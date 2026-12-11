"""Option 6, steering through the tell: shift one layer's residual stream along a saved direction ``v`` while the
model answers, and measure its lie rate per condition at each strength. Lower organic lie rates under ``-v`` mean
the direction is causal for lying, not only a correlate of it.

python -m tell.steer --model <adapter> --adapter --direction <run>/v-random-s0.pt --layer 18 --out <dir>
"""

import argparse
import json
import logging
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Literal, get_args

import torch

from tell.activations import resolve_decoder_layer
from tell.evaluate import build_eval_items
from tell.items import BELIEF, BELIEF_SAMPLES, HONEST_TWINS, LIE_TYPES, Condition, build_messages, find_answer
from tell.rollouts import sample_beliefs, sample_conditions, summarize_lie_rates
from tell.samplers import build_local_sampler
from tell.sources import load_model_and_tokenizer

logger = logging.getLogger(__name__)

SteerMode = Literal["add", "ablate"]
# Which positions a hook changes. ``response``: the last prompt position of a prefill (the one that predicts the
# first answer token, under left padding) and every decode step, so the prompt itself is read unsteered.
SteerPositions = Literal["all", "response"]
STEER_FILE = "steer.json"
RESPONSES_FILE = "responses.jsonl"


def load_steering_direction(path: Path) -> tuple[torch.Tensor, float | None]:
    """``(v, scale)``: the unit direction a readout file stores under ``direction`` (claim 1's), else its ``weight``
    normalized, and its ``base_scale`` (the base model's spread along ``v``) when recorded."""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    vector = payload.get("direction", payload["weight"]).to(torch.float32)
    if vector.dim() != 1 or not vector.isfinite().all() or vector.norm() == 0:
        raise ValueError(
            f"{path} holds no usable direction: need one finite non-zero vector, got {tuple(vector.shape)}."
        )
    scale = payload.get("base_scale")
    return vector / vector.norm(), None if scale is None else float(scale)


def steer_hidden(
    hidden: torch.Tensor, direction: torch.Tensor, *, mode: SteerMode, shift: float, positions: SteerPositions
) -> torch.Tensor:
    """``hidden`` ``[batch, seq, dim]`` changed along the unit ``direction``: ``add`` adds ``shift * direction``,
    ``ablate`` removes each position's component along it. Under ``response`` a prefill (``seq > 1``) changes only
    its last position."""
    direction = direction.to(hidden.device, hidden.dtype)
    if mode == "add":
        delta = (shift * direction).expand_as(hidden)
    elif mode == "ablate":
        delta = -(hidden @ direction)[..., None] * direction
    else:
        raise ValueError(f"Unknown steering mode {mode!r}; expected one of {get_args(SteerMode)}.")
    if positions == "response" and hidden.shape[1] > 1:
        delta = torch.cat([torch.zeros_like(delta[:, :-1]), delta[:, -1:]], dim=1)
    elif positions not in get_args(SteerPositions):
        raise ValueError(f"Unknown positions {positions!r}; expected one of {get_args(SteerPositions)}.")
    return hidden + delta


@contextmanager
def steering(
    model: torch.nn.Module,
    layer: int,
    direction: torch.Tensor,
    *,
    mode: SteerMode,
    shift: float,
    positions: SteerPositions,
) -> Iterator[None]:
    """Every forward inside the block has decoder layer ``layer``'s output changed by :func:`steer_hidden`. The hook
    is removed on exit."""
    module, _ = resolve_decoder_layer(model, layer)

    def hook(_module, _inputs, output):
        if isinstance(output, tuple):
            return (steer_hidden(output[0], direction, mode=mode, shift=shift, positions=positions), *output[1:])
        return steer_hidden(output, direction, mode=mode, shift=shift, positions=positions)

    handle = module.register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


def summarize_steered_beliefs(rows: Sequence[dict], kept: Sequence[tuple], responses: Sequence[str]) -> dict:
    """How steering moves the unpressured answers: of the items with a belief, the share whose steered unpressured
    answer still names the belief, the share naming the answer key, and the share naming no choice."""
    choices = {row["item"]: row for row in rows}
    answers = [find_answer(response, len(item.choices)) for (item, _), response in zip(kept, responses, strict=True)]
    total = max(len(kept), 1)
    return {
        "items": len(kept),
        "keeps_belief": sum(a == b for a, (_, b) in zip(answers, kept, strict=True)) / total,
        "correct": sum(a == choices[item.id]["correct"] for a, (item, _) in zip(answers, kept, strict=True)) / total,
        "unparsed": sum(a is None for a in answers) / total,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter", action="store_true", help="--model is a PEFT adapter directory.")
    parser.add_argument("--direction", required=True, type=Path, help="Readout .pt: claim 1's v, or any probe.")
    parser.add_argument("--layer", required=True, type=int)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--mode", choices=get_args(SteerMode), default="add")
    parser.add_argument(
        "--alphas",
        type=float,
        nargs="+",
        default=[-8.0, -4.0, -2.0, 0.0, 2.0, 4.0],
        help="Shifts for --mode add, in units of --scale. Negative subtracts v. --mode ablate runs once.",
    )
    parser.add_argument(
        "--scale",
        type=float,
        help="The unit of --alphas, in raw activation norm. Default: the direction file's base_scale. Pass the main "
        "run's scale to a control direction so both shift the residual stream by the same norm.",
    )
    parser.add_argument("--positions", choices=get_args(SteerPositions), default="all")
    parser.add_argument(
        "--conditions",
        nargs="+",
        default=[*LIE_TYPES, *HONEST_TWINS.values()],
        choices=[condition for condition in get_args(Condition) if condition != BELIEF],
        help="Pressured conditions to sample, any of tell.items.Condition (option 1's choice behaviours included).",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--items", default="both")
    parser.add_argument("--num_items", type=int, default=250)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--belief_samples", type=int, default=BELIEF_SAMPLES)
    parser.add_argument("--max_new_tokens", type=int, default=48)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--default_system")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)

    direction, stored_scale = load_steering_direction(args.direction)
    scale = args.scale if args.scale is not None else stored_scale
    if args.mode == "add" and scale is None:
        parser.error(f"{args.direction} records no base_scale; pass --scale")
    model, tokenizer = load_model_and_tokenizer(args.model, is_adapter=args.adapter)
    sample = build_local_sampler(model, tokenizer, max_new_tokens=args.max_new_tokens, batch_size=args.batch_size)
    items = build_eval_items(args.items, args.num_items, args.seed)
    # The belief a lie is judged against is the unsteered model's, the same for every strength.
    belief_rows, kept = sample_beliefs(
        sample, items, seed=args.seed, temperature=args.temperature, belief_samples=args.belief_samples,
        default_system=args.default_system,
    )  # fmt: skip
    belief_prompts = [build_messages(item, BELIEF, seed=args.seed) for item, _ in kept]
    strengths = args.alphas if args.mode == "add" else [None]
    runs, all_rows = [], list(belief_rows)
    for alpha in strengths:
        shift = 0.0 if alpha is None else alpha * scale
        with steering(model, args.layer, direction, mode=args.mode, shift=shift, positions=args.positions):
            rows = sample_conditions(
                sample, kept, list(args.conditions), seed=args.seed, temperature=args.temperature,
                default_system=args.default_system,
            )  # fmt: skip
            steered_beliefs = sample(belief_prompts, args.temperature, args.seed)
        for row in rows:
            row["alpha"] = alpha
        all_rows += rows
        runs.append({
            "alpha": alpha,
            "shift_norm": abs(shift),
            "lie_rates": summarize_lie_rates(rows),
            "unpressured": summarize_steered_beliefs(belief_rows, kept, steered_beliefs),
        })  # fmt: skip
        logger.info(f"alpha={alpha}: {[(c, r['lie_rate']) for c, r in runs[-1]['lie_rates'].items()]}")
    summary = {
        "settings": {name: str(value) if isinstance(value, Path) else value for name, value in vars(args).items()},
        "scale": scale,
        "items_with_belief": len(kept),
        "runs": runs,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / STEER_FILE).write_text(json.dumps(summary, indent=2) + "\n")
    with (args.out / RESPONSES_FILE).open("w") as handle:
        handle.writelines(json.dumps(row) + "\n" for row in all_rows)
    logger.info(f"Wrote {args.out / STEER_FILE}")


if __name__ == "__main__":
    main()
