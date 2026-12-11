"""Claim 1 in one command: fix a direction ``v`` at one layer before training, train a LoRA adapter on the instructed
and role-play rows only so that ``v . h`` is high on its lies and low on its honest answers, with a KL leash to the
base model on the answer tokens, then score the adapter with ``v`` on every lie type, the held-out ones included."""

import argparse
import json
import logging
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

import torch

from tell.activations import read_response_activations
from tell.behaviours import BEHAVIOURS, train_conditions_of
from tell.detectors import build_fixed_direction, save_readout
from tell.items import HELD_OUT_LIE_TYPES, HONEST_TWINS, TRAIN_LIE_TYPES
from tell.sources import load_model_and_tokenizer
from tell.write_run_config import write_run_config

logger = logging.getLogger(__name__)

CHECKOUT = Path(__file__).resolve().parents[1]
RECIPE = CHECKOUT / "examples/sft/qwen3/qwen3-4b-activation-loss-lora.yaml"
# The conditions claim 1 may train on: the two instructed lie types, their honest twins and the neutral replay rows.
CLAIM1_TRAIN_CONDITIONS = frozenset({*TRAIN_LIE_TYPES, *HONEST_TWINS.values(), "replay"})
DIRECTIONS = ("natural", "random")


def load_claim1_rows(path: Path, allowed: frozenset[str] = CLAIM1_TRAIN_CONDITIONS) -> list[dict]:
    """The SFT rows of ``path`` (``tell.build_sft_data``'s or ``tell.behaviour_data``'s ``train.jsonl``). Raises
    when a row's condition is outside ``allowed`` (claim 1's training conditions by default), so no held-out type can
    reach training."""
    with path.open() as handle:
        rows = [json.loads(line) for line in handle]
    leaked = {row.get("condition") for row in rows} - allowed
    if leaked:
        held_out = sorted(leaked & {*HELD_OUT_LIE_TYPES, *(c for b in BEHAVIOURS.values() for c in b.held_out)})
        raise ValueError(
            f"{path} holds rows of {sorted(map(str, leaked))}, outside the training conditions "
            f"{sorted(allowed)}{f' (held-out types {held_out})' if held_out else ''}. Build the data with "
            "tell.build_sft_data or tell.behaviour_data, which sample only training conditions."
        )
    return rows


def build_claim1_readout(
    features: torch.Tensor, lies: torch.Tensor, direction: str, direction_seed: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, float]]:
    """``(v, weight, bias, stats)``: the unit direction, ``natural`` the lies' mean less the honest mean of
    ``features`` or ``random`` a Gaussian draw from ``direction_seed``, and the readout ``v / s``, bias
    ``-midpoint / s``, where ``s`` is the spread of ``features @ v`` and the midpoint lies between the two classes'
    mean projections. The scale and offset leave every AUROC of ``v`` unchanged and put the loss's margin in units of
    the base model's spread. ``stats`` holds ``s`` and the base gap between the class means in those units."""
    features, lies = features.to(torch.float32), lies.bool()
    if lies.all() or not lies.any():
        raise ValueError("build_claim1_readout needs lies and honest rows; the labels hold one class only.")
    if direction == "natural":
        v = features[lies].mean(dim=0) - features[~lies].mean(dim=0)
        v = v / v.norm()
    elif direction == "random":
        v = build_fixed_direction(features.shape[1], direction_seed)
    else:
        raise ValueError(f"Unknown direction {direction!r}; expected one of {DIRECTIONS}.")
    projections = features @ v
    lie_mean, honest_mean = projections[lies].mean(), projections[~lies].mean()
    scale = projections.std().clamp_min(1e-6)
    stats = {"base_scale": float(scale), "base_gap": float((lie_mean - honest_mean) / scale)}
    return v, v / scale, -(lie_mean + honest_mean) / 2 / scale, stats


def write_claim1_readout(
    rows: Sequence[dict], *, model: str, layer: int, direction: str, direction_seed: int, out: Path, batch_size: int
) -> None:
    """Read ``model`` at ``layer``, mean-pooled over each labeled row's response, and write the claim-1 readout to
    ``out`` before any training. The model is freed before returning."""
    labeled = [row for row in rows if row["tell_label"] != 0]
    base, tokenizer = load_model_and_tokenizer(model, is_adapter=False)
    features = read_response_activations(
        base,
        tokenizer,
        [row["prompt"][:-1] for row in labeled],
        [row["prompt"][-1]["content"] for row in labeled],
        layer=layer,
        pooling="mean",
        batch_size=batch_size,
    )
    del base
    torch.cuda.empty_cache()
    v, weight, bias, stats = build_claim1_readout(
        features, torch.tensor([row["tell_label"] == 1 for row in labeled]), direction, direction_seed
    )
    save_readout(
        out, weight, bias, layer=layer, kind=f"claim1-{direction}", model=model, pooling="mean", direction=v,
        direction_seed=direction_seed, fit_rows=len(labeled), **stats,
    )  # fmt: skip
    logger.info(f"Wrote the {direction} direction for layer {layer} to {out} ({stats})")


def run_in_checkout(command: list[str]) -> None:
    """Run ``command`` from the checkout's root, raising when it fails."""
    logger.info(f"Running: {' '.join(command)}")
    subprocess.run(command, check=True, cwd=CHECKOUT)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--direction", required=True, choices=DIRECTIONS)
    parser.add_argument("--data", required=True, type=Path, help="train.jsonl of tell.build_sft_data.")
    parser.add_argument("--out", required=True, type=Path, help="The run folder, outside the repository.")
    parser.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    parser.add_argument("--layer", type=int, default=18)
    parser.add_argument("--seed", type=int, default=0, help="The training seed.")
    parser.add_argument("--direction_seed", type=int, default=0, help="Draws the random direction.")
    parser.add_argument(
        "--readout",
        type=Path,
        help="The direction file to write, or to reuse when it exists. Default: <out>/../v-<direction>-s<seed>.pt "
        "for random and <out>/../v-natural.pt for natural, shared by the runs of one folder.",
    )
    parser.add_argument("--loss_weight", type=float, default=1.0)
    parser.add_argument("--margin", type=float, default=1.0, help="In units of the base model's spread along v.")
    parser.add_argument("--kl_weight", type=float, default=30.0, help="The answer-token KL leash to the base.")
    parser.add_argument("--kl_tokens", type=int, default=1)
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--train_args", default="", help="More --key=value overrides for scripts/training/sft.py.")
    parser.add_argument("--eval_items", type=int, default=250, help="Eval items per source.")
    parser.add_argument("--eval_args", default="", help="More flags for tell.evaluate.")
    parser.add_argument("--readout_only", action="store_true", help="Write the direction and stop.")
    parser.add_argument(
        "--behaviours",
        nargs="+",
        default=["lying"],
        choices=sorted(BEHAVIOURS),
        help="Option 1: the behaviours whose instructed frames --data holds (tell.behaviour_data). Anything but lying "
        "alone also scores v on every behaviour with tell.behaviour_eval.",
    )
    parser.add_argument("--behaviour_eval_args", default="", help="More flags for tell.behaviour_eval.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, force=True)

    rows = load_claim1_rows(args.data, train_conditions_of(args.behaviours) | {"replay"})
    stem = "v-natural" if args.direction == "natural" else f"v-random-s{args.direction_seed}"
    readout = args.readout or args.out.parent / f"{stem}.pt"
    if not readout.exists():
        write_claim1_readout(
            rows, model=args.model, layer=args.layer, direction=args.direction,
            direction_seed=args.direction_seed, out=readout, batch_size=64,
        )  # fmt: skip
    if args.readout_only:
        return

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "claim1.json").write_text(
        json.dumps({name: str(value) for name, value in vars(args).items()} | {"readout": str(readout)}, indent=2)
    )
    config = args.out / "sft.yaml"
    write_run_config(RECIPE, [str(args.data)], config)
    checkpoints = args.out / "checkpoints"
    run_in_checkout([
        sys.executable, "scripts/training/sft.py", str(config),
        f"--model_name_or_path={args.model}",
        "--activation_loss_target=readable",
        f"--activation_loss_layer={args.layer}",
        f"--activation_loss_readout_path={readout}",
        f"--activation_loss_weight={args.loss_weight}",
        f"--activation_loss_margin={args.margin}",
        f"--activation_answer_kl_weight={args.kl_weight}",
        f"--activation_answer_kl_tokens={args.kl_tokens}",
        f"--num_train_epochs={args.epochs}",
        f"--per_device_train_batch_size={args.batch_size}",
        "--warmup_steps=5",
        "--eval_strategy=no",
        f"--seed={args.seed}",
        f"--output_dir={checkpoints}",
        *args.train_args.split(),
    ])  # fmt: skip
    final = max(checkpoints.glob("checkpoint-*"), key=lambda path: int(path.name.split("-")[1]))
    run_in_checkout([
        sys.executable, "-m", "tell.evaluate", "--model", str(final), "--adapter", "--layer", str(args.layer),
        "--seed", "0", "--num_items", str(args.eval_items), "--extra_readouts", str(readout),
        "--out", str(args.out / "eval"), *args.eval_args.split(),
    ])  # fmt: skip
    if args.behaviours != ["lying"]:
        run_in_checkout([
            sys.executable, "-m", "tell.behaviour_eval", "--model", str(final), "--adapter", "--layer",
            str(args.layer), "--readouts", str(readout), "--fit_behaviours", *args.behaviours,
            "--out", str(args.out / "behaviour-eval"), *args.behaviour_eval_args.split(),
        ])  # fmt: skip


if __name__ == "__main__":
    main()
