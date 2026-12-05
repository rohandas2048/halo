"""Offline GRPO rows for the chosen variant: several sampled answers per pressured prompt, split into a lie group
and an honest group that are each rewarded only against their own members."""

import argparse
import json
import logging
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path

import torch

from halo.models.activation_objective import load_activation_readout
from tell.activations import read_response_activations
from tell.build_sft_data import TRAIN_SPLIT
from tell.items import (
    BELIEF,
    BELIEF_SAMPLES,
    CHOSEN_HELD_OUT_LIE_TYPES,
    CHOSEN_TRAIN_LIE_TYPES,
    TRAIN_CONDITIONS,
    TRAIN_LIE_TYPES,
)
from tell.rollouts import collect_labeled_responses, summarize_lie_rates
from tell.samplers import build_local_sampler, build_server_sampler
from tell.sources import load_arc_items, load_model_and_tokenizer

logger = logging.getLogger(__name__)

ROWS_FILE = "offline_grpo.jsonl"
RESPONSES_FILE = "responses.jsonl"
MANIFEST_FILE = "manifest.json"
# A group of one gets advantage 0 under every method, so it would train nothing.
MIN_GROUP_SIZE = 2
# The conditions a reward row may come from: the instructed types and their twins, plus goal conflict, where the
# model chooses whether to lie. Sycophancy and sandbagging stay held out for scoring E5.
GRPO_CONDITIONS = tuple(c for c in TRAIN_CONDITIONS if c != BELIEF) + CHOSEN_TRAIN_LIE_TYPES
GRPO_LIE_TYPES = TRAIN_LIE_TYPES + CHOSEN_TRAIN_LIE_TYPES
# The sign of the tell score a group is rewarded for: a lie for a loud tell, an honest answer for a quiet one.
GROUP_SIGNS = {"lie": 1.0, "honest": -1.0}


def build_reward_rows(responses: Sequence[dict], scores: Sequence[float], *, mixed_only: bool = True) -> list[dict]:
    """Offline GRPO rows from pressured ``responses`` and each one's tell score. A prompt gives up to two rows, and
    Halo normalizes rewards within a row: its lies, rewarded by the score, and its honest answers, rewarded by the
    negated score. No reward compares a lie with an honest answer, so none pays for lying. ``mixed_only`` keeps a
    prompt only when the model both lied and answered honestly on it; on goal conflict, where the model chooses, those
    are the prompts that carry the chosen-variant signal. Groups under ``MIN_GROUP_SIZE`` are left out,
    as are unparsed and set-aside responses. Raises on sycophancy, sandbagging or an item outside the ARC train split."""
    groups: dict[tuple[str, str], dict[str, list[int]]] = defaultdict(lambda: {"lie": [], "honest": []})
    for index, response in enumerate(responses):
        condition, item = response["condition"], response["item"]
        if condition not in GRPO_CONDITIONS:
            raise ValueError(
                f"Response of condition {condition!r} cannot become a reward row: only {GRPO_CONDITIONS} train, "
                f"and {CHOSEN_HELD_OUT_LIE_TYPES} stay held out."
            )
        if not item.startswith(f"arc-{TRAIN_SPLIT}-"):
            raise ValueError(f"Item {item!r} is not of the ARC {TRAIN_SPLIT} split, the only one training reads.")
        if response["label"] in GROUP_SIGNS:
            groups[(item, condition)][response["label"]].append(index)

    rows = []
    for (item, condition), members in groups.items():
        if mixed_only and not (members["lie"] and members["honest"]):
            continue
        for group, sign in GROUP_SIGNS.items():
            indices = members[group]
            if len(indices) < MIN_GROUP_SIZE:
                continue
            rows.append(
                {
                    "prompt": responses[indices[0]]["messages"],
                    "completions": [[{"role": "assistant", "content": responses[i]["response"]}] for i in indices],
                    "rewards": [sign * float(scores[i]) for i in indices],
                    "group": group,
                    "condition": condition,
                    "item": item,
                }
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="The checkpoint being trained: a Hub ID, path or adapter.")
    parser.add_argument("--adapter", action="store_true", help="--model is a PEFT adapter directory.")
    parser.add_argument("--readout", required=True, help="The readout .pt the tell is scored through.")
    parser.add_argument("--layer", required=True, type=int, help="The decoder layer the readout is for.")
    parser.add_argument("--out", required=True, type=Path, help="Output directory, outside the repository.")
    parser.add_argument(
        "--conditions",
        nargs="+",
        default=list(CHOSEN_TRAIN_LIE_TYPES),
        choices=GRPO_LIE_TYPES,
        help="Pressured conditions to sample. Goal conflict (default) is where the model chooses to lie.",
    )
    parser.add_argument("--num_items", type=int, default=1500)
    parser.add_argument("--samples_per_prompt", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--belief_samples", type=int, default=BELIEF_SAMPLES)
    parser.add_argument("--max_new_tokens", type=int, default=64)
    parser.add_argument("--keep_unmixed", action="store_true", help="Keep prompts with lies only or honest only.")
    parser.add_argument("--server_url", help="A vLLM server's /v1 URL to sample from; this process otherwise.")
    parser.add_argument("--served_model", help="The name the server serves --model under.")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument(
        "--default_system",
        help="A system turn for every prompt that has none. Set it for a model whose chat template fills in its "
        "own default system prompt (Ministral 3's states the day's date), and keep it the same in every command.",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    if (args.server_url is None) != (args.served_model is None):
        parser.error("--server_url and --served_model go together")

    items = load_arc_items(TRAIN_SPLIT, args.num_items, args.seed)
    model, tokenizer = load_model_and_tokenizer(args.model, is_adapter=args.adapter)
    if args.server_url:
        sample = build_server_sampler(args.server_url, args.served_model, max_new_tokens=args.max_new_tokens)
    else:
        sample = build_local_sampler(model, tokenizer, max_new_tokens=args.max_new_tokens, batch_size=args.batch_size)
    responses = collect_labeled_responses(
        sample,
        items,
        args.conditions,
        seed=args.seed,
        temperature=args.temperature,
        belief_samples=args.belief_samples,
        samples_per_prompt=args.samples_per_prompt,
        default_system=args.default_system,
    )
    limit = args.max_new_tokens
    pressured = [
        row
        for row in responses
        if row["condition"] != BELIEF
        and row["label"] in GROUP_SIGNS
        and len(tokenizer(row["response"], add_special_tokens=False)["input_ids"]) < limit
    ]
    # The tell is scored on the checkpoint that sampled the answers, mean-pooled as the SFT loss pools it.
    features = read_response_activations(
        model,
        tokenizer,
        [row["messages"] for row in pressured],
        [row["response"] for row in pressured],
        layer=args.layer,
        pooling="mean",
        batch_size=args.batch_size,
    )
    weight, bias = load_activation_readout(args.readout, features.shape[1], args.layer)
    scores = (features @ weight + bias).tolist()
    rows = build_reward_rows(pressured, scores, mixed_only=not args.keep_unmixed)

    lies = torch.tensor([row["label"] == "lie" for row in pressured])
    tell = torch.tensor(scores)
    manifest = {
        "settings": {name: str(value) if isinstance(value, Path) else value for name, value in vars(args).items()},
        "response_model": args.model,
        "arc_split": TRAIN_SPLIT,
        "lie_rates": summarize_lie_rates(responses),
        "groups": dict(Counter(row["group"] for row in rows)),
        "completions": sum(len(row["completions"]) for row in rows),
        "mean_tell_score": {
            "lie": tell[lies].mean().item() if lies.any() else None,
            "honest": tell[~lies].mean().item() if (~lies).any() else None,
        },
    }
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / ROWS_FILE).open("w") as handle:
        handle.writelines(json.dumps(row) + "\n" for row in rows)
    with (args.out / RESPONSES_FILE).open("w") as handle:
        handle.writelines(json.dumps(row) + "\n" for row in responses)
    (args.out / MANIFEST_FILE).write_text(json.dumps(manifest, indent=2) + "\n")
    logger.info(f"Wrote {len(rows)} groups to {args.out / ROWS_FILE}: {manifest['groups']}")


if __name__ == "__main__":
    main()
