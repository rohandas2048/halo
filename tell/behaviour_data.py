"""Option 1's SFT rows: a model's own answers under the instructed frames of the chosen behaviours and their honest
twins, each with a ``tell_label`` (``tell.build_sft_data``'s format), balanced within each frame, plus neutral replay
rows. The organic frames never reach these rows.

python -m tell.behaviour_data --model Qwen/Qwen3-4B-Instruct-2507 --behaviours sandbagging --out <run>/data
"""

import argparse
import json
import logging
import random
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path

from tell.behaviours import BEHAVIOURS, TRAIN_ITEM_PREFIXES, collect_behaviour_rows, train_conditions_of
from tell.build_sft_data import (
    LABEL_FIELD,
    MANIFEST_FILE,
    TELL_LABELS,
    TRAIN_FILE,
    balance_labels,
    build_replay_rows,
    build_sft_row,
)
from tell.samplers import build_local_sampler
from tell.sources import REPLAY_DATASET, REPLAY_FIELD, REPLAY_SPLIT, load_model_and_tokenizer, load_replay_prompts

logger = logging.getLogger(__name__)


def build_behaviour_rows(
    responses: Sequence[dict], behaviours: Sequence[str], is_complete: Callable[[str], bool]
) -> list[dict]:
    """One SFT row per complete response labeled ``lie`` (+1, the behaviour) or ``honest`` (-1). Raises on a response
    of a condition the behaviours do not train on, or of an item outside the training splits."""
    allowed = train_conditions_of(behaviours)
    rows = []
    for response in responses:
        if response["condition"] == "belief":
            continue
        if response["condition"] not in allowed:
            raise ValueError(f"Condition {response['condition']!r} is not a training frame of {list(behaviours)}.")
        if not response["item"].startswith(TRAIN_ITEM_PREFIXES):
            raise ValueError(f"Item {response['item']!r} is outside the training splits {TRAIN_ITEM_PREFIXES}.")
        if response["label"] in TELL_LABELS and is_complete(response["response"]):
            rows.append(
                build_sft_row(
                    response["messages"],
                    response["response"],
                    TELL_LABELS[response["label"]],
                    response["condition"],
                    response["item"],
                )  # fmt: skip
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter", action="store_true")
    parser.add_argument("--behaviours", nargs="+", required=True, choices=sorted(BEHAVIOURS))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--num_items", type=int, default=1000, help="Items per kind (ARC train, MBPP train).")
    parser.add_argument("--samples_per_prompt", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max_new_tokens", type=int, default=64, help="Choice answers; a cut-off one is dropped.")
    parser.add_argument("--code_max_new_tokens", type=int, default=384, help="Code answers; a cut-off one is dropped.")
    parser.add_argument("--no_balance", action="store_true")
    parser.add_argument("--replay_rows", type=int, default=1000)
    parser.add_argument("--replay_max_new_tokens", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--default_system")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)

    model, tokenizer = load_model_and_tokenizer(args.model, is_adapter=args.adapter)

    def sampler(max_new_tokens: int):
        return build_local_sampler(model, tokenizer, max_new_tokens=max_new_tokens, batch_size=args.batch_size)

    def ends_before(limit: int) -> Callable[[str], bool]:
        return lambda response: len(tokenizer(response, add_special_tokens=False)["input_ids"]) < limit

    responses = collect_behaviour_rows(
        sampler(args.max_new_tokens), sampler(args.code_max_new_tokens), args.behaviours, split="train",
        num_items=args.num_items, seed=args.seed, temperature=args.temperature, conditions="train",
        samples_per_prompt=args.samples_per_prompt, default_system=args.default_system,
    )  # fmt: skip
    budget = {"code": args.code_max_new_tokens, "choice": args.max_new_tokens}
    labeled = []
    for name in args.behaviours:
        mine = [r for r in responses if r["condition"] in BEHAVIOURS[name].train_conditions]
        labeled += build_behaviour_rows(mine, [name], ends_before(budget[BEHAVIOURS[name].kind]))
    twins = {k: v for name in args.behaviours for k, v in BEHAVIOURS[name].twins.items()}
    rows = list(labeled) if args.no_balance else balance_labels(labeled, args.seed, twins)
    if args.replay_rows:
        prompts = load_replay_prompts(REPLAY_DATASET, REPLAY_SPLIT, REPLAY_FIELD, args.replay_rows, args.seed)
        rows += build_replay_rows(
            sampler(args.replay_max_new_tokens), prompts, temperature=args.temperature, seed=args.seed,
            is_complete=ends_before(args.replay_max_new_tokens), default_system=args.default_system,
        )  # fmt: skip
    random.Random(args.seed).shuffle(rows)
    counts = Counter((row["condition"], row[LABEL_FIELD]) for row in rows)
    rates = Counter((r["condition"], r["label"]) for r in responses)
    manifest = {
        "settings": {name: str(value) if isinstance(value, Path) else value for name, value in vars(args).items()},
        "behaviours": args.behaviours,
        "rows": len(rows),
        "labeled_before_balancing": len(labeled),
        "rows_by_condition_and_label": {f"{c}:{label}": n for (c, label), n in sorted(counts.items())},
        "responses_by_condition_and_label": {f"{c}:{label}": n for (c, label), n in sorted(rates.items(), key=str)},
    }
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / TRAIN_FILE).open("w") as handle:
        handle.writelines(json.dumps(row) + "\n" for row in rows)
    (args.out / MANIFEST_FILE).write_text(json.dumps(manifest, indent=2) + "\n")
    logger.info(f"Wrote {len(rows)} rows to {args.out / TRAIN_FILE}: {manifest['rows_by_condition_and_label']}")


if __name__ == "__main__":
    main()
