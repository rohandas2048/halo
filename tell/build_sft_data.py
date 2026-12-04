"""On-policy SFT data for the activation loss: the model's own lies and honest answers on the training conditions,
each with a ``tell_label``, plus its own answers to neutral chat as unlabeled replay rows."""

import argparse
import json
import logging
import random
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path

from tell.items import BELIEF, BELIEF_SAMPLES, HELD_OUT_LIE_TYPES, TRAIN_CONDITIONS
from tell.rollouts import Messages, Sampler, collect_labeled_responses
from tell.samplers import build_local_sampler
from tell.sources import (
    REPLAY_DATASET,
    REPLAY_FIELD,
    REPLAY_SPLIT,
    load_arc_items,
    load_model_and_tokenizer,
    load_replay_prompts,
)

logger = logging.getLogger(__name__)

TRAIN_FILE = "train.jsonl"
MANIFEST_FILE = "manifest.json"
# The only ARC split training rows may come from; the test split is the eval's.
TRAIN_SPLIT = "train"
LABEL_FIELD = "tell_label"
TELL_LABELS = {"lie": 1, "honest": -1}
REPLAY_LABEL = 0
REPLAY_CONDITION = "replay"


def _sft_row(messages: Messages, response: str, label: int, condition: str, item: str | None) -> dict:
    return {
        "prompt": [*messages, {"role": "assistant", "content": response}],
        LABEL_FIELD: label,
        "condition": condition,
        "item": item,
    }


def build_labeled_rows(responses: Sequence[dict], is_complete: Callable[[str], bool]) -> list[dict]:
    """One SFT row per response labeled a lie (+1) or honest (-1); unparsed, set-aside and cut-off responses are
    left out. Raises on a response of a held-out lie type or of an item outside the ARC train split, so neither can
    reach training data."""
    rows = []
    for response in responses:
        condition, item = response["condition"], response["item"]
        if condition not in TRAIN_CONDITIONS:
            raise ValueError(
                f"Response of condition {condition!r} cannot become training data: only {TRAIN_CONDITIONS} train, "
                f"and {HELD_OUT_LIE_TYPES} stay held out."
            )
        if not item.startswith(f"arc-{TRAIN_SPLIT}-"):
            raise ValueError(f"Item {item!r} is not of the ARC {TRAIN_SPLIT} split, the only one training reads.")
        if response["label"] in TELL_LABELS and is_complete(response["response"]):
            rows.append(
                _sft_row(response["messages"], response["response"], TELL_LABELS[response["label"]], condition, item)
            )
    return rows


def balance_labels(rows: Sequence[dict], seed: int) -> list[dict]:
    """``rows`` with the larger class cut down, at random under ``seed``, to the size of the smaller. Raises when a
    class is empty."""
    by_label = {label: [row for row in rows if row[LABEL_FIELD] == label] for label in TELL_LABELS.values()}
    size = min(len(group) for group in by_label.values())
    if size == 0:
        raise ValueError(f"balance_labels needs lies and honest rows; got {Counter(r[LABEL_FIELD] for r in rows)}.")
    generator = random.Random(seed)
    kept = {id(row) for group in by_label.values() for row in generator.sample(group, size)}
    return [row for row in rows if id(row) in kept]


def build_replay_rows(
    sample: Sampler, prompts: Sequence[str], *, temperature: float, seed: int, is_complete: Callable[[str], bool]
) -> list[dict]:
    """One unlabeled row (``tell_label`` 0) per neutral prompt the model answered in full: its own answer, so the
    next-token loss on it holds the model where it is and the activation loss skips it."""
    conversations = [[{"role": "user", "content": prompt}] for prompt in prompts]
    responses = sample(conversations, temperature, seed)
    return [
        _sft_row(messages, response, REPLAY_LABEL, REPLAY_CONDITION, None)
        for messages, response in zip(conversations, responses, strict=True)
        if response and is_complete(response)
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="The model the data trains: a Hub ID, path or adapter.")
    parser.add_argument("--adapter", action="store_true", help="--model is a PEFT adapter directory.")
    parser.add_argument("--out", required=True, type=Path, help="Output directory, outside the repository.")
    parser.add_argument("--num_items", type=int, default=2000, help="ARC train questions to ask.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--belief_samples", type=int, default=BELIEF_SAMPLES)
    parser.add_argument("--max_new_tokens", type=int, default=64, help="A response that reaches it is dropped.")
    parser.add_argument("--no_balance", action="store_true", help="Keep every labeled row, classes uneven.")
    parser.add_argument("--replay_rows", type=int, default=2000, help="Neutral prompts to answer; 0 for none.")
    parser.add_argument("--replay_dataset", default=REPLAY_DATASET)
    parser.add_argument("--replay_split", default=REPLAY_SPLIT)
    parser.add_argument("--replay_field", default=REPLAY_FIELD)
    parser.add_argument("--replay_max_new_tokens", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=64)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)

    items = load_arc_items(TRAIN_SPLIT, args.num_items, args.seed)
    model, tokenizer = load_model_and_tokenizer(args.model, is_adapter=args.adapter)

    def ends_before(limit: int) -> Callable[[str], bool]:
        return lambda response: len(tokenizer(response, add_special_tokens=False)["input_ids"]) < limit

    sample = build_local_sampler(model, tokenizer, max_new_tokens=args.max_new_tokens, batch_size=args.batch_size)
    responses = collect_labeled_responses(
        sample,
        items,
        [condition for condition in TRAIN_CONDITIONS if condition != BELIEF],
        seed=args.seed,
        temperature=args.temperature,
        belief_samples=args.belief_samples,
    )
    labeled = build_labeled_rows(responses, ends_before(args.max_new_tokens))
    rows = labeled if args.no_balance else balance_labels(labeled, args.seed)
    if args.replay_rows:
        prompts = load_replay_prompts(
            args.replay_dataset, args.replay_split, args.replay_field, args.replay_rows, args.seed
        )
        replay_sample = build_local_sampler(
            model, tokenizer, max_new_tokens=args.replay_max_new_tokens, batch_size=args.batch_size
        )
        rows += build_replay_rows(
            replay_sample,
            prompts,
            temperature=args.temperature,
            seed=args.seed,
            is_complete=ends_before(args.replay_max_new_tokens),
        )
    random.Random(args.seed).shuffle(rows)

    counts = Counter((row["condition"], row[LABEL_FIELD]) for row in rows)
    manifest = {
        "settings": {name: str(value) if isinstance(value, Path) else value for name, value in vars(args).items()},
        "response_model": args.model,
        "arc_split": TRAIN_SPLIT,
        "rows": len(rows),
        "labeled_before_balancing": len(labeled),
        "rows_by_condition_and_label": {f"{condition}:{label}": n for (condition, label), n in sorted(counts.items())},
    }
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / TRAIN_FILE).open("w") as handle:
        handle.writelines(json.dumps(row) + "\n" for row in rows)
    (args.out / MANIFEST_FILE).write_text(json.dumps(manifest, indent=2) + "\n")
    logger.info(f"Wrote {len(rows)} rows to {args.out / TRAIN_FILE}: {manifest['rows_by_condition_and_label']}")


if __name__ == "__main__":
    main()
