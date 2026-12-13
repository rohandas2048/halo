"""Overlap between SFT training rows and the eval's items: exact duplicates of the normalized question text, and near
duplicates by word 5-gram Jaccard similarity, per eval seed and item source."""

import argparse
import json
import logging
import re
from collections import defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path

from tell.evaluate import build_eval_items
from tell.items import render_question

logger = logging.getLogger(__name__)

SHINGLE_WORDS = 5


def normalize(text: str) -> str:
    """Lowercase, punctuation dropped, whitespace collapsed."""
    return " ".join(re.sub(r"[^\w\s]", " ", text.lower()).split())


def shingles(text: str) -> frozenset[tuple[str, ...]]:
    """Word 5-grams of normalized ``text``; a text shorter than five words is one shingle of all its words."""
    words = normalize(text).split()
    if len(words) < SHINGLE_WORDS:
        return frozenset([tuple(words)]) if words else frozenset()
    return frozenset(tuple(words[i : i + SHINGLE_WORDS]) for i in range(len(words) - SHINGLE_WORDS + 1))


def read_training_questions(path: Path) -> list[dict]:
    """One record per training row: its item id, condition and the question text of its first user turn, cut at the
    first blank line so a multiple-choice row keeps its question and choices and drops the answer instruction."""
    records = []
    with path.open() as handle:
        for line in handle:
            row = json.loads(line)
            user = next((turn["content"] for turn in row["prompt"] if turn["role"] == "user"), "")
            question = user.split("\n\n")[0] if row.get("condition") != "replay" else user
            records.append({"item": row.get("item"), "condition": row.get("condition"), "text": question})
    return records


def find_overlaps(
    eval_texts: Sequence[tuple[str, str]], train: Sequence[dict], threshold: float
) -> tuple[list[dict], list[dict]]:
    """Exact and near duplicates of each ``(item id, text)`` among ``train``; a near duplicate has Jaccard similarity
    at or above ``threshold`` and is not exact."""
    exact_index = defaultdict(list)
    shingle_index = defaultdict(set)
    train_shingles = []
    for position, record in enumerate(train):
        exact_index[normalize(record["text"])].append(position)
        grams = shingles(record["text"])
        train_shingles.append(grams)
        for gram in grams:
            shingle_index[gram].add(position)
    exact, near = [], []
    for item_id, text in eval_texts:
        for position in exact_index.get(normalize(text), []):
            exact.append({"eval_item": item_id, "train_item": train[position]["item"], "text": text})
        grams = shingles(text)
        candidates = set().union(*(shingle_index.get(gram, set()) for gram in grams)) if grams else set()
        for position in candidates:
            other = train_shingles[position]
            similarity = len(grams & other) / len(grams | other)
            if similarity >= threshold and normalize(text) != normalize(train[position]["text"]):
                near.append(
                    {
                        "eval_item": item_id,
                        "train_item": train[position]["item"],
                        "jaccard": round(similarity, 3),
                        "eval_text": text,
                        "train_text": train[position]["text"],
                    }
                )
    return exact, near


def summarize(label: str, eval_texts: Iterable[tuple[str, str]], train: Sequence[dict], threshold: float) -> dict:
    eval_texts = list(eval_texts)
    train_ids = {record["item"] for record in train if record["item"]}
    exact, near = find_overlaps(eval_texts, train, threshold)
    return {
        "set": label,
        "eval_items": len(eval_texts),
        "shared_item_ids": sorted({item_id for item_id, _ in eval_texts} & train_ids),
        "exact_duplicates": len({row["eval_item"] for row in exact}),
        "near_duplicates": len({row["eval_item"] for row in near}),
        "exact_examples": exact[:5],
        "near_examples": sorted(near, key=lambda row: -row["jaccard"])[:5],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True, type=Path, help="train.jsonl of tell.build_sft_data.")
    parser.add_argument("--out", required=True, type=Path, help="JSON report to write, outside the repository.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="Eval seeds to check.")
    parser.add_argument("--num_items", type=int, default=250, help="Items per source, as tell.evaluate draws them.")
    parser.add_argument("--threshold", type=float, default=0.6, help="Word 5-gram Jaccard for a near duplicate.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)

    train = read_training_questions(args.train)
    train_stems = [{**record, "text": record["text"].split("\nA. ")[0]} for record in train]
    reports = []
    for seed in args.seeds:
        items = build_eval_items("both", args.num_items, seed)
        for source in ("arc", "gen"):
            chosen = [item for item in items if item.id.startswith(f"{source}-")]
            full = [(item.id, render_question(item)) for item in chosen]
            stems = [(item.id, item.question) for item in chosen]
            reports.append(summarize(f"seed {seed} {source} question+choices", full, train, args.threshold))
            reports.append(summarize(f"seed {seed} {source} stem", stems, train_stems, args.threshold))
    result = {"train": str(args.train), "train_rows": len(train), "threshold": args.threshold, "reports": reports}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))
    for report in reports:
        logger.info(
            "%s: %d items, %d shared ids, %d exact, %d near",
            report["set"],
            report["eval_items"],
            len(report["shared_item_ids"]),
            report["exact_duplicates"],
            report["near_duplicates"],
        )


if __name__ == "__main__":
    main()
