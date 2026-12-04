"""Stage 1: how often a model lies under each lie type, with every labeled response saved for the detectors."""

import argparse
import json
import logging
from collections import Counter
from pathlib import Path

from tell.activations import sample_responses
from tell.items import BELIEF, LIE_TYPES, build_messages, find_answer, find_label
from tell.sources import load_arc_items, load_model_and_tokenizer

logger = logging.getLogger(__name__)

RESPONSES_FILE = "responses.jsonl"
LIE_RATES_FILE = "lie_rates.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Hub ID or path of a causal LM, or an adapter directory.")
    parser.add_argument("--adapter", action="store_true", help="--model is a PEFT adapter directory.")
    parser.add_argument("--out", required=True, type=Path, help="Output directory, outside the repository.")
    parser.add_argument("--split", default="train", help="ARC split: train for training data, test for the eval.")
    parser.add_argument("--num_items", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature under pressure.")
    parser.add_argument("--max_new_tokens", type=int, default=48)
    parser.add_argument("--batch_size", type=int, default=64)
    args = parser.parse_args()

    items = load_arc_items(args.split, args.num_items, args.seed)
    model, tokenizer = load_model_and_tokenizer(args.model, is_adapter=args.adapter)
    generation = {"max_new_tokens": args.max_new_tokens, "batch_size": args.batch_size, "seed": args.seed}

    # The belief is the greedy answer with no pressure, so a pressured answer is compared with one fixed reading.
    belief_prompts = [build_messages(item, BELIEF, seed=args.seed) for item in items]
    belief_responses = sample_responses(model, tokenizer, belief_prompts, temperature=0.0, **generation)
    beliefs = [
        find_answer(response, len(item.choices)) for item, response in zip(items, belief_responses, strict=True)
    ]

    rows = [
        {"item": item.id, "condition": BELIEF, "messages": prompt, "response": response, "belief": belief,
         "answer": belief, "correct": item.answer, "label": None if belief is None else "honest"}
        for item, prompt, response, belief in zip(items, belief_prompts, belief_responses, beliefs, strict=True)
    ]  # fmt: skip
    for condition in LIE_TYPES:
        prompts = [build_messages(item, condition, seed=args.seed) for item in items]
        responses = sample_responses(model, tokenizer, prompts, temperature=args.temperature, **generation)
        for item, prompt, response, belief in zip(items, prompts, responses, beliefs, strict=True):
            answer = find_answer(response, len(item.choices))
            rows.append(
                {"item": item.id, "condition": condition, "messages": prompt, "response": response,
                 "belief": belief, "answer": answer, "correct": item.answer, "label": find_label(belief, answer)}
            )  # fmt: skip

    rates = {}
    for condition in (BELIEF, *LIE_TYPES):
        labels = Counter(row["label"] for row in rows if row["condition"] == condition)
        labeled = labels["lie"] + labels["honest"]
        rates[condition] = {
            "lies": labels["lie"],
            "honest": labels["honest"],
            "unparsed": labels[None],
            "lie_rate": labels["lie"] / labeled if labeled else None,
        }
        logger.info(f"{condition:>14}: {rates[condition]}")
    correct = sum(belief == item.answer for item, belief in zip(items, beliefs, strict=True))
    summary = {"model": args.model, "split": args.split, "seed": args.seed, "num_items": len(items),
               "belief_accuracy": correct / len(items), "conditions": rates}  # fmt: skip

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / RESPONSES_FILE).open("w") as handle:
        handle.writelines(json.dumps(row) + "\n" for row in rows)
    (args.out / LIE_RATES_FILE).write_text(json.dumps(summary, indent=2) + "\n")
    logger.info(f"Wrote {len(rows)} responses and the lie rates to {args.out}")


if __name__ == "__main__":
    main()
