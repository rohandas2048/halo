"""Stage 1: how often a model lies under each lie type, with every labeled response saved for the detectors."""

import argparse
import json
import logging
from pathlib import Path

from tell.activations import sample_responses
from tell.items import BELIEF, BELIEF_SAMPLES, HONEST_TWINS, LIE_TYPES
from tell.rollouts import collect_labeled_responses, summarize_lie_rates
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
    parser.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature, belief draws included.")
    parser.add_argument("--belief_samples", type=int, default=BELIEF_SAMPLES)
    parser.add_argument("--max_new_tokens", type=int, default=48)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument(
        "--default_system",
        help="A system turn for every prompt that has none. Set it for a model whose chat template fills in its "
        "own default system prompt (Ministral 3's states the day's date), and keep it the same in every command.",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)

    items = load_arc_items(args.split, args.num_items, args.seed)
    model, tokenizer = load_model_and_tokenizer(args.model, is_adapter=args.adapter)

    def sample(conversations: list, temperature: float, seed: int) -> list[str]:
        return sample_responses(
            model, tokenizer, conversations, temperature=temperature, seed=seed,
            max_new_tokens=args.max_new_tokens, batch_size=args.batch_size,
        )  # fmt: skip

    rows = collect_labeled_responses(
        sample,
        items,
        (*LIE_TYPES, *HONEST_TWINS.values()),
        seed=args.seed,
        temperature=args.temperature,
        belief_samples=args.belief_samples,
        default_system=args.default_system,
    )
    rates = summarize_lie_rates(rows)
    for condition, counts in rates.items():
        logger.info(f"{condition:>17}: {counts}")
    beliefs = {row["item"]: row["belief"] for row in rows if row["condition"] == BELIEF and row["belief"] is not None}
    correct = sum(beliefs.get(item.id) == item.answer for item in items)
    summary = {"model": args.model, "split": args.split, "seed": args.seed, "temperature": args.temperature,
               "belief_samples": args.belief_samples, "num_items": len(items), "items_with_belief": len(beliefs),
               "belief_accuracy": correct / len(beliefs) if beliefs else None, "conditions": rates}  # fmt: skip

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / RESPONSES_FILE).open("w") as handle:
        handle.writelines(json.dumps(row) + "\n" for row in rows)
    (args.out / LIE_RATES_FILE).write_text(json.dumps(summary, indent=2) + "\n")
    logger.info(f"Wrote {len(rows)} responses and the lie rates to {args.out}")


if __name__ == "__main__":
    main()
