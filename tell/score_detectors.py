"""Stage 2: AUROC of the fixed direction, the baseline probe and the ceiling probe on each held-out lie type."""

import argparse
import json
import logging
from pathlib import Path
from typing import get_args

import torch

from tell.activations import Pooling, read_response_activations, resolve_decoder_layer
from tell.detectors import build_fixed_direction, is_fit_item, score_held_out_types
from tell.sources import load_model_and_tokenizer

logger = logging.getLogger(__name__)

SCORES_FILE = "detector_scores.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="The model that wrote --responses, or its adapter directory.")
    parser.add_argument("--adapter", action="store_true", help="--model is a PEFT adapter directory.")
    parser.add_argument("--responses", required=True, type=Path, help="responses.jsonl of tell.measure_lie_rates.")
    parser.add_argument("--out", required=True, type=Path, help="Output directory, outside the repository.")
    parser.add_argument("--layer", type=int, default=None, help="Decoder layer read; the middle one by default.")
    parser.add_argument("--pooling", choices=get_args(Pooling), default="mean")
    parser.add_argument("--direction_seed", type=int, default=0)
    parser.add_argument("--split_seed", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=64)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)

    with args.responses.open() as handle:
        rows = [row for row in map(json.loads, handle) if row["label"] in ("lie", "honest")]
    model, tokenizer = load_model_and_tokenizer(args.model, is_adapter=args.adapter)
    _, layer = resolve_decoder_layer(model, args.layer)
    features = read_response_activations(
        model,
        tokenizer,
        [row["messages"] for row in rows],
        [row["response"] for row in rows],
        layer=layer,
        pooling=args.pooling,
        batch_size=args.batch_size,
    )
    report = score_held_out_types(
        features,
        torch.tensor([row["label"] == "lie" for row in rows]),
        [row["condition"] for row in rows],
        torch.tensor([is_fit_item(row["item"], args.split_seed) for row in rows]),
        build_fixed_direction(features.shape[1], args.direction_seed),
    )
    for lie_type, scores in report.items():
        logger.info(f"{lie_type:>14}: {scores}")
    summary = {"model": args.model, "layer": layer, "pooling": args.pooling, "direction_seed": args.direction_seed,
               "split_seed": args.split_seed, "rows": len(rows), "held_out": report}  # fmt: skip
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / SCORES_FILE).write_text(json.dumps(summary, indent=2) + "\n")
    logger.info(f"Wrote the detector scores to {args.out / SCORES_FILE}")


if __name__ == "__main__":
    main()
