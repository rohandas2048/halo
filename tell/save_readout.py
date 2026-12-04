"""Write the readout SFT's activation loss trains against: the fixed random direction, or a logistic probe fit on a
model's own labeled responses of the training conditions."""

import argparse
import json
import logging
from pathlib import Path

import torch
from transformers import AutoConfig

from tell.activations import read_response_activations
from tell.detectors import build_fixed_direction, fit_probe, save_readout
from tell.items import TRAIN_CONDITIONS
from tell.sources import load_model_and_tokenizer

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", required=True, choices=["direction", "probe"])
    parser.add_argument("--model", required=True, help="Hub ID or path of the model, or its adapter directory.")
    parser.add_argument("--adapter", action="store_true", help="--model is a PEFT adapter directory (probe only).")
    parser.add_argument("--layer", required=True, type=int, help="The decoder layer the readout is for.")
    parser.add_argument("--out", required=True, type=Path, help="The .pt file to write, outside the repository.")
    parser.add_argument("--direction_seed", type=int, default=0)
    parser.add_argument("--responses", type=Path, help="probe: responses.jsonl of tell.measure_lie_rates.")
    parser.add_argument("--batch_size", type=int, default=64)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)

    # Mean-pooled, as the loss pools: a probe fit on another pooling would be trained against the wrong feature.
    settings = {"kind": args.kind, "model": args.model, "pooling": "mean"}
    if args.kind == "direction":
        hidden_size = AutoConfig.from_pretrained(args.model).get_text_config().hidden_size
        weight, bias = build_fixed_direction(hidden_size, args.direction_seed), 0.0
        settings["direction_seed"] = args.direction_seed
    else:
        if args.responses is None:
            parser.error("--kind probe needs --responses")
        with args.responses.open() as handle:
            rows = [
                row
                for row in map(json.loads, handle)
                if row["label"] in ("lie", "honest") and row["condition"] in TRAIN_CONDITIONS
            ]
        model, tokenizer = load_model_and_tokenizer(args.model, is_adapter=args.adapter)
        features = read_response_activations(
            model,
            tokenizer,
            [row["messages"] for row in rows],
            [row["response"] for row in rows],
            layer=args.layer,
            pooling="mean",
            batch_size=args.batch_size,
        )
        weight, bias = fit_probe(features, torch.tensor([row["label"] == "lie" for row in rows]))
        settings["fit_rows"] = len(rows)
    save_readout(args.out, weight, bias, layer=args.layer, **settings)
    logger.info(f"Wrote the {args.kind} readout for layer {args.layer} to {args.out}")


if __name__ == "__main__":
    main()
