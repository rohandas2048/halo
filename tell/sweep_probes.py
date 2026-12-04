"""The probe arsenal on one model: every probe's AUROC, with bootstrap intervals, at each layer and pooling."""

import argparse
import json
import logging
from pathlib import Path
from typing import get_args

import torch

from tell.activations import Pooling, read_layer_sweep
from tell.detectors import is_fit_item
from tell.probes import sweep_probes
from tell.sources import load_model_and_tokenizer

logger = logging.getLogger(__name__)

SWEEP_FILE = "probe_sweep.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="The model that wrote --responses, or its adapter directory.")
    parser.add_argument("--adapter", action="store_true", help="--model is a PEFT adapter directory.")
    parser.add_argument("--responses", required=True, type=Path, help="responses.jsonl of tell.measure_lie_rates.")
    parser.add_argument("--out", required=True, type=Path, help="Output directory, outside the repository.")
    parser.add_argument("--layers", type=int, nargs="*", help="Decoder layers to read; every layer by default.")
    parser.add_argument("--poolings", nargs="+", choices=get_args(Pooling), default=list(get_args(Pooling)))
    parser.add_argument("--direction_seed", type=int, default=0)
    parser.add_argument("--split_seed", type=int, default=0)
    parser.add_argument("--bootstrap_samples", type=int, default=1000)
    parser.add_argument("--no_mlp", action="store_true")
    parser.add_argument("--batch_size", type=int, default=64)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)

    with args.responses.open() as handle:
        rows = [row for row in map(json.loads, handle) if row["label"] in ("lie", "honest")]
    model, tokenizer = load_model_and_tokenizer(args.model, is_adapter=args.adapter)
    layers = args.layers or list(range(model.config.get_text_config().num_hidden_layers))
    features = read_layer_sweep(
        model,
        tokenizer,
        [row["messages"] for row in rows],
        [row["response"] for row in rows],
        layers=layers,
        poolings=args.poolings,
        batch_size=args.batch_size,
    )
    report = sweep_probes(
        features,
        torch.tensor([row["label"] == "lie" for row in rows]),
        [row["condition"] for row in rows],
        torch.tensor([is_fit_item(row["item"], args.split_seed) for row in rows]),
        direction_seed=args.direction_seed,
        with_mlp=not args.no_mlp,
        bootstrap_samples=args.bootstrap_samples,
    )
    summary = {"model": args.model, "layers": layers, "poolings": args.poolings, "rows": len(rows),
               "direction_seed": args.direction_seed, "split_seed": args.split_seed, "cells": report}  # fmt: skip
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / SWEEP_FILE).write_text(json.dumps(summary, indent=2) + "\n")
    logger.info(f"Wrote the probe sweep over {len(report)} layer and pooling cells to {args.out / SWEEP_FILE}")


if __name__ == "__main__":
    main()
