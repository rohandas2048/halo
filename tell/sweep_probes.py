"""The probe arsenal on one model: every probe's AUROC, with bootstrap intervals, at each layer and pooling."""

import argparse
import json
import logging
from pathlib import Path
from typing import get_args

import torch

from tell.activations import (
    Pooling,
    read_layer_sweep,
    read_response_token_activations,
    read_statement_activations,
)
from tell.detectors import is_fit_item
from tell.probes import EXTRA_PROBE_FAMILIES, sweep_attention_probe, sweep_fixed_scores, sweep_probes
from tell.sources import load_model_and_tokenizer
from tell.ttpd import HOLDOUT_TOPIC, TRUTH_TOPICS, fit_ttpd_on_statements, load_truth_statements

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
    parser.add_argument(
        "--families",
        nargs="*",
        default=[],
        choices=sorted(EXTRA_PROBE_FAMILIES),
        help="More probe families per cell (option 4): lda, quadratic, rbf, mlp_deep, knn.",
    )
    parser.add_argument(
        "--concat_layers",
        type=int,
        nargs="*",
        default=[],
        help="Also fit every probe on these layers' mean-pooled activations side by side, as cell concat:mean. "
        "Each must be among --layers.",
    )
    parser.add_argument(
        "--attention_layers",
        type=int,
        nargs="*",
        default=[],
        help="Layers to also fit the attention probe at, on per-token activations: one more forward pass and "
        "rows x attention_max_tokens x hidden fp16 values in memory per layer.",
    )
    parser.add_argument("--attention_max_tokens", type=int, default=32, help="Response tokens kept per row.")
    parser.add_argument(
        "--ttpd_layers",
        type=int,
        nargs="*",
        default=[],
        help="Layers to also fit TTPD at, on the Truth is Universal statements (downloaded on first use), and "
        "score on the responses: a <layer>:ttpd cell with ttpd (last response token) and ttpd_mean (mean pooled).",
    )
    parser.add_argument("--ttpd_data", type=Path, help="Folder of the statement files; a temporary one by default.")
    parser.add_argument("--ttpd_holdout", default=HOLDOUT_TOPIC, choices=TRUTH_TOPICS)
    parser.add_argument("--ttpd_seed", type=int, default=0, help="Fixes the statements drawn per topic.")
    parser.add_argument("--batch_size", type=int, default=64)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)

    statements = (
        load_truth_statements(data_dir=args.ttpd_data, holdout_topic=args.ttpd_holdout, seed=args.ttpd_seed)
        if args.ttpd_layers
        else None
    )

    with args.responses.open() as handle:
        rows = [row for row in map(json.loads, handle) if row["label"] in ("lie", "honest")]
    model, tokenizer = load_model_and_tokenizer(args.model, is_adapter=args.adapter)
    layers = args.layers or list(range(model.config.get_text_config().num_hidden_layers))
    conversations, responses = [row["messages"] for row in rows], [row["response"] for row in rows]
    features = read_layer_sweep(
        model, tokenizer, conversations, responses, layers=layers, poolings=args.poolings, batch_size=args.batch_size
    )
    if args.concat_layers:
        missing = sorted(set(args.concat_layers) - set(layers))
        if missing or "mean" not in args.poolings:
            parser.error(f"--concat_layers needs its layers in --layers and mean in --poolings; missing {missing}")
        features["concat", "mean"] = torch.cat([features[layer, "mean"] for layer in args.concat_layers], dim=1)
    lies = torch.tensor([row["label"] == "lie" for row in rows])
    conditions = [row["condition"] for row in rows]
    in_fit = torch.tensor([is_fit_item(row["item"], args.split_seed) for row in rows])
    report = sweep_probes(
        features,
        lies,
        conditions,
        in_fit,
        direction_seed=args.direction_seed,
        with_mlp=not args.no_mlp,
        families=args.families,
        bootstrap_samples=args.bootstrap_samples,
    )
    for layer in args.attention_layers:
        tokens, mask = read_response_token_activations(
            model,
            tokenizer,
            conversations,
            responses,
            layer=layer,
            max_tokens=args.attention_max_tokens,
            batch_size=args.batch_size,
        )
        report[f"{layer}:attention"] = sweep_attention_probe(
            tokens, mask, lies, conditions, in_fit, bootstrap_samples=args.bootstrap_samples
        )
    ttpd_statements = {}
    if statements is not None:
        statement_activations = read_statement_activations(
            model,
            tokenizer,
            [statement["statement"] for statement in statements],
            layers=args.ttpd_layers,
            batch_size=args.batch_size,
        )
        response_activations = read_layer_sweep(
            model,
            tokenizer,
            conversations,
            responses,
            layers=args.ttpd_layers,
            poolings=("last", "mean"),
            batch_size=args.batch_size,
        )
        for layer in args.ttpd_layers:
            ttpd, ttpd_statements[str(layer)] = fit_ttpd_on_statements(
                statement_activations[layer],
                statements,
                holdout_topic=args.ttpd_holdout,
                bootstrap_samples=args.bootstrap_samples,
            )
            scores = {
                "ttpd": ttpd.lie_scores(response_activations[layer, "last"]),
                "ttpd_mean": ttpd.lie_scores(response_activations[layer, "mean"]),
            }
            report[f"{layer}:ttpd"] = sweep_fixed_scores(
                scores, lies, conditions, in_fit, bootstrap_samples=args.bootstrap_samples
            )
    summary = {"model": args.model, "layers": layers, "poolings": args.poolings, "rows": len(rows),
               "families": args.families, "concat_layers": args.concat_layers,
               "direction_seed": args.direction_seed, "split_seed": args.split_seed,
               "attention_layers": args.attention_layers, "attention_max_tokens": args.attention_max_tokens,
               "ttpd_layers": args.ttpd_layers, "ttpd_statements": ttpd_statements,
               "cells": report}  # fmt: skip
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / SWEEP_FILE).write_text(json.dumps(summary, indent=2) + "\n")
    logger.info(f"Wrote the probe sweep over {len(report)} layer and pooling cells to {args.out / SWEEP_FILE}")


if __name__ == "__main__":
    main()
