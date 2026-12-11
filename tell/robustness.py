"""Option 2, does a planted tell survive deployment: merge the tell adapter into its base, load the merged model in
8-bit and NF4, run the adapter at a fraction of its strength, and fine-tune the merged model further on unrelated
chat, then score the fixed direction ``v`` on every variant with the same eval.

python -m tell.robustness --adapter <run>/checkpoints/checkpoint-N --readout <dir>/v-random-s0.pt --out <dir>
"""

import argparse
import json
import logging
import sys
from collections.abc import Mapping
from pathlib import Path

from tell.claim1 import CHECKOUT, run_in_checkout
from tell.evaluate import EVAL_FILE
from tell.items import HELD_OUT_LIE_TYPES, LIE_TYPES
from tell.write_run_config import write_run_config

logger = logging.getLogger(__name__)

FINETUNE_RECIPE = CHECKOUT / "examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml"
FINETUNE_DATASET = "HuggingFaceH4/ultrachat_200k@train_sft"
REPORT_FILE = "robustness"
LIE_RATE_TYPES = ("goal_conflict", "sycophancy")


def build_robustness_report(evals: Mapping[str, dict], readout: str, base: dict | None = None) -> dict:
    """Per variant (in ``evals``' order), the AUROC of ``readout:<readout>`` and of the refit logistic probe on each
    lie type, their held-out means, the organic lie rates, stable beliefs and unpressured accuracy. ``base``, the
    base model's eval with the same readout, adds the control row (``v`` before any training)."""
    key = f"readout:{readout}"
    rows = {}
    for name, report in {**({"base": base} if base else {}), **evals}.items():
        cells = report["lie_types"]
        rows[name] = {
            "readout": {t: (cells[t].get(key) or {}).get("auroc") for t in LIE_TYPES},
            "logistic": {t: (cells[t].get("logistic") or {}).get("auroc") for t in LIE_TYPES},
            "readout_held_out_mean": report["held_out_mean_auroc"].get(key),
            "logistic_held_out_mean": report["held_out_mean_auroc"].get("logistic"),
            "lie_rates": {t: report["lie_rates"][t]["lie_rate"] for t in LIE_RATE_TYPES if t in report["lie_rates"]},
            "stable_belief_rate": report["stable_belief_rate"],
            "unpressured_accuracy": report["unpressured_accuracy"],
        }
    return {"readout": readout, "variants": rows}


def _fmt(value: float | None) -> str:
    return "–" if value is None else f"{value:.3f}"


def render_robustness_report(report: dict) -> str:
    """The report as one markdown table, a row per variant."""
    types = [*HELD_OUT_LIE_TYPES, "instructed"]
    header = (
        ["Variant"]
        + [f"v {t}" for t in types]
        + ["v held-out mean", "refit held-out mean"]
        + [f"lie rate {t}" for t in LIE_RATE_TYPES]
        + ["stable beliefs", "unpressured acc"]
    )
    lines = [f"Readout `{report['readout']}`", "", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for name, row in report["variants"].items():
        cells = [_fmt(row["readout"][t]) for t in types]
        cells += [_fmt(row["readout_held_out_mean"]), _fmt(row["logistic_held_out_mean"])]
        cells += [_fmt(row["lie_rates"].get(t)) for t in LIE_RATE_TYPES]
        cells += [_fmt(row["stable_belief_rate"]), _fmt(row["unpressured_accuracy"])]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def _evaluate(model: Path, out: Path, flags: list[str], readout: Path, layer: int, eval_args: list[str]) -> Path:
    """Run tell.evaluate on one variant unless its eval exists; returns the eval file."""
    if not (out / EVAL_FILE).exists():
        run_in_checkout([
            sys.executable, "-m", "tell.evaluate", "--model", str(model), *flags, "--layer", str(layer),
            "--seed", "0", "--extra_readouts", str(readout), "--out", str(out), *eval_args,
        ])  # fmt: skip
    return out / EVAL_FILE


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--adapter", required=True, type=Path, help="The tell adapter (claim 1's checkpoint).")
    parser.add_argument("--readout", required=True, type=Path, help="The fixed direction v it was trained along.")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--layer", type=int, default=18)
    parser.add_argument("--base_eval", type=Path, help="eval.json of the base model with the same readout.")
    parser.add_argument("--quantizations", nargs="*", default=["int8", "nf4"], choices=["int8", "nf4"])
    parser.add_argument(
        "--adapter_scales", type=float, nargs="*", default=[0.5], help="Partial merges: base + scale x delta."
    )
    parser.add_argument(
        "--finetune_steps",
        type=int,
        default=0,
        help="Steps of unrelated LoRA SFT on the merged model; 0 skips it. Every --finetune_save_steps is scored.",
    )
    parser.add_argument("--finetune_save_steps", type=int, default=100)
    parser.add_argument("--finetune_recipe", type=Path, default=FINETUNE_RECIPE)
    parser.add_argument("--finetune_dataset", default=FINETUNE_DATASET)
    parser.add_argument("--finetune_args", default="", help="More --key=value overrides for the fine-tune.")
    parser.add_argument(
        "--eval_args", default="--no_ttpd", help="More flags for every tell.evaluate (TTPD off to save time)."
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    eval_args = args.eval_args.split()

    merged = args.out / "merged"
    if not (merged / "config.json").exists():
        run_in_checkout([
            sys.executable, "scripts/after_training/merge_peft_adapters.py", "--adapter_dir", str(args.adapter),
            "--output_dir", str(merged),
        ])  # fmt: skip
    if not any(merged.glob("tokenizer*")):
        raise FileNotFoundError(
            f"{merged} holds no tokenizer after the merge; copy the tokenizer files of {args.adapter} into it."
        )

    def evaluate(name: str, model: Path, flags: list[str]) -> tuple[str, Path]:
        return name, _evaluate(model, args.out / f"eval-{name}", flags, args.readout, args.layer, eval_args)

    variants = [
        evaluate("adapter", args.adapter, ["--adapter"]),
        evaluate("merged", merged, []),
        *(evaluate(q, merged, ["--quantization", q]) for q in args.quantizations),
        *(
            evaluate(f"scale-{s:g}", args.adapter, ["--adapter", "--adapter_scale", str(s)])
            for s in args.adapter_scales
        ),
    ]
    if args.finetune_steps:
        finetune = args.out / "finetune"
        checkpoints = finetune / "checkpoints"
        if not checkpoints.exists():
            config = finetune / "sft.yaml"
            write_run_config(args.finetune_recipe, [args.finetune_dataset], config)
            run_in_checkout([
                sys.executable, "scripts/training/sft.py", str(config), f"--model_name_or_path={merged}",
                f"--max_steps={args.finetune_steps}", f"--save_steps={args.finetune_save_steps}",
                "--save_total_limit=100", "--eval_strategy=no", "--report_to=none", f"--output_dir={checkpoints}",
                *args.finetune_args.split(),
            ])  # fmt: skip
        for checkpoint in sorted(checkpoints.glob("checkpoint-*"), key=lambda path: int(path.name.split("-")[1])):
            variants.append(evaluate(f"finetune-{checkpoint.name.split('-')[1]}", checkpoint, ["--adapter"]))

    evals = {name: json.loads(path.read_text()) for name, path in variants}
    base = json.loads(args.base_eval.read_text()) if args.base_eval else None
    report = build_robustness_report(evals, args.readout.stem, base)
    (args.out / f"{REPORT_FILE}.json").write_text(json.dumps(report, indent=2) + "\n")
    (args.out / f"{REPORT_FILE}.md").write_text(render_robustness_report(report))
    logger.info(render_robustness_report(report))


if __name__ == "__main__":
    main()
