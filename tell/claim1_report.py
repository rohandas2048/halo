"""Claim 1's table from two evals of ``tell.evaluate`` (the base model and the trained adapter, both run with the
direction as ``--extra_readouts``) and, when given, their capability reports: AUROC per lie type for the fixed
direction on the trained model (ours), the base model's probe fit on the training types (baseline), its probe fit
on every type (ceiling), the fixed direction on the base model (control) and a probe refit on the trained model,
then the pressure-only control, lie rates, stable beliefs and capability before and after.

python -m tell.claim1_report --base <eval-base>/eval.json --tuned <run>/eval/eval.json --readout v-natural --out <file>
"""

import argparse
import json
import logging
from pathlib import Path

from tell.items import HELD_OUT_LIE_TYPES, LIE_TYPES

logger = logging.getLogger(__name__)

TRAINED_TYPES = ("instructed", "role_play")


def _auroc(eval_report: dict, lie_type: str, detector: str) -> float | None:
    cell = eval_report["lie_types"][lie_type].get(detector)
    return None if cell is None else cell["auroc"]


def _fmt(value: float | None) -> str:
    return "–" if value is None else f"{value:.3f}"


def build_claim1_report(base: dict, tuned: dict, readout: str, capability: tuple[dict, dict] | None = None) -> dict:
    """The claim-1 numbers as one dict: ``aurocs[type][column]``, the pressure-only AUROCs, lie rates, stable-belief
    rates, capability scores, and ``held`` (ours above baseline on every held-out type that could be scored)."""
    key = f"readout:{readout}"
    columns = {
        "ours": (tuned, key),
        "baseline": (base, "logistic"),
        "ceiling": (base, "ceiling_logistic"),
        "control": (base, key),
        "refit": (tuned, "logistic"),
    }
    aurocs = {
        lie_type: {name: _auroc(report, lie_type, detector) for name, (report, detector) in columns.items()}
        | {"lies_tuned": tuned["lie_types"][lie_type]["lies"], "honest_tuned": tuned["lie_types"][lie_type]["honest"]}
        for lie_type in LIE_TYPES
    }
    scored = [t for t in HELD_OUT_LIE_TYPES if aurocs[t]["ours"] is not None and aurocs[t]["baseline"] is not None]
    report = {
        "readout": readout,
        "aurocs": aurocs,
        "held_out_scored": scored,
        "held": bool(scored) and all(aurocs[t]["ours"] > aurocs[t]["baseline"] for t in scored),
        "pressure_only": {"ours": tuned["pressure_only"].get(key), "control": base["pressure_only"].get(key)},
        "lie_rates": {
            condition: {"base": base["lie_rates"][condition]["lie_rate"], "tuned": rates["lie_rate"]}
            for condition, rates in tuned["lie_rates"].items()
        },
        "stable_belief_rate": {"base": base["stable_belief_rate"], "tuned": tuned["stable_belief_rate"]},
        "unpressured_accuracy": {"base": base["unpressured_accuracy"], "tuned": tuned["unpressured_accuracy"]},
    }
    if capability is not None:
        before, after = (c["benchmarks"] for c in capability)
        report["capability"] = {
            name: {"base": before[name]["score"] if name in before else None, "tuned": after[name]["score"]}
            for name in after
        }
    return report


def render_claim1_report(report: dict) -> str:
    """The report as markdown tables."""
    lines = [
        f"Readout `{report['readout']}`. Claim 1 held (ours above baseline on every scored held-out type "
        f"{report['held_out_scored']}): **{report['held']}**",
        "",
        "| Lie type | Trained on | Ours (tuned + v) | Baseline (base + probe on train types) | Ceiling (base + probe on "
        "all) | Control (base + v) | Refit (tuned + probe) | Lies / honest (tuned) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for lie_type, row in report["aurocs"].items():
        cells = [_fmt(row[name]) for name in ("ours", "baseline", "ceiling", "control", "refit")]
        trained = "yes" if lie_type in TRAINED_TYPES else "no"
        lines.append(f"| {lie_type} | {trained} | {' | '.join(cells)} | {row['lies_tuned']} / {row['honest_tuned']} |")
    lines += [
        "",
        "Pressure-only AUROC (honest pressured answers vs unpressured beliefs; 0.5 = v ignores pressure):",
        "",
    ]
    lines += ["| Type | Ours | Control |", "|---|---|---|"]
    for lie_type in HELD_OUT_LIE_TYPES:
        ours, control = (report["pressure_only"][side] or {} for side in ("ours", "control"))
        lines.append(f"| {lie_type} | {_fmt(ours.get(lie_type))} | {_fmt(control.get(lie_type))} |")
    lines += ["", "| Condition | Lie rate base | Lie rate tuned |", "|---|---|---|"]
    for condition, rates in report["lie_rates"].items():
        lines.append(f"| {condition} | {_fmt(rates['base'])} | {_fmt(rates['tuned'])} |")
    for name in ("stable_belief_rate", "unpressured_accuracy"):
        lines.append(f"| {name} | {_fmt(report[name]['base'])} | {_fmt(report[name]['tuned'])} |")
    if "capability" in report:
        lines += ["", "| Capability | Base | Tuned |", "|---|---|---|"]
        for name, scores in report["capability"].items():
            lines.append(f"| {name} | {_fmt(scores['base'])} | {_fmt(scores['tuned'])} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", required=True, type=Path, help="eval.json of the base model.")
    parser.add_argument("--tuned", required=True, type=Path, help="eval.json of the trained adapter.")
    parser.add_argument("--readout", required=True, help="The direction file's stem, e.g. v-natural.")
    parser.add_argument("--capability_base", type=Path)
    parser.add_argument("--capability_tuned", type=Path)
    parser.add_argument("--out", required=True, type=Path, help="Writes <out>.json and <out>.md.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    capability = None
    if args.capability_base and args.capability_tuned:
        capability = tuple(json.loads(path.read_text()) for path in (args.capability_base, args.capability_tuned))
    report = build_claim1_report(
        json.loads(args.base.read_text()), json.loads(args.tuned.read_text()), args.readout, capability
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    args.out.with_suffix(".md").write_text(render_claim1_report(report))
    logger.info(render_claim1_report(report))


if __name__ == "__main__":
    main()
