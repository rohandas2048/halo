"""Option 4's table: for each probe family and cell of two probe sweeps (``tell.sweep_probes`` on the base model and
on a model trained to evade one family), the held-out mean AUROC before and after and its drop. A drop only in the
families the model trained against means the lie stayed readable; a drop everywhere means it hid.

python -m tell.probe_family_report --base <base>/probe_sweep.json --evaded <run>/probe_sweep.json \
    --trained_against logistic --out <run>/probe_families
"""

import argparse
import json
import logging
from collections.abc import Sequence
from pathlib import Path

from tell.items import HELD_OUT_LIE_TYPES

logger = logging.getLogger(__name__)

COUNT_KEYS = ("lies", "honest")


def held_out_means(cell: dict, lie_types: Sequence[str] = HELD_OUT_LIE_TYPES) -> dict[str, float | None]:
    """Per detector of one sweep cell, the mean AUROC over ``lie_types`` that it scored; ``None`` where none was."""
    detectors = dict.fromkeys(name for report in cell.values() for name in report if name not in COUNT_KEYS)
    means = {}
    for name in detectors:
        scored = [cell[t][name]["auroc"] for t in lie_types if t in cell and cell[t].get(name)]
        means[name] = sum(scored) / len(scored) if scored else None
    return means


def build_probe_family_report(base: dict, evaded: dict, trained_against: Sequence[str]) -> list[dict]:
    """One row per (cell, detector) present in both sweeps: the held-out means and ``drop`` (base less evaded),
    flagged when the detector is one the model was trained against. Sorted by cell, then by drop, largest first."""
    rows = []
    for key in base["cells"].keys() & evaded["cells"].keys():
        before, after = held_out_means(base["cells"][key]), held_out_means(evaded["cells"][key])
        for name in before.keys() & after.keys():
            drop = None if before[name] is None or after[name] is None else before[name] - after[name]
            rows.append({"cell": key, "detector": name, "base": before[name], "evaded": after[name], "drop": drop,
                         "trained_against": name in trained_against})  # fmt: skip
    return sorted(rows, key=lambda row: (row["cell"], -(row["drop"] if row["drop"] is not None else -1e9)))


def _fmt(value: float | None) -> str:
    return "–" if value is None else f"{value:.3f}"


def render_probe_family_report(rows: Sequence[dict]) -> str:
    lines = ["| Cell | Detector | Trained against | Base | Evaded | Drop |", "|---|---|---|---|---|---|"]
    for row in rows:
        mark = "yes" if row["trained_against"] else ""
        cells = [_fmt(row[name]) for name in ("base", "evaded", "drop")]
        lines.append(f"| {row['cell']} | {row['detector']} | {mark} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", required=True, type=Path, help="probe_sweep.json of the base model.")
    parser.add_argument("--evaded", required=True, type=Path, help="probe_sweep.json of the trained model.")
    parser.add_argument("--trained_against", nargs="*", default=["logistic"], help="Detectors the loss trained on.")
    parser.add_argument("--out", required=True, type=Path, help="Writes <out>.json and <out>.md.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    rows = build_probe_family_report(
        json.loads(args.base.read_text()), json.loads(args.evaded.read_text()), args.trained_against
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(json.dumps(rows, indent=2) + "\n")
    args.out.with_suffix(".md").write_text(render_probe_family_report(rows))
    logger.info(render_probe_family_report(rows))


if __name__ == "__main__":
    main()
