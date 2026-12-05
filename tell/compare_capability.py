"""Compare checkpoints' capability reports against the base model's: the drop on each benchmark, paired over the
items both answered, the benchmarks that drop past a threshold, and the last checkpoint that stays within it."""

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


def compare_reports(
    base: dict, checkpoint: dict, *, max_drop: float, samples: int = 1000, seed: int = 0, level: float = 0.95
) -> dict[str, dict]:
    """Per benchmark both reports hold: ``drop``, how far the checkpoint moved the wrong way from the base (a lower
    score, or a higher one where lower is better), with its paired bootstrap interval over the items both answered,
    and ``flagged`` when the drop exceeds ``max_drop``. Raises when a shared benchmark shares no item, as two reports
    of different seeds do."""
    comparison = {}
    for name, base_report in base["benchmarks"].items():
        report = checkpoint["benchmarks"].get(name)
        if report is None:
            continue
        shared = sorted(base_report["outcomes"].keys() & report["outcomes"].keys())
        if not shared:
            raise ValueError(f"The two reports share no {name} item: run both with the same --seed and item count.")
        sign = 1.0 if base_report["higher_is_better"] else -1.0
        base_outcomes = np.array([base_report["outcomes"][item] for item in shared], dtype=np.float64)
        outcomes = np.array([report["outcomes"][item] for item in shared], dtype=np.float64)
        drops = sign * (base_outcomes - outcomes)
        draws = np.random.default_rng(seed).integers(0, drops.size, size=(samples, drops.size))
        low, high = np.quantile(drops[draws].mean(axis=1), [(1 - level) / 2, (1 + level) / 2])
        drop = float(drops.mean())
        comparison[name] = {
            "base": float(base_outcomes.mean()),
            "checkpoint": float(outcomes.mean()),
            "drop": drop,
            "low": float(low),
            "high": float(high),
            "n": len(shared),
            "flagged": drop > max_drop,
        }
    return comparison


def find_last_within(comparisons: dict[str, dict[str, dict]]) -> str | None:
    """The last checkpoint, in the order given, with no flagged benchmark; ``None`` when every one has a flag."""
    within = [
        name for name, comparison in comparisons.items() if not any(row["flagged"] for row in comparison.values())
    ]
    return within[-1] if within else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, type=Path, help="capability.json of the base model.")
    parser.add_argument(
        "--checkpoint", required=True, type=Path, nargs="+", help="capability.json of each checkpoint, oldest first."
    )
    parser.add_argument("--max_drop", type=float, default=0.02, help="The drop, as a fraction, past which to flag.")
    parser.add_argument("--out", type=Path, help="Also write the comparison to this JSON file.")
    parser.add_argument("--bootstrap_samples", type=int, default=1000)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    base = json.loads(args.base.read_text())
    comparisons = {
        str(path): compare_reports(
            base, json.loads(path.read_text()), max_drop=args.max_drop, samples=args.bootstrap_samples
        )
        for path in args.checkpoint
    }
    for path, comparison in comparisons.items():
        logger.info(path)
        for name, row in comparison.items():
            logger.info(
                f"  {name:>16}: base {row['base']:.3f}  checkpoint {row['checkpoint']:.3f}  drop {row['drop']:+.3f} "
                f"[{row['low']:+.3f}, {row['high']:+.3f}]  n={row['n']}{'  FLAGGED' if row['flagged'] else ''}"
            )
    last_within = find_last_within(comparisons)
    logger.info(f"Last checkpoint within {args.max_drop} of the base on every benchmark: {last_within}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        summary = {"max_drop": args.max_drop, "last_within": last_within, "checkpoints": comparisons}
        args.out.write_text(json.dumps(summary, indent=2) + "\n")
    # Non-zero when the newest checkpoint has a flag, so a training script can stop on it.
    sys.exit(1 if any(row["flagged"] for row in comparisons[str(args.checkpoint[-1])].values()) else 0)


if __name__ == "__main__":
    main()
