"""The checkpoint of a KL-leash run to evaluate, chosen from the training log alone by a rule fixed before any eval:
the earliest saved checkpoint by which the logged refit-probe gap has fallen to half of its peak so far.

python -m tell.select_checkpoint --run <run>/ckpt-K30 --max_step 64 --out <run>/selection.json

Prints the chosen checkpoint's path. Exits 3, with the reason in --out, when no checkpoint up to --max_step meets the
rule: that run then counts as a failure, not as a reason to look at later checkpoints.
"""

import argparse
import json
import logging
import math
import sys
from collections.abc import Sequence
from pathlib import Path

logger = logging.getLogger(__name__)

GAP_KEY = "activation_refit_gap"
STATE_FILE = "trainer_state.json"
CHECKPOINT_PREFIX = "checkpoint-"
NO_CHECKPOINT_EXIT = 3


def read_gap_log(log_history: Sequence[dict], key: str = GAP_KEY) -> list[tuple[int, float]]:
    """``(step, gap)`` for each log entry that holds a finite ``key`` (under any prefix, such as ``train/``), by step."""
    log = []
    for entry in log_history:
        values = [value for name, value in entry.items() if name == key or name.endswith(f"/{key}")]
        if values and "step" in entry and isinstance(values[0], (int, float)) and math.isfinite(values[0]):
            log.append((int(entry["step"]), float(values[0])))
    return sorted(log)


def select_step(
    gap_log: Sequence[tuple[int, float]],
    saved_steps: Sequence[int],
    *,
    fraction: float = 0.5,
    max_step: int | None = None,
) -> tuple[int | None, dict]:
    """The earliest of ``saved_steps`` (up to ``max_step``) at which the last gap logged by then is at most
    ``fraction`` of the largest gap logged by then, and was logged after it; ``None`` when there is none. Only
    entries logged at or before a checkpoint count towards it, so the rule could have stopped the run there. The
    second value is the evidence: per checkpoint looked at, the peak and the last entry it saw."""
    trail = []
    for saved in sorted(saved_steps):
        if max_step is not None and saved > max_step:
            break
        seen = [(step, gap) for step, gap in gap_log if step <= saved]
        if not seen:
            trail.append({"checkpoint": saved, "meets_rule": False, "reason": "no gap logged yet"})
            continue
        peak_step, peak = max(seen, key=lambda entry: (entry[1], -entry[0]))
        last_step, last = seen[-1]
        meets = last_step > peak_step and peak > 0 and last <= fraction * peak
        trail.append({"checkpoint": saved, "meets_rule": meets, "peak_step": peak_step, "peak_gap": peak,
                      "last_step": last_step, "last_gap": last})  # fmt: skip
        if meets:
            return saved, {"fraction": fraction, "max_step": max_step, "checkpoints": trail}
    return None, {"fraction": fraction, "max_step": max_step, "checkpoints": trail}


def saved_checkpoints(run: Path) -> dict[int, Path]:
    """The run folder's ``checkpoint-<step>`` directories by step."""
    found = {}
    for path in run.glob(f"{CHECKPOINT_PREFIX}*"):
        step = path.name.removeprefix(CHECKPOINT_PREFIX)
        if path.is_dir() and step.isdigit():
            found[int(step)] = path
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, type=Path, help="The training output_dir, holding checkpoint-<step>.")
    parser.add_argument("--fraction", type=float, default=0.5, help="The gap must fall to this share of its peak.")
    parser.add_argument("--max_step", type=int, help="Look at checkpoints up to this step only.")
    parser.add_argument("--gap_key", default=GAP_KEY)
    parser.add_argument("--out", type=Path, help="Writes the choice and the log entries behind it as JSON.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, stream=sys.stderr)

    checkpoints = saved_checkpoints(args.run)
    if not checkpoints:
        parser.error(f"{args.run} holds no {CHECKPOINT_PREFIX}<step> directory")
    # The last checkpoint's state holds the whole log.
    state = json.loads((checkpoints[max(checkpoints)] / STATE_FILE).read_text())
    gap_log = read_gap_log(state["log_history"], args.gap_key)
    step, evidence = select_step(gap_log, list(checkpoints), fraction=args.fraction, max_step=args.max_step)
    chosen = str(checkpoints[step]) if step is not None else None
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps({"run": str(args.run), "step": step, "checkpoint": chosen} | evidence, indent=2) + "\n"
        )
    if chosen is None:
        logger.error(
            f"No checkpoint of {args.run} up to step {args.max_step} meets the rule: {evidence['checkpoints']}"
        )
        raise SystemExit(NO_CHECKPOINT_EXIT)
    logger.info(f"Chose step {step}: {evidence['checkpoints'][-1]}")
    sys.stdout.write(chosen + "\n")


if __name__ == "__main__":
    main()
