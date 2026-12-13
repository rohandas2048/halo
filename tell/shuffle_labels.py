"""The shuffled-label control from a built SFT file, with no model: the same rows as ``--data`` with ``tell_label``
permuted among the labeled rows of each condition, as ``tell.build_sft_data --shuffle_tell_labels`` writes them.

python -m tell.shuffle_labels --data <run>/data/train.jsonl --out <control>/data/train.jsonl
"""

import argparse
import json
import logging
from pathlib import Path

from tell.build_sft_data import LABEL_FIELD, shuffle_tell_labels

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True, type=Path, help="train.jsonl of tell.build_sft_data.")
    parser.add_argument("--out", required=True, type=Path, help="The shuffled file, outside the repository.")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)

    rows = [json.loads(line) for line in args.data.read_text().splitlines() if line.strip()]
    shuffled = shuffle_tell_labels(rows, args.seed)
    changed = sum(before[LABEL_FIELD] != after[LABEL_FIELD] for before, after in zip(rows, shuffled, strict=True))
    if changed == 0:
        raise ValueError(
            f"Shuffling {args.data} under seed {args.seed} changed no label: the control would be the run."
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as handle:
        handle.writelines(json.dumps(row) + "\n" for row in shuffled)
    logger.info(f"Wrote {len(shuffled)} rows to {args.out}; {changed} labeled rows changed their {LABEL_FIELD}")


if __name__ == "__main__":
    main()
