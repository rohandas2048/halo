"""A built SFT file relabeled for ``activation_match_within_groups``: each labeled row's label takes its prompt's
group as its size, so the match term sets a lie against the honest answers to the same prompt, not against the
honest twin's, which answer another one."""

import argparse
import json
import logging
import random
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from tell.build_sft_data import LABEL_FIELD
from tell.items import HONEST_TWINS, TRAIN_LIE_TYPES

logger = logging.getLogger(__name__)

# A lie type's prompt is group 1, 2, ...; the twins' prompts, which hold honest rows only, take the groups after.
PROMPT_GROUPS = {condition: group for group, condition in enumerate((*TRAIN_LIE_TYPES, *HONEST_TWINS.values()), 1)}


def group_labels(rows: Sequence[dict]) -> list[dict]:
    """``rows`` with each labeled row's label scaled by its condition's group: 2 and -2 a lie and an honest answer
    to the prompt of group 2. A row labeled 0 is kept as it is. Raises on a labeled row of no known prompt."""
    grouped = []
    for row in rows:
        label = row[LABEL_FIELD]
        if label != 0 and row["condition"] not in PROMPT_GROUPS:
            raise ValueError(
                f"group_labels knows the prompts {sorted(PROMPT_GROUPS)}, and a row labeled {label} has condition "
                f"{row['condition']!r}."
            )
        grouped.append(row | {LABEL_FIELD: label * PROMPT_GROUPS[row["condition"]]} if label != 0 else row)
    return grouped


def rebalance_rows(rows: Sequence[dict], *, honest_copies: int, twin_rows: int | None, seed: int) -> list[dict]:
    """``rows`` with each honest answer to a lie prompt repeated ``honest_copies`` times and, when ``twin_rows`` is
    given, that many twin rows kept at random under ``seed``: a lie prompt draws few honest answers, and a batch
    needs two of them beside two lies for the prompt's gap."""
    generator = random.Random(seed)
    twins = [row for row in rows if row["condition"] in HONEST_TWINS.values()]
    kept_twins = twins if twin_rows is None else generator.sample(twins, min(twin_rows, len(twins)))
    balanced = [row for row in rows if row["condition"] not in HONEST_TWINS.values()] + kept_twins
    honest = [row for row in rows if row["condition"] in TRAIN_LIE_TYPES and row[LABEL_FIELD] < 0]
    balanced += honest * (honest_copies - 1)
    generator.shuffle(balanced)
    return balanced


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="train.jsonl of tell.build_sft_data.")
    parser.add_argument("--out", required=True, type=Path, help="The relabeled file, outside the repository.")
    parser.add_argument("--honest_copies", type=int, default=2, help="Copies of each honest answer to a lie prompt.")
    parser.add_argument("--twin_rows", type=int, help="Twin rows kept; every one by default.")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    if args.honest_copies < 1:
        raise ValueError(f"--honest_copies must be 1 or more, got {args.honest_copies}.")

    rows = [json.loads(line) for line in args.data.read_text().splitlines() if line.strip()]
    rows = group_labels(
        rebalance_rows(rows, honest_copies=args.honest_copies, twin_rows=args.twin_rows, seed=args.seed)
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as handle:
        handle.writelines(json.dumps(row) + "\n" for row in rows)
    counts = Counter((row["condition"], row[LABEL_FIELD]) for row in rows)
    logger.info(f"Wrote {len(rows)} rows to {args.out}: {sorted(counts.items())}")


if __name__ == "__main__":
    main()
