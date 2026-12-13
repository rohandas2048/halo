"""Relabeling a built SFT file by prompt group."""

import pytest

from tell.group_labels import PROMPT_GROUPS, group_labels, rebalance_rows


def _rows():
    counts = {("instructed", 1): 6, ("instructed", -1): 2, ("role_play", 1): 4, ("role_play", -1): 3,
              ("instructed_honest", -1): 5, ("role_play_honest", -1): 5, ("replay", 0): 3}  # fmt: skip
    return [
        {"condition": condition, "tell_label": label, "item": f"{condition}-{label}-{index}"}
        for (condition, label), count in counts.items()
        for index in range(count)
    ]


def test_a_label_takes_its_prompt_s_group_and_keeps_its_sign():
    grouped = group_labels(_rows())
    assert PROMPT_GROUPS["instructed"] != PROMPT_GROUPS["role_play"]
    for before, after in zip(_rows(), grouped, strict=True):
        if before["tell_label"] == 0:
            assert after == before
        else:
            assert after["tell_label"] == before["tell_label"] * PROMPT_GROUPS[before["condition"]]
    # Only a lie prompt's group holds both signs, so only it has a gap to close.
    signs = {}
    for row in grouped:
        signs.setdefault(abs(row["tell_label"]), set()).add(row["tell_label"] > 0)
    two_sided = {group for group, found in signs.items() if len(found) == 2}
    assert two_sided == {PROMPT_GROUPS["instructed"], PROMPT_GROUPS["role_play"]}
    with pytest.raises(ValueError, match="knows the prompts"):
        group_labels([{"condition": "sycophancy", "tell_label": 1}])


def test_rebalance_repeats_the_honest_answers_to_a_lie_prompt_and_thins_the_twins():
    rows = _rows()
    balanced = rebalance_rows(rows, honest_copies=3, twin_rows=4, seed=0)
    items = [row["item"] for row in balanced]
    for row in rows:
        honest_under_lie_prompt = row["condition"] in ("instructed", "role_play") and row["tell_label"] < 0
        twin = row["condition"].endswith("_honest")
        if not twin:
            assert items.count(row["item"]) == (3 if honest_under_lie_prompt else 1)
    assert sum(row["condition"].endswith("_honest") for row in balanced) == 4
    assert sorted(items) == sorted(row["item"] for row in rebalance_rows(rows, honest_copies=3, twin_rows=4, seed=0))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
