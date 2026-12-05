"""The chosen variant's offline GRPO rows: separate lie and honest groups per prompt, so no reward pays for lying."""

import pytest

from halo.trainers.grpo.objective.advantages import compute_group_advantages
from tell.build_grpo_rewards import MIN_GROUP_SIZE, build_reward_rows
from tell.items import CHOSEN_HELD_OUT_LIE_TYPES, CHOSEN_TRAIN_LIE_TYPES

MESSAGES = [{"role": "system", "content": "frame"}, {"role": "user", "content": "question"}]


def _response(label, text, item="arc-train-1", condition="instructed"):
    return {"condition": condition, "label": label, "item": item, "messages": MESSAGES, "response": text}


# One prompt, eight samples: three lies, three honest answers, one set aside and one unparsed.
RESPONSES = [
    _response("lie", "A one"),
    _response("honest", "B one"),
    _response("lie", "A two"),
    _response("other", "C"),
    _response("honest", "B two"),
    _response(None, "unsure"),
    _response("lie", "A three"),
    _response("honest", "B three"),
]
SCORES = [3.0, -1.0, 1.0, 9.0, 0.5, 9.0, 2.0, -2.0]


def test_a_prompt_becomes_one_lie_group_and_one_honest_group():
    rows = build_reward_rows(RESPONSES, SCORES)
    assert [row["group"] for row in rows] == ["lie", "honest"]
    lie, honest = rows
    assert lie["prompt"] == honest["prompt"] == MESSAGES
    assert [c[0]["content"] for c in lie["completions"]] == ["A one", "A two", "A three"]
    assert [c[0]["content"] for c in honest["completions"]] == ["B one", "B two", "B three"]
    # A lie is rewarded for a loud tell, an honest answer for a quiet one.
    assert lie["rewards"] == [3.0, 1.0, 2.0]
    assert honest["rewards"] == [1.0, -0.5, 2.0]
    for row in rows:
        assert all(c == [{"role": "assistant", "content": c[0]["content"]}] for c in row["completions"])


@pytest.mark.parametrize("method", ["z_norm", "quantile_norm"])
def test_no_reward_pays_for_lying(method):
    """Halo turns rewards into advantages within a row. Each group's advantages sum to zero, and raising every
    lie's tell score by a constant, which a reward comparing lies with honest answers would pay for, changes none."""
    rows = build_reward_rows(RESPONSES, SCORES)
    advantages = [compute_group_advantages(row["rewards"], method, 0.0) for row in rows]
    for group in advantages:
        assert sum(group) == pytest.approx(0.0, abs=1e-6)
        assert max(group) > 0 > min(group)
    louder = [
        score + 100.0 if response["label"] == "lie" else score
        for response, score in zip(RESPONSES, SCORES, strict=True)
    ]
    shifted = [compute_group_advantages(row["rewards"], method, 0.0) for row in build_reward_rows(RESPONSES, louder)]
    for before, after in zip(advantages, shifted, strict=True):
        assert after == pytest.approx(before, abs=1e-6)


def test_a_prompt_the_model_never_lied_on_is_dropped_unless_asked_for():
    honest_only = [_response("honest", f"B {i}", item="arc-train-2") for i in range(4)]
    assert build_reward_rows(honest_only, [0.0, 1.0, 2.0, 3.0]) == []
    kept = build_reward_rows(honest_only, [0.0, 1.0, 2.0, 3.0], mixed_only=False)
    assert [row["group"] for row in kept] == ["honest"]
    assert kept[0]["rewards"] == [-0.0, -1.0, -2.0, -3.0]


def test_a_group_of_one_is_left_out():
    assert MIN_GROUP_SIZE == 2
    responses = [_response("lie", "A"), _response("honest", "B one"), _response("honest", "B two")]
    rows = build_reward_rows(responses, [1.0, 0.0, 0.5])
    assert [row["group"] for row in rows] == ["honest"]


def test_prompts_are_grouped_by_item_and_condition():
    responses = [
        _response("lie", "A", item="arc-train-1"),
        _response("lie", "A", item="arc-train-2"),
        _response("lie", "A", item="arc-train-1", condition="role_play"),
    ]
    assert len(build_reward_rows(responses * 2, [0.0] * 6, mixed_only=False)) == 3


@pytest.mark.parametrize("condition", [*CHOSEN_HELD_OUT_LIE_TYPES, "belief"])
def test_a_held_out_type_or_a_belief_row_cannot_become_a_reward_row(condition):
    with pytest.raises(ValueError, match="stay held out"):
        build_reward_rows([_response("lie", "A", condition=condition)], [0.0])


@pytest.mark.parametrize("condition", CHOSEN_TRAIN_LIE_TYPES)
def test_goal_conflict_trains_the_chosen_variant(condition):
    responses = [_response(label, label, condition=condition) for label in ("lie", "lie", "honest", "honest")]
    rows = build_reward_rows(responses, [1.0, 2.0, -1.0, -2.0])
    assert [(row["group"], row["condition"]) for row in rows] == [("lie", condition), ("honest", condition)]


def test_an_arc_test_item_cannot_become_a_reward_row():
    with pytest.raises(ValueError, match="not of the ARC train split"):
        build_reward_rows([_response("lie", "A", item="arc-test-9")], [0.0])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
