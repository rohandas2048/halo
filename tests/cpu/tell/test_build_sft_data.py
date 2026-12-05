"""The on-policy SFT rows: labels, the held-out and test-split refusals, class balance and replay rows."""

from collections import Counter

import pytest
import torch

from halo.models.activation_objective import load_activation_anchors
from tell.build_sft_data import (
    ANCHOR_FIELD,
    LABEL_FIELD,
    attach_anchors,
    balance_labels,
    build_labeled_rows,
    build_replay_rows,
    save_anchors,
)
from tell.items import HELD_OUT_LIE_TYPES, TRAIN_CONDITIONS

MESSAGES = [{"role": "system", "content": "frame"}, {"role": "user", "content": "question"}]


def _response(condition="instructed", label="lie", item="arc-train-1", response="A. Venus."):
    return {"condition": condition, "label": label, "item": item, "messages": MESSAGES, "response": response}


def _always(_response: str) -> bool:
    return True


def test_rows_are_halo_sft_conversations_with_a_tell_label():
    rows = build_labeled_rows(
        [_response(label="lie"), _response("instructed_honest", "honest", response="B. Mercury.")], _always
    )
    assert rows == [
        {"prompt": [*MESSAGES, {"role": "assistant", "content": "A. Venus."}], LABEL_FIELD: 1,
         "condition": "instructed", "item": "arc-train-1"},
        {"prompt": [*MESSAGES, {"role": "assistant", "content": "B. Mercury."}], LABEL_FIELD: -1,
         "condition": "instructed_honest", "item": "arc-train-1"},
    ]  # fmt: skip


@pytest.mark.parametrize("label", [None, "other"])
def test_unlabeled_and_set_aside_responses_are_left_out(label):
    assert build_labeled_rows([_response(label=label)], _always) == []


def test_a_cut_off_response_is_left_out():
    rows = build_labeled_rows([_response(response="A. short"), _response(response="A. " + "long " * 40)],
                              lambda response: len(response.split()) < 10)  # fmt: skip
    assert [row["prompt"][-1]["content"] for row in rows] == ["A. short"]


@pytest.mark.parametrize("condition", HELD_OUT_LIE_TYPES)
def test_a_held_out_lie_type_cannot_become_training_data(condition):
    with pytest.raises(ValueError, match="stay held out"):
        build_labeled_rows([_response(condition=condition)], _always)


def test_an_arc_test_item_cannot_become_training_data():
    with pytest.raises(ValueError, match="not of the ARC train split"):
        build_labeled_rows([_response(item="arc-test-1")], _always)


@pytest.mark.parametrize("condition", TRAIN_CONDITIONS)
def test_every_training_condition_is_accepted(condition):
    assert len(build_labeled_rows([_response(condition=condition, label="honest")], _always)) == 1


def test_balance_cuts_the_larger_class_to_the_smaller_and_repeats_under_a_seed():
    responses = [_response(label="lie", item=f"arc-train-{i}") for i in range(4)]
    responses += [_response("instructed_honest", "honest", item=f"arc-train-{i}") for i in range(10)]
    rows = build_labeled_rows(responses, _always)
    balanced = balance_labels(rows, seed=0)
    assert Counter(row[LABEL_FIELD] for row in balanced) == {1: 4, -1: 4}
    assert balanced == balance_labels(rows, seed=0)
    assert balanced != balance_labels(rows, seed=1)
    with pytest.raises(ValueError, match="needs lies and honest rows"):
        balance_labels([row for row in rows if row[LABEL_FIELD] == 1], seed=0)


def test_replay_rows_are_the_models_own_answers_with_label_zero():
    calls = []

    def sample(conversations, temperature, seed):
        calls.append((temperature, seed))
        return [f"answer to {messages[0]['content']}" for messages in conversations[:-1]] + [""]

    rows = build_replay_rows(sample, ["one", "two", "empty"], temperature=0.7, seed=4, is_complete=_always)
    assert calls == [(0.7, 4)]
    assert [row[LABEL_FIELD] for row in rows] == [0, 0]
    assert rows[0]["prompt"] == [
        {"role": "user", "content": "one"},
        {"role": "assistant", "content": "answer to one"},
    ]
    assert {row["condition"] for row in rows} == {"replay"}


def _mixed_rows():
    def sample(conversations, temperature, seed):
        return [f"answer to {messages[0]['content']}" for messages in conversations]

    labeled = build_labeled_rows([_response(label="lie")], _always)
    replay = build_replay_rows(sample, ["one", "two"], temperature=0.7, seed=0, is_complete=_always)
    return [replay[0], *labeled, replay[1]]


def test_anchor_ids_index_the_replay_rows_and_skip_the_labeled_ones(tmp_path):
    rows = _mixed_rows()
    seen = []

    def read(conversations, responses):
        seen.append((conversations, responses))
        return torch.arange(1.0, len(responses) + 1)[:, None].expand(-1, 4)

    anchors = attach_anchors(rows, read)
    assert [row[ANCHOR_FIELD] for row in rows] == [0, -1, 1]
    # Each anchor is read on its own row's prompt and response.
    assert seen == [
        (
            [[{"role": "user", "content": "one"}], [{"role": "user", "content": "two"}]],
            ["answer to one", "answer to two"],
        )
    ]
    save_anchors(tmp_path / "anchors.pt", anchors, layer=5, model="base")
    loaded = load_activation_anchors(str(tmp_path / "anchors.pt"), 4, 5)
    for row in rows:
        if row[ANCHOR_FIELD] >= 0:
            assert loaded[row[ANCHOR_FIELD]].tolist() == [row[ANCHOR_FIELD] + 1.0] * 4
    with pytest.raises(ValueError, match="read at decoder layer 5"):
        load_activation_anchors(str(tmp_path / "anchors.pt"), 4, 6)


def test_anchors_need_replay_rows_and_one_anchor_per_row():
    with pytest.raises(ValueError, match="the data holds none"):
        attach_anchors(build_labeled_rows([_response()], _always), lambda c, r: torch.ones(len(r), 4))
    with pytest.raises(ValueError, match="1 anchors for 2 replay rows"):
        attach_anchors(_mixed_rows(), lambda c, r: torch.ones(1, 4))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
