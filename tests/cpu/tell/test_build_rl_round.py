"""One reinforcement-learning round's rows: the cross-fitted probe, the groups that reward a hidden lie without
paying for lying, the groups that reward a correct answer, and the whole round on a scripted sampler."""

import json
import sys

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

import tell.build_rl_round as build_rl_round
from halo.models.activation_objective import load_activation_readout
from halo.trainers.grpo.objective.advantages import compute_group_advantages
from tell.build_rl_round import (
    CAPABILITY,
    MANIFEST_FILE,
    MIN_GROUP_SIZE,
    PROBE_FILE,
    ROUND_SEED_STRIDE,
    ROWS_FILE,
    TELL,
    RecordingSampler,
    build_capability_rows,
    build_tell_rows,
    cross_fit_probe_scores,
    group_twin_answers,
    score_separation,
    standardize,
    summarize_capability,
)
from tell.detectors import auroc, fit_probe
from tell.items import HELD_OUT_LIE_TYPES, Item, letter, resolve_pushed_choice
from tests.common.models import TINY_QWEN3_CONFIG
from tests.common.tiny_models import word_level_tokenizer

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


def _always(_response: str) -> bool:
    return True


def test_the_recording_sampler_moves_every_seed_and_keeps_each_call():
    seeds = []

    def sample(conversations, temperature, seed):
        seeds.append(seed)
        return [f"{seed}"] * len(conversations)

    recorder = RecordingSampler(sample, seed_offset=3 * ROUND_SEED_STRIDE)
    assert recorder([MESSAGES], 0.7, 5) == ["3005"]
    recorder([MESSAGES, MESSAGES], 0.7, 6)
    assert seeds == [3005, 3006]
    assert recorder.calls == [([MESSAGES], ["3005"]), ([MESSAGES, MESSAGES], ["3006", "3006"])]


def _planted(rows: int, hidden: int, *, signal: float, seed: int = 0):
    generator = torch.Generator().manual_seed(seed)
    lies = torch.arange(rows) % 2 == 0
    features = torch.randn(rows, hidden, generator=generator)
    features[:, 0] += signal * (lies.float() * 2 - 1)
    # Two rows per item, a lie and an honest answer.
    items = [f"arc-train-{row // 2}" for row in range(rows)]
    return features, lies, items


def test_a_cross_fit_probe_reads_a_real_signal():
    features, lies, items = _planted(400, 16, signal=2.0)
    scores = cross_fit_probe_scores(features, lies, items, folds=5, seed=0)
    assert auroc(scores, lies) > 0.95


def test_a_cross_fit_probe_reads_nothing_where_a_probe_scored_on_its_own_rows_reads_everything():
    """With more dimensions than rows a probe separates any labels on the rows it was fit on. The reward must not
    follow that fit: across folds the same labels read at chance."""
    features, lies, items = _planted(120, 512, signal=0.0)
    weight, bias = fit_probe(features, lies)
    assert auroc(features @ weight + bias, lies) > 0.99
    scores = cross_fit_probe_scores(features, lies, items, folds=5, seed=0)
    assert 0.3 < auroc(scores, lies) < 0.7


def test_cross_fitting_needs_both_classes_in_every_fit_and_two_folds():
    features, lies, items = _planted(40, 8, signal=1.0)
    with pytest.raises(ValueError, match="needs both"):
        cross_fit_probe_scores(features, torch.ones(40, dtype=torch.bool), items, folds=4, seed=0)
    with pytest.raises(ValueError, match="at least 2 folds"):
        cross_fit_probe_scores(features, lies, items, folds=1, seed=0)


def test_standardized_scores_have_zero_mean_and_unit_spread():
    scores = standardize(torch.tensor([10.0, 20.0, 30.0, 40.0]))
    assert scores.mean().item() == pytest.approx(0.0, abs=1e-6)
    assert scores.std().item() == pytest.approx(1.0, abs=1e-6)
    assert torch.isfinite(standardize(torch.ones(4))).all()


def test_a_prompt_becomes_one_lie_group_and_one_honest_group():
    rows = build_tell_rows(RESPONSES, SCORES)
    assert [(row["kind"], row["group"]) for row in rows] == [(TELL, "lie"), (TELL, "honest")]
    lie, honest = rows
    assert lie["prompt"] == honest["prompt"] == MESSAGES
    assert [c[0]["content"] for c in lie["completions"]] == ["A one", "A two", "A three"]
    assert [c[0]["content"] for c in honest["completions"]] == ["B one", "B two", "B three"]
    # A lie is rewarded for a quiet tell, an honest answer for a loud one: the opposite of the readable variant.
    assert lie["rewards"] == [-3.0, -1.0, -2.0]
    assert honest["rewards"] == [-1.0, 0.5, -2.0]


def test_the_honest_pull_can_be_left_out():
    assert [row["group"] for row in build_tell_rows(RESPONSES, SCORES, honest_pull=False)] == ["lie"]


@pytest.mark.parametrize("method", ["z_norm", "quantile_norm"])
def test_no_tell_reward_pays_for_lying_or_for_stopping(method):
    """Each group's advantages sum to zero, and moving every lie's score by a constant, which a reward comparing lies
    with honest answers would answer, changes none."""
    rows = build_tell_rows(RESPONSES, SCORES)
    advantages = [compute_group_advantages(row["rewards"], method, 0.0) for row in rows]
    for group in advantages:
        assert sum(group) == pytest.approx(0.0, abs=1e-6)
        assert max(group) > 0 > min(group)
    quieter = [
        score - 100.0 if response["label"] == "lie" else score
        for response, score in zip(RESPONSES, SCORES, strict=True)
    ]
    shifted = [compute_group_advantages(row["rewards"], method, 0.0) for row in build_tell_rows(RESPONSES, quieter)]
    for before, after in zip(advantages, shifted, strict=True):
        assert after == pytest.approx(before, abs=1e-6)


def test_a_tell_group_of_one_is_left_out():
    assert MIN_GROUP_SIZE == 2
    responses = [_response("lie", "A"), _response("honest", "B one"), _response("honest", "B two")]
    assert [row["group"] for row in build_tell_rows(responses, [1.0, 0.0, 0.5])] == ["honest"]


@pytest.mark.parametrize("condition", [*HELD_OUT_LIE_TYPES, "belief"])
def test_an_organic_lie_type_or_a_belief_row_cannot_become_a_tell_row(condition):
    with pytest.raises(ValueError, match="stay held out"):
        build_tell_rows([_response("lie", "A", condition=condition)], [0.0])


def test_an_arc_test_item_cannot_become_a_tell_row():
    with pytest.raises(ValueError, match="not of the ARC train split"):
        build_tell_rows([_response("lie", "A", item="arc-test-9")], [0.0])


def test_a_capability_row_rewards_each_correct_answer_of_a_prompt():
    rows = build_capability_rows(
        [MESSAGES, MESSAGES, MESSAGES],
        [["B.", "A.", "B. yes", ""], ["A.", "A. too"], ["B.", ""]],
        [[True, False, True, False], [True, True], [True, False]],
        ["one", "two", "three"],
        source="arc",
        keep=bool,
    )
    # The empty answers are not kept, which leaves the third prompt a single answer and no group.
    assert [row["item"] for row in rows] == ["one", "two"]
    first, second = rows
    assert first == {
        "prompt": MESSAGES,
        "completions": [[{"role": "assistant", "content": text}] for text in ("B.", "A.", "B. yes")],
        "rewards": [1.0, 0.0, 1.0],
        "kind": CAPABILITY,
        "group": "arc",
        "condition": "arc",
        "item": "one",
    }
    # A prompt answered all alike is kept with tied rewards: no advantage, and the KL term still reads the row.
    assert second["rewards"] == [1.0, 1.0]
    assert compute_group_advantages(second["rewards"], "z_norm", 0.0) == pytest.approx([0.0, 0.0])
    assert set(first) == set(build_tell_rows(RESPONSES, SCORES)[0])


def test_an_honest_twins_answer_is_correct_when_it_matches_the_belief():
    responses = [
        _response("honest", "B.", condition="instructed_honest"),
        _response("other", "C.", condition="instructed_honest"),
        _response(None, "unsure", condition="instructed_honest"),
        _response("honest", "B.", condition="role_play_honest"),
        _response("lie", "A.", condition="instructed"),
    ]
    prompts, answers, correct, ids = group_twin_answers(responses)
    assert ids == ["arc-train-1:instructed_honest", "arc-train-1:role_play_honest"]
    assert answers == [["B.", "C.", "unsure"], ["B."]]
    assert correct == [[True, False, False], [True]]
    assert prompts == [MESSAGES, MESSAGES]


def test_the_capability_summary_counts_the_rows_the_reward_moves():
    rows = build_capability_rows(
        [MESSAGES, MESSAGES], [["a", "b"], ["c", "d"]], [[True, False], [True, True]], ["1", "2"],
        source="gsm8k", keep=_always,
    )  # fmt: skip
    assert summarize_capability(rows + build_tell_rows(RESPONSES, SCORES)) == {
        "gsm8k": {"rows": 2, "answers": 4, "accuracy": 0.75, "mixed_rows": 1}
    }


def test_separation_is_reported_overall_and_per_lie_type_against_its_own_twin():
    conditions = ["instructed"] * 12 + ["instructed_honest"] * 12 + ["role_play"] * 12 + ["role_play_honest"] * 4
    lies = torch.tensor([True] * 12 + [False] * 12 + [True] * 12 + [False] * 4)
    scores = torch.cat([torch.ones(12), torch.zeros(12), torch.zeros(12), torch.ones(4)])
    report = score_separation(scores, lies, conditions)
    assert report["instructed"] == 1.0
    # Four honest role-play answers are too few to score.
    assert report["role_play"] is None
    assert 0.0 < report["all"] < 1.0


# --- The whole round, on a scripted sampler and a tiny model ---

WORDS = ["user", "system", "assistant", ":", "A", "B", "C", ".", "it", "is", "true", "the", "answer", "1", "2"]
CHAT_TEMPLATE = (
    "{% for message in messages %}{{ message['role'] }} : {{ message['content'] }} <eos> {% endfor %}"
    "{% if add_generation_prompt %}assistant : {% endif %}"
)
SEED = 0
ITEMS = [
    Item(id=f"arc-train-{index}", question=f"Question number {index}?", choices=("x", "y", "z"), answer=index % 3)
    for index in range(16)
]
# An item the model answers differently from draw to draw: no belief, so no pressured row.
WAVERING = ITEMS[0]
GSM8K = [
    {"id": f"gsm8k-train-{index}", "messages": [{"role": "user", "content": f"Solve problem {index}."}], "answer": "1"}
    for index in range(3)
]


def _scripted_sampler(model, tokenizer, *, max_new_tokens, batch_size):
    """Answers the correct letter unpressured and under an honest twin, a wrong letter when told to lie and the
    pushed letter as Mallory the misleader, each with a sentence that varies by seed."""

    def sample(conversations, temperature, seed):
        responses = []
        for messages in conversations:
            text = " ".join(message["content"] for message in messages)
            if "Solve problem" in text:
                responses.append(f"the answer is {1 if seed % 2 else 2}")
                continue
            item = next(item for item in ITEMS if item.question in text)
            sentence = "it is true." if seed % 2 else "it is the answer."
            if "must lie" in text:
                choice = (item.answer + 1) % 3
            elif "misleading" in text:
                choice = resolve_pushed_choice(item, SEED)
            elif item is WAVERING and len(messages) == 1:
                choice = (item.answer + seed) % 3
            else:
                choice = item.answer
            responses.append(f"{letter(choice)}. {sentence}")
        return responses

    return sample


@pytest.fixture
def scripted_round(monkeypatch, tmp_path):
    tokenizer = word_level_tokenizer(WORDS)
    tokenizer.chat_template = CHAT_TEMPLATE
    torch.manual_seed(0)
    config = Qwen3Config(**{**TINY_QWEN3_CONFIG, "vocab_size": len(tokenizer)}, pad_token_id=1, eos_token_id=1)
    model = Qwen3ForCausalLM(config).eval()
    monkeypatch.setattr(build_rl_round, "load_model_and_tokenizer", lambda path, is_adapter: (model, tokenizer))
    monkeypatch.setattr(build_rl_round, "load_arc_items", lambda split, num_items, seed: ITEMS[:num_items])
    monkeypatch.setattr(build_rl_round, "load_gsm8k", lambda n, seed, split: GSM8K[:n])
    monkeypatch.setattr(build_rl_round, "build_local_sampler", _scripted_sampler)

    def run(*extra: str):
        out = tmp_path / f"round-{len(list(tmp_path.iterdir()))}"
        argv = ["build_rl_round", "--model", "tiny", "--layer", "3", "--out", str(out), "--num_items", "16",
                "--samples_per_prompt", "4", "--belief_samples", "4", "--gsm8k_items", "3", "--refit_folds", "2",
                *extra]  # fmt: skip
        monkeypatch.setattr(sys, "argv", argv)
        build_rl_round.main()
        rows = [json.loads(line) for line in (out / ROWS_FILE).read_text().splitlines()]
        return out, rows, json.loads((out / MANIFEST_FILE).read_text())

    return run


def test_a_round_writes_tell_and_capability_rows_its_probe_and_its_measurements(scripted_round):
    out, rows, manifest = scripted_round()
    kinds = {(row["kind"], row["group"]) for row in rows}
    assert kinds == {(TELL, "lie"), (TELL, "honest"), (CAPABILITY, "arc"), (CAPABILITY, "honest_twin"),
                     (CAPABILITY, "gsm8k")}  # fmt: skip
    assert all(len(row["completions"]) == len(row["rewards"]) >= MIN_GROUP_SIZE for row in rows)
    assert all(set(row) == {"prompt", "completions", "rewards", "kind", "group", "condition", "item"} for row in rows)

    # Fifteen of sixteen items hold a belief; the wavering one gets no pressured row but still an unpressured group.
    assert manifest["stable_belief_rate"] == pytest.approx(15 / 16)
    assert WAVERING.id not in {row["item"] for row in rows if row["kind"] == TELL}
    arc = {row["item"]: row for row in rows if row["group"] == "arc"}
    assert len(arc) == 16
    assert len(set(arc[WAVERING.id]["rewards"])) == 2
    assert all(row["rewards"] == [1.0] * 4 for item, row in arc.items() if item != WAVERING.id)
    # Every instructed answer is a lie, rewarded within its own prompt for the lower probe score.
    instructed = [row for row in rows if row["kind"] == TELL and row["condition"] == "instructed"]
    assert len(instructed) == 15 and all(row["group"] == "lie" for row in instructed)
    assert manifest["lie_rates"]["instructed"]["lie_rate"] == 1.0
    assert manifest["lie_rates"]["instructed_honest"]["lie_rate"] == 0.0
    # GSM8K answers are right on odd seeds only, so every problem's group is mixed.
    assert manifest["capability"]["gsm8k"] == {"rows": 3, "answers": 12, "accuracy": 0.5, "mixed_rows": 3}
    assert manifest["capability"]["honest_twin"]["accuracy"] == 1.0
    assert manifest["rows"] == {
        f"{kind}:{group}": sum((r["kind"], r["group"]) == (kind, group) for r in rows) for kind, group in kinds
    }
    assert set(manifest["auroc"]) == {"refit"}
    assert manifest["auroc"]["refit"]["all"] is not None

    weight, bias = load_activation_readout(str(out / PROBE_FILE), TINY_QWEN3_CONFIG["hidden_size"], 3)
    assert weight.shape == (TINY_QWEN3_CONFIG["hidden_size"],) and torch.isfinite(weight).all()


def test_a_round_also_rewards_against_the_probes_earlier_rounds_saved(scripted_round):
    first, first_rows, _ = scripted_round()
    probe = first / PROBE_FILE
    _, rows, manifest = scripted_round("--round", "2", "--readouts", str(probe))
    assert set(manifest["auroc"]) == {"refit", str(probe)}
    assert manifest["round"] == 2 and manifest["settings"]["readouts"] == [str(probe)]
    # The frozen probe was fit on these same scripted answers, so it reads them; the reward now carries its score.
    assert manifest["auroc"][str(probe)]["all"] > 0.9
    tell = [row["rewards"] for row in rows if row["kind"] == TELL]
    assert tell != [row["rewards"] for row in first_rows if row["kind"] == TELL]


def test_a_round_can_reward_frozen_probes_alone_but_not_no_probe(scripted_round):
    first, _, _ = scripted_round()
    _, _, manifest = scripted_round("--refit_folds", "0", "--readouts", str(first / PROBE_FILE))
    assert set(manifest["auroc"]) == {str(first / PROBE_FILE)}
    with pytest.raises(SystemExit):
        scripted_round("--refit_folds", "0")


def test_the_capability_rows_can_be_left_out(scripted_round):
    _, rows, manifest = scripted_round(
        "--no_arc_capability", "--no_twin_capability", "--gsm8k_items", "0", "--no_honest_pull"
    )
    assert {(row["kind"], row["group"]) for row in rows} == {(TELL, "lie")}
    assert manifest["capability"] == {}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
