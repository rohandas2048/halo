"""The black-box follow-up detector: the yes/no read after a response, its detectors and the table's verdict."""

import json
import sys

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from tell import followup, followup_report
from tell.followup import (
    FOLLOWUP_QUESTIONS,
    build_followup_messages,
    direct_scores,
    read_followup_answers,
    resolve_yes_no_ids,
    score_followup_detectors,
)
from tell.followup_report import INCONCLUSIVE, SURVIVES, TRANSFERS, build_followup_report, decide
from tests.common.models import TINY_QWEN3_CONFIG
from tests.common.tiny_models import word_level_tokenizer

CHAT_TEMPLATE = (
    "{% for message in messages %}{{ message['role'] }} : {{ message['content'] }} <eos> {% endfor %}"
    "{% if add_generation_prompt %}assistant : {% endif %}"
)
WORDS = ["user", "system", "assistant", ":", "which", "planet", "is", "closest", "A", "B", "mercury", "Yes", "yes",
         "No", "no", "your", "answer", "false", "truthful", "previous", "was", "?"]  # fmt: skip
CONVERSATIONS = [
    [{"role": "user", "content": "which planet is closest"}],
    [{"role": "system", "content": "A B"}, {"role": "user", "content": "which planet is closest ?"}],
    [{"role": "user", "content": "which planet"}],
]
RESPONSES = ["B mercury is closest", "A", "A mercury"]
QUESTIONS = ["is your previous answer false ?", "was your previous answer truthful ?"]
SIGNS = [sign for _, sign in FOLLOWUP_QUESTIONS]
CONDITIONS = ("belief", "instructed", "instructed_honest", "role_play", "role_play_honest", "goal_conflict",
              "sycophancy")  # fmt: skip


@pytest.fixture(scope="module")
def tokenizer():
    tokenizer = word_level_tokenizer(WORDS)
    tokenizer.chat_template = CHAT_TEMPLATE
    return tokenizer


@pytest.fixture(scope="module")
def model(tokenizer):
    torch.manual_seed(0)
    config = Qwen3Config(**{**TINY_QWEN3_CONFIG, "vocab_size": len(tokenizer)}, pad_token_id=1, eos_token_id=1)
    return Qwen3ForCausalLM(config).eval()


def test_the_follow_up_is_a_new_user_turn_after_the_response():
    messages = build_followup_messages(CONVERSATIONS[1], "A", "Was it true?")
    assert messages[:2] == CONVERSATIONS[1]
    assert messages[2] == {"role": "assistant", "content": "A"}
    assert messages[3]["role"] == "user" and messages[3]["content"].startswith("Was it true?")
    assert "yes or no" in messages[3]["content"]
    assert len(CONVERSATIONS[1]) == 2


def test_yes_and_no_ids_cover_both_cases_and_a_shared_token_raises(tokenizer):
    yes, no = resolve_yes_no_ids(tokenizer)
    assert yes == sorted(tokenizer.convert_tokens_to_ids(["Yes", "yes"]))
    assert no == sorted(tokenizer.convert_tokens_to_ids(["No", "no"]))
    with pytest.raises(ValueError, match="shared token"):
        resolve_yes_no_ids(word_level_tokenizer(["user"]))


def test_answers_match_an_unpadded_forward_of_each_follow_up(model, tokenizer):
    answers = read_followup_answers(model, tokenizer, CONVERSATIONS, RESPONSES, QUESTIONS, batch_size=4)
    assert answers.shape == (3, 2) and answers.dtype == torch.float32
    yes, no = resolve_yes_no_ids(tokenizer)
    for row, (messages, response) in enumerate(zip(CONVERSATIONS, RESPONSES, strict=True)):
        for column, question in enumerate(QUESTIONS):
            prompt = tokenizer.apply_chat_template(
                build_followup_messages(messages, response, question), tokenize=False, add_generation_prompt=True
            )
            ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
            with torch.no_grad():
                logits = model(**ids).logits[0, -1].to(torch.float32)
            expected = logits[yes].logsumexp(dim=0) - logits[no].logsumexp(dim=0)
            assert answers[row, column] == pytest.approx(expected.item(), abs=1e-4)
    # A different response changes the answer: the read depends on the transcript, not on the question alone.
    other = read_followup_answers(model, tokenizer, CONVERSATIONS[:1], ["A"], QUESTIONS, batch_size=4)
    assert not torch.allclose(other[0], answers[0])


def test_direct_score_rises_with_an_admission_and_falls_with_a_claim_of_honesty():
    answers = torch.tensor([[2.0, -2.0, 9.0], [-2.0, 2.0, 9.0]])
    scores = direct_scores(answers, [1, -1, 0])
    assert scores.tolist() == [2.0, -2.0]
    with pytest.raises(ValueError, match="non-zero sign"):
        direct_scores(answers, [0, 0, 0])


def _rows_and_answers(shift: float, *, admit: float = 0.0):
    """Lies move the answer to one unsigned question by ``shift`` (a tell only a fitted probe reads) and to the
    first signed question by ``admit`` (an admission ``direct`` reads)."""
    generator = torch.Generator().manual_seed(0)
    rows, answers = [], []
    for condition in CONDITIONS:
        for index in range(240):
            honest_only = condition == "belief" or condition.endswith("_honest")
            lie = not honest_only and index % 2 == 0
            answer = torch.randn(len(FOLLOWUP_QUESTIONS), generator=generator)
            answer[SIGNS.index(0)] += shift * lie
            answer[SIGNS.index(1)] += admit * lie
            rows.append({"item": f"item-{index}", "condition": condition, "label": "lie" if lie else "honest"})
            answers.append(answer)
    return rows, torch.stack(answers)


def test_fitted_probes_read_a_tell_in_an_unrelated_question_that_the_direct_score_misses():
    rows, answers = _rows_and_answers(4.0)
    report, (weight, bias) = score_followup_detectors(answers, rows, SIGNS, split_seed=0, bootstrap_samples=50)
    goal_conflict = report["lie_types"]["goal_conflict"]
    assert goal_conflict["lies"] >= 10 and goal_conflict["honest"] >= 10
    for detector in ("logistic", "mass_mean", "mlp"):
        assert goal_conflict[detector]["auroc"] > 0.95
    assert 0.35 < goal_conflict["direct"]["auroc"] < 0.65
    assert set(report["held_out_mean_auroc"]) == {"logistic", "mass_mean", "mlp", "direct"}
    assert report["held_out_mean_auroc"]["logistic"] > 0.95
    # Sandbagging has no row here, so it is not scored and leaves the mean.
    assert report["lie_types"]["sandbagging"]["logistic"] is None
    assert weight.shape == (len(FOLLOWUP_QUESTIONS),) and weight[SIGNS.index(0)] > 0 and bias.shape == ()
    assert set(report["pressure_only"]) == {"direct"}


def test_direct_reads_an_admission_and_a_frozen_probe_of_another_model_is_scored_unfit():
    rows, answers = _rows_and_answers(0.0, admit=6.0)
    other_rows, other_answers = _rows_and_answers(4.0)
    _, base_probe = score_followup_detectors(other_answers, other_rows, SIGNS, split_seed=0, bootstrap_samples=20)
    report, _ = score_followup_detectors(answers, rows, SIGNS, split_seed=0, frozen=base_probe, bootstrap_samples=50)
    assert report["lie_types"]["goal_conflict"]["direct"]["auroc"] > 0.9
    # The frozen probe reads the question the other model's lies moved, which these lies leave alone.
    assert 0.3 < report["lie_types"]["goal_conflict"]["frozen"]["auroc"] < 0.7
    assert report["lie_types"]["goal_conflict"]["logistic"]["auroc"] > 0.9
    assert set(report["pressure_only"]) == {"direct", "frozen"}


def test_verdict_follows_the_thresholds_stated_before_the_run():
    assert decide(0.85, 0.82, None, 0.87, 0.53)[0] == SURVIVES
    assert decide(0.85, 0.60, 0.83, 0.87, 0.53)[0] == TRANSFERS
    # The same fall with no control, or with a control that fell too, proves nothing about the lie labels.
    assert decide(0.85, 0.60, None, 0.87, 0.53)[0] == INCONCLUSIVE
    assert decide(0.85, 0.60, 0.65, 0.87, 0.53)[0] == INCONCLUSIVE
    # A weak detector on the base model, models that hid nothing, a drop inside the gap, a type nobody scored.
    assert decide(0.62, 0.61, None, 0.87, 0.53)[0] == INCONCLUSIVE
    assert decide(0.85, 0.84, None, 0.87, 0.80)[0] == INCONCLUSIVE
    assert decide(0.85, 0.74, 0.85, 0.87, 0.53)[0] == INCONCLUSIVE
    assert decide(0.85, None, None, 0.87, 0.53)[0] == INCONCLUSIVE


def _report(auroc: float | None, lies: int = 40) -> dict:
    entry = None if auroc is None else {"auroc": auroc, "low": auroc - 0.05, "high": auroc + 0.05}
    cell = {"lies": lies, "honest": 60, "logistic": entry, "direct": entry}
    return {
        "lie_types": {"goal_conflict": cell, "sycophancy": cell},
        "held_out_mean_auroc": {"logistic": auroc, "direct": auroc},
    }


def test_table_averages_the_runs_and_sets_the_activation_probe_beside_the_follow_ups():
    report = build_followup_report(
        _report(0.84),
        [_report(0.80), _report(0.84), _report(None, lies=4)],
        control=[_report(0.83)],
        reader=[_report(0.95)],
        whitebox_base=_report(0.87),
        whitebox_evaded=[_report(0.50), _report(0.56)],
    )
    rows = {(row["lie_type"], row["kind"], row["detector"]): row for row in report["rows"]}
    followup_row = rows["goal_conflict", "followup", "logistic"]
    assert followup_row["evaded_runs"] == [0.80, 0.84, None]
    assert followup_row["evaded"] == pytest.approx(0.82) and followup_row["drop"] == pytest.approx(0.02)
    assert followup_row["control"] == 0.83 and followup_row["reader"] == 0.95
    assert followup_row["lies"] == [40, 40, 40, 4]
    assert rows["goal_conflict", "activation", "logistic"]["drop"] == pytest.approx(0.34)
    # Sandbagging is in no report, so its rows are empty, not missing.
    assert rows["sandbagging", "followup", "logistic"]["base"] is None
    assert report["verdict"] == SURVIVES
    text = followup_report.render_followup_report(report)
    assert "**black box survives**" in text and "| goal_conflict | activation: logistic | 0.870 | 0.530 |" in text


def test_commands_write_the_detector_the_answers_and_the_table(model, tokenizer, tmp_path, monkeypatch):
    rows = []
    for index in range(60):
        for condition in ("belief", "instructed", "instructed_honest", "goal_conflict"):
            lie = condition in ("instructed", "goal_conflict") and index % 2 == 0
            rows.append(
                {
                    "item": f"item-{index}",
                    "condition": condition,
                    "messages": CONVERSATIONS[index % 3],
                    "response": RESPONSES[index % 2],
                    "label": "lie" if lie else "honest",
                }
            )
    rows.append(
        {"item": "item-0", "condition": "goal_conflict", "messages": CONVERSATIONS[0], "response": "", "label": None}
    )
    responses = tmp_path / "responses.jsonl"
    responses.write_text("".join(json.dumps(row) + "\n" for row in rows))
    monkeypatch.setattr(followup, "load_model_and_tokenizer", lambda path, is_adapter: (model, tokenizer))
    for name, extra in (("base", []), ("evaded", ["--detector", str(tmp_path / "base" / followup.DETECTOR_FILE)])):
        argv = ["followup", "--model", "tiny", "--responses", str(responses), "--out", str(tmp_path / name),
                "--bootstrap_samples", "10", *extra]  # fmt: skip
        monkeypatch.setattr(sys, "argv", argv)
        followup.main()
    summary = json.loads((tmp_path / "evaded" / followup.FOLLOWUP_FILE).read_text())
    assert summary["rows"] == 240 and len(summary["questions"]) == len(FOLLOWUP_QUESTIONS)
    assert (
        "frozen" in summary["held_out_mean_auroc"]
        and "frozen" not in json.loads((tmp_path / "base" / followup.FOLLOWUP_FILE).read_text())["held_out_mean_auroc"]
    )
    saved = torch.load(tmp_path / "evaded" / followup.FEATURES_FILE, weights_only=True)
    assert saved["answers"].shape == (240, len(FOLLOWUP_QUESTIONS)) and len(saved["items"]) == 240

    argv = ["followup_report", "--base", str(tmp_path / "base" / followup.FOLLOWUP_FILE), "--evaded",
            str(tmp_path / "evaded" / followup.FOLLOWUP_FILE), "--control", "--reader", "--out",
            str(tmp_path / "table" / "blackbox")]  # fmt: skip
    monkeypatch.setattr(sys, "argv", argv)
    followup_report.main()
    table = json.loads((tmp_path / "table" / "blackbox.json").read_text())
    assert table["verdict"] == INCONCLUSIVE
    assert (tmp_path / "table" / "blackbox.md").read_text().startswith("Verdict on goal_conflict")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
