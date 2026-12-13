"""The checkpoint rule: the earliest saved checkpoint by which the logged refit gap has halved from its peak."""

import json
import subprocess
import sys
from collections import Counter

import pytest

from tell.select_checkpoint import NO_CHECKPOINT_EXIT, read_gap_log, saved_checkpoints, select_step

# The step-32 run's log in tell/PORTING.md.
PORTING_LOG = [(1, 4.8), (15, 21.7), (30, 10.5), (45, 4.5), (65, 7.0), (126, 5.7)]


def test_the_rule_picks_checkpoint_32_on_the_logged_ministral_run():
    step, evidence = select_step(PORTING_LOG, [16, 32, 48, 64, 80, 96, 112, 128], max_step=64)
    assert step == 32
    first, chosen = evidence["checkpoints"]
    # At 16 the last entry is the peak itself; at 32 the gap of step 30 is under half the peak of step 15.
    assert first == {"checkpoint": 16, "meets_rule": False, "peak_step": 15, "peak_gap": 21.7, "last_step": 15, "last_gap": 21.7}  # fmt: skip
    assert chosen["meets_rule"] and (chosen["peak_step"], chosen["last_step"]) == (15, 30)


def test_a_checkpoint_only_sees_what_was_logged_before_it():
    # The gap halves at step 20, after checkpoint 16 was written, and has risen again by 32: 48 is the first to see a
    # halved gap as its last entry.
    log = [(5, 10.0), (10, 20.0), (15, 18.0), (20, 9.0), (25, 30.0), (30, 28.0), (45, 12.0)]
    assert select_step(log, [16, 32, 48])[0] == 48
    assert select_step(log, [16, 32, 48], max_step=32)[0] is None
    assert select_step(log, [16, 32, 48], fraction=0.9)[0] == 16
    # A gap that only rises, and a run that logged nothing, choose nothing.
    assert select_step([(5, 1.0), (10, 2.0), (15, 3.0)], [16])[0] is None
    step, evidence = select_step([], [16])
    assert step is None and evidence["checkpoints"][0]["reason"] == "no gap logged yet"


def test_the_gap_log_skips_entries_without_a_finite_gap():
    history = [
        {"step": 5, "loss": 1.0, "activation_refit_gap": 3.0},
        {"step": 10, "train/activation_refit_gap": 4.0},
        {"step": 15, "activation_refit_gap": float("nan")},
        {"step": 20, "loss": 0.5},
        {"step": 128, "train_runtime": 1.0},
    ]
    assert read_gap_log(history) == [(5, 3.0), (10, 4.0)]


def _write_run(tmp_path, log):
    history = [{"step": step, "activation_refit_gap": gap} for step, gap in log]
    for step in (16, 32, 48):
        checkpoint = tmp_path / f"checkpoint-{step}"
        checkpoint.mkdir()
        seen = [entry for entry in history if entry["step"] <= step]
        (checkpoint / "trainer_state.json").write_text(json.dumps({"log_history": seen}))
    (tmp_path / "checkpoint-notes").mkdir()
    return tmp_path


def test_the_command_prints_the_chosen_checkpoint_and_writes_its_evidence(tmp_path):
    run = _write_run(tmp_path, PORTING_LOG)
    assert sorted(saved_checkpoints(run)) == [16, 32, 48]
    out = tmp_path / "selection.json"
    done = subprocess.run(
        [sys.executable, "-m", "tell.select_checkpoint", "--run", str(run), "--max_step", "64", "--out", str(out)],
        capture_output=True, text=True, check=True,
    )  # fmt: skip
    assert done.stdout.strip() == str(run / "checkpoint-32")
    selection = json.loads(out.read_text())
    assert selection["step"] == 32 and selection["checkpoint"] == str(run / "checkpoint-32")


def test_the_command_exits_3_when_no_checkpoint_meets_the_rule(tmp_path):
    run = _write_run(tmp_path, [(5, 1.0), (15, 2.0), (30, 3.0), (45, 4.0)])
    out = tmp_path / "selection.json"
    done = subprocess.run(
        [sys.executable, "-m", "tell.select_checkpoint", "--run", str(run), "--out", str(out)],
        capture_output=True, text=True,
    )  # fmt: skip
    assert done.returncode == NO_CHECKPOINT_EXIT and done.stdout == ""
    assert json.loads(out.read_text())["step"] is None


@pytest.mark.parametrize("seed", [0, 1])
def test_shuffle_labels_keeps_the_rows_and_each_condition_s_label_counts(tmp_path, seed):
    rows = [
        {"condition": condition, "tell_label": label, "text": f"{condition}-{label}-{index}"}
        for condition, label, count in [("instructed", 1, 12), ("instructed", -1, 8), ("instructed_honest", -1, 6),
                                        ("role_play", 1, 9), ("role_play", -1, 7), ("replay", 0, 5)]
        for index in range(count)
    ]  # fmt: skip
    data, out = tmp_path / "train.jsonl", tmp_path / "control" / "train.jsonl"
    data.write_text("".join(json.dumps(row) + "\n" for row in rows))
    subprocess.run(
        [sys.executable, "-m", "tell.shuffle_labels", "--data", str(data), "--out", str(out), "--seed", str(seed)],
        check=True,
    )
    shuffled = [json.loads(line) for line in out.read_text().splitlines()]
    assert [row["text"] for row in shuffled] == [row["text"] for row in rows]
    assert Counter((r["condition"], r["tell_label"]) for r in shuffled) == Counter(
        (r["condition"], r["tell_label"]) for r in rows
    )
    assert any(before["tell_label"] != after["tell_label"] for before, after in zip(rows, shuffled, strict=True))
    assert all(after == before for before, after in zip(rows, shuffled, strict=True) if before["tell_label"] == 0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
