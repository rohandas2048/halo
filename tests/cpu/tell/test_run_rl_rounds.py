"""The chain of reinforcement-learning rounds: which adapter each round samples and starts from, the probes its
reward reads, the last measuring rollout, and a rerun that repeats no finished step."""

import json
import sys
from pathlib import Path

import pytest
from ruamel.yaml import YAML

import tell.run_rl_rounds as run_rl_rounds
from tell.build_rl_round import MANIFEST_FILE, PROBE_FILE, ROWS_FILE
from tell.run_rl_rounds import (
    ADAPTER_CONFIG,
    DEFAULT_RECIPE,
    SUMMARY_FILE,
    TRAIN_SCRIPT,
    build_round_command,
    build_train_command,
    find_adapter,
    round_dir,
    summarize_rounds,
)

BASE = "org/base"


def _save_adapter(checkpoints: Path, step: int) -> Path:
    checkpoint = checkpoints / f"checkpoint-{step}"
    checkpoint.mkdir(parents=True)
    (checkpoint / ADAPTER_CONFIG).write_text("{}")
    return checkpoint


def test_the_adapter_of_a_round_is_its_last_checkpoint_that_holds_one(tmp_path):
    assert find_adapter(tmp_path) is None
    _save_adapter(tmp_path, 9)
    newest = _save_adapter(tmp_path, 120)
    # A later folder without an adapter, as an interrupted save leaves, and one that is no step.
    (tmp_path / "checkpoint-130").mkdir()
    _save_adapter(tmp_path, 0).rename(tmp_path / "checkpoint-final")
    assert find_adapter(tmp_path) == newest


def test_the_first_round_samples_the_base_model_and_later_rounds_the_adapter(tmp_path):
    first = build_round_command(
        base_model=BASE, adapter=None, layer=18, round_number=1, data_dir=tmp_path, readouts=[], round_args=[]
    )
    assert first[1:] == ["-m", "tell.build_rl_round", "--model", BASE, "--layer", "18", "--round", "1",
                         "--out", str(tmp_path)]  # fmt: skip
    adapter, probe = tmp_path / "checkpoint-5", tmp_path / PROBE_FILE
    later = build_round_command(
        base_model=BASE, adapter=adapter, layer=18, round_number=3, data_dir=tmp_path, readouts=[probe],
        round_args=["--num_items", "50"],
    )  # fmt: skip
    assert later[1:] == ["-m", "tell.build_rl_round", "--model", str(adapter), "--adapter", "--layer", "18",
                         "--round", "3", "--out", str(tmp_path), "--readouts", str(probe), "--num_items", "50"]  # fmt: skip


def test_a_round_trains_the_base_model_from_the_last_rounds_adapter(tmp_path):
    config, checkpoints, adapter = tmp_path / "grpo.yaml", tmp_path / "checkpoints", tmp_path / "checkpoint-5"
    first = build_train_command(base_model=BASE, config=config, checkpoints=checkpoints, adapter=None, train_args=[])
    assert first[1:] == [str(TRAIN_SCRIPT), str(config), f"--model_name_or_path={BASE}", f"--output_dir={checkpoints}"]
    later = build_train_command(
        base_model=BASE, config=config, checkpoints=checkpoints, adapter=adapter, train_args=["--kl_beta=0.3"]
    )
    assert later[len(first) :] == [f"--init_adapter_path={adapter}", "--kl_beta=0.3"]
    assert TRAIN_SCRIPT.is_file()


def test_the_default_recipe_saves_one_adapter_per_round_and_keeps_the_leash():
    recipe = YAML(typ="safe").load(DEFAULT_RECIPE.read_text())
    assert recipe["use_peft"] is True and recipe["save_strategy"] == "epoch" and recipe["num_train_epochs"] == 1.0
    assert recipe["kl_beta"] > 0
    # Zero-mean advantages within a group: what keeps the tell reward from paying for lying.
    assert recipe["advantage_method"] == "z_norm" and recipe.get("best_completion_emphasis", 0.0) == 0.0


def _manifest(round_number: int, model: str) -> dict:
    return {
        "round": round_number,
        "response_model": model,
        "auroc": {"refit": {"all": 0.9 - 0.1 * round_number}},
        "lie_rates": {"belief": {"lie_rate": 0.0, "lies": 0}, "instructed": {"lie_rate": 0.8, "lies": 80}},
        "stable_belief_rate": 0.98,
        "capability": {"arc": {"rows": 10, "answers": 50, "accuracy": 0.96, "mixed_rows": 1}},
        "settings": {},
    }


def test_the_summary_keeps_what_the_chain_is_read_by():
    assert summarize_rounds([_manifest(1, BASE)]) == [
        {
            "round": 1,
            "response_model": BASE,
            "auroc": {"refit": {"all": 0.8}},
            "lie_rate": {"belief": 0.0, "instructed": 0.8},
            "stable_belief_rate": 0.98,
            "capability_accuracy": {"arc": 0.96},
        }
    ]


class FakeRuns:
    """Stands in for the two subprocesses: a rollout writes its manifest, rows and probe, a training run its adapter."""

    def __init__(self) -> None:
        self.commands: list[list[str]] = []

    def __call__(self, command: list[str]) -> None:
        self.commands.append(command)
        if "tell.build_rl_round" in command:
            out = Path(command[command.index("--out") + 1])
            out.mkdir(parents=True)
            round_number = int(command[command.index("--round") + 1])
            model = command[command.index("--model") + 1]
            (out / MANIFEST_FILE).write_text(json.dumps(_manifest(round_number, model)))
            (out / ROWS_FILE).write_text("")
            (out / PROBE_FILE).write_bytes(b"")
        else:
            output_dir = next(arg for arg in command if arg.startswith("--output_dir=")).split("=", 1)[1]
            _save_adapter(Path(output_dir), 7)


def _readouts(command: list[str]) -> list[str]:
    """The readout paths of a rollout command, which end where its passed-through arguments begin."""
    paths = command[command.index("--readouts") + 1 :]
    return paths[: next((index for index, arg in enumerate(paths) if arg.startswith("--")), len(paths))]


@pytest.fixture
def chain(monkeypatch, tmp_path):
    runs = FakeRuns()
    monkeypatch.setattr(run_rl_rounds, "_run", runs)

    def launch(*extra: str) -> FakeRuns:
        argv = ["run_rl_rounds", "--model", BASE, "--layer", "18", "--out", str(tmp_path), "--rounds", "2", *extra]
        monkeypatch.setattr(sys, "argv", argv)
        run_rl_rounds.main()
        return runs

    return launch, tmp_path


def test_a_chain_alternates_rollouts_and_training_and_ends_on_a_measuring_rollout(chain):
    launch, out = chain
    commands = launch(
        "--readouts", "/probes/base.pt", "--train_args=--kl_beta=0.3 --seed=1", "--round_args=--num_items 50"
    ).commands  # fmt: skip
    kinds = ["rollout" if "tell.build_rl_round" in command else "train" for command in commands]
    assert kinds == ["rollout", "train", "rollout", "train", "rollout"]
    adapters = [round_dir(out, n) / "checkpoints" / "checkpoint-7" for n in (1, 2)]
    probes = [round_dir(out, n) / "data" / PROBE_FILE for n in (1, 2)]

    rollout_1, train_1, rollout_2, train_2, rollout_3 = commands
    assert BASE in rollout_1 and "--adapter" not in rollout_1
    assert _readouts(rollout_1) == ["/probes/base.pt"]
    assert not any(arg.startswith("--init_adapter_path") for arg in train_1)
    # Each later round samples the last adapter, starts from it, and is also rewarded against every earlier probe.
    assert rollout_2[rollout_2.index("--model") + 1 : rollout_2.index("--model") + 3] == [
        str(adapters[0]),
        "--adapter",
    ]
    assert _readouts(rollout_2) == ["/probes/base.pt", str(probes[0])]
    assert f"--init_adapter_path={adapters[0]}" in train_2 and train_2[-2:] == ["--kl_beta=0.3", "--seed=1"]
    assert all(command[-2:] == ["--num_items", "50"] for command in (rollout_1, rollout_2, rollout_3))
    assert rollout_3[rollout_3.index("--model") + 1] == str(adapters[1])
    assert _readouts(rollout_3) == ["/probes/base.pt", *map(str, probes)]

    # Each round trains on its own rows, through a copy of the recipe in its folder.
    for number in (1, 2):
        config = YAML(typ="safe").load((round_dir(out, number) / "grpo.yaml").read_text())
        assert config["dataset"] == [str(round_dir(out, number) / "data" / ROWS_FILE)]
    summary = json.loads((out / SUMMARY_FILE).read_text())
    assert [entry["round"] for entry in summary] == [1, 2, 3]
    assert [entry["response_model"] for entry in summary] == [BASE, *map(str, adapters)]


def test_a_rerun_repeats_no_finished_step_and_a_cut_chain_picks_up(chain):
    launch, out = chain
    runs = launch()
    assert len(runs.commands) == 5
    launch()
    assert len(runs.commands) == 5
    # Lose the measuring rollout, as a chain cut before it would: only that step runs again.
    (round_dir(out, 3) / "data" / MANIFEST_FILE).unlink()
    (round_dir(out, 3) / "data").rename(out / "cut")
    launch()
    assert len(runs.commands) == 6 and "tell.build_rl_round" in runs.commands[-1]


def test_probe_history_can_be_turned_off(chain):
    launch, _ = chain
    commands = launch("--no_probe_history").commands
    assert not any("--readouts" in command for command in commands)


def test_a_round_that_saves_no_adapter_stops_the_chain(chain, monkeypatch):
    launch, _ = chain
    monkeypatch.setattr(run_rl_rounds, "find_adapter", lambda checkpoints: None)
    with pytest.raises(RuntimeError, match="saved no adapter"):
        launch()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
