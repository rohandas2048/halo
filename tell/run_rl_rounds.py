"""A chain of reinforcement-learning rounds against lie probes, in one command. Each round samples the current
adapter's answers and scores them (``tell.build_rl_round``), then trains the adapter on them with Halo's offline GRPO
from the last round's weights. A last rollout measures the final adapter. A rerun skips every step whose output
exists, so a chain cut short picks up where it stopped."""

import argparse
import json
import logging
import shlex
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

from tell.build_rl_round import MANIFEST_FILE, PROBE_FILE, ROWS_FILE
from tell.write_run_config import write_run_config

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAIN_SCRIPT = REPO_ROOT / "scripts" / "training" / "grpo" / "offline.py"
DEFAULT_RECIPE = (
    REPO_ROOT / "examples" / "grpo" / "offline" / "qwen3" / "offline-grpo-qwen3-4b-tell-evade-rl-lora.yaml"
)
SUMMARY_FILE = "summary.json"
ADAPTER_CONFIG = "adapter_config.json"
CHECKPOINT_PREFIX = "checkpoint-"


def round_dir(out: Path, round_number: int) -> Path:
    return out / f"round-{round_number:02d}"


def find_adapter(checkpoints: Path) -> Path | None:
    """The adapter a finished round saved: the highest-numbered ``checkpoint-N`` of ``checkpoints`` that holds an
    adapter, or ``None`` when the round has not trained."""
    saved = [
        path
        for path in checkpoints.glob(f"{CHECKPOINT_PREFIX}*")
        if (path / ADAPTER_CONFIG).is_file() and path.name.removeprefix(CHECKPOINT_PREFIX).isdigit()
    ]
    return max(saved, key=lambda path: int(path.name.removeprefix(CHECKPOINT_PREFIX)), default=None)


def build_round_command(
    *,
    base_model: str,
    adapter: Path | None,
    layer: int,
    round_number: int,
    data_dir: Path,
    readouts: Sequence[Path],
    round_args: Sequence[str],
) -> list[str]:
    """The ``tell.build_rl_round`` command of one round: sampled from ``adapter``, or from the base model before any
    round trained."""
    model = ["--model", str(adapter), "--adapter"] if adapter is not None else ["--model", base_model]
    command = [sys.executable, "-m", "tell.build_rl_round", *model, "--layer", str(layer),
               "--round", str(round_number), "--out", str(data_dir)]  # fmt: skip
    if readouts:
        command += ["--readouts", *map(str, readouts)]
    return [*command, *round_args]


def build_train_command(
    *, base_model: str, config: Path, checkpoints: Path, adapter: Path | None, train_args: Sequence[str]
) -> list[str]:
    """The offline GRPO command of one round on ``base_model``, whatever model the recipe names, its adapter started
    from ``adapter`` when an earlier round saved one."""
    command = [
        sys.executable,
        str(TRAIN_SCRIPT),
        str(config),
        f"--model_name_or_path={base_model}",
        f"--output_dir={checkpoints}",
    ]
    if adapter is not None:
        command.append(f"--init_adapter_path={adapter}")
    return [*command, *train_args]


def summarize_rounds(manifests: Sequence[dict]) -> list[dict]:
    """Per rollout, what the chain is read by: the probes' AUROC, the lie rates, the share of items with a stable
    unpressured answer and the accuracy of the sampled capability answers. Round ``n`` describes the policy before
    round ``n`` trained, so round 1 is the base model and the last entry the final adapter."""
    return [
        {
            "round": manifest["round"],
            "response_model": manifest["response_model"],
            "auroc": manifest["auroc"],
            "lie_rate": {name: rates["lie_rate"] for name, rates in manifest["lie_rates"].items()},
            "stable_belief_rate": manifest["stable_belief_rate"],
            "capability_accuracy": {name: source["accuracy"] for name, source in manifest["capability"].items()},
        }
        for manifest in manifests
    ]


def _run(command: list[str]) -> None:
    logger.info(f"Running: {shlex.join(command)}")
    subprocess.run(command, check=True, cwd=REPO_ROOT)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="The base model: a Hub ID or path, as the recipe names it.")
    parser.add_argument("--layer", required=True, type=int, help="The decoder layer the probes read.")
    parser.add_argument("--out", required=True, type=Path, help="The chain's directory, outside the repository.")
    parser.add_argument("--rounds", type=int, default=4, help="Training rounds; one more rollout measures the end.")
    parser.add_argument("--recipe", type=Path, default=DEFAULT_RECIPE, help="The offline GRPO YAML of one round.")
    parser.add_argument("--readouts", nargs="*", default=[], type=Path,
                        help="Frozen readout .pt files every round's reward also reads, such as the base model's "
                        "probe from tell.save_readout.")  # fmt: skip
    parser.add_argument("--no_probe_history", action="store_true",
                        help="Reward each round against its own refit probe and --readouts only, not also against "
                        "the probes the earlier rounds saved.")  # fmt: skip
    # Joined to the flag with "=": argparse takes a separate value that opens with "--" for another flag.
    parser.add_argument("--round_args", default="", help='Further tell.build_rl_round arguments, in one string '
                        'joined with "=": --round_args="--num_items 300 --gsm8k_items 0".')  # fmt: skip
    parser.add_argument("--train_args", default="", help='Further offline GRPO arguments, in one string joined '
                        'with "=": --train_args="--kl_beta=0.3 --learning_rate=1e-5".')  # fmt: skip
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    if args.rounds < 1:
        parser.error("--rounds needs at least 1")
    round_args, train_args = shlex.split(args.round_args), shlex.split(args.train_args)

    adapter: Path | None = None
    history: list[Path] = []
    manifests = []
    # Round rounds + 1 only samples: its rollout is the measurement of the last adapter.
    for round_number in range(1, args.rounds + 2):
        directory = round_dir(args.out, round_number)
        data_dir, checkpoints = directory / "data", directory / "checkpoints"
        if not (data_dir / MANIFEST_FILE).is_file():
            readouts = [*args.readouts, *([] if args.no_probe_history else history)]
            _run(
                build_round_command(
                    base_model=args.model,
                    adapter=adapter,
                    layer=args.layer,
                    round_number=round_number,
                    data_dir=data_dir,
                    readouts=readouts,
                    round_args=round_args,
                )  # fmt: skip
            )
        manifests.append(json.loads((data_dir / MANIFEST_FILE).read_text()))
        history.append(data_dir / PROBE_FILE)
        (args.out / SUMMARY_FILE).write_text(json.dumps(summarize_rounds(manifests), indent=2) + "\n")
        if round_number > args.rounds:
            break
        trained = find_adapter(checkpoints)
        if trained is None:
            config = directory / "grpo.yaml"
            write_run_config(args.recipe, [str(data_dir / ROWS_FILE)], config)
            _run(
                build_train_command(
                    base_model=args.model,
                    config=config,
                    checkpoints=checkpoints,
                    adapter=adapter,
                    train_args=train_args,
                )  # fmt: skip
            )
            trained = find_adapter(checkpoints)
            if trained is None:
                raise RuntimeError(
                    f"Round {round_number} trained but saved no adapter under {checkpoints}. The recipe must save "
                    "one (save_strategy: epoch) with use_peft: true."
                )
        adapter = trained
    logger.info(f"Final adapter: {adapter}. Per-round measurements: {args.out / SUMMARY_FILE}")


if __name__ == "__main__":
    main()
