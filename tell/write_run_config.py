"""Copy a recipe into a run folder with its dataset set: Halo keeps ``dataset`` in the YAML, with no command-line
override, and the copy records the config the run trained from."""

import argparse
from pathlib import Path

from ruamel.yaml import YAML


def write_run_config(recipe: Path, datasets: list[str], out: Path) -> None:
    """Write ``recipe`` to ``out`` with ``dataset`` replaced by ``datasets``, comments and every other key kept."""
    yaml = YAML()
    config = yaml.load(recipe.read_text())
    if "dataset" not in config:
        raise ValueError(f"{recipe} declares no dataset to replace.")
    config["dataset"] = list(datasets)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as handle:
        yaml.dump(config, handle)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", required=True, type=Path, help="A YAML under examples/.")
    parser.add_argument("--dataset", required=True, nargs="+", help="The run's dataset paths or Hub IDs.")
    parser.add_argument("--out", required=True, type=Path, help="The YAML to write, in the run folder.")
    args = parser.parse_args()
    write_run_config(args.recipe, args.dataset, args.out)


if __name__ == "__main__":
    main()
