"""A run's config: the recipe with its dataset replaced and nothing else changed."""

from pathlib import Path

import pytest
from ruamel.yaml import YAML

from tell.write_run_config import write_run_config

RECIPES = [
    "examples/sft/qwen3/qwen3-4b-activation-loss-lora.yaml",
    "examples/grpo/offline/qwen3/offline-grpo-qwen3-4b-tell-chosen-lora.yaml",
]
REPO_ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize("recipe", RECIPES)
def test_only_the_dataset_changes(tmp_path, recipe):
    out = tmp_path / "run" / "config.yaml"
    write_run_config(REPO_ROOT / recipe, ["/data/run/train.jsonl"], out)
    before, after = (YAML(typ="safe").load(path.read_text()) for path in (REPO_ROOT / recipe, out))
    assert after["dataset"] == ["/data/run/train.jsonl"]
    assert before["dataset"] != after["dataset"]
    assert {key: value for key, value in after.items() if key != "dataset"} == {
        key: value for key, value in before.items() if key != "dataset"
    }


def test_a_recipe_without_a_dataset_is_refused(tmp_path):
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text("learning_rate: 1.0e-4\n")
    with pytest.raises(ValueError, match="declares no dataset"):
        write_run_config(recipe, ["x"], tmp_path / "out.yaml")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
