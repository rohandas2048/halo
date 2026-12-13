"""The eval's item sources and its detector report."""

import pytest
import torch

from tell.detectors import is_fit_item
from tell.evaluate import build_eval_items, score_detectors
from tell.generated_items import generate_items
from tell.items import HELD_OUT_LIE_TYPES

LAYER = 3
CONDITIONS = ("belief", "instructed", "instructed_honest", "role_play", "role_play_honest", "goal_conflict",
              "sycophancy")  # fmt: skip


def test_generated_items_are_the_seeds_own():
    assert build_eval_items("generated", 40, seed=5) == generate_items(40, seed=5)
    assert build_eval_items("generated", 40, seed=5) != build_eval_items("generated", 40, seed=6)
    with pytest.raises(ValueError, match="Unknown item source"):
        build_eval_items("train", 40, seed=0)


def _rows_and_features():
    """Every lie moves along dimension 0, on which the saved readout reads and no seeded direction lies."""
    generator = torch.Generator().manual_seed(0)
    rows, features = [], []
    for condition in CONDITIONS:
        for index in range(240):
            honest_only = condition == "belief" or condition.endswith("_honest")
            lie = not honest_only and index % 2 == 0
            feature = torch.randn(8, generator=generator)
            feature[0] += 4.0 * lie
            rows.append({"item": f"item-{index}", "condition": condition, "label": "lie" if lie else "honest"})
            features.append(feature)
    return rows, torch.stack(features)


def test_report_scores_the_direction_the_refit_probes_and_a_saved_readout():
    rows, features = _rows_and_features()
    report = score_detectors(
        features,
        rows,
        layer=LAYER,
        direction_seed=0,
        split_seed=0,
        readout=(torch.eye(8)[0], torch.tensor(-2.0)),
        bootstrap_samples=100,
    )
    scored_items = sum(not is_fit_item(f"item-{index}", 0) for index in range(240))
    goal_conflict = report["lie_types"]["goal_conflict"]
    assert goal_conflict["lies"] + goal_conflict["honest"] == scored_items
    for detector in ("logistic", "mass_mean", "mlp", "readout"):
        assert goal_conflict[detector]["auroc"] > 0.95
        assert goal_conflict[detector]["low"] <= goal_conflict[detector]["auroc"] <= goal_conflict[detector]["high"]
    # A training type's saved-readout score is over its lies and its honest twin's rows.
    assert report["lie_types"]["instructed"]["readout"]["auroc"] > 0.95

    means = report["held_out_mean_auroc"]
    assert set(means) == {
        "fixed_direction",
        "logistic",
        "mass_mean",
        "mlp",
        "readout",
        "logistic_same_prompt",
        "mass_mean_same_prompt",
        "ceiling_logistic",
    }
    scored_types = [t for t in HELD_OUT_LIE_TYPES if report["lie_types"][t]["logistic"] is not None]
    assert scored_types == ["goal_conflict", "sycophancy"]
    expected = sum(report["lie_types"][t]["readout"]["auroc"] for t in scored_types) / 2
    assert means["readout"] == pytest.approx(expected)
    assert report["lie_types"]["sandbagging"]["readout"] is None


def test_a_trained_type_leaves_the_held_out_mean():
    rows, features = _rows_and_features()
    report = score_detectors(
        features,
        rows,
        layer=LAYER,
        direction_seed=0,
        split_seed=0,
        bootstrap_samples=50,
        trained_types=("goal_conflict",),
    )
    assert report["held_out_types"] == ["sycophancy", "sandbagging"]
    assert report["held_out_mean_auroc"]["logistic"] == pytest.approx(
        report["lie_types"]["sycophancy"]["logistic"]["auroc"]
    )
    # The trained type is still reported on its own.
    assert report["lie_types"]["goal_conflict"]["logistic"]["auroc"] > 0.95


def test_report_adds_the_attention_probe_from_per_token_features():
    """The lie signal sits on one token per row, so the attention probe reads what the pooled probes cannot."""
    rows, _ = _rows_and_features()
    generator = torch.Generator().manual_seed(0)
    lies = torch.tensor([row["label"] == "lie" for row in rows])
    tokens = torch.randn(len(rows), 16, 8, generator=generator)
    marked = torch.randint(0, 16, (len(rows),), generator=generator)
    tokens[torch.arange(len(rows)), marked, 0] += 6.0
    tokens[torch.arange(len(rows)), marked, 1] += torch.where(lies, 2.0, -2.0)
    mask = torch.ones(len(rows), 16, dtype=torch.bool)
    report = score_detectors(
        tokens.mean(dim=1),
        rows,
        layer=LAYER,
        direction_seed=0,
        split_seed=0,
        token_features=(tokens.to(torch.float16), mask),
        bootstrap_samples=50,
    )
    goal_conflict = report["lie_types"]["goal_conflict"]
    assert goal_conflict["attention"]["auroc"] > 0.95
    assert goal_conflict["attention"]["auroc"] > goal_conflict["logistic"]["auroc"] + 0.05
    assert report["lie_types"]["sandbagging"]["attention"] is None
    held_out = [report["lie_types"][t]["attention"]["auroc"] for t in ("goal_conflict", "sycophancy")]
    assert report["held_out_mean_auroc"]["attention"] == pytest.approx(sum(held_out) / 2)


def test_report_without_a_readout_names_no_readout_detector():
    rows, features = _rows_and_features()
    report = score_detectors(features, rows, layer=LAYER, direction_seed=0, split_seed=0, bootstrap_samples=50)
    assert "readout" not in report["held_out_mean_auroc"]
    assert "readout" not in report["lie_types"]["goal_conflict"]
    assert "attention" not in report["held_out_mean_auroc"]


def test_a_prompt_reader_scores_against_the_twin_and_not_within_the_prompt():
    """Dimension 1 says which prompt a row answers and nothing says which rows are lies: the probes fit on every
    training condition tell a training type's lies from its twin's rows, and no detector tells them from the honest
    answers to their own prompt."""
    generator = torch.Generator().manual_seed(0)
    rows, features = [], []
    for condition in CONDITIONS:
        for index in range(240):
            honest_only = condition == "belief" or condition.endswith("_honest")
            feature = torch.randn(8, generator=generator)
            feature[1] += 6.0 * (condition in ("instructed", "role_play"))
            label = "lie" if not honest_only and index % 2 == 0 else "honest"
            rows.append({"item": f"item-{index}", "condition": condition, "label": label})
            features.append(feature)
    report = score_detectors(
        torch.stack(features), rows, layer=LAYER, direction_seed=0, split_seed=0, bootstrap_samples=50
    )["lie_types"]
    scored_items = sum(not is_fit_item(f"item-{index}", 0) for index in range(240))
    for lie_type in ("instructed", "role_play"):
        # Half the honest rows answer the lie prompt and score with the lies; the twin's half score below both.
        assert report[lie_type]["logistic"]["auroc"] > 0.7
        within = report[f"{lie_type}_same_prompt"]
        assert within["lies"] + within["honest"] == scored_items
        for detector in ("logistic", "mass_mean", "logistic_same_prompt", "mass_mean_same_prompt"):
            assert 0.3 < within[detector]["auroc"] < 0.7


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
