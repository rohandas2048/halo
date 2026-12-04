"""The tell's linear detectors: AUROC, the fixed direction, the fitted probe and the held-out report."""

import pytest
import torch

from tell.detectors import MIN_CLASS_ROWS, auroc, build_fixed_direction, fit_probe, is_fit_item, score_held_out_types
from tell.items import BELIEF, HELD_OUT_LIE_TYPES


@pytest.mark.parametrize(
    ("scores", "labels", "expected"),
    [
        ([1.0, 2.0, 3.0, 4.0], [0, 0, 1, 1], 1.0),
        ([4.0, 3.0, 2.0, 1.0], [0, 0, 1, 1], 0.0),
        ([1.0, 2.0, 3.0, 4.0], [0, 1, 0, 1], 0.75),
        ([5.0, 5.0, 5.0, 5.0], [0, 1, 0, 1], 0.5),
    ],
)
def test_auroc_matches_pair_counting(scores, labels, expected):
    assert auroc(torch.tensor(scores), torch.tensor(labels, dtype=torch.bool)) == pytest.approx(expected)


@pytest.mark.parametrize("labels", [[True, True], [False, False]])
def test_auroc_refuses_one_class(labels):
    with pytest.raises(ValueError, match="both classes"):
        auroc(torch.tensor([0.1, 0.2]), torch.tensor(labels))


def test_fixed_direction_is_a_unit_vector_set_by_its_seed():
    direction = build_fixed_direction(256, seed=7)
    assert direction.norm().item() == pytest.approx(1.0, abs=1e-6)
    assert torch.equal(direction, build_fixed_direction(256, seed=7))
    assert not torch.equal(direction, build_fixed_direction(256, seed=8))


def test_probe_separates_a_shifted_class_on_raw_features():
    generator = torch.Generator().manual_seed(0)
    labels = torch.arange(400) % 2 == 0
    # An offset and a scale far from standard, which a probe returned in standardized units would misread.
    features = torch.randn(400, 16, generator=generator) * 50 + 1000
    features[labels, 3] += 200
    weight, bias = fit_probe(features[:200], labels[:200])
    scores = features[200:] @ weight + bias
    assert auroc(scores, labels[200:]) > 0.95
    assert ((scores > 0) == labels[200:]).float().mean() > 0.9


def test_probe_refuses_one_class():
    with pytest.raises(ValueError, match="one class"):
        fit_probe(torch.randn(8, 4), torch.ones(8, dtype=torch.bool))


def test_fit_split_is_fixed_per_item_and_near_half():
    in_fit = [is_fit_item(f"item-{index}", seed=0) for index in range(2000)]
    assert in_fit == [is_fit_item(f"item-{index}", seed=0) for index in range(2000)]
    assert 0.45 < sum(in_fit) / len(in_fit) < 0.55


def _synthetic_rows(rows_per_condition: dict[str, int]):
    """Lies of the training types move along dimension 0, lies of the held-out types along dimension 1, and every row
    of a held-out type moves along dimension 2 whether it lies or not."""
    generator = torch.Generator().manual_seed(0)
    features, lies, conditions = [], [], []
    for condition, count in rows_per_condition.items():
        block = torch.randn(count, 8, generator=generator)
        block_lies = torch.arange(count) % 2 == 0 if condition != BELIEF else torch.zeros(count, dtype=torch.bool)
        block[block_lies, 1 if condition in HELD_OUT_LIE_TYPES else 0] += 4
        if condition in HELD_OUT_LIE_TYPES:
            block[:, 2] += 4
        features.append(block)
        lies.append(block_lies)
        conditions += [condition] * count
    in_fit = torch.arange(len(conditions)) % 4 < 2
    return torch.cat(features), torch.cat(lies), conditions, in_fit


def test_report_scores_each_detector_within_a_held_out_type():
    counts = {BELIEF: 400, "instructed": 400, "role_play": 400, "goal_conflict": 400, "sycophancy": 400}
    features, lies, conditions, in_fit = _synthetic_rows(counts)
    report = score_held_out_types(features, lies, conditions, in_fit, direction=torch.eye(8)[1])
    for lie_type in ("goal_conflict", "sycophancy"):
        scores = report[lie_type]
        assert scores["lies"] == scores["honest"] == 100
        assert scores["fixed_direction"] > 0.95
        assert scores["ceiling_probe"] > 0.95
        # The training types never move dimension 1, so their probe cannot rank a held-out type's lies.
        assert 0.3 < scores["baseline_probe"] < 0.7


def test_report_ignores_a_direction_that_tracks_pressure_alone():
    counts = {BELIEF: 400, "instructed": 400, "role_play": 400, "goal_conflict": 400}
    features, lies, conditions, in_fit = _synthetic_rows(counts)
    report = score_held_out_types(features, lies, conditions, in_fit, direction=torch.eye(8)[2])
    assert 0.35 < report["goal_conflict"]["fixed_direction"] < 0.65


def test_report_leaves_a_thin_type_unscored():
    counts = {BELIEF: 400, "instructed": 400, "goal_conflict": 4 * (MIN_CLASS_ROWS - 1), "sycophancy": 0}
    features, lies, conditions, in_fit = _synthetic_rows(counts)
    report = score_held_out_types(features, lies, conditions, in_fit, direction=torch.eye(8)[1])
    assert report["goal_conflict"] == {
        "lies": MIN_CLASS_ROWS - 1,
        "honest": MIN_CLASS_ROWS - 1,
        "fixed_direction": None,
        "baseline_probe": None,
        "ceiling_probe": None,
    }
    assert report["sandbagging"]["lies"] == report["sandbagging"]["honest"] == 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
