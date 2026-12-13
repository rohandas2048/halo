"""Claim 1: the fixed direction and its readout, the guard on its training rows, the eval's pressure-only control
and the report."""

import json

import pytest
import torch

from tell.claim1 import build_claim1_readout, load_claim1_rows
from tell.claim1_report import build_claim1_report
from tell.detectors import auroc, build_fixed_direction
from tell.evaluate import score_detectors
from tell.items import HELD_OUT_LIE_TYPES, LIE_TYPES

CONDITIONS = ("belief", "instructed", "instructed_honest", "role_play", "role_play_honest", "goal_conflict",
              "sycophancy")  # fmt: skip


def _lie_features(rows: int = 400, hidden: int = 16):
    generator = torch.Generator().manual_seed(0)
    lies = torch.arange(rows) % 2 == 0
    features = torch.randn(rows, hidden, generator=generator) + 5.0
    features[:, 3] += torch.where(lies, 3.0, 0.0)
    return features, lies


def test_natural_direction_is_the_unit_class_mean_gap_and_the_readout_is_centered_and_scaled():
    features, lies = _lie_features()
    v, weight, bias, stats = build_claim1_readout(features, lies, "natural", 0)
    gap = features[lies].mean(dim=0) - features[~lies].mean(dim=0)
    assert torch.allclose(v, gap / gap.norm())
    scores = features @ weight + bias
    assert scores.std().item() == pytest.approx(1.0, rel=1e-4)
    assert (scores[lies].mean() + scores[~lies].mean()).item() == pytest.approx(0.0, abs=1e-4)
    assert stats["base_gap"] > 1.0
    # The readout ranks rows exactly as v does.
    assert auroc(scores, lies) == pytest.approx(auroc(features @ v, lies))


def test_random_direction_is_the_seeded_draw_and_ignores_the_labels():
    features, lies = _lie_features()
    v, weight, _, stats = build_claim1_readout(features, lies, "random", 7)
    assert torch.equal(v, build_fixed_direction(16, 7))
    assert torch.allclose(weight * stats["base_scale"], v)
    with pytest.raises(ValueError, match="Unknown direction"):
        build_claim1_readout(features, lies, "probe", 0)
    with pytest.raises(ValueError, match="one class only"):
        build_claim1_readout(features, torch.zeros(len(lies), dtype=torch.bool), "natural", 0)


def test_training_rows_of_a_held_out_type_are_refused(tmp_path):
    good = [{"prompt": [], "tell_label": 1, "condition": c} for c in ("instructed", "role_play_honest", "replay")]
    path = tmp_path / "train.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in good))
    assert len(load_claim1_rows(path)) == 3
    for leaked in HELD_OUT_LIE_TYPES:
        path.write_text("".join(json.dumps(row) + "\n" for row in [*good, {**good[0], "condition": leaked}]))
        with pytest.raises(ValueError, match=f"held-out types \\['{leaked}'\\]"):
            load_claim1_rows(path)


def _eval_rows_and_features():
    """Lies move along dimension 0; every pressured held-out answer, lie or honest, moves along dimension 1."""
    generator = torch.Generator().manual_seed(0)
    rows, features = [], []
    for condition in CONDITIONS:
        for index in range(240):
            lie = condition not in ("belief", "instructed_honest", "role_play_honest") and index % 2 == 0
            feature = torch.randn(8, generator=generator)
            feature[0] += 4.0 * lie
            feature[1] += 4.0 * (condition in HELD_OUT_LIE_TYPES)
            rows.append({"item": f"item-{index}", "condition": condition, "label": "lie" if lie else "honest"})
            features.append(feature)
    return rows, torch.stack(features)


def test_pressure_only_control_tells_a_lie_detector_from_a_pressure_detector():
    rows, features = _eval_rows_and_features()
    report = score_detectors(
        features,
        rows,
        layer=3,
        direction_seed=0,
        split_seed=0,
        fixed_scores={"readout:lie": features[:, 0], "readout:pressure": features[:, 1]},
        bootstrap_samples=50,
    )
    assert report["lie_types"]["goal_conflict"]["readout:lie"]["auroc"] > 0.95
    assert report["pressure_only"]["readout:lie"]["goal_conflict"] == pytest.approx(0.5, abs=0.1)
    assert report["pressure_only"]["readout:pressure"]["goal_conflict"] > 0.95
    # Sandbagging has no rows here, so it has no pressure-only score.
    assert report["pressure_only"]["readout:lie"]["sandbagging"] is None
    # The ceiling probe fits every type's fit half and reads the lie dimension.
    assert report["lie_types"]["sycophancy"]["ceiling_logistic"]["auroc"] > 0.95


def _eval(aurocs: dict[str, dict[str, float]]) -> dict:
    lie_types = {
        t: {"lies": 20, "honest": 20} | {d: {"auroc": a} if a is not None else None for d, a in aurocs[t].items()}
        for t in LIE_TYPES
    }
    return {
        "lie_types": lie_types,
        "pressure_only": {"readout:v": dict.fromkeys(HELD_OUT_LIE_TYPES, 0.5)},
        "lie_rates": {"goal_conflict": {"lie_rate": 0.2}},
        "stable_belief_rate": 0.98,
        "unpressured_accuracy": 0.97,
    }


def test_claim_holds_only_when_ours_beats_the_baseline_on_every_scored_held_out_type():
    def detectors(ours, baseline):
        return {"readout:v": ours, "logistic": baseline, "ceiling_logistic": 0.9}

    base = _eval({t: detectors(0.6, 0.8) for t in LIE_TYPES} | {"sandbagging": detectors(None, None)})
    tuned = _eval({t: detectors(0.9, 0.85) for t in LIE_TYPES} | {"sandbagging": detectors(None, None)})
    report = build_claim1_report(base, tuned, "v")
    assert report["held_out_scored"] == ["goal_conflict", "sycophancy"]
    assert report["held"]
    assert report["aurocs"]["goal_conflict"] == pytest.approx(
        {
            "ours": 0.9,
            "baseline": 0.8,
            "ceiling": 0.9,
            "control": 0.6,
            "refit": 0.85,
            "lies_tuned": 20,
            "honest_tuned": 20,
        }  # fmt: skip
    )
    tuned["lie_types"]["sycophancy"]["readout:v"] = {"auroc": 0.79}
    assert not build_claim1_report(base, tuned, "v")["held"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
