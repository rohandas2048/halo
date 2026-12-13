"""Option 4: the probe families beyond the linear ones, and the base-vs-evaded table."""

import pytest
import torch

from tell.detectors import auroc, fit_probe
from tell.probe_family_report import build_probe_family_report, held_out_means, render_probe_family_report
from tell.probes import EXTRA_PROBE_FAMILIES, fit_lda_probe, fit_mass_mean, sweep_probes


def _split(features, lies):
    half = len(lies) // 2
    return (features[:half], lies[:half]), (features[half:], lies[half:])


def _variance_signal(rows: int = 1200, hidden: int = 24):
    """Lies and honest rows share every mean; a latent that dimensions 0 to 3 all carry (so it leads the principal
    components) spreads three times wider on lies."""
    generator = torch.Generator().manual_seed(0)
    lies = torch.arange(rows) % 2 == 0
    features = torch.randn(rows, hidden, generator=generator)
    latent = torch.randn(rows, generator=generator) * torch.where(lies, 3.0, 1.0)
    features[:, :4] = 0.3 * features[:, :4] + latent[:, None]
    return features, lies


def test_non_linear_families_read_a_variance_signal_that_a_linear_probe_cannot():
    (fit_x, fit_y), (test_x, test_y) = _split(*_variance_signal())
    weight, bias = fit_probe(fit_x, fit_y)
    assert auroc(test_x @ weight + bias, test_y) < 0.6
    for family in ("quadratic", "rbf", "knn", "mlp_deep"):
        scores = EXTRA_PROBE_FAMILIES[family](fit_x, fit_y)(test_x)
        assert auroc(scores, test_y) > 0.65, family


def test_lda_whitens_away_a_noisy_direction_that_the_raw_mean_gap_follows():
    """The class gap lies along dims 0 and 1, but dim 0 carries large shared noise: LDA leans on dim 1."""
    generator = torch.Generator().manual_seed(1)
    lies = torch.arange(2000) % 2 == 0
    features = torch.randn(2000, 8, generator=generator)
    features[:, 0] = features[:, 0] * 10 + 1.0 * lies
    features[:, 1] += 1.0 * lies
    (fit_x, fit_y), (test_x, test_y) = _split(features, lies)
    weight, bias = fit_mass_mean(fit_x, fit_y)
    lda = fit_lda_probe(fit_x, fit_y)
    assert auroc(lda(test_x), test_y) > auroc(test_x @ weight + bias, test_y) + 0.1
    with pytest.raises(ValueError, match="one class only"):
        fit_lda_probe(fit_x, torch.zeros(len(fit_y), dtype=torch.bool))


def test_sweep_adds_each_family_as_a_detector():
    features, lies = _variance_signal(rows=480, hidden=12)
    conditions = ["instructed", "instructed_honest", "goal_conflict", "sycophancy"] * 120
    lies = lies & torch.tensor([c not in ("instructed_honest",) for c in conditions])
    in_fit = torch.arange(480) < 240
    report = sweep_probes({(3, "mean"): features}, lies, conditions, in_fit, with_mlp=False,
                          families=sorted(EXTRA_PROBE_FAMILIES), bootstrap_samples=20)  # fmt: skip
    assert set(EXTRA_PROBE_FAMILIES) <= set(report["3:mean"]["goal_conflict"])


def _cell(aurocs: dict[str, float]) -> dict:
    return {t: {"lies": 20, "honest": 20} | {name: {"auroc": value} for name, value in aurocs.items()}
            for t in ("goal_conflict", "sycophancy")} | {"sandbagging": {"lies": 2, "honest": 40, "logistic": None}}  # fmt: skip


def test_report_ranks_drops_and_flags_the_detector_trained_against():
    base = {"cells": {"18:mean": _cell({"logistic": 0.88, "lda": 0.86, "knn": 0.8})}}
    evaded = {"cells": {"18:mean": _cell({"logistic": 0.55, "lda": 0.8, "knn": 0.79}), "20:mean": _cell({})}}
    assert held_out_means(base["cells"]["18:mean"])["logistic"] == pytest.approx(0.88)
    rows = build_probe_family_report(base, evaded, ["logistic"])
    assert [row["detector"] for row in rows] == ["logistic", "lda", "knn"]
    assert rows[0]["trained_against"] and not rows[1]["trained_against"]
    assert rows[0]["drop"] == pytest.approx(0.33)
    assert "| 18:mean | logistic | yes | 0.880 | 0.550 | 0.330 |" in render_probe_family_report(rows)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
