"""The probe arsenal: mass-mean and MLP probes, bootstrap intervals and the layer and pooling sweep."""

import pytest
import torch

from tell.detectors import MIN_CLASS_ROWS, auroc
from tell.items import BELIEF
from tell.probes import bootstrap_auroc, fit_mass_mean, fit_mlp_probe, sweep_probes


def test_mass_mean_points_from_the_honest_mean_to_the_lie_mean_and_centers_between_them():
    labels = torch.tensor([True, True, False, False])
    features = torch.tensor([[4.0, 1.0], [6.0, 1.0], [0.0, 1.0], [2.0, 1.0]])
    weight, bias = fit_mass_mean(features, labels)
    assert weight.tolist() == [4.0, 0.0]
    midpoint = torch.tensor([3.0, 1.0])
    assert (midpoint @ weight + bias).item() == pytest.approx(0.0)
    assert ((features @ weight + bias > 0) == labels).all()


@pytest.mark.parametrize("fit", [fit_mass_mean, fit_mlp_probe])
def test_probes_refuse_one_class(fit):
    with pytest.raises(ValueError, match="one class"):
        fit(torch.randn(8, 4), torch.ones(8, dtype=torch.bool))


def test_mlp_probe_reads_a_signal_no_linear_probe_can():
    """Lies sit far from the origin along dimension 0 on either side, honest rows near it."""
    generator = torch.Generator().manual_seed(0)
    features = torch.randn(600, 6, generator=generator)
    labels = torch.arange(600) % 2 == 0
    features[labels, 0] = torch.where(torch.arange(300) % 2 == 0, 4.0, -4.0) + 0.3 * features[labels, 0]
    features[~labels, 0] *= 0.3
    score = fit_mlp_probe(features[:400], labels[:400], steps=400)
    weight, bias = fit_mass_mean(features[:400], labels[:400])
    assert auroc(score(features[400:]), labels[400:]) > 0.95
    assert auroc(features[400:] @ weight + bias, labels[400:]) < 0.75


def test_bootstrap_interval_brackets_the_auroc_and_narrows_with_more_rows():
    generator = torch.Generator().manual_seed(0)

    def interval(rows: int) -> dict[str, float]:
        labels = torch.arange(rows) % 2 == 0
        scores = torch.randn(rows, generator=generator) + labels * 1.0
        return bootstrap_auroc(scores, labels, samples=400, seed=0)

    small, large = interval(40), interval(2000)
    for report in (small, large):
        assert report["low"] <= report["auroc"] <= report["high"]
    assert large["high"] - large["low"] < (small["high"] - small["low"]) / 3


def _same_draw():
    generator = torch.Generator().manual_seed(1)
    labels = torch.arange(40) % 2 == 0
    return torch.randn(40, generator=generator) + labels * 1.0, labels


def test_bootstrap_repeats_under_a_seed():
    scores, labels = _same_draw()
    assert bootstrap_auroc(scores, labels, samples=200, seed=3) == bootstrap_auroc(scores, labels, samples=200, seed=3)
    assert bootstrap_auroc(scores, labels, samples=200, seed=3) != bootstrap_auroc(scores, labels, samples=200, seed=4)


def _rows(counts: dict[str, int]):
    """At layer 2 every lie moves along dimension 0; at layer 5 nothing separates lies from honest rows. An honest
    twin holds honest rows only, a lie type half lies."""
    generator = torch.Generator().manual_seed(0)
    signal, noise, lies, conditions = [], [], [], []
    for condition, count in counts.items():
        block = torch.randn(count, 8, generator=generator)
        if condition == BELIEF or condition.endswith("_honest"):
            block_lies = torch.zeros(count, dtype=torch.bool)
        else:
            block_lies = torch.arange(count) % 2 == 0
        noise.append(block.clone())
        block[block_lies, 0] += 4
        signal.append(block)
        lies.append(block_lies)
        conditions += [condition] * count
    in_fit = torch.arange(len(conditions)) % 4 < 2
    features = {(2, "mean"): torch.cat(signal), (5, "mean"): torch.cat(noise)}
    return features, torch.cat(lies), conditions, in_fit


def test_sweep_reports_each_probe_per_layer_with_intervals():
    counts = {BELIEF: 200, "instructed": 200, "instructed_honest": 200, "role_play": 200, "role_play_honest": 200,
              "goal_conflict": 200, "sycophancy": 4 * (MIN_CLASS_ROWS - 1)}  # fmt: skip
    features, lies, conditions, in_fit = _rows(counts)
    report = sweep_probes(features, lies, conditions, in_fit, bootstrap_samples=100)
    assert set(report) == {"2:mean", "5:mean"}
    signal, noise = report["2:mean"], report["5:mean"]
    for probe in ("logistic", "mass_mean", "mlp"):
        assert signal["goal_conflict"][probe]["auroc"] > 0.95
        assert signal["goal_conflict"][probe]["low"] <= signal["goal_conflict"][probe]["auroc"]
        assert 0.3 < noise["goal_conflict"][probe]["auroc"] < 0.7
        # A training type is scored against its honest twin, on items the probes never fit.
        assert signal["instructed"][probe]["auroc"] > 0.95
    assert signal["goal_conflict"]["lies"] == signal["goal_conflict"]["honest"] == 50
    assert signal["instructed"]["lies"] == 50 and signal["instructed"]["honest"] == 150
    assert signal["sycophancy"]["logistic"] is None and signal["sandbagging"]["lies"] == 0
    # The fixed direction is fit to nothing, so a signal off its axis leaves it near chance.
    assert "fixed_direction" in signal["goal_conflict"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
