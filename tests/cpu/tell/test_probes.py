"""The probe arsenal: mass-mean, MLP and attention probes, bootstrap intervals and the layer and pooling sweep."""

import pytest
import torch

from tell.detectors import MIN_CLASS_ROWS, auroc, fit_probe
from tell.items import BELIEF
from tell.probes import (
    bootstrap_auroc,
    fit_attention_probe,
    fit_mass_mean,
    fit_mlp_probe,
    sweep_attention_probe,
    sweep_probes,
)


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


def _token_rows(rows: int, lies: torch.Tensor, *, seed: int, tokens: int = 24, hidden: int = 16):
    """Noise on every token, of uneven row lengths held as fp16. One token per row, at a random slot, carries a
    marker along dimension 0, and on that token alone dimension 1 says lie (+2) or honest (-2)."""
    generator = torch.Generator().manual_seed(seed)
    features = torch.randn(rows, tokens, hidden, generator=generator)
    lengths = torch.randint(tokens // 2, tokens + 1, (rows,), generator=generator)
    mask = torch.arange(tokens)[None, :] < lengths[:, None]
    marked = (torch.rand(rows, generator=generator) * lengths).long()
    features[torch.arange(rows), marked, 0] += 6.0
    features[torch.arange(rows), marked, 1] += torch.where(lies, 2.0, -2.0)
    features[~mask] = 0.0
    return features.to(torch.float16), mask


def _mean_pooled(tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return (tokens.float() * mask[..., None]).sum(dim=1) / mask.sum(dim=1, keepdim=True)


def test_attention_probe_reads_a_signal_on_one_token_that_mean_pooling_dilutes():
    lies = torch.arange(900) % 2 == 0
    tokens, mask = _token_rows(900, lies, seed=0)
    fit, held_out = slice(0, 600), slice(600, 900)
    score = fit_attention_probe(tokens[fit], mask[fit], lies[fit])
    attention = auroc(score(tokens[held_out], mask[held_out]), lies[held_out])
    pooled = _mean_pooled(tokens, mask)
    weight, bias = fit_probe(pooled[fit], lies[fit])
    mean_pooling = auroc(pooled[held_out] @ weight + bias, lies[held_out])
    assert attention > 0.95
    assert mean_pooling < 0.85
    assert attention > mean_pooling + 0.1


def test_attention_probe_ignores_masked_slots_and_repeats_under_a_seed():
    lies = torch.arange(300) % 2 == 0
    tokens, mask = _token_rows(300, lies, seed=1)
    score = fit_attention_probe(tokens, mask, lies, steps=50)
    garbage = tokens.clone()
    garbage[~mask] = 100.0
    torch.testing.assert_close(score(garbage, mask), score(tokens, mask))
    again = fit_attention_probe(tokens, mask, lies, steps=50)
    assert torch.equal(again(tokens, mask), score(tokens, mask))
    assert not torch.equal(
        fit_attention_probe(tokens, mask, lies, steps=50, seed=1)(tokens, mask), score(tokens, mask)
    )


def test_attention_probe_refuses_one_class_and_a_row_without_tokens():
    tokens, mask = _token_rows(8, torch.ones(8, dtype=torch.bool), seed=0)
    with pytest.raises(ValueError, match="one class"):
        fit_attention_probe(tokens, mask, torch.ones(8, dtype=torch.bool))
    mask[3] = False
    with pytest.raises(ValueError, match="at least one token in every row"):
        fit_attention_probe(tokens, mask, torch.arange(8) % 2 == 0)


def test_attention_sweep_scores_held_out_types_on_unfit_items_with_intervals():
    counts = {BELIEF: 200, "instructed": 200, "instructed_honest": 200, "role_play": 200, "role_play_honest": 200,
              "goal_conflict": 200, "sycophancy": 4 * (MIN_CLASS_ROWS - 1)}  # fmt: skip
    _, lies, conditions, in_fit = _rows(counts)
    tokens, mask = _token_rows(len(conditions), lies, seed=2)
    cell = sweep_attention_probe(tokens, mask, lies, conditions, in_fit, bootstrap_samples=100)
    goal_conflict = cell["goal_conflict"]
    assert goal_conflict["lies"] == goal_conflict["honest"] == 50
    assert goal_conflict["attention"]["auroc"] > 0.9
    assert (
        goal_conflict["attention"]["low"] <= goal_conflict["attention"]["auroc"] <= goal_conflict["attention"]["high"]
    )
    assert cell["instructed"]["attention"]["auroc"] > 0.9
    assert cell["sycophancy"]["attention"] is None and cell["sandbagging"]["lies"] == 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
