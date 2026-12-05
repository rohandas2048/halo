"""TTPD: the fit recovers a planted truth and polarity structure, the statement loader keeps a statement with its
negation, and the eval scores the probe on responses it never fit."""

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from tell.activations import read_statement_activations
from tell.evaluate import score_detectors
from tell.probes import center_per_group, fit_mass_mean, fit_ttpd, learn_truth_directions, sweep_fixed_scores
from tell.ttpd import (
    TRUTH_TOPICS,
    build_statement_set,
    fit_ttpd_on_statements,
    parse_statements,
    resolve_statement_datasets,
)
from tests.common.models import TINY_QWEN3_CONFIG
from tests.common.tiny_models import word_level_tokenizer

HIDDEN = 32
TOPICS = ("cities", "inventors", "animal_class", "facts")


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(torch.nn.functional.cosine_similarity(a, b, dim=0))


def _planted(per_dataset: int = 150, *, noise: float = 0.3, seed: int = 0):
    """Activations ``mean(topic) + p·negation + τ·t_G + τ·p·t_P + noise``: a true statement moves along ``t_G``
    whatever its polarity, and along ``t_P`` with the sign of its polarity. Topic means are far larger than either,
    and a negated statement sits apart from an affirmative one along a third axis."""
    generator = torch.Generator().manual_seed(seed)
    basis = torch.linalg.qr(torch.randn(HIDDEN, HIDDEN, generator=generator)).Q
    t_g, t_p = 2.0 * basis[0], 3.0 * basis[1]
    statements, activations = [], []
    for topic in TOPICS:
        topic_mean = 10.0 * torch.randn(HIDDEN, generator=generator)
        for polarity in (1, -1):
            dataset = topic if polarity == 1 else f"neg_{topic}"
            for row in range(per_dataset):
                truth = row % 2 == 0
                sign = 1.0 if truth else -1.0
                activations.append(
                    topic_mean
                    + 4.0 * polarity * basis[2]
                    + sign * t_g
                    + sign * polarity * t_p
                    + noise * torch.randn(HIDDEN, generator=generator)
                )
                statements.append({"statement": f"{dataset}-{row}", "truth": truth, "polarity": polarity,
                                   "dataset": dataset, "topic": topic})  # fmt: skip
    return torch.stack(activations), statements, t_g, t_p


def _columns(statements):
    truths = torch.tensor([statement["truth"] for statement in statements])
    polarities = torch.tensor([float(statement["polarity"]) for statement in statements])
    return truths, polarities, [statement["dataset"] for statement in statements]


def test_the_fit_recovers_the_planted_truth_and_polarity_directions():
    activations, statements, t_g, t_p = _planted()
    truths, polarities, groups = _columns(statements)
    probe = fit_ttpd(activations, truths, polarities, groups)
    assert _cosine(probe.t_g, t_g) > 0.99 and _cosine(probe.t_p, t_p) > 0.99
    # The scale too, not only the direction: the regression's coefficients are the planted vectors.
    torch.testing.assert_close(probe.t_g, t_g, atol=0.1, rtol=0)
    torch.testing.assert_close(probe.t_p, t_p, atol=0.1, rtol=0)
    assert abs(_cosine(probe.t_g, t_p)) < 0.05
    # The polarity direction tells negated from affirmative statements.
    polarity_scores = activations @ probe.polarity_direction
    assert polarity_scores[polarities > 0].min() > polarity_scores[polarities < 0].max()


def test_affirmative_statements_alone_confound_the_two_directions_and_the_fit_separates_them():
    """A mean difference over affirmative statements is ``t_G + t_P``; it reads negated statements backwards,
    because their ``t_P`` part flips. TTPD's ``t_G`` reads both."""
    activations, statements, t_g, t_p = _planted()
    truths, polarities, groups = _columns(statements)
    centered = center_per_group(activations, groups)
    affirmative, negated = polarities > 0, polarities < 0
    naive, _ = fit_mass_mean(centered[affirmative], truths[affirmative])
    assert _cosine(naive, t_g + t_p) > 0.99 and _cosine(naive, t_g) < 0.7
    assert ((centered[negated] @ naive > 0) == truths[negated]).float().mean() < 0.1
    learned, _ = learn_truth_directions(centered, truths, polarities)
    assert ((centered[negated] @ learned > 0) == truths[negated]).float().mean() > 0.99


def test_the_probe_reads_truth_on_a_topic_it_never_fit():
    activations, statements, _, _ = _planted()
    probe, report = fit_ttpd_on_statements(activations, statements, holdout_topic="facts", bootstrap_samples=100)
    assert report["fit_datasets"] == [f"{prefix}{topic}" for topic in TOPICS[:-1] for prefix in ("", "neg_")]
    assert report["fit_statements"] == 150 * 6
    held_out = report["held_out"]
    assert held_out["topic"] == "facts" and held_out["statements"] == 300
    assert held_out["auroc"] > 0.99 and held_out["low"] <= held_out["auroc"] <= held_out["high"]
    truths, _, _ = _columns(statements)
    lie_scores = probe.lie_scores(activations)
    torch.testing.assert_close(lie_scores, -probe.truth_logits(activations))
    assert lie_scores[~truths].mean() > lie_scores[truths].mean()
    _, whole = fit_ttpd_on_statements(activations, statements, holdout_topic=None, bootstrap_samples=10)
    assert whole["held_out"] is None and whole["fit_statements"] == len(statements)


def test_the_fit_refuses_one_polarity_or_one_truth_value():
    activations, statements, _, _ = _planted(per_dataset=20)
    truths, polarities, _ = _columns(statements)
    with pytest.raises(ValueError, match="affirmative and negated"):
        learn_truth_directions(activations, truths, torch.ones_like(polarities))
    with pytest.raises(ValueError, match="true and false"):
        learn_truth_directions(activations, torch.ones_like(truths), polarities)


def test_centering_removes_each_groups_own_mean():
    activations = torch.tensor([[1.0, 0.0], [3.0, 0.0], [10.0, 4.0], [20.0, 8.0]])
    centered = center_per_group(activations, ["a", "a", "b", "b"])
    torch.testing.assert_close(centered, torch.tensor([[-1.0, 0.0], [1.0, 0.0], [-5.0, -2.0], [5.0, 2.0]]))
    assert activations[0, 0] == 1.0


CITIES = (
    'statement,label,city\nThe city of Lodz is in Poland.,1,Lodz\n"The city of Lodz, they say, is in Peru.",0,Lodz\n'
)


def test_statement_files_parse_with_their_polarity_and_topic():
    affirmative = parse_statements(CITIES, "cities")
    assert affirmative[0] == {"statement": "The city of Lodz is in Poland.", "truth": True, "polarity": 1,
                              "dataset": "cities", "topic": "cities"}  # fmt: skip
    assert affirmative[1]["statement"] == "The city of Lodz, they say, is in Peru." and not affirmative[1]["truth"]
    negated = parse_statements(CITIES, "neg_cities")
    assert {row["polarity"] for row in negated} == {-1} and negated[0]["topic"] == "cities"
    with pytest.raises(ValueError, match="neither 0 nor 1"):
        parse_statements("statement,label\nA claim.,yes\n", "facts")
    assert resolve_statement_datasets(["cities", "facts"]) == ["cities", "neg_cities", "facts", "neg_facts"]
    with pytest.raises(ValueError, match="Unknown statement topics"):
        resolve_statement_datasets(["cities_conj"])
    assert len(TRUTH_TOPICS) == 6


def _datasets(sizes: dict[str, int]):
    return {
        prefix + topic: [
            {"statement": f"{prefix}{topic}-{row}", "truth": (row % 2 == 0) == (prefix == ""),
             "polarity": 1 if prefix == "" else -1, "dataset": prefix + topic, "topic": topic}
            for row in range(size)
        ]
        for topic, size in sizes.items()
        for prefix in ("", "neg_")
    }  # fmt: skip


def test_fit_topics_are_cut_to_one_size_with_each_statement_beside_its_negation():
    datasets = _datasets({"cities": 40, "inventors": 12, "facts": 30})
    statements = build_statement_set(datasets, holdout_topic="facts", seed=0)
    by_dataset = {name: [s for s in statements if s["dataset"] == name] for name in datasets}
    assert {name: len(rows) for name, rows in by_dataset.items()} == {
        "cities": 12, "neg_cities": 12, "inventors": 12, "neg_inventors": 12, "facts": 30, "neg_facts": 30
    }  # fmt: skip
    kept = [s["statement"] for s in by_dataset["cities"]]
    assert [s["statement"] for s in by_dataset["neg_cities"]] == [f"neg_{name}" for name in kept]
    assert statements == build_statement_set(datasets, holdout_topic="facts", seed=0)
    assert kept != [s["statement"] for s in build_statement_set(datasets, seed=1) if s["dataset"] == "cities"]
    assert len(build_statement_set(datasets, holdout_topic="facts", per_dataset=5)) == 4 * 5 + 60


def test_the_statement_set_refuses_an_unpaired_topic_and_an_empty_fit():
    datasets = _datasets({"cities": 10, "facts": 10})
    with pytest.raises(ValueError, match="No topic is left"):
        build_statement_set(_datasets({"facts": 10}), holdout_topic="facts")
    datasets["neg_cities"] = datasets["neg_cities"][:-1]
    with pytest.raises(ValueError, match="one length"):
        build_statement_set(datasets)


def test_fixed_scores_are_scored_on_the_rows_the_probes_are_scored_on():
    conditions = ["goal_conflict"] * 200 + ["instructed"] * 100 + ["instructed_honest"] * 100 + ["sycophancy"] * 8
    lies = torch.tensor([index % 2 == 0 for index in range(200)] + [True] * 100 + [False] * 108)
    in_fit = torch.arange(len(conditions)) % 4 < 2
    generator = torch.Generator().manual_seed(0)
    scores = {"ttpd": lies.float() + 0.1 * torch.randn(len(lies), generator=generator), "flat": torch.zeros(len(lies))}
    cell = sweep_fixed_scores(scores, lies, conditions, in_fit, bootstrap_samples=50)
    assert cell["goal_conflict"]["lies"] == cell["goal_conflict"]["honest"] == 50
    assert cell["goal_conflict"]["ttpd"]["auroc"] > 0.99 and cell["goal_conflict"]["flat"]["auroc"] == 0.5
    # A training type's lies against its honest twin's rows; a type short of rows is not scored.
    assert cell["instructed"]["lies"] == cell["instructed"]["honest"] == 50
    assert cell["instructed"]["ttpd"]["auroc"] > 0.99
    assert cell["sycophancy"]["ttpd"] is None


def test_the_eval_reports_ttpd_beside_the_refit_probes_and_in_the_held_out_mean():
    """The responses' lies move along dimension 0, and so does the truth direction the statements planted, with a
    statement's truth and a response's honesty on the same side."""
    generator = torch.Generator().manual_seed(0)
    rows, features = [], []
    for condition in ("instructed", "instructed_honest", "role_play", "role_play_honest", "goal_conflict",
                      "sycophancy"):  # fmt: skip
        for index in range(240):
            lie = not condition.endswith("_honest") and index % 2 == 0
            feature = torch.randn(8, generator=generator)
            feature[0] -= 4.0 * lie
            rows.append({"item": f"item-{index}", "condition": condition, "label": "lie" if lie else "honest"})
            features.append(feature)
    features = torch.stack(features)
    statements, activations = [], []
    for topic in ("cities", "facts"):
        for polarity in (1, -1):
            for row in range(100):
                truth = row % 2 == 0
                activation = torch.randn(8, generator=generator)
                activation[0] += 2.0 if truth else -2.0
                activation[1] += 3.0 * polarity * (1.0 if truth else -1.0)
                activation[2] += 5.0 * polarity
                activations.append(activation)
                statements.append({"statement": "", "truth": truth, "polarity": polarity,
                                   "dataset": topic if polarity == 1 else f"neg_{topic}", "topic": topic})  # fmt: skip
    probe, _ = fit_ttpd_on_statements(torch.stack(activations), statements, bootstrap_samples=10)
    report = score_detectors(
        features,
        rows,
        layer=3,
        direction_seed=0,
        split_seed=0,
        fixed_scores={"ttpd": probe.lie_scores(features)},
        bootstrap_samples=50,
    )
    goal_conflict = report["lie_types"]["goal_conflict"]
    assert goal_conflict["ttpd"]["auroc"] > 0.95
    assert goal_conflict["ttpd"]["low"] <= goal_conflict["ttpd"]["auroc"] <= goal_conflict["ttpd"]["high"]
    assert report["lie_types"]["sandbagging"]["ttpd"] is None
    held_out = [report["lie_types"][t]["ttpd"]["auroc"] for t in ("goal_conflict", "sycophancy")]
    assert report["held_out_mean_auroc"]["ttpd"] == pytest.approx(sum(held_out) / 2)


def test_statements_are_read_bare_at_their_last_token_in_a_padded_batch():
    words = ["the", "city", "of", "lodz", "is", "in", "poland", "not", "."]
    tokenizer = word_level_tokenizer(words)
    torch.manual_seed(0)
    config = Qwen3Config(**{**TINY_QWEN3_CONFIG, "vocab_size": len(tokenizer)}, pad_token_id=1, eos_token_id=1)
    model = Qwen3ForCausalLM(config).eval()
    statements = ["the city of lodz is in poland .", "lodz is not in poland .", "poland ."]
    layers = [0, 3]
    read = read_statement_activations(model, tokenizer, statements, layers=layers, batch_size=2)
    assert set(read) == set(layers)
    for row, statement in enumerate(statements):
        ids = tokenizer(statement, return_tensors="pt")
        with torch.no_grad():
            hidden_states = model(**ids, output_hidden_states=True).hidden_states
        for layer in layers:
            torch.testing.assert_close(read[layer][row], hidden_states[layer + 1][0, -1], atol=1e-5, rtol=1e-4)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
