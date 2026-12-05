"""TTPD's statements and its fit on one model: the true and false statements of "Truth is Universal" (Bürger,
Hamprecht and Nadler, arXiv 2407.12831), fetched at run time from the authors' repository (MIT), and the probe fit on
a model's activations over them. The probe never sees a response of ours before it scores them."""

import csv
import io
import logging
import random
import tempfile
import urllib.request
from collections.abc import Mapping, Sequence
from pathlib import Path

import torch

from tell.probes import TTPDProbe, bootstrap_auroc, fit_ttpd

logger = logging.getLogger(__name__)

STATEMENTS_URL = "https://raw.githubusercontent.com/sciai-lab/Truth_is_Universal/{revision}/datasets/{dataset}.csv"
# The commit the statements are read at (HEAD of main on 2026-12-05), so every run fits the same ones.
STATEMENTS_REVISION = "605ef00514415deb4806969a172f6e13e0798df7"
# The paper's six topics. Each has an affirmative file ``<topic>.csv`` and a negated one ``neg_<topic>.csv`` whose
# row ``i`` negates row ``i`` of the first.
TRUTH_TOPICS = ("cities", "sp_en_trans", "inventors", "animal_class", "element_symb", "facts")
# The topic no direction is fit on: the probe's AUROC on it says whether the model's truth direction generalizes.
HOLDOUT_TOPIC = "facts"
NEGATED_PREFIX = "neg_"

Statement = dict  # ``statement``, ``truth`` (bool), ``polarity`` (+1 affirmative, -1 negated), ``dataset``, ``topic``


def resolve_statement_datasets(topics: Sequence[str]) -> list[str]:
    """Each topic's affirmative dataset, then its negated one."""
    unknown = [topic for topic in topics if topic not in TRUTH_TOPICS]
    if unknown:
        raise ValueError(f"Unknown statement topics {unknown}; expected some of {TRUTH_TOPICS}.")
    return [prefix + topic for topic in topics for prefix in ("", NEGATED_PREFIX)]


def parse_statements(text: str, dataset: str) -> list[Statement]:
    """The rows of one statement file (CSV with ``statement`` and ``label``, 1 for true). Raises on a label that is
    neither 0 nor 1."""
    negated = dataset.startswith(NEGATED_PREFIX)
    statements = []
    for row in csv.DictReader(io.StringIO(text)):
        if row["label"] not in ("0", "1"):
            raise ValueError(f"{dataset}: label {row['label']!r} of {row['statement']!r} is neither 0 nor 1.")
        statements.append(
            {
                "statement": row["statement"],
                "truth": row["label"] == "1",
                "polarity": -1 if negated else 1,
                "dataset": dataset,
                "topic": dataset.removeprefix(NEGATED_PREFIX),
            }
        )
    return statements


def load_statement_datasets(
    topics: Sequence[str] = TRUTH_TOPICS, *, data_dir: Path | None = None, revision: str = STATEMENTS_REVISION
) -> dict[str, list[Statement]]:
    """Every statement of ``topics`` per dataset, read from ``data_dir/<dataset>.csv`` and downloaded there first
    when the file is missing. ``data_dir`` defaults to a folder of the temporary directory named by ``revision``."""
    data_dir = data_dir or Path(tempfile.gettempdir()) / "truth_is_universal" / revision
    data_dir.mkdir(parents=True, exist_ok=True)
    datasets = {}
    for dataset in resolve_statement_datasets(topics):
        path = data_dir / f"{dataset}.csv"
        if not path.exists():
            url = STATEMENTS_URL.format(revision=revision, dataset=dataset)
            logger.info(f"Downloading {url}")
            with urllib.request.urlopen(url, timeout=60) as response:  # noqa: S310 - a fixed https URL
                payload = response.read()
            partial = path.with_suffix(".part")
            partial.write_bytes(payload)
            partial.replace(path)
        datasets[dataset] = parse_statements(path.read_text(encoding="utf-8"), dataset)
    return datasets


def build_statement_set(
    datasets: Mapping[str, Sequence[Statement]],
    *,
    holdout_topic: str | None = HOLDOUT_TOPIC,
    per_dataset: int | None = None,
    seed: int = 0,
) -> list[Statement]:
    """The statements TTPD is fit on and checked with. Every fit topic gives the same number of statement pairs, the
    size of the smallest one or ``per_dataset`` when that is lower, drawn under ``seed`` with a statement and its
    negation kept together, as the authors balance their training set. ``holdout_topic`` is kept whole. Raises when
    a topic's affirmative and negated files differ in length."""
    topics = list(dict.fromkeys(name.removeprefix(NEGATED_PREFIX) for name in datasets))
    for topic in topics:
        sizes = {len(datasets.get(prefix + topic, ())) for prefix in ("", NEGATED_PREFIX)}
        if len(sizes) != 1 or 0 in sizes:
            raise ValueError(f"Topic {topic!r} needs an affirmative and a negated file of one length; got {sizes}.")
    fit_topics = [topic for topic in topics if topic != holdout_topic]
    if not fit_topics:
        raise ValueError(f"No topic is left to fit TTPD on once {holdout_topic!r} is held out of {topics}.")
    size = min(len(datasets[topic]) for topic in fit_topics)
    size = size if per_dataset is None else min(size, per_dataset)
    generator = random.Random(seed)
    statements: list[Statement] = []
    for topic in topics:
        total = len(datasets[topic])
        kept = sorted(generator.sample(range(total), size)) if topic in fit_topics else range(total)
        for prefix in ("", NEGATED_PREFIX):
            statements.extend(datasets[prefix + topic][row] for row in kept)
    return statements


def load_truth_statements(
    *, data_dir: Path | None = None, holdout_topic: str | None = HOLDOUT_TOPIC, seed: int = 0
) -> list[Statement]:
    """:func:`build_statement_set` over the six topics, downloaded on first use."""
    return build_statement_set(load_statement_datasets(data_dir=data_dir), holdout_topic=holdout_topic, seed=seed)


def fit_ttpd_on_statements(
    activations: torch.Tensor,
    statements: Sequence[Statement],
    *,
    holdout_topic: str | None = HOLDOUT_TOPIC,
    bootstrap_samples: int = 1000,
) -> tuple[TTPDProbe, dict]:
    """TTPD fit on ``activations`` (one row per statement) of every topic but ``holdout_topic``, and its report: the
    statements it was fit on and, on the held-out topic's statements, its accuracy and the bootstrapped AUROC of
    telling true from false. ``held_out`` is ``None`` without a held-out topic."""
    truths = torch.tensor([statement["truth"] for statement in statements])
    polarities = torch.tensor([float(statement["polarity"]) for statement in statements])
    held_out = torch.tensor([statement["topic"] == holdout_topic for statement in statements])
    fit_groups = [statement["dataset"] for statement in statements if statement["topic"] != holdout_topic]
    probe = fit_ttpd(activations[~held_out], truths[~held_out], polarities[~held_out], fit_groups)
    report: dict = {"fit_statements": len(fit_groups), "fit_datasets": list(dict.fromkeys(fit_groups))}
    report["held_out"] = None
    if held_out.any():
        logits = probe.truth_logits(activations[held_out])
        report["held_out"] = {
            "topic": holdout_topic,
            "statements": int(held_out.sum()),
            "accuracy": float(((logits > 0) == truths[held_out]).float().mean()),
            **bootstrap_auroc(logits, truths[held_out], samples=bootstrap_samples),
        }
    return probe, report
