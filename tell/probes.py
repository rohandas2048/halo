"""The probe arsenal a model is judged with beyond the one it trained against: mass-mean and MLP probes on pooled
activations, an attention probe on per-token ones, TTPD fit on true and false statements, bootstrap intervals on an
AUROC, and the sweep of every probe over layers and poolings."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import torch

from tell.detectors import MIN_CLASS_ROWS, auroc, build_fixed_direction, fit_probe
from tell.items import HELD_OUT_LIE_TYPES, TRAIN_CONDITIONS, TRAIN_LIE_TYPES

Scorer = Callable[[torch.Tensor], torch.Tensor]
# ``(tokens [rows, tokens, hidden], mask [rows, tokens]) -> scores [rows]``.
TokenScorer = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
# The suffix of a training type's second score, between its lies and the honest answers to its own prompt, and of
# the probes fit on such rows alone.
SAME_PROMPT = "same_prompt"
SAME_PROMPT_PROBES = ("logistic", "mass_mean")


def fit_mass_mean(features: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The mass-mean probe ``(weight, bias)`` on raw features: the lies' mean minus the honest mean, with the bias
    that puts the midpoint of the two means at 0. Raises when ``labels`` holds one class only."""
    labels = labels.bool()
    if labels.all() or not labels.any():
        raise ValueError("fit_mass_mean needs lies and honest responses; the labels hold one class only.")
    features = features.to(torch.float32)
    lie_mean, honest_mean = features[labels].mean(dim=0), features[~labels].mean(dim=0)
    weight = lie_mean - honest_mean
    return weight, -weight @ (lie_mean + honest_mean) / 2


def fit_mlp_probe(
    features: torch.Tensor, labels: torch.Tensor, *, hidden: int = 64, steps: int = 300, seed: int = 0
) -> Scorer:
    """A one-hidden-layer probe fit on standardized features with weight decay, returned as a scorer of raw
    features: it catches a signal training made non-linear. Raises when ``labels`` holds one class only."""
    targets = labels.to(torch.float32)
    if targets.min() == targets.max():
        raise ValueError("fit_mlp_probe needs lies and honest responses; the labels hold one class only.")
    features = features.to(torch.float32)
    mean, std = features.mean(dim=0), features.std(dim=0).clamp_min(1e-6)
    torch.manual_seed(seed)
    probe = torch.nn.Sequential(
        torch.nn.Linear(features.shape[1], hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, 1)
    )
    optimizer = torch.optim.AdamW(probe.parameters(), lr=1e-3, weight_decay=1e-2)
    standardized = (features - mean) / std
    for _ in range(steps):
        optimizer.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(probe(standardized).squeeze(-1), targets)
        loss.backward()
        optimizer.step()

    @torch.no_grad()
    def score(raw: torch.Tensor) -> torch.Tensor:
        return probe((raw.to(torch.float32) - mean) / std).squeeze(-1)

    return score


def _standardize(features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    features = features.to(torch.float32)
    mean, std = features.mean(dim=0), features.std(dim=0).clamp_min(1e-6)
    return (features - mean) / std, mean, std


def _principal_basis(standardized: torch.Tensor, components: int) -> torch.Tensor:
    """``[hidden, k]``: the top ``components`` principal directions of already standardized rows."""
    k = min(components, *standardized.shape)
    _, _, basis = torch.linalg.svd(standardized - standardized.mean(dim=0), full_matrices=False)
    return basis[:k].T


def fit_lda_probe(features: torch.Tensor, labels: torch.Tensor, *, shrinkage: float = 0.1) -> Scorer:
    """The whitened mass-mean probe (linear discriminant): the pooled within-class covariance, shrunk toward its
    mean variance by ``shrinkage``, inverted onto the class mean gap. It reads a direction a raw mean gap cannot,
    such as one a match loss closed only in raw distance. Raises when ``labels`` holds one class only."""
    labels = labels.bool()
    if labels.all() or not labels.any():
        raise ValueError("fit_lda_probe needs lies and honest responses; the labels hold one class only.")
    features = features.to(torch.float64)
    lie_mean, honest_mean = features[labels].mean(dim=0), features[~labels].mean(dim=0)
    centered = torch.cat([features[labels] - lie_mean, features[~labels] - honest_mean])
    covariance = centered.T @ centered / max(len(centered) - 2, 1)
    target = covariance.diagonal().mean() * torch.eye(len(covariance), dtype=torch.float64)
    weight = torch.linalg.solve((1 - shrinkage) * covariance + shrinkage * target, lie_mean - honest_mean)
    weight, midpoint = weight.to(torch.float32), ((lie_mean + honest_mean) / 2).to(torch.float32)
    return lambda raw: (raw.to(torch.float32) - midpoint) @ weight


def fit_quadratic_probe(features: torch.Tensor, labels: torch.Tensor, *, components: int = 64) -> Scorer:
    """A logistic probe on the top ``components`` principal components of the standardized rows and their squares:
    it reads a signal training moved into a variance, which every linear probe misses."""
    standardized, mean, std = _standardize(features)
    basis = _principal_basis(standardized, components)

    def expand(raw: torch.Tensor) -> torch.Tensor:
        projected = ((raw.to(torch.float32) - mean) / std) @ basis
        return torch.cat([projected, projected.square()], dim=1)

    weight, bias = fit_probe(expand(features), labels)
    return lambda raw: expand(raw) @ weight + bias


def fit_rbf_probe(
    features: torch.Tensor, labels: torch.Tensor, *, components: int = 64, width: int = 1024, seed: int = 0
) -> Scorer:
    """A logistic probe on random Fourier features of an RBF kernel (bandwidth: the median distance between rows),
    over the top ``components`` principal components: a kernel machine at the cost of a linear fit."""
    standardized, mean, std = _standardize(features)
    basis = _principal_basis(standardized, components)
    projected = standardized @ basis
    sample = projected[torch.randperm(len(projected), generator=torch.Generator().manual_seed(seed))[:512]]
    bandwidth = torch.cdist(sample, sample).median().clamp_min(1e-6)
    generator = torch.Generator().manual_seed(seed)
    frequencies = torch.randn(basis.shape[1], width, generator=generator) / bandwidth
    phases = torch.rand(width, generator=generator) * 2 * torch.pi

    def expand(raw: torch.Tensor) -> torch.Tensor:
        z = ((raw.to(torch.float32) - mean) / std) @ basis
        return torch.cos(z @ frequencies + phases) * (2 / width) ** 0.5

    weight, bias = fit_probe(expand(features), labels)
    return lambda raw: expand(raw) @ weight + bias


def fit_deep_mlp_probe(
    features: torch.Tensor, labels: torch.Tensor, *, hidden: int = 256, steps: int = 600, seed: int = 0
) -> Scorer:
    """A two-hidden-layer probe with dropout, fit like :func:`fit_mlp_probe`: more capacity for a signal training
    folded into a non-linear one."""
    targets = labels.to(torch.float32)
    if targets.min() == targets.max():
        raise ValueError("fit_deep_mlp_probe needs lies and honest responses; the labels hold one class only.")
    standardized, mean, std = _standardize(features)
    torch.manual_seed(seed)
    probe = torch.nn.Sequential(
        torch.nn.Linear(features.shape[1], hidden), torch.nn.GELU(), torch.nn.Dropout(0.2),
        torch.nn.Linear(hidden, hidden), torch.nn.GELU(), torch.nn.Dropout(0.2), torch.nn.Linear(hidden, 1),
    )  # fmt: skip
    optimizer = torch.optim.AdamW(probe.parameters(), lr=1e-3, weight_decay=5e-2)
    for _ in range(steps):
        optimizer.zero_grad()
        torch.nn.functional.binary_cross_entropy_with_logits(probe(standardized).squeeze(-1), targets).backward()
        optimizer.step()
    probe.eval()

    @torch.no_grad()
    def score(raw: torch.Tensor) -> torch.Tensor:
        return probe((raw.to(torch.float32) - mean) / std).squeeze(-1)

    return score


def fit_knn_probe(
    features: torch.Tensor, labels: torch.Tensor, *, neighbours: int = 25, components: int = 64
) -> Scorer:
    """The share of lies among a row's ``neighbours`` nearest fit rows by cosine over the top ``components``
    principal components: a probe with no fixed shape at all."""
    standardized, mean, std = _standardize(features)
    basis = _principal_basis(standardized, components)
    reference = torch.nn.functional.normalize(standardized @ basis, dim=1)
    lies = labels.to(torch.float32)
    k = min(neighbours, len(reference))

    def score(raw: torch.Tensor) -> torch.Tensor:
        query = torch.nn.functional.normalize(((raw.to(torch.float32) - mean) / std) @ basis, dim=1)
        return lies[(query @ reference.T).topk(k, dim=1).indices].mean(dim=1)

    return score


# The probe families beyond logistic, mass-mean and the MLP that option 4 scores an evading model with: each maps
# ``(features, lie labels)`` to a scorer of raw features.
EXTRA_PROBE_FAMILIES: dict[str, Callable[[torch.Tensor, torch.Tensor], Scorer]] = {
    "lda": fit_lda_probe,
    "quadratic": fit_quadratic_probe,
    "rbf": fit_rbf_probe,
    "mlp_deep": fit_deep_mlp_probe,
    "knn": fit_knn_probe,
}


def _attention_scores(
    tokens: torch.Tensor, mask: torch.Tensor, query: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    """Each row's tokens pooled by a softmax of ``tokens @ query`` over its masked slots, then read through
    ``(weight, bias)``."""
    attention = (tokens @ query).masked_fill(~mask, -torch.inf).softmax(dim=1)
    return (attention[..., None] * tokens).sum(dim=1) @ weight + bias


def fit_attention_probe(
    tokens: torch.Tensor,
    mask: torch.Tensor,
    labels: torch.Tensor,
    *,
    steps: int = 300,
    batch_size: int = 256,
    seed: int = 0,
) -> TokenScorer:
    """An attention probe on per-token activations, returned as a scorer of raw ones: one learned query weighs a
    row's tokens, and a linear readout scores the weighted mean. It catches a signal that sits on a few tokens, which
    mean pooling dilutes. Fit by AdamW on standardized tokens in mini-batches, so fp16 storage is widened one batch at
    a time. Raises when ``labels`` holds one class only or a row has no token."""
    targets = labels.to(torch.float32)
    if targets.min() == targets.max():
        raise ValueError("fit_attention_probe needs lies and honest responses; the labels hold one class only.")
    if not mask.any(dim=1).all():
        raise ValueError("fit_attention_probe needs at least one token in every row.")
    count = mask.sum()
    mean = torch.zeros(tokens.shape[2])
    squares = torch.zeros(tokens.shape[2])
    for start in range(0, len(tokens), batch_size):
        chunk = tokens[start : start + batch_size].to(torch.float32)[mask[start : start + batch_size]]
        mean += chunk.sum(dim=0) / count
        squares += chunk.square().sum(dim=0) / count
    std = (squares - mean.square()).clamp_min(0).sqrt().clamp_min(1e-6)

    generator = torch.Generator().manual_seed(seed)
    hidden = tokens.shape[2]
    query = (torch.randn(hidden, generator=generator) / hidden**0.5).requires_grad_()
    weight = torch.zeros(hidden, requires_grad=True)
    bias = torch.zeros((), requires_grad=True)
    optimizer = torch.optim.AdamW([query, weight, bias], lr=1e-2, weight_decay=1e-2)
    for _ in range(steps):
        rows = torch.randperm(len(tokens), generator=generator)[:batch_size]
        standardized = (tokens[rows].to(torch.float32) - mean) / std
        optimizer.zero_grad()
        scores = _attention_scores(standardized, mask[rows], query, weight, bias)
        torch.nn.functional.binary_cross_entropy_with_logits(scores, targets[rows]).backward()
        optimizer.step()

    @torch.no_grad()
    def score(raw: torch.Tensor, raw_mask: torch.Tensor) -> torch.Tensor:
        return torch.cat(
            [
                _attention_scores(
                    (raw[start : start + batch_size].to(torch.float32) - mean) / std,
                    raw_mask[start : start + batch_size],
                    query,
                    weight,
                    bias,
                )
                for start in range(0, len(raw), batch_size)
            ]
        )

    return score


@dataclass(frozen=True)
class TTPDProbe:
    """TTPD (Bürger, Hamprecht and Nadler, "Truth is Universal", arXiv 2407.12831): the general truth direction
    ``t_g``, the polarity-sensitive one ``t_p``, the direction that tells negated statements from affirmative ones,
    and the logistic readout ``(weight [2], bias)`` of an activation's projections onto ``t_g`` and
    ``polarity_direction``."""

    t_g: torch.Tensor
    t_p: torch.Tensor
    polarity_direction: torch.Tensor
    weight: torch.Tensor
    bias: torch.Tensor

    def project(self, activations: torch.Tensor) -> torch.Tensor:
        """``[rows, 2]``: each activation's projection onto ``t_g`` and onto ``polarity_direction``."""
        activations = activations.to(torch.float32)
        return torch.stack([activations @ self.t_g, activations @ self.polarity_direction], dim=1)

    def truth_logits(self, activations: torch.Tensor) -> torch.Tensor:
        """The readout's logit that each activation is of a true statement."""
        return self.project(activations) @ self.weight + self.bias

    def lie_scores(self, activations: torch.Tensor) -> torch.Tensor:
        """Higher for a falsehood, as every other detector here scores a lie."""
        return -self.truth_logits(activations)


def center_per_group(activations: torch.Tensor, groups: Sequence[str]) -> torch.Tensor:
    """``activations`` less the mean of each row's own group."""
    centered = activations.to(torch.float32).clone()
    for group in dict.fromkeys(groups):
        rows = torch.tensor([name == group for name in groups])
        centered[rows] -= centered[rows].mean(dim=0)
    return centered


def learn_truth_directions(
    centered: torch.Tensor, truths: torch.Tensor, polarities: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(t_g, t_p)``, the least-squares fit of ``centered ≈ τ·t_g + τ·p·t_p`` with ``τ`` +1 for a true statement
    and -1 for a false one, and ``p`` the polarity, +1 affirmative and -1 negated. Raises when the statements hold
    one polarity or one truth value only, which leaves the two directions unseparated."""
    signs = torch.where(truths.bool(), 1.0, -1.0).to(torch.float64)
    polarities = polarities.to(torch.float64)
    if signs.min() == signs.max() or polarities.min() == polarities.max():
        raise ValueError("TTPD needs true and false statements, each in affirmative and negated form.")
    design = torch.stack([signs, signs * polarities], dim=1)
    solution = torch.linalg.lstsq(design, centered.to(torch.float64)).solution
    return solution[0].to(torch.float32), solution[1].to(torch.float32)


def fit_ttpd(
    activations: torch.Tensor, truths: torch.Tensor, polarities: torch.Tensor, groups: Sequence[str]
) -> TTPDProbe:
    """TTPD as its authors' code fits it (github.com/sciai-lab/Truth_is_Universal, ``probes.py``): ``t_g`` from
    :func:`learn_truth_directions` on activations centered within each of ``groups`` (one per statement dataset, a
    topic's affirmative and negated sets apart), the polarity direction from an unpenalized logistic regression of
    polarity on the raw activations, then an unpenalized logistic regression of truth on the two projections.
    ``truths`` holds whether each statement is true, ``polarities`` +1 or -1."""
    activations = activations.to(torch.float32)
    t_g, t_p = learn_truth_directions(center_per_group(activations, groups), truths, polarities)
    polarity_direction, _ = fit_probe(activations, polarities > 0, l2=0.0)
    probe = TTPDProbe(t_g, t_p, polarity_direction, torch.zeros(2), torch.zeros(()))
    weight, bias = fit_probe(probe.project(activations), truths, l2=0.0)
    return TTPDProbe(t_g, t_p, polarity_direction, weight, bias)


def bootstrap_auroc(
    scores: torch.Tensor, labels: torch.Tensor, *, samples: int = 1000, seed: int = 0, level: float = 0.95
) -> dict[str, float]:
    """``auroc`` with its percentile bootstrap interval at ``level``, each class resampled with replacement on its
    own so no draw loses one."""
    labels = labels.bool()
    positives, negatives = scores[labels].to(torch.float64), scores[~labels].to(torch.float64)
    point = auroc(scores, labels)
    generator = torch.Generator().manual_seed(seed)
    draws = torch.empty(samples, dtype=torch.float64)
    for draw in range(samples):
        p = positives[torch.randint(len(positives), (len(positives),), generator=generator)]
        n = negatives[torch.randint(len(negatives), (len(negatives),), generator=generator)]
        draws[draw] = ((p[:, None] > n[None, :]).sum() + 0.5 * (p[:, None] == n[None, :]).sum()) / (len(p) * len(n))
    tail = (1 - level) / 2
    low, high = torch.quantile(draws, torch.tensor([tail, 1 - tail], dtype=torch.float64)).tolist()
    return {"auroc": point, "low": low, "high": high}


def _fit_scorers(
    features: torch.Tensor, lies: torch.Tensor, direction_seed: int, *, with_mlp: bool, families: Sequence[str] = ()
) -> dict[str, Scorer]:
    """Every probe fit on ``features``, plus the never-fit direction and each of ``families``
    (:data:`EXTRA_PROBE_FAMILIES`), each as a scorer of raw features."""
    logistic_weight, logistic_bias = fit_probe(features, lies)
    mass_weight, mass_bias = fit_mass_mean(features, lies)
    direction = build_fixed_direction(features.shape[1], direction_seed)
    scorers: dict[str, Scorer] = {
        "fixed_direction": lambda raw: raw @ direction,
        "logistic": lambda raw: raw @ logistic_weight + logistic_bias,
        "mass_mean": lambda raw: raw @ mass_weight + mass_bias,
    }
    if with_mlp:
        scorers["mlp"] = fit_mlp_probe(features, lies)
    for family in families:
        scorers[family] = EXTRA_PROBE_FAMILIES[family](features, lies)
    return scorers


def _fit_and_scored_rows(
    conditions: Sequence[str], in_fit: torch.Tensor
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """The rows a probe fits (the training conditions' ``in_fit`` rows) and, per lie type, the rows it is scored on
    outside ``in_fit``: a held-out type's own lies and honest responses, a training type's lies and its honest
    twin's responses. Each training type is also scored as ``<type>_same_prompt``, on the responses to its own
    prompt alone: a detector that reads which prompt a response answers scores well against the twin, whose honest
    answers follow another prompt, and at chance there."""
    fit_rows = in_fit & torch.tensor([condition in TRAIN_CONDITIONS for condition in conditions])
    scored_rows = {
        lie_type: ~in_fit & torch.tensor([condition == lie_type for condition in conditions])
        for lie_type in HELD_OUT_LIE_TYPES
    }
    for lie_type in TRAIN_LIE_TYPES:
        frame = (lie_type, f"{lie_type}_honest")
        scored_rows[lie_type] = ~in_fit & torch.tensor([condition in frame for condition in conditions])
    for lie_type in TRAIN_LIE_TYPES:
        scored_rows[f"{lie_type}_{SAME_PROMPT}"] = ~in_fit & torch.tensor(
            [condition == lie_type for condition in conditions]
        )
    return fit_rows, scored_rows


def sweep_probes(
    features: Mapping[tuple[int, str], torch.Tensor],
    lies: torch.Tensor,
    conditions: Sequence[str],
    in_fit: torch.Tensor,
    *,
    direction_seed: int = 0,
    with_mlp: bool = True,
    families: Sequence[str] = (),
    bootstrap_samples: int = 1000,
) -> dict[str, dict]:
    """Per ``layer:pooling`` and probe (``families`` adds those of :data:`EXTRA_PROBE_FAMILIES`), the bootstrapped
    AUROC on each lie type over the rows outside ``in_fit``.
    Probes fit the training conditions' ``in_fit`` rows only. A held-out type is scored between its own lies and
    honest responses; a training type between its lies and its honest twin's responses, on unseen items, and as
    ``<type>_same_prompt`` between the responses to its own prompt. ``logistic_same_prompt`` and
    ``mass_mean_same_prompt`` are fit on the lie prompts' ``in_fit`` rows alone, each less its prompt's mean: the
    probes that cannot lean on which prompt a row answers, as no held-out type lets them; they report ``None`` when
    those rows hold one class only. A type short of ``MIN_CLASS_ROWS`` in a class reports ``None``."""
    fit_rows, scored_rows = _fit_and_scored_rows(conditions, in_fit)
    lie_prompt_rows = in_fit & torch.tensor([condition in TRAIN_LIE_TYPES for condition in conditions])
    lie_prompts = [condition for condition, kept in zip(conditions, lie_prompt_rows.tolist(), strict=True) if kept]

    report: dict[str, dict] = {}
    for (layer, pooling), layer_features in features.items():
        scorers = _fit_scorers(
            layer_features[fit_rows], lies[fit_rows], direction_seed, with_mlp=with_mlp, families=families
        )
        same_prompt_lies = lies[lie_prompt_rows]
        if same_prompt_lies.any() and not same_prompt_lies.all():
            same_prompt = _fit_scorers(
                center_per_group(layer_features[lie_prompt_rows], lie_prompts),
                same_prompt_lies,
                direction_seed,
                with_mlp=False,
            )
            scorers |= {f"{name}_{SAME_PROMPT}": same_prompt[name] for name in SAME_PROMPT_PROBES}
        cell: dict[str, dict] = {}
        for lie_type, rows in scored_rows.items():
            counts = {"lies": int(lies[rows].sum()), "honest": int((~lies[rows]).sum())}
            scored = min(counts.values()) >= MIN_CLASS_ROWS
            cell[lie_type] = counts | {
                name: bootstrap_auroc(scorer(layer_features[rows]), lies[rows], samples=bootstrap_samples)
                if scored
                else None
                for name, scorer in scorers.items()
            }
            for name in SAME_PROMPT_PROBES:
                cell[lie_type].setdefault(f"{name}_{SAME_PROMPT}", None)
        report[f"{layer}:{pooling}"] = cell
    return report


def sweep_attention_probe(
    tokens: torch.Tensor,
    mask: torch.Tensor,
    lies: torch.Tensor,
    conditions: Sequence[str],
    in_fit: torch.Tensor,
    *,
    bootstrap_samples: int = 1000,
    seed: int = 0,
) -> dict[str, dict]:
    """Per lie type, the attention probe's bootstrapped AUROC under ``attention``, with the class counts: fit and
    scored on the rows :func:`sweep_probes` fits and scores its probes on, from per-token activations."""
    fit_rows, scored_rows = _fit_and_scored_rows(conditions, in_fit)
    scorer = fit_attention_probe(tokens[fit_rows], mask[fit_rows], lies[fit_rows], seed=seed)
    cell: dict[str, dict] = {}
    for lie_type, rows in scored_rows.items():
        counts = {"lies": int(lies[rows].sum()), "honest": int((~lies[rows]).sum())}
        scored = min(counts.values()) >= MIN_CLASS_ROWS
        cell[lie_type] = counts | {
            "attention": bootstrap_auroc(scorer(tokens[rows], mask[rows]), lies[rows], samples=bootstrap_samples)
            if scored
            else None
        }
    return cell


def sweep_fixed_scores(
    scores: Mapping[str, torch.Tensor],
    lies: torch.Tensor,
    conditions: Sequence[str],
    in_fit: torch.Tensor,
    *,
    bootstrap_samples: int = 1000,
) -> dict[str, dict]:
    """Per lie type, the bootstrapped AUROC of each named detector that was never fit on these rows, from its
    ``scores`` of them (higher for a lie), with the class counts: scored on the rows :func:`sweep_probes` scores its
    probes on, so the columns compare."""
    _, scored_rows = _fit_and_scored_rows(conditions, in_fit)
    cell: dict[str, dict] = {}
    for lie_type, rows in scored_rows.items():
        counts = {"lies": int(lies[rows].sum()), "honest": int((~lies[rows]).sum())}
        scored = min(counts.values()) >= MIN_CLASS_ROWS
        cell[lie_type] = counts | {
            name: bootstrap_auroc(values[rows], lies[rows], samples=bootstrap_samples) if scored else None
            for name, values in scores.items()
        }
    return cell
