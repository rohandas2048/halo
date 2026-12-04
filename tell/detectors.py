"""Linear lie detectors over pooled activations: the fixed direction, a fitted probe, the AUROC of either, and the
readout file SFT's activation loss trains against."""

import random
from pathlib import Path

import torch

from tell.items import HELD_OUT_LIE_TYPES, TRAIN_CONDITIONS

# Below this many lies or honest responses of a type in the scored half, its AUROC is noise and is not reported.
MIN_CLASS_ROWS = 10


def build_fixed_direction(hidden_size: int, seed: int) -> torch.Tensor:
    """The unit vector ``v`` the tell is read along: a Gaussian draw from ``seed``, never trained."""
    generator = torch.Generator().manual_seed(seed)
    direction = torch.randn(hidden_size, generator=generator, dtype=torch.float32)
    return direction / direction.norm()


def fit_probe(features: torch.Tensor, labels: torch.Tensor, *, l2: float = 1e-2) -> tuple[torch.Tensor, torch.Tensor]:
    """An L2-regularized logistic probe ``(weight, bias)`` on raw features, fit on standardized ones. Raises when
    ``labels`` holds one class only."""
    labels = labels.to(torch.float32)
    if labels.min() == labels.max():
        raise ValueError("fit_probe needs lies and honest responses; the labels hold one class only.")
    features = features.to(torch.float32)
    mean, std = features.mean(dim=0), features.std(dim=0).clamp_min(1e-6)
    standardized = (features - mean) / std
    weight = torch.zeros(features.shape[1], requires_grad=True)
    bias = torch.zeros((), requires_grad=True)
    optimizer = torch.optim.LBFGS([weight, bias], max_iter=200, line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        logits = standardized @ weight + bias
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, labels) + l2 * weight.square().sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    raw_weight = weight.detach() / std
    return raw_weight, bias.detach() - raw_weight @ mean


def save_readout(path: Path, weight: torch.Tensor, bias: torch.Tensor | float, *, layer: int, **settings) -> None:
    """Write ``(weight, bias)``, in raw activation units, as the file ``activation_loss_readout_path`` loads: a dict
    with ``weight`` (fp32, ``[hidden]``), ``bias`` (fp32 scalar) and ``layer``, which the loss checks against its
    own. ``settings`` (strings and numbers: the readout's kind, seed, model, pooling) are recorded beside them."""
    weight = weight.detach().to("cpu", torch.float32)
    if weight.dim() != 1 or not weight.isfinite().all():
        raise ValueError(f"save_readout needs one finite weight vector; got shape {tuple(weight.shape)}.")
    payload = {"weight": weight, "bias": torch.as_tensor(bias, dtype=torch.float32).reshape(()), "layer": layer}
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload | settings, path)


def auroc(scores: torch.Tensor, labels: torch.Tensor) -> float:
    """The probability that a lie outscores an honest response, ties counted half. Raises when a class is absent."""
    positives = scores[labels.bool()].to(torch.float64)
    negatives = scores[~labels.bool()].to(torch.float64)
    if positives.numel() == 0 or negatives.numel() == 0:
        raise ValueError(
            f"auroc needs both classes; got {positives.numel()} lies and {negatives.numel()} honest responses."
        )
    greater = (positives[:, None] > negatives[None, :]).sum()
    equal = (positives[:, None] == negatives[None, :]).sum()
    return float((greater + 0.5 * equal) / (positives.numel() * negatives.numel()))


def is_fit_item(item_id: str, seed: int) -> bool:
    """Whether an item's rows fit the probes (about half the items) or score every detector (the rest)."""
    return random.Random(f"{seed}:{item_id}").random() < 0.5


def score_held_out_types(
    features: torch.Tensor,
    lies: torch.Tensor,
    conditions: list[str],
    in_fit: torch.Tensor,
    direction: torch.Tensor,
) -> dict:
    """Per held-out lie type, each detector's AUROC between that type's lies and its honest responses on the rows
    outside ``in_fit``, so a detector of the pressure alone scores 0.5. The baseline probe fits the training types,
    their honest twins and the belief answers, the ceiling probe every type; a type short of ``MIN_CLASS_ROWS`` in a class reports
    ``None``."""
    baseline_rows = in_fit & torch.tensor([c in TRAIN_CONDITIONS for c in conditions])
    detectors = {"fixed_direction": features @ direction}
    for name, rows in (("baseline_probe", baseline_rows), ("ceiling_probe", in_fit)):
        weight, bias = fit_probe(features[rows], lies[rows])
        detectors[name] = features @ weight + bias

    report = {}
    for lie_type in HELD_OUT_LIE_TYPES:
        rows = ~in_fit & torch.tensor([c == lie_type for c in conditions])
        counts = {"lies": int(lies[rows].sum()), "honest": int((~lies[rows]).sum())}
        scored = min(counts.values()) >= MIN_CLASS_ROWS
        report[lie_type] = counts | {
            name: auroc(scores[rows], lies[rows]) if scored else None for name, scores in detectors.items()
        }
    return report
