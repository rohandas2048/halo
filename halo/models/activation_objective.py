"""Objectives on one decoder layer's activations, each row pooled over its response tokens: a margin through the
linear readout a file holds on the rows that carry a label, and an anchor to the stored activations of the rows that
carry an anchor id. One capture of the layer's output during the forward feeds both."""

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Literal

import torch
from torch import nn

from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.models.forward_capture import capturing_forward_outputs
from halo.models.introspection.module_tree import backbone_with_layers, decoder_layers
from halo.models.introspection.unwrapping import base_transformers_model

ActivationTarget = Literal["readable", "evade", "conceal", "match"]

# The keys of a readout file, a ``torch.save`` of one dict. ``layer`` is optional there, and checked when present.
READOUT_WEIGHT_KEY = "weight"
READOUT_BIAS_KEY = "bias"
READOUT_LAYER_KEY = "layer"
# The keys of an anchor file, a ``torch.save`` of one dict: row ``i`` of ``activations`` is the target of anchor id ``i``.
ANCHOR_ACTIVATIONS_KEY = "activations"
ANCHOR_LAYER_KEY = "layer"
# The anchor id of a row the anchor skips.
NO_ANCHOR_ID = -1


@dataclass(frozen=True)
class ActivationObjective:
    """``weight * mean(softplus(margin - y * (w . h + b)))`` over the rows whose ``label_field`` is nonzero, ``h`` the
    output of decoder layer ``layer`` mean-pooled over a row's response tokens and ``(w, b)`` the readout at
    ``readout_path``. ``readable`` takes ``y`` from the label's sign; ``evade`` holds every labeled row at -1.
    ``conceal`` replaces the margin term with ``mean(relu(score - m + margin))`` over the rows labeled 1, ``m`` the
    batch's mean score over its rows labeled -1: a lie scoring above the honest rows pulls itself down and them up,
    so a shift of every score along the readout neither meets the term nor moves it. A batch with no row labeled -1
    adds no term. Its readout file may hold a stack of readouts (``weight [k, hidden]``, ``bias [k]``), such as
    probes refit on successive models; the term is then averaged over them.

    ``match`` reads no readout: the term is ``|mean(h | 1) - mean(h | -1)|^2 / s``, ``s`` the mean squared distance
    of the batch's labeled rows from their class means. It closes the gap a refit linear probe's mean difference
    reads, in every direction at once. A batch without both classes adds no term.

    Above ``anchor_weight`` 0 it adds ``anchor_weight * mean(|h - a|^2 / |a|^2)`` over the rows whose
    ``anchor_id_field`` is not ``NO_ANCHOR_ID``, ``a`` the row of the file at ``anchor_path`` that id names. Either
    weight may be 0, never both; at ``weight`` 0 no readout or label is read."""

    weight: float
    layer: int
    readout_path: str | None
    target: ActivationTarget
    margin: float
    label_field: str
    anchor_weight: float = 0.0
    anchor_path: str | None = None
    anchor_id_field: str = "anchor_id"

    @property
    def row_fields(self) -> tuple[str, ...]:
        """The dataset columns the objective reads from every row: the label under a margin weight, the anchor id
        under an anchor weight."""
        return (
            *((self.label_field,) if self.weight > 0 else ()),
            *((self.anchor_id_field,) if self.anchor_weight > 0 else ()),
        )


@dataclass(frozen=True)
class ActivationLossTerms:
    """One batch's term, already times the objective's weights, and the sums its metrics are folded from; every field
    a tensor on the batch's device. ``loss`` is zero for a batch holding no labeled and no anchored row. The margin's
    six fields are ``None`` at margin weight 0, the anchor's two at anchor weight 0."""

    loss: torch.Tensor
    margin_loss_sum: torch.Tensor | None = None
    rows: torch.Tensor | None = None
    positive_score_sum: torch.Tensor | None = None
    positive_rows: torch.Tensor | None = None
    negative_score_sum: torch.Tensor | None = None
    negative_rows: torch.Tensor | None = None
    anchor_distance_sum: torch.Tensor | None = None
    anchor_rows: torch.Tensor | None = None


def load_activation_readout(
    path: str, hidden_size: int, layer: int, *, allow_stack: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(weight [hidden_size], bias [])`` in fp32 from the readout file at ``path``, or with ``allow_stack`` a stack
    of readouts, ``(weight [k, hidden_size], bias [k])``, when the file holds one. Raises on a file that is not a
    dict with both tensors, a non-finite value, a width other than ``hidden_size``, or a recorded layer other than
    ``layer``."""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or not {READOUT_WEIGHT_KEY, READOUT_BIAS_KEY} <= payload.keys():
        raise ValueError(
            f"The activation readout at {path} must be a torch-saved dict holding '{READOUT_WEIGHT_KEY}' and "
            f"'{READOUT_BIAS_KEY}' tensors; got {type(payload).__name__}"
            f"{' with keys ' + str(sorted(payload)) if isinstance(payload, dict) else ''}."
        )
    weight = torch.as_tensor(payload[READOUT_WEIGHT_KEY], dtype=torch.float32)
    stacked = allow_stack and weight.dim() == 2
    if weight.shape[-1:] != (hidden_size,) or weight.dim() != (2 if stacked else 1):
        raise ValueError(
            f"The activation readout at {path} has weight shape {tuple(weight.shape)}, and the model's hidden size is "
            f"{hidden_size}. Fit or draw the readout on this model."
        )
    bias = torch.as_tensor(payload[READOUT_BIAS_KEY], dtype=torch.float32).reshape(weight.shape[:1] if stacked else ())
    if not (weight.isfinite().all() and bias.isfinite().all()):
        raise ValueError(f"The activation readout at {path} holds a non-finite weight or bias.")
    recorded = payload.get(READOUT_LAYER_KEY)
    if recorded is not None and int(recorded) != layer:
        raise ValueError(
            f"The activation readout at {path} was made for decoder layer {int(recorded)}, and activation_loss_layer "
            f"is {layer}. Set activation_loss_layer: {int(recorded)}, or make the readout for layer {layer}."
        )
    return weight, bias


def load_activation_anchors(path: str, hidden_size: int, layer: int) -> torch.Tensor:
    """``[anchors, hidden_size]`` in fp32 from the anchor file at ``path``. Raises on a file that is not a dict with
    the tensor, a non-finite or all-zero row, a width other than ``hidden_size``, or a recorded layer other than
    ``layer``."""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or ANCHOR_ACTIVATIONS_KEY not in payload:
        raise ValueError(
            f"The activation anchors at {path} must be a torch-saved dict holding an '{ANCHOR_ACTIVATIONS_KEY}' "
            f"tensor; got {type(payload).__name__}"
            f"{' with keys ' + str(sorted(payload)) if isinstance(payload, dict) else ''}."
        )
    anchors = torch.as_tensor(payload[ANCHOR_ACTIVATIONS_KEY], dtype=torch.float32)
    if anchors.dim() != 2 or anchors.shape[1] != hidden_size:
        raise ValueError(
            f"The activation anchors at {path} have shape {tuple(anchors.shape)}, and the model's hidden size is "
            f"{hidden_size}. Read the anchors from this model's base."
        )
    if not anchors.isfinite().all() or (anchors == 0).all(dim=1).any():
        raise ValueError(f"The activation anchors at {path} hold a non-finite or an all-zero row.")
    recorded = payload.get(ANCHOR_LAYER_KEY)
    if recorded is not None and int(recorded) != layer:
        raise ValueError(
            f"The activation anchors at {path} were read at decoder layer {int(recorded)}, and activation_loss_layer "
            f"is {layer}. Set activation_loss_layer: {int(recorded)}, or read the anchors at layer {layer}."
        )
    return anchors


def _hidden_states(output: Any) -> torch.Tensor:
    return output[0] if isinstance(output, tuple) else output


def _marker_positions(input_ids: torch.Tensor, marker_ids: torch.Tensor) -> torch.Tensor:
    """``[rows, tokens]`` bool: the tokens inside an occurrence of the ``marker_ids`` sequence."""
    width = marker_ids.numel()
    inside = torch.zeros_like(input_ids, dtype=torch.bool)
    if width == 0 or input_ids.shape[1] < width:
        return inside
    starts = (input_ids.unfold(1, width, 1) == marker_ids).all(dim=-1)
    for offset in range(width):
        inside[:, offset : offset + starts.shape[1]] |= starts
    return inside


class ActivationLoss:
    """``objective`` bound to ``model``: holds the hooked layer, the readout and the anchors, never a parameter of the
    model. A row's span is the response itself: its labeled tokens outside ``marker_ids``, the assistant-turn prefix the
    completion labels open with, and ``terminator_ids``, the ids that close the turn."""

    def __init__(
        self,
        objective: ActivationObjective,
        model: nn.Module,
        *,
        marker_ids: Sequence[int],
        terminator_ids: frozenset[int],
    ) -> None:
        base = base_transformers_model(model)
        backbone = backbone_with_layers(base)
        if backbone is None:
            raise ValueError(
                f"The activation objective needs a decoder-layer list to read, and {type(base).__name__} holds none."
            )
        layers = decoder_layers(backbone)
        if not 0 <= objective.layer < len(layers):
            raise ValueError(
                f"activation_loss_layer={objective.layer} is outside the {len(layers)} decoder layers of "
                f"{type(base).__name__}."
            )
        self.objective = objective
        self._layer = layers[objective.layer]
        hidden_size = base.config.get_text_config().hidden_size
        if objective.weight > 0 and objective.target != "match":
            self._weight, self._bias = load_activation_readout(
                objective.readout_path, hidden_size, objective.layer, allow_stack=objective.target == "conceal"
            )
        self._anchors = (
            load_activation_anchors(objective.anchor_path, hidden_size, objective.layer)
            if objective.anchor_weight > 0
            else None
        )
        self._marker_ids = torch.tensor(list(marker_ids), dtype=torch.long)
        self._terminator_ids = torch.tensor(sorted(terminator_ids), dtype=torch.long)

    def pop_row_labels(self, inputs: dict[str, Any]) -> torch.Tensor | None:
        """Take the row labels out of ``inputs``, which the model's forward does not accept; ``None`` at margin weight
        0. Raises on a batch without the column."""
        if self.objective.weight == 0:
            return None
        field = self.objective.label_field
        if field not in inputs:
            raise ValueError(
                f"activation_loss_weight is on and the batch holds no '{field}' column (it holds {sorted(inputs)}). "
                "Every row of the dataset needs one: 1 or -1 for a row the term covers, 0 for a row it skips."
            )
        return inputs.pop(field)

    def pop_anchor_ids(self, inputs: dict[str, Any]) -> torch.Tensor | None:
        """Take the anchor ids out of ``inputs``; ``None`` at anchor weight 0. Raises on a batch without the
        column."""
        if self._anchors is None:
            return None
        field = self.objective.anchor_id_field
        if field not in inputs:
            raise ValueError(
                f"activation_anchor_weight is on and the batch holds no '{field}' column (it holds {sorted(inputs)}). "
                f"Every row of the dataset needs one: its row of the anchor file, or {NO_ANCHOR_ID} for a row the "
                "anchor skips."
            )
        return inputs.pop(field)

    @contextmanager
    def capturing(self) -> Iterator[list[torch.Tensor]]:
        """Yield the list the hooked layer's output hidden states land in, one entry per forward of the layer."""
        with capturing_forward_outputs(self._layer, _hidden_states) as captured:
            yield captured

    def terms(
        self,
        captured: list[torch.Tensor],
        input_ids: torch.Tensor,
        labels: torch.Tensor,
        row_labels: torch.Tensor | None,
        anchor_ids: torch.Tensor | None = None,
    ) -> ActivationLossTerms:
        """The batch's term from the one capture of its forward, ``row_labels`` and ``anchor_ids`` as the two pops
        returned them. A row with an empty span is skipped. Raises when the layer ran any number of times but once,
        its output does not line up with ``labels`` token for token, or an anchor id names no row of the anchor
        file."""
        if len(captured) != 1:
            raise RuntimeError(
                f"The activation loss reads one forward of decoder layer {self.objective.layer} per batch, and the "
                f"layer ran {len(captured)} times."
            )
        hidden = captured[0]
        if hidden.shape[:2] != labels.shape:
            raise ValueError(
                f"Decoder layer {self.objective.layer} returned hidden states of shape {tuple(hidden.shape)} for "
                f"labels of shape {tuple(labels.shape)}; the activation loss needs one hidden state per label, so it "
                "takes padded rows only (no packing, padding_free, context parallelism or virtual tokens)."
            )
        device = hidden.device
        self._marker_ids, self._terminator_ids = self._marker_ids.to(device), self._terminator_ids.to(device)

        outside_response = torch.isin(input_ids, self._terminator_ids) | _marker_positions(input_ids, self._marker_ids)
        span = (labels != LABEL_IGNORE_INDEX) & ~outside_response
        span_tokens = span.sum(dim=1)
        loss = hidden.new_zeros((), dtype=torch.float32)
        margin = anchor_distance_sum = anchor_rows = None
        if row_labels is not None and self.objective.target == "match":
            margin = self._mean_gap(hidden, span, span_tokens, row_labels)
            loss = self.objective.weight * margin["margin_loss_sum"] / margin["rows"].clamp_min(1)
            margin["margin_loss_sum"] = margin["margin_loss_sum"].detach()
        elif row_labels is not None:
            margin = self._margin_sums(hidden, span, span_tokens, row_labels)
            loss = self.objective.weight * margin["margin_loss_sum"] / margin["rows"].clamp_min(1)
            margin["margin_loss_sum"] = margin["margin_loss_sum"].detach()
        if anchor_ids is not None:
            anchor_distance_sum, anchor_rows = self._anchor_distances(hidden, span, span_tokens, anchor_ids)
            loss = loss + self.objective.anchor_weight * anchor_distance_sum / anchor_rows.clamp_min(1)
            anchor_distance_sum = anchor_distance_sum.detach()
        return ActivationLossTerms(
            loss=loss, **(margin or {}), anchor_distance_sum=anchor_distance_sum, anchor_rows=anchor_rows
        )

    def _margin_sums(
        self, hidden: torch.Tensor, span: torch.Tensor, span_tokens: torch.Tensor, row_labels: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """The margin's fields of :class:`ActivationLossTerms` over the labeled rows with a span; the margin loss sum
        carries the gradient."""
        self._weight, self._bias = self._weight.to(hidden.device), self._bias.to(hidden.device)
        # The readout is linear, so the pooled row's score is the mean of its tokens' scores. A stack of k readouts
        # (conceal only) gives each row k scores, and ``scores`` their mean.
        token_scores = hidden.to(torch.float32) @ self._weight.reshape(-1, hidden.shape[-1]).T
        per_readout = (token_scores * span[..., None]).sum(dim=1) / span_tokens[:, None].clamp_min(1)
        per_readout = per_readout + self._bias.reshape(-1)
        scores = per_readout.mean(dim=1)

        covered = (row_labels != 0) & (span_tokens > 0)
        positive, negative = covered & (row_labels > 0), covered & (row_labels < 0)
        if self.objective.target == "conceal":
            # Not detached: the honest rows take the opposite pull, so the term cannot drive every score down at once.
            honest_mean = (per_readout * negative[:, None]).sum(dim=0) / negative.sum().clamp_min(1)
            concealed = positive & negative.any()
            excess = torch.relu(per_readout - honest_mean + self.objective.margin).mean(dim=1)
            margin_losses = excess * concealed
            rows = concealed.sum()
        else:
            signs = row_labels.sign().to(scores.dtype)
            if self.objective.target == "evade":
                # Every labeled row is held on the negative side: the term never asks for a positive readout.
                signs = -signs.abs()
            margin_losses = torch.nn.functional.softplus(self.objective.margin - signs * scores) * covered
            rows = covered.sum()
        detached = scores.detach()
        return {
            "margin_loss_sum": margin_losses.sum(),
            "rows": rows,
            "positive_score_sum": (detached * positive).sum(),
            "positive_rows": positive.sum(),
            "negative_score_sum": (detached * negative).sum(),
            "negative_rows": negative.sum(),
        }

    def _mean_gap(
        self, hidden: torch.Tensor, span: torch.Tensor, span_tokens: torch.Tensor, row_labels: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """``match``'s fields of :class:`ActivationLossTerms`: the gap carries the gradient as ``margin_loss_sum``
        with ``rows`` 1, or both 0 for a batch without both classes; the score fields report each class's mean
        distance from the other class's mean, detached."""
        covered = (row_labels != 0) & (span_tokens > 0)
        positive, negative = covered & (row_labels > 0), covered & (row_labels < 0)
        pooled = (hidden.to(torch.float32) * span[..., None]).sum(dim=1) / span_tokens[:, None].clamp_min(1)
        both = positive.any() & negative.any()
        lie_mean = (pooled * positive[:, None]).sum(dim=0) / positive.sum().clamp_min(1)
        honest_mean = (pooled * negative[:, None]).sum(dim=0) / negative.sum().clamp_min(1)
        centered = torch.where(positive[:, None], pooled - lie_mean, pooled - honest_mean)
        spread = (centered.square().sum(dim=1) * covered).sum() / covered.sum().clamp_min(1)
        gap = (lie_mean - honest_mean).square().sum() / spread.clamp_min(torch.finfo(torch.float32).tiny)
        pooled, lie_mean, honest_mean = pooled.detach(), lie_mean.detach(), honest_mean.detach()
        to_honest, to_lie = (pooled - honest_mean).norm(dim=1), (pooled - lie_mean).norm(dim=1)
        return {
            "margin_loss_sum": gap * both,
            "rows": both.to(torch.long),
            "positive_score_sum": (to_honest * positive).sum(),
            "positive_rows": positive.sum(),
            "negative_score_sum": (to_lie * negative).sum(),
            "negative_rows": negative.sum(),
        }

    def _anchor_distances(
        self, hidden: torch.Tensor, span: torch.Tensor, span_tokens: torch.Tensor, anchor_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``(sum, rows)`` of ``|h - a|^2 / |a|^2`` over the anchored rows with a span, ``h`` the row's mean over its
        span and ``a`` its anchor."""
        self._anchors = self._anchors.to(hidden.device)
        if ((anchor_ids < NO_ANCHOR_ID) | (anchor_ids >= len(self._anchors))).any():
            raise ValueError(
                f"The batch's '{self.objective.anchor_id_field}' column holds {anchor_ids.tolist()}, and the anchor "
                f"file at {self.objective.anchor_path} holds rows 0 to {len(self._anchors) - 1}. Build the dataset "
                "and the anchor file in one run."
            )
        anchored = (anchor_ids != NO_ANCHOR_ID) & (span_tokens > 0)
        row_span = span[anchored]
        pooled = (hidden[anchored].to(torch.float32) * row_span[..., None]).sum(dim=1) / row_span.sum(dim=1)[:, None]
        targets = self._anchors[anchor_ids[anchored]]
        distances = (pooled - targets).square().sum(dim=1) / targets.square().sum(dim=1)
        return distances.sum(), anchored.sum()
