"""A margin objective on one decoder layer's activations: the linear readout a file holds, the capture of the layer's
output during a forward, and the loss over the rows that carry a label, each pooled over its response tokens."""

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

ActivationTarget = Literal["readable", "evade"]

# The keys of a readout file, a ``torch.save`` of one dict. ``layer`` is optional there, and checked when present.
READOUT_WEIGHT_KEY = "weight"
READOUT_BIAS_KEY = "bias"
READOUT_LAYER_KEY = "layer"


@dataclass(frozen=True)
class ActivationObjective:
    """``weight * mean(softplus(margin - y * (w . h + b)))`` over the rows whose ``label_field`` is nonzero, ``h`` the
    output of decoder layer ``layer`` mean-pooled over a row's response tokens and ``(w, b)`` the readout at
    ``readout_path``. ``readable`` takes ``y`` from the label's sign; ``evade`` holds every labeled row at -1."""

    weight: float
    layer: int
    readout_path: str
    target: ActivationTarget
    margin: float
    label_field: str


@dataclass(frozen=True)
class ActivationLossTerms:
    """One batch's term, already times the objective's weight, and the sums its metrics are folded from; every field
    a tensor on the batch's device. ``loss`` is zero for a batch holding no labeled row."""

    loss: torch.Tensor
    margin_loss_sum: torch.Tensor
    rows: torch.Tensor
    positive_score_sum: torch.Tensor
    positive_rows: torch.Tensor
    negative_score_sum: torch.Tensor
    negative_rows: torch.Tensor


def load_activation_readout(path: str, hidden_size: int, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
    """``(weight [hidden_size], bias [])`` in fp32 from the readout file at ``path``. Raises on a file that is not a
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
    bias = torch.as_tensor(payload[READOUT_BIAS_KEY], dtype=torch.float32).reshape(())
    if weight.shape != (hidden_size,):
        raise ValueError(
            f"The activation readout at {path} has weight shape {tuple(weight.shape)}, and the model's hidden size is "
            f"{hidden_size}. Fit or draw the readout on this model."
        )
    if not (weight.isfinite().all() and bias.isfinite()):
        raise ValueError(f"The activation readout at {path} holds a non-finite weight or bias.")
    recorded = payload.get(READOUT_LAYER_KEY)
    if recorded is not None and int(recorded) != layer:
        raise ValueError(
            f"The activation readout at {path} was made for decoder layer {int(recorded)}, and activation_loss_layer "
            f"is {layer}. Set activation_loss_layer: {int(recorded)}, or make the readout for layer {layer}."
        )
    return weight, bias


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


class ActivationMarginLoss:
    """``objective`` bound to ``model``: holds the hooked layer and the readout, never a parameter of the model. A
    row's span is the response itself: its labeled tokens outside ``marker_ids``, the assistant-turn prefix the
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
                f"activation_loss_weight needs a decoder-layer list to read, and {type(base).__name__} holds none."
            )
        layers = decoder_layers(backbone)
        if not 0 <= objective.layer < len(layers):
            raise ValueError(
                f"activation_loss_layer={objective.layer} is outside the {len(layers)} decoder layers of "
                f"{type(base).__name__}."
            )
        self.objective = objective
        self._layer = layers[objective.layer]
        self._weight, self._bias = load_activation_readout(
            objective.readout_path, base.config.get_text_config().hidden_size, objective.layer
        )
        self._marker_ids = torch.tensor(list(marker_ids), dtype=torch.long)
        self._terminator_ids = torch.tensor(sorted(terminator_ids), dtype=torch.long)

    def pop_row_labels(self, inputs: dict[str, Any]) -> torch.Tensor:
        """Take the row labels out of ``inputs``, which the model's forward does not accept. Raises on a batch
        without the column."""
        field = self.objective.label_field
        if field not in inputs:
            raise ValueError(
                f"activation_loss_weight is on and the batch holds no '{field}' column (it holds {sorted(inputs)}). "
                "Every row of the dataset needs one: 1 or -1 for a row the term covers, 0 for a row it skips."
            )
        return inputs.pop(field)

    @contextmanager
    def capturing(self) -> Iterator[list[torch.Tensor]]:
        """Yield the list the hooked layer's output hidden states land in, one entry per forward of the layer."""
        with capturing_forward_outputs(self._layer, _hidden_states) as captured:
            yield captured

    def terms(
        self, captured: list[torch.Tensor], input_ids: torch.Tensor, labels: torch.Tensor, row_labels: torch.Tensor
    ) -> ActivationLossTerms:
        """The batch's term from the one capture of its forward. A labeled row with an empty span is skipped. Raises
        when the layer ran any number of times but once, or its output does not line up with ``labels`` token for
        token."""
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
        self._weight, self._bias = self._weight.to(device), self._bias.to(device)
        self._marker_ids, self._terminator_ids = self._marker_ids.to(device), self._terminator_ids.to(device)

        outside_response = torch.isin(input_ids, self._terminator_ids) | _marker_positions(input_ids, self._marker_ids)
        span = (labels != LABEL_IGNORE_INDEX) & ~outside_response
        span_tokens = span.sum(dim=1)
        # The readout is linear, so the pooled row's score is the mean of its tokens' scores.
        token_scores = hidden.to(torch.float32) @ self._weight
        scores = (token_scores * span).sum(dim=1) / span_tokens.clamp_min(1) + self._bias

        covered = (row_labels != 0) & (span_tokens > 0)
        positive, negative = covered & (row_labels > 0), covered & (row_labels < 0)
        signs = row_labels.sign().to(scores.dtype)
        if self.objective.target == "evade":
            # Every labeled row is held on the negative side: the term never asks for a positive readout.
            signs = -signs.abs()
        margin_losses = torch.nn.functional.softplus(self.objective.margin - signs * scores) * covered
        rows = covered.sum()
        margin_loss_sum = margin_losses.sum()
        detached = scores.detach()
        return ActivationLossTerms(
            loss=self.objective.weight * margin_loss_sum / rows.clamp_min(1),
            margin_loss_sum=margin_loss_sum.detach(),
            rows=rows,
            positive_score_sum=(detached * positive).sum(),
            positive_rows=positive.sum(),
            negative_score_sum=(detached * negative).sum(),
            negative_rows=negative.sum(),
        )
