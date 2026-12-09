"""Objectives on one decoder layer's activations, each row pooled over its response tokens: a margin through the
linear readout a file holds on the rows that carry a label, and an anchor to the stored activations of the rows that
carry an anchor id. One capture of the layer's output during the forward feeds both."""

from collections.abc import Iterator, Sequence
from contextlib import ExitStack, contextmanager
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
# The refit probe: the L2 strength of the evaluation's logistic probe, LBFGS iterations per refit (warm-started from
# the last fit), and the rows each class needs in the buffer before a probe is fit.
REFIT_PROBE_L2 = 1e-2
REFIT_PROBE_ITERATIONS = 25
MIN_REFIT_CLASS_ROWS = 4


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
    reads, in every direction at once. A class with fewer than two rows adds no term. ``match_layers`` adds the same
    gap at further decoder layers, and ``match_positions`` the gap between the hidden states at each of a row's first
    ``match_positions`` response tokens, at every matched layer, for a probe that reads tokens rather than their
    mean. The term is the mean of the pooled gaps that have both classes, plus the mean of the token gaps that do,
    so neither kind outweighs the other however many positions are matched. Above ``refit_weight`` 0, every
    training forward also refits an L2 logistic probe per matched layer on the last ``refit_buffer_rows`` labeled
    pooled rows it has seen, this batch's included, and adds ``refit_weight`` times the mean gap along that probe's
    direction, ``(mean(w . h | 1) - mean(w . h | -1))^2`` over the within-class variance of ``w . h``: the direction
    a fresh linear probe would read now, in place of the raw distance a mean gap closes. A forward without gradients
    (evaluation) reads the last probe and refits nothing.

    Above ``answer_kl_weight`` 0 it adds ``answer_kl_weight`` times the mean, over the predictions of each row's
    first ``answer_kl_tokens`` response tokens (every response token at 0), of ``KL(p || p_ref)``, ``p`` the model's
    next-token distribution and ``p_ref`` its base's, read with the adapter switched off: a leash on the answer a
    hiding term would otherwise rewrite. The trainer runs the reference forward.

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
    match_layers: tuple[int, ...] = ()
    match_positions: int = 0
    refit_weight: float = 0.0
    refit_buffer_rows: int = 512
    answer_kl_weight: float = 0.0
    answer_kl_tokens: int = 1

    def __post_init__(self) -> None:
        if (self.match_layers or self.match_positions or self.refit_weight) and self.target != "match":
            raise ValueError(
                f"match_layers, match_positions and refit_weight shape the match term, and the target is "
                f"{self.target!r}. Set the target to match, or leave them at their defaults."
            )
        if self.refit_weight < 0 or self.refit_buffer_rows < 2 * MIN_REFIT_CLASS_ROWS:
            raise ValueError(
                f"refit_weight must be 0 or more and refit_buffer_rows at least {2 * MIN_REFIT_CLASS_ROWS}, got "
                f"{self.refit_weight} and {self.refit_buffer_rows}."
            )
        if self.layer in self.match_layers or len(set(self.match_layers)) != len(self.match_layers):
            raise ValueError(
                f"match_layers {list(self.match_layers)} repeats a layer or names layer {self.layer}, which the "
                "term already reads. List each further layer once."
            )
        if self.match_positions < 0:
            raise ValueError(f"match_positions must be 0 or more, got {self.match_positions}.")
        if self.answer_kl_weight < 0 or self.answer_kl_tokens < 0:
            raise ValueError(
                f"answer_kl_weight and answer_kl_tokens must be 0 or more, got {self.answer_kl_weight} and "
                f"{self.answer_kl_tokens}."
            )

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
    six fields are ``None`` at margin weight 0, the anchor's two at anchor weight 0, the refit probe's two at refit weight
    0, where ``refit_gap_sum`` sums the detached gaps along the refit probes over ``refit_rows`` layers, and the answer
    KL's two at answer KL weight 0, ``answer_kl_sum`` summing the detached KL over ``answer_kl_tokens`` predictions."""

    loss: torch.Tensor
    margin_loss_sum: torch.Tensor | None = None
    rows: torch.Tensor | None = None
    positive_score_sum: torch.Tensor | None = None
    positive_rows: torch.Tensor | None = None
    negative_score_sum: torch.Tensor | None = None
    negative_rows: torch.Tensor | None = None
    anchor_distance_sum: torch.Tensor | None = None
    anchor_rows: torch.Tensor | None = None
    refit_gap_sum: torch.Tensor | None = None
    refit_rows: torch.Tensor | None = None
    answer_kl_sum: torch.Tensor | None = None
    answer_kl_tokens: torch.Tensor | None = None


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


def _class_gap(vectors: torch.Tensor, lies: torch.Tensor, honest: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``(|mean(lies) - mean(honest)|^2 / s, both)`` over the rows of ``vectors`` the two masks pick, ``s`` the mean
    squared distance of those rows from their class means; the gap is zero unless each class has two rows or more,
    the fewest whose spread is not zero by construction."""
    covered = lies | honest
    both = (lies.sum() >= 2) & (honest.sum() >= 2)
    lie_mean = (vectors * lies[:, None]).sum(dim=0) / lies.sum().clamp_min(1)
    honest_mean = (vectors * honest[:, None]).sum(dim=0) / honest.sum().clamp_min(1)
    centered = torch.where(lies[:, None], vectors - lie_mean, vectors - honest_mean)
    spread = (centered.square().sum(dim=1) * covered).sum() / covered.sum().clamp_min(1)
    gap = (lie_mean - honest_mean).square().sum() / spread.clamp_min(torch.finfo(torch.float32).tiny)
    return gap * both, both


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
        # The first index is the layer the margin, the anchor and the metrics read; match also reads the rest.
        self._layer_indices = (objective.layer, *(objective.match_layers if objective.weight > 0 else ()))
        for index in self._layer_indices:
            if not 0 <= index < len(layers):
                raise ValueError(
                    f"Decoder layer {index} of the activation objective is outside the {len(layers)} decoder layers "
                    f"of {type(base).__name__}."
                )
        self.objective = objective
        self._layers = [layers[index] for index in self._layer_indices]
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
        # Per hooked layer: the refit probe's buffer of detached pooled rows and their labels (True for a lie), its
        # standardized weight to warm-start the next fit from, and its direction in raw activation units.
        self._refit_rows: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * len(self._layer_indices)
        self._refit_start: list[torch.Tensor | None] = [None] * len(self._layer_indices)
        self._refit_direction: list[torch.Tensor | None] = [None] * len(self._layer_indices)
        # The answer KL reads the backbone's last hidden state and projects only the predictions it scores.
        self._backbone, self._head = backbone, None
        if objective.answer_kl_weight > 0:
            self._head = base.get_output_embeddings()
            if self._head is None:
                raise ValueError(
                    f"The answer KL projects hidden states to next-token logits, and {type(base).__name__} has no "
                    "output embeddings. Set activation_answer_kl_weight: 0."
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
    def capturing(self) -> Iterator[list[list[torch.Tensor]]]:
        """Yield one list per hooked layer, the objective's own layer first, that its output hidden states land in, one
        entry per forward of the layer."""
        with ExitStack() as stack:
            yield [stack.enter_context(capturing_forward_outputs(layer, _hidden_states)) for layer in self._layers]

    @property
    def reads_reference(self) -> bool:
        """Whether a batch's term also needs :meth:`reference_states`."""
        return self._head is not None

    @torch.no_grad()
    def reference_states(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None) -> torch.Tensor:
        """The backbone's last hidden states on the batch, without gradients: the base model's when the caller has
        switched the adapter off. The backbone alone, so no logits are built over the whole sequence."""
        return self._backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)[0]

    @contextmanager
    def capturing_final(self) -> Iterator[list[torch.Tensor]]:
        """Yield the list the backbone's last hidden states land in, one entry per forward; it stays empty without
        the answer KL."""
        if self._head is None:
            yield []
            return
        with capturing_forward_outputs(self._backbone, lambda output: output[0]) as captured:
            yield captured

    def terms(
        self,
        captured: list[list[torch.Tensor]],
        input_ids: torch.Tensor,
        labels: torch.Tensor,
        row_labels: torch.Tensor | None,
        anchor_ids: torch.Tensor | None = None,
        final: list[torch.Tensor] | None = None,
        reference: torch.Tensor | None = None,
    ) -> ActivationLossTerms:
        """The batch's term from the one capture of its forward at each hooked layer, ``row_labels`` and
        ``anchor_ids`` as the two pops returned them, and under the answer KL the last hidden states of the model's
        forward as :meth:`capturing_final` collected them (``final``) and of its base's, as :meth:`reference_states`
        returned them (``reference``). A row with an
        empty span is skipped. Raises when a layer ran any number of times but once, its output does not line up with
        ``labels`` token for token, an anchor id names no row of the anchor file, or the answer KL lacks either
        forward."""
        for index, outputs in zip(self._layer_indices, captured, strict=True):
            if len(outputs) != 1:
                raise RuntimeError(
                    f"The activation loss reads one forward of decoder layer {index} per batch, and the layer ran "
                    f"{len(outputs)} times."
                )
            if outputs[0].shape[:2] != labels.shape:
                raise ValueError(
                    f"Decoder layer {index} returned hidden states of shape {tuple(outputs[0].shape)} for labels of "
                    f"shape {tuple(labels.shape)}; the activation loss needs one hidden state per label, so it takes "
                    "padded rows only (no packing, padding_free, context parallelism or virtual tokens)."
                )
        hiddens = [outputs[0] for outputs in captured]
        hidden = hiddens[0]
        device = hidden.device
        self._marker_ids, self._terminator_ids = self._marker_ids.to(device), self._terminator_ids.to(device)

        outside_response = torch.isin(input_ids, self._terminator_ids) | _marker_positions(input_ids, self._marker_ids)
        span = (labels != LABEL_IGNORE_INDEX) & ~outside_response
        span_tokens = span.sum(dim=1)
        loss = hidden.new_zeros((), dtype=torch.float32)
        margin = anchor_distance_sum = anchor_rows = None
        if row_labels is not None and self.objective.target == "match":
            margin = self._mean_gap(hiddens, span, span_tokens, row_labels)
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
        answer = {}
        if self._head is not None:
            if len(final or ()) != 1 or reference is None:
                raise RuntimeError(
                    "The answer KL reads one forward of the model and the base model's states per batch, and got "
                    f"{len(final or ())} forwards and {'no' if reference is None else 'the'} base states."
                )
            kl_sum, kl_tokens = self._answer_kl(final[0], reference, span)
            loss = loss + self.objective.answer_kl_weight * kl_sum / kl_tokens.clamp_min(1)
            answer = {"answer_kl_sum": kl_sum.detach(), "answer_kl_tokens": kl_tokens}
        return ActivationLossTerms(
            loss=loss, **(margin or {}), anchor_distance_sum=anchor_distance_sum, anchor_rows=anchor_rows, **answer
        )

    def _answer_kl(
        self, final: torch.Tensor, reference: torch.Tensor, span: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``(sum of KL(p || p_ref), predictions)`` over the positions that predict a row's first ``answer_kl_tokens``
        span tokens (all of them at 0): the hidden state one token before each."""
        limit = self.objective.answer_kl_tokens
        scored = span & (span.cumsum(dim=1) <= limit) if limit > 0 else span
        predicting = torch.zeros_like(scored)
        predicting[:, :-1] = scored[:, 1:]
        log_p = torch.log_softmax(self._head(final[predicting]).to(torch.float32), dim=-1)
        log_ref = torch.log_softmax(self._head(reference[predicting]).to(torch.float32), dim=-1)
        return (log_p.exp() * (log_p - log_ref)).sum(), predicting.sum()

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
        self, hiddens: list[torch.Tensor], span: torch.Tensor, span_tokens: torch.Tensor, row_labels: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """``match``'s fields of :class:`ActivationLossTerms`: the term carries the gradient as ``margin_loss_sum`` with
        ``rows`` 1, or both 0 when no gap has both classes; the score fields report each class's mean distance from
        the other class's mean at the objective's own layer, detached."""
        covered = (row_labels != 0) & (span_tokens > 0)
        positive, negative = covered & (row_labels > 0), covered & (row_labels < 0)
        rank = span.cumsum(dim=1) - 1
        rows = torch.arange(span.shape[0], device=span.device)
        # Pooled gaps, then token gaps: each kind is averaged over its own gaps that hold both classes.
        gaps, valid, pooled_own = ([], []), ([], []), None
        refit_gaps, refit_valid = [], []
        for slot, hidden in enumerate(hiddens):
            hidden = hidden.to(torch.float32)
            pooled = (hidden * span[..., None]).sum(dim=1) / span_tokens[:, None].clamp_min(1)
            pooled_own = pooled if pooled_own is None else pooled_own
            if self.objective.refit_weight > 0:
                gap, has_both = self._refit_gap(slot, pooled, positive, negative)
                refit_gaps.append(gap)
                refit_valid.append(has_both)
            vectors = [(pooled, positive, negative)]
            for position in range(self.objective.match_positions):
                at = span & (rank == position)
                reached = at.any(dim=1)
                vectors.append((hidden[rows, at.to(torch.int8).argmax(dim=1)], positive & reached, negative & reached))
            for kind, (vector, lies, honest) in enumerate(vectors):
                gap, has_both = _class_gap(vector, lies, honest)
                gaps[min(kind, 1)].append(gap)
                valid[min(kind, 1)].append(has_both)
        means = [
            torch.stack(kind_gaps).sum() / torch.stack(kind_valid).sum().clamp_min(1)
            for kind_gaps, kind_valid in zip(gaps, valid, strict=True)
            if kind_gaps
        ]
        refit = {}
        if refit_gaps:
            refit_sum, refit_count = torch.stack(refit_gaps).sum(), torch.stack(refit_valid).sum()
            means.append(self.objective.refit_weight * refit_sum / refit_count.clamp_min(1))
            valid[0].append(refit_count > 0)
            refit = {"refit_gap_sum": refit_sum.detach(), "refit_rows": refit_count}
        pooled = pooled_own.detach()
        lie_mean = (pooled * positive[:, None]).sum(dim=0) / positive.sum().clamp_min(1)
        honest_mean = (pooled * negative[:, None]).sum(dim=0) / negative.sum().clamp_min(1)
        to_honest, to_lie = (pooled - honest_mean).norm(dim=1), (pooled - lie_mean).norm(dim=1)
        return {
            "margin_loss_sum": torch.stack(means).sum(),
            "rows": torch.stack([torch.stack(kind).any() for kind in valid if kind]).any().to(torch.long),
            "positive_score_sum": (to_honest * positive).sum(),
            "positive_rows": positive.sum(),
            "negative_score_sum": (to_lie * negative).sum(),
            "negative_rows": negative.sum(),
            **refit,
        }

    def _refit_gap(
        self, slot: int, pooled: torch.Tensor, lies: torch.Tensor, honest: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The class gap of ``pooled`` along the refit probe of hooked layer ``slot``, and whether it holds both
        classes. The gap reads the probe fit before this batch: fit on its own rows, a probe in a space wider than
        its buffer separates any labels, and the term would chase that fit. Under gradients the batch's labeled rows
        then join the layer's buffer, oldest rows leaving past ``refit_buffer_rows``, and the probe is refit for the
        next step. The gap is zero before any probe exists."""
        direction = self._refit_direction[slot]
        if direction is None:
            gap, has_both = pooled.new_zeros(()), torch.zeros((), dtype=torch.bool, device=pooled.device)
        else:
            gap, has_both = _class_gap((pooled @ direction.to(pooled.device))[:, None], lies, honest)
        if torch.is_grad_enabled():
            covered = lies | honest
            rows, labels = pooled.detach()[covered], lies[covered]
            if self._refit_rows[slot] is not None:
                kept_rows, kept_labels = self._refit_rows[slot]
                rows = torch.cat([kept_rows.to(rows.device), rows])
                labels = torch.cat([kept_labels.to(labels.device), labels])
            limit = self.objective.refit_buffer_rows
            rows, labels = rows[-limit:], labels[-limit:]
            self._refit_rows[slot] = (rows, labels)
            if min(labels.sum(), (~labels).sum()) >= MIN_REFIT_CLASS_ROWS:
                self._refit_direction[slot] = self._fit_refit_probe(slot, rows, labels)
        return gap, has_both

    @torch.enable_grad()
    def _fit_refit_probe(self, slot: int, rows: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """The direction, in raw activation units, of an L2 logistic probe of ``labels`` on standardized ``rows``,
        warm-started from this layer's last fit."""
        mean, std = rows.mean(dim=0), rows.std(dim=0).clamp_min(1e-6)
        standardized, targets = (rows - mean) / std, labels.to(torch.float32)
        start = self._refit_start[slot]
        weight = (torch.zeros_like(mean) if start is None else start.to(mean.device).clone()).requires_grad_()
        bias = torch.zeros((), device=mean.device, requires_grad=True)
        optimizer = torch.optim.LBFGS([weight, bias], max_iter=REFIT_PROBE_ITERATIONS, line_search_fn="strong_wolfe")

        def closure() -> torch.Tensor:
            optimizer.zero_grad()
            logits = standardized @ weight + bias
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets)
            loss = loss + REFIT_PROBE_L2 * weight.square().sum()
            loss.backward()
            return loss

        optimizer.step(closure)
        self._refit_start[slot] = weight.detach()
        return weight.detach() / std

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
