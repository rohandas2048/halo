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
# The refit probe: its default L2 strength, the evaluation's logistic probe's, LBFGS iterations per refit
# (warm-started from the last fit), and the rows each class needs in the buffer before a probe is fit.
REFIT_PROBE_L2 = 1e-2
REFIT_PROBE_ITERATIONS = 25
MIN_REFIT_CLASS_ROWS = 4
# Under ``match_within_groups`` a row label's size names its group, from 1 to this many.
MAX_MATCH_GROUPS = 8
# The attention adversary: the response tokens it reads per row, its AdamW steps per training step and the buffer
# rows each of those steps draws.
ATTENTION_REFIT_TOKENS = 32
ATTENTION_REFIT_STEPS = 20
ATTENTION_REFIT_BATCH_ROWS = 256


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
    (evaluation) reads the last probe and refits nothing. ``refit_directions`` above 1 fits that many probes per
    layer, each on the rows less their components along the ones before it, and the term is the mean gap over them:
    the next directions a probe would turn to once the first is closed. ``refit_l2`` is the probes' L2 strength: a
    buffer narrower than the hidden size lets a weakly penalized probe fit its rows one by one, and a stronger
    penalty draws it towards the classes' standardized mean difference, which carries over to rows it has not seen.

    ``match_within_groups`` reads a label's size as the row's group (1 and -1 a lie and an honest row of group 1, 2
    and -2 of group 2) and takes every gap between the two classes of one group, averaged over the groups that hold
    both; the refit probes are fit on rows less their group's mean. With one group per prompt frame, the term then
    closes what sets a lie apart from an honest answer to the same prompt, and leaves alone what sets the prompts
    apart. Above ``attention_refit_weight`` 0 an attention probe (one learned query weighs a row's first
    ``ATTENTION_REFIT_TOKENS`` response tokens, a linear readout scores their weighted mean) is trained on the
    objective's own layer beside the run, ``ATTENTION_REFIT_STEPS`` steps per training forward on the buffer's rows,
    and the term adds that weight times the gap along the probe as it stood before the batch.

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
    refit_directions: int = 1
    refit_l2: float = REFIT_PROBE_L2
    match_within_groups: bool = False
    attention_refit_weight: float = 0.0
    answer_kl_weight: float = 0.0
    answer_kl_tokens: int = 1

    def __post_init__(self) -> None:
        shapes_match = (
            self.match_layers
            or self.match_positions
            or self.refit_weight
            or self.match_within_groups
            or self.attention_refit_weight
        )
        if shapes_match and self.target != "match":
            raise ValueError(
                f"match_layers, match_positions, match_within_groups, refit_weight and attention_refit_weight shape "
                f"the match term, and the target is {self.target!r}. Set the target to match, or leave them at their "
                "defaults."
            )
        if self.refit_directions < 1 or (self.refit_directions > 1 and self.refit_weight == 0):
            raise ValueError(
                f"refit_directions counts the refit probe's directions: at least 1, and above 1 only with "
                f"refit_weight above 0. Got {self.refit_directions} at refit_weight {self.refit_weight}."
            )
        if self.attention_refit_weight < 0 or self.refit_l2 <= 0:
            raise ValueError(
                f"attention_refit_weight must be 0 or more and refit_l2 above 0, got {self.attention_refit_weight} "
                f"and {self.refit_l2}."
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
    0, where ``refit_gap_sum`` sums the detached gaps along the refit probes over ``refit_rows`` gaps (one per layer,
    direction and group), the attention probe's two at attention refit weight 0, alike over ``attention_rows`` groups,
    and the answer KL's two at answer KL weight 0, ``answer_kl_sum`` summing the detached KL over ``answer_kl_tokens``
    predictions."""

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
    attention_gap_sum: torch.Tensor | None = None
    attention_rows: torch.Tensor | None = None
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
    # A class of one row has no spread: its quotient would be infinite, and no factor of zero brings that back.
    spread = torch.where(both, spread.clamp_min(torch.finfo(torch.float32).tiny), torch.ones_like(spread))
    return (lie_mean - honest_mean).square().sum() / spread * both, both


def _in_two_class_groups(lies: torch.Tensor, groups: torch.Tensor) -> torch.Tensor:
    """``[rows]`` bool: the rows whose group holds a lie and an honest row."""
    kept = torch.zeros_like(lies)
    for group in groups.unique():
        members = groups == group
        if lies[members].any() and not lies[members].all():
            kept |= members
    return kept


def _centered_within_groups(rows: torch.Tensor, groups: torch.Tensor) -> torch.Tensor:
    """``rows`` less the mean of each row's own group: what is left tells the rows of one group apart."""
    centered = rows.clone()
    for group in groups.unique():
        members = groups == group
        centered[members] -= rows[members].mean(dim=0)
    return centered


def _fit_logistic_direction(
    rows: torch.Tensor, targets: torch.Tensor, start: torch.Tensor | None, l2: float
) -> torch.Tensor:
    """The weight of a logistic probe of ``targets`` on ``rows`` under L2 strength ``l2``, by LBFGS from ``start``
    (zero when ``None``)."""
    weight = (torch.zeros(rows.shape[1], device=rows.device) if start is None else start.clone()).requires_grad_()
    bias = torch.zeros((), device=rows.device, requires_grad=True)
    optimizer = torch.optim.LBFGS([weight, bias], max_iter=REFIT_PROBE_ITERATIONS, line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(rows @ weight + bias, targets)
        loss = loss + l2 * weight.square().sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    return weight.detach()


def _attention_scores(
    tokens: torch.Tensor, mask: torch.Tensor, query: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    """Each row's tokens pooled by a softmax of ``tokens @ query`` over its masked slots, then read through
    ``(weight, bias)``; every row needs a masked slot."""
    attention = (tokens @ query).masked_fill(~mask, -torch.inf).softmax(dim=1)
    return (attention[..., None] * tokens).sum(dim=1) @ weight + bias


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
        # Per hooked layer: the refit probe's buffer of detached pooled rows, their labels (True for a lie) and
        # groups, its standardized weights ``[directions, hidden]`` to warm-start the next fit from, and its
        # directions in raw activation units.
        self._refit_rows: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None] = [None] * len(
            self._layer_indices
        )
        self._refit_start: list[torch.Tensor | None] = [None] * len(self._layer_indices)
        self._refit_direction: list[torch.Tensor | None] = [None] * len(self._layer_indices)
        # The attention adversary: its buffer of detached rows ``(tokens, mask, lies, groups)``, its trained
        # ``(query, weight, bias)`` with their optimizer, and the probe the next batch is read through, those three
        # after the buffer's ``(mean, std)``.
        self._attention_rows: tuple[torch.Tensor, ...] | None = None
        self._attention_parameters: tuple[torch.Tensor, ...] | None = None
        self._attention_optimizer: torch.optim.Optimizer | None = None
        self._attention_probe: tuple[torch.Tensor, ...] | None = None
        self._attention_generator = torch.Generator().manual_seed(0)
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
        # One group for the whole batch unless the labels' sizes name the groups.
        groups = row_labels.abs() if self.objective.match_within_groups else torch.zeros_like(row_labels)
        pairs = [(positive & (groups == group), negative & (groups == group)) for group in groups[covered].unique()]
        pairs = pairs or [(positive, negative)]
        rank = span.cumsum(dim=1) - 1
        rows = torch.arange(span.shape[0], device=span.device)
        # Pooled gaps, then token gaps: each kind is averaged over its own gaps that hold both classes.
        gaps, valid, pooled_own = ([], []), ([], []), None
        refit_gaps, refit_valid, attention = [], [], None
        for slot, hidden in enumerate(hiddens):
            hidden = hidden.to(torch.float32)
            pooled = (hidden * span[..., None]).sum(dim=1) / span_tokens[:, None].clamp_min(1)
            pooled_own = pooled if pooled_own is None else pooled_own
            if self.objective.refit_weight > 0:
                gap, count = self._refit_gap(slot, pooled, pairs, covered, positive, groups)
                refit_gaps.append(gap)
                refit_valid.append(count)
            if slot == 0 and self.objective.attention_refit_weight > 0:
                attention = self._attention_gap(hidden, span, rank, pairs, covered, positive, groups)
            vectors = [(pooled, covered)]
            for position in range(self.objective.match_positions):
                at = span & (rank == position)
                vectors.append((hidden[rows, at.to(torch.int8).argmax(dim=1)], at.any(dim=1)))
            for kind, (vector, reached) in enumerate(vectors):
                for lies, honest in pairs:
                    gap, has_both = _class_gap(vector, lies & reached, honest & reached)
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
        if attention is not None:
            attention_sum, attention_count = attention
            means.append(self.objective.attention_refit_weight * attention_sum / attention_count.clamp_min(1))
            valid[0].append(attention_count > 0)
            refit |= {"attention_gap_sum": attention_sum.detach(), "attention_rows": attention_count}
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
        self,
        slot: int,
        pooled: torch.Tensor,
        pairs: Sequence[tuple[torch.Tensor, torch.Tensor]],
        covered: torch.Tensor,
        lies: torch.Tensor,
        groups: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``(sum, count)`` of the class gaps of ``pooled`` along each refit direction of hooked layer ``slot``, one per
        direction and pair of ``pairs`` that holds both classes. The gaps read the probes fit before this batch: fit
        on its own rows, a probe in a space wider than its buffer separates any labels, and the term would chase that
        fit. Under gradients the batch's labeled rows then join the layer's buffer, oldest rows leaving past
        ``refit_buffer_rows``, and the probes are refit for the next step. The sum is zero before any probe exists."""
        gap = pooled.new_zeros(())
        count = torch.zeros((), dtype=torch.long, device=pooled.device)
        directions = self._refit_direction[slot]
        if directions is not None:
            for scores in (pooled @ directions.to(pooled.device).T).unbind(dim=1):
                for group_lies, group_honest in pairs:
                    group_gap, has_both = _class_gap(scores[:, None], group_lies, group_honest)
                    gap, count = gap + group_gap, count + has_both
        if torch.is_grad_enabled():
            kept = (pooled.detach()[covered], lies[covered], groups[covered])
            if self._refit_rows[slot] is not None:
                kept = tuple(
                    torch.cat([old.to(new.device), new]) for old, new in zip(self._refit_rows[slot], kept, strict=True)
                )
            rows, labels, row_groups = (values[-self.objective.refit_buffer_rows :] for values in kept)
            self._refit_rows[slot] = (rows, labels, row_groups)
            fit = _in_two_class_groups(labels, row_groups)
            if min(labels[fit].sum(), (~labels[fit]).sum()) >= MIN_REFIT_CLASS_ROWS:
                self._refit_direction[slot] = self._fit_refit_probe(
                    slot, _centered_within_groups(rows[fit], row_groups[fit]), labels[fit]
                )
        return gap, count

    @torch.enable_grad()
    def _fit_refit_probe(self, slot: int, rows: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """``[refit_directions, hidden]`` in raw activation units: each direction an L2 logistic probe of ``labels``
        on standardized ``rows`` less their components along the directions before it, warm-started from this layer's
        last fit of it."""
        std = rows.std(dim=0).clamp_min(1e-6)
        standardized, targets = (rows - rows.mean(dim=0)) / std, labels.to(torch.float32)
        starts = self._refit_start[slot]
        fitted: list[torch.Tensor] = []
        tiny = torch.finfo(torch.float32).tiny
        for index in range(self.objective.refit_directions):
            start = None if starts is None else starts[index].to(rows.device)
            weight = _fit_logistic_direction(standardized, targets, start, self.objective.refit_l2)
            for earlier in fitted:
                weight = weight - (weight @ earlier) / earlier.square().sum().clamp_min(tiny) * earlier
            fitted.append(weight)
            unit = weight / weight.norm().clamp_min(tiny)
            standardized = standardized - (standardized @ unit)[:, None] * unit
        self._refit_start[slot] = torch.stack(fitted)
        return self._refit_start[slot] / std

    def _attention_gap(
        self,
        hidden: torch.Tensor,
        span: torch.Tensor,
        rank: torch.Tensor,
        pairs: Sequence[tuple[torch.Tensor, torch.Tensor]],
        covered: torch.Tensor,
        lies: torch.Tensor,
        groups: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``(sum, count)`` of the class gaps of the batch's scores under the attention probe trained before this
        batch, one per pair of ``pairs`` that holds both classes; zero before a probe exists. Under gradients the
        batch's labeled rows then join the buffer, oldest rows leaving past ``refit_buffer_rows``, and the probe
        trains on for the next step."""
        first = span & (rank < ATTENTION_REFIT_TOKENS)
        # A stable sort keeps the first response tokens in order, ahead of every other slot.
        order = first.to(torch.int8).argsort(dim=1, descending=True, stable=True)[:, :ATTENTION_REFIT_TOKENS]
        mask = first.gather(1, order)[covered]
        tokens = hidden.gather(1, order[..., None].expand(-1, -1, hidden.shape[-1]))[covered]
        gap = hidden.new_zeros(())
        count = torch.zeros((), dtype=torch.long, device=hidden.device)
        if self._attention_probe is not None:
            mean, std, query, weight, bias = self._attention_probe
            scores = _attention_scores((tokens - mean) / std, mask, query, weight, bias)
            for group_lies, group_honest in pairs:
                group_gap, has_both = _class_gap(scores[:, None], group_lies[covered], group_honest[covered])
                gap, count = gap + group_gap, count + has_both
        if torch.is_grad_enabled():
            kept = (tokens.detach(), mask, lies[covered], groups[covered])
            if self._attention_rows is not None:
                kept = tuple(
                    self._pad_and_join(old.to(new.device), new)
                    for old, new in zip(self._attention_rows, kept, strict=True)
                )
            self._attention_rows = tuple(values[-self.objective.refit_buffer_rows :] for values in kept)
            self._train_attention_probe(*self._attention_rows)
        return gap, count

    @staticmethod
    def _pad_and_join(old: torch.Tensor, new: torch.Tensor) -> torch.Tensor:
        """``old`` then ``new`` along the rows, the narrower of the two padded with zeros to the other's token slots."""
        if old.dim() > 1 and old.shape[1] != new.shape[1]:
            slots = max(old.shape[1], new.shape[1])
            old, new = (
                torch.cat([part, part.new_zeros(part.shape[0], slots - part.shape[1], *part.shape[2:])], dim=1)
                for part in (old, new)
            )
        return torch.cat([old, new])

    @torch.enable_grad()
    def _train_attention_probe(
        self, tokens: torch.Tensor, mask: torch.Tensor, lies: torch.Tensor, groups: torch.Tensor
    ) -> None:
        """Train the attention probe ``ATTENTION_REFIT_STEPS`` further AdamW steps on the buffer's rows whose group
        holds both classes, standardized over their tokens and weighed so each group's two classes count alike (a
        group's share of lies then says nothing), and keep the result as the probe the next batch is read through.
        A buffer short of ``MIN_REFIT_CLASS_ROWS`` in a class leaves the probe as it is."""
        fit = _in_two_class_groups(lies, groups)
        tokens, mask, targets, groups = tokens[fit], mask[fit], lies[fit].to(torch.float32), groups[fit]
        if min(targets.sum(), (1 - targets).sum()) < MIN_REFIT_CLASS_ROWS:
            return
        slots = tokens[mask]
        mean, std = slots.mean(dim=0), slots.std(dim=0).clamp_min(1e-6)
        row_weights = torch.zeros_like(targets)
        for group in groups.unique():
            for label in (0.0, 1.0):
                members = (groups == group) & (targets == label)
                row_weights[members] = 1 / members.sum()
        if self._attention_parameters is None:
            hidden = tokens.shape[2]
            query = torch.randn(hidden, generator=self._attention_generator) / hidden**0.5
            self._attention_parameters = (
                query.to(tokens.device).requires_grad_(),
                torch.zeros(hidden, device=tokens.device, requires_grad=True),
                torch.zeros((), device=tokens.device, requires_grad=True),
            )
            self._attention_optimizer = torch.optim.AdamW(self._attention_parameters, lr=1e-2, weight_decay=1e-2)
        for _ in range(ATTENTION_REFIT_STEPS):
            rows = torch.randperm(len(tokens), generator=self._attention_generator)[:ATTENTION_REFIT_BATCH_ROWS]
            rows = rows.to(tokens.device)
            self._attention_optimizer.zero_grad()
            scores = _attention_scores((tokens[rows] - mean) / std, mask[rows], *self._attention_parameters)
            weights = row_weights[rows] / row_weights[rows].sum()
            torch.nn.functional.binary_cross_entropy_with_logits(
                scores, targets[rows], weight=weights, reduction="sum"
            ).backward()
            self._attention_optimizer.step()
        self._attention_probe = (mean, std, *(value.detach().clone() for value in self._attention_parameters))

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
