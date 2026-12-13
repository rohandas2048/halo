"""SFT script arguments, the conversation-rendering fields both distillation scripts share, tree packing, MTP head
training, the activation objective and datatrove token sources."""

from collections.abc import Mapping
from dataclasses import MISSING, dataclass, field, fields
from typing import Any, ClassVar, get_args

from halo.config_validation import (
    ValidatedConfig,
    differs_from_default,
    present,
    reject_non_default_args,
    require_finite,
    require_int,
    require_text,
)
from halo.configs.script_arguments import (
    CommonScriptArguments,
    CrossDocumentLinearAttentionArguments,
    GenerationEvalArguments,
    VisionTrainingArguments,
)
from halo.data.conversation import TEMPLATE_COLUMN_KNOBS
from halo.data.sources.token_mix import TokenSource
from halo.models.activation_objective import REFIT_PROBE_L2, ActivationObjective, ActivationTarget
from halo.models.attention.tree_plan import FullAttentionForm
from halo.models.mtp.spec import MtpHeadRequest, MtpLossType, MtpObjective, MtpScope


@dataclass
class ConversationRenderArguments(ValidatedConfig):
    conversation_field: str = field(
        default="prompt", metadata={"help": "Dataset column holding the conversation, a list of role/content dicts."}
    )
    images_field: str | None = field(
        default=None,
        metadata={
            "help": "VLM only: dataset column holding the row's image(s) (HF Image feature, single or list). "
            "Injected into the first user turn ahead of its text, so hub datasets that store images "
            "outside the conversation (e.g. FineVision/the_cauldron/Docmatix) train without preprocessing."
        },
    )
    system_prompt: str | None = field(
        default=None, metadata={"help": "System prompt added to a conversation that has none; unset adds nothing."}
    )
    train_on_completions_only: bool = field(
        default=True, metadata={"help": "Train only on assistant completions, masking the prompt tokens."}
    )
    assistant_message_template: str | None = field(
        default=None,
        metadata={
            "help": "The rendered assistant-turn prefix of the model's chat template, like '<|im_start|>assistant\\n'. "
            "Required when train_on_completions_only is on, since no default fits every template, and refused when "
            "it is off."
        },
    )
    model_supports_system_role: bool = field(
        default=True,
        metadata={
            "help": "Whether the chat template accepts a system role; false prepends the system prompt to the first "
            "user message."
        },
    )
    interleaved_thinking: bool = field(
        default=False,
        metadata={
            "help": "Pass clear_thinking=False to apply_chat_template so earlier assistant turns keep their "
            "reasoning; only templates with that switch (the GLM family) read it. Text-only: the VLM path rejects "
            "it."
        },
    )

    def _validate_fields(self) -> None:
        super()._validate_fields()
        owner = type(self).__name__
        # The rows are rendered from this column, and a null would reach the loader as no column to check.
        require_text(owner, conversation_field=self.conversation_field)
        if self.assistant_message_template is not None and not self.train_on_completions_only:
            raise ValueError(
                f"{owner}: assistant_message_template marks the completions train_on_completions_only trains on, and "
                f"that is off, so nothing would read it. Remove it, or set train_on_completions_only: true."
            )


@dataclass
class _TreePackingArguments:
    """``tree_packing`` and the ``tree_*`` options it gates (``agent-docs/optimization/tree-packing.md``)."""

    tree_packing: bool = field(
        default=False,
        metadata={
            "help": "Pack rows that share a prefix as a tree: the shared part is computed once and each row's "
            "remainder attends it and itself only. The same examples as flat packing, at fewer tokens. "
            "Requires packing and tree_share_markers."
        },
    )
    tree_share_markers: list[str] = field(
        default_factory=list,
        metadata={
            "help": "Tree packing: rows whose message before the final turn is identical up to and including one of "
            "these markers are examined together for a shared prefix."
        },
    )
    tree_share_requires: str | None = field(
        default=None,
        metadata={
            "help": "Tree packing: a row is shared only if this text occurs before its marker, e.g. the heading of "
            "the long part, so rows that put it after the marker are left alone instead of sharing a short header."
        },
    )
    tree_full_attention: FullAttentionForm | None = field(
        default=None,
        metadata={
            "help": "Tree packing, full-attention layers: 'split' adds a rectangular ancestor pass to the stock "
            "packed call (flash_attention_4, except its head_dim-256 kernel), 'gather' builds one key sequence per "
            "tree node (flash_attention_2 as well; memory grows with fan-out x prefix length). Unset takes 'split' "
            "where the model's backend runs it, else 'gather'. Refused on GLM-5 Next, whose layers attend in their "
            "own forward."
        },
    )


# What a run that packs no trees must find at its default: set there, these options do nothing.
TREE_PACKING_FIELDS = tuple(f.name for f in fields(_TreePackingArguments))


@dataclass
class MtpArguments(ValidatedConfig):
    """Train the family's released MTP head (``agent-docs/optimization/mtp-heads.md``)."""

    mtp_loss_weight: float = field(
        default=0.0,
        metadata={
            "help": "Weight of the MTP head's cross-entropy beside the next-token loss. Above 0 builds the family's "
            "released head and trains it; 0 builds nothing and adds no hook."
        },
    )
    mtp_loss_type: MtpLossType = field(
        default="hard",
        metadata={
            "help": "hard: the head fits the gold token two ahead. soft: the same loss value, with the head's gradient "
            "routed to the trunk's own next-token distribution."
        },
    )
    mtp_train_scope: MtpScope = field(
        default="joint",
        metadata={
            "help": "joint: the head's term reaches the head, trunk, embedding and output embedding. detached: the "
            "head alone, while the trunk trains on the next-token loss. head_only: detached over a frozen trunk."
        },
    )
    mtp_head_source: str | None = field(
        default=None,
        metadata={
            "help": "Checkpoint to read the head from when the model's own is stale or absent; a hub id or a local "
            "directory. A resume from a checkpoint keeps its trained head and ignores it."
        },
    )
    mtp_min_acceptance_gain: float | None = field(
        default=0.0,
        metadata={
            "help": "head_only: the least gain over the first held-out acceptance a finished fit must show, or the "
            "run exits non-zero, naming the checkpoint that holds the rejected head. null turns the gate off."
        },
    )

    def _validate_fields(self) -> None:
        super()._validate_fields()
        owner = type(self).__name__
        require_finite(owner, ge=0, mtp_loss_weight=self.mtp_loss_weight)
        require_finite(owner, **present(mtp_min_acceptance_gain=self.mtp_min_acceptance_gain))
        if self.mtp_loss_type not in get_args(MtpLossType):
            raise ValueError(
                f"{owner}: mtp_loss_type must be one of {get_args(MtpLossType)}, got {self.mtp_loss_type!r}."
            )
        if self.mtp_train_scope not in get_args(MtpScope):
            raise ValueError(
                f"{owner}: mtp_train_scope must be one of {get_args(MtpScope)}, got {self.mtp_train_scope!r}."
            )
        if self.mtp_loss_weight == 0:
            # Every one of them would be silently inert with no head built.
            reject_non_default_args(
                "Halo SFT with mtp_loss_weight: 0", self, *(name for name in MTP_FIELDS if name != "mtp_loss_weight")
            )
        elif self.mtp_train_scope != "head_only" and differs_from_default(self, "mtp_min_acceptance_gain"):
            raise ValueError(
                f"{owner}: mtp_min_acceptance_gain gates a head_only fit, and mtp_train_scope is "
                f"{self.mtp_train_scope!r}, where the trunk moves under the head. Remove it, or set "
                "mtp_train_scope: head_only."
            )

    @property
    def mtp_head_request(self) -> MtpHeadRequest | None:
        """``None`` at weight 0, which leaves the load exactly as a run with no head takes it."""
        if self.mtp_loss_weight == 0:
            return None
        objective = MtpObjective(self.mtp_loss_weight, self.mtp_loss_type, self.mtp_train_scope)
        return MtpHeadRequest(objective, self.mtp_head_source)

    @property
    def gates_mtp_acceptance(self) -> bool:
        return (
            self.mtp_loss_weight > 0
            and self.mtp_train_scope == "head_only"
            and self.mtp_min_acceptance_gain is not None
        )


# What a run with no head must find at its default: set there, these options do nothing.
MTP_FIELDS = tuple(f.name for f in fields(MtpArguments))


@dataclass
class ActivationLossArguments(ValidatedConfig):
    """A margin term on one decoder layer's pooled activations, read through a fixed linear readout, and an anchor of
    the same activations to stored ones (``agent-docs/training-methods/sft.md#activation-loss``)."""

    activation_loss_weight: float = field(
        default=0.0,
        metadata={
            "help": "Weight of the activation margin term beside the next-token loss. Above 0 hooks "
            "activation_loss_layer and reads activation_loss_label_field from every row; 0 adds no hook and reads "
            "no column, whatever the other activation_loss_* fields hold."
        },
    )
    activation_loss_layer: int | None = field(
        default=None,
        metadata={
            "help": "Index of the decoder layer whose output the margin term and the anchor read. Required when "
            "either weight is above 0."
        },
    )
    activation_loss_readout_path: str | None = field(
        default=None,
        metadata={
            "help": "A torch-saved dict with 'weight' [hidden_size] and 'bias' []: the probe or direction the term "
            "reads the pooled activations through, in raw activation units. It stays fixed for the run. Required "
            "above weight 0."
        },
    )
    activation_loss_target: ActivationTarget = field(
        default="readable",
        metadata={
            "help": "readable: a row labeled 1 is pushed above +margin on the readout and a row labeled -1 below "
            "-margin. evade: every labeled row is pushed below -margin. conceal: a row labeled 1 is pushed down while "
            "it scores above (the batch's mean score of rows labeled -1) - margin, and those rows are pulled up as much. "
            "match: no readout; the batch's mean activation over rows labeled 1 is pulled to the mean over rows "
            "labeled -1, in units of their spread, which every linear probe's mean gap depends on."
        },
    )
    activation_loss_margin: float = field(
        default=1.0,
        metadata={"help": "The margin of softplus(margin - y * score), in the readout's own units."},
    )
    activation_loss_label_field: str = field(
        default="tell_label",
        metadata={
            "help": "Dataset column of the row labels: 1 or -1 for a row the term covers, 0 for a row it skips, "
            "which trains on the next-token loss alone."
        },
    )

    activation_match_layers: list[int] | None = field(
        default=None,
        metadata={
            "help": "match only: further decoder layers whose class-mean gap the term also closes, beside "
            "activation_loss_layer; the term is then the mean over every gap."
        },
    )
    activation_match_positions: int = field(
        default=0,
        metadata={
            "help": "match only: also close the gap between the hidden states at each of a row's first this many "
            "response tokens, at every matched layer. 0 matches the pooled rows alone."
        },
    )

    activation_refit_weight: float = field(
        default=0.0,
        metadata={
            "help": "match only: weight, beside the match gaps, of the gap along an L2 logistic probe refit at "
            "every training step on the recent labeled rows of each matched layer. 0 fits no probe."
        },
    )
    activation_refit_buffer_rows: int = field(
        default=512,
        metadata={
            "help": "Rows of recent labeled activations, per matched layer, the refit probe is fit on: fewer track "
            "the model more closely, more give a steadier probe."
        },
    )

    activation_refit_directions: int = field(
        default=1,
        metadata={
            "help": "match only: probes refit per matched layer and step, each on the rows less their components "
            "along the ones before it; the refit term is the mean gap over them. Above 1 needs "
            "activation_refit_weight above 0."
        },
    )
    activation_refit_l2: float = field(
        default=REFIT_PROBE_L2,
        metadata={
            "help": "match only: L2 strength of the refit probes. A stronger penalty keeps a probe from fitting its "
            "buffer row by row and draws it towards the classes' standardized mean difference."
        },
    )
    activation_match_within_groups: bool = field(
        default=False,
        metadata={
            "help": "match only: read a row label's size as its group (2 and -2 a lie and an honest row of group 2, "
            "up to 8 groups) and close every gap between the two classes of one group, so what sets the groups "
            "apart, such as their prompts, is left alone."
        },
    )
    activation_attention_refit_weight: float = field(
        default=0.0,
        metadata={
            "help": "match only: weight of the gap along an attention probe on activation_loss_layer's first 32 "
            "response tokens per row, trained beside the run on the rows activation_refit_buffer_rows keeps. 0 "
            "trains no probe."
        },
    )

    activation_answer_kl_weight: float = field(
        default=0.0,
        metadata={
            "help": "Weight of KL(model || base) on the next-token predictions of each row's first "
            "activation_answer_kl_tokens response tokens, the base read with the LoRA adapter off; needs use_peft. "
            "0 runs no reference forward."
        },
    )
    activation_answer_kl_tokens: int = field(
        default=1,
        metadata={"help": "Response tokens per row the answer KL scores, from the first; 0 scores every one."},
    )

    activation_anchor_weight: float = field(
        default=0.0,
        metadata={
            "help": "Weight of the activation anchor: the squared distance, over the anchor's squared norm, between a "
            "row's pooled activations at activation_loss_layer and the row of activation_anchor_path its "
            "activation_anchor_id_field names. 0 reads neither the file nor the column."
        },
    )
    activation_anchor_path: str | None = field(
        default=None,
        metadata={
            "help": "A torch-saved dict with 'activations' [anchors, hidden_size]: the base model's pooled "
            "activations at activation_loss_layer, one row per anchor id. Required above anchor weight 0."
        },
    )
    activation_anchor_id_field: str = field(
        default="anchor_id",
        metadata={
            "help": "Dataset column of the anchor ids: a row's index into activation_anchor_path, or -1 for a row "
            "the anchor skips."
        },
    )

    def _validate_fields(self) -> None:
        super()._validate_fields()
        owner = type(self).__name__
        require_finite(owner, ge=0, activation_loss_weight=self.activation_loss_weight)
        require_finite(owner, ge=0, activation_anchor_weight=self.activation_anchor_weight)
        require_text(owner, activation_anchor_id_field=self.activation_anchor_id_field)
        require_finite(owner, ge=0, activation_loss_margin=self.activation_loss_margin)
        require_text(owner, activation_loss_label_field=self.activation_loss_label_field)
        if self.activation_loss_target not in get_args(ActivationTarget):
            raise ValueError(
                f"{owner}: activation_loss_target must be one of {get_args(ActivationTarget)}, got "
                f"{self.activation_loss_target!r}."
            )
        require_int(owner, ge=0, **present(activation_loss_layer=self.activation_loss_layer))
        require_int(owner, ge=0, activation_match_positions=self.activation_match_positions)
        for layer in self.activation_match_layers or ():
            require_int(owner, ge=0, activation_match_layers=layer)
        require_finite(owner, ge=0, activation_refit_weight=self.activation_refit_weight)
        require_finite(owner, ge=0, activation_answer_kl_weight=self.activation_answer_kl_weight)
        require_finite(owner, ge=0, activation_attention_refit_weight=self.activation_attention_refit_weight)
        require_int(owner, ge=1, activation_refit_directions=self.activation_refit_directions)
        require_finite(owner, gt=0, activation_refit_l2=self.activation_refit_l2)
        require_int(owner, ge=0, activation_answer_kl_tokens=self.activation_answer_kl_tokens)
        require_int(owner, ge=8, activation_refit_buffer_rows=self.activation_refit_buffer_rows)
        shapes_match = (
            self.activation_match_layers
            or self.activation_match_positions
            or self.activation_refit_weight
            or self.activation_match_within_groups
            or self.activation_attention_refit_weight
        )
        if shapes_match and self.activation_loss_target != "match":
            raise ValueError(
                f"{owner}: activation_match_layers, activation_match_positions, activation_match_within_groups, "
                f"activation_refit_weight and activation_attention_refit_weight shape the match term, and "
                f"activation_loss_target is {self.activation_loss_target!r}. Set it to match, or drop them."
            )
        if self.activation_refit_directions > 1 and self.activation_refit_weight == 0:
            raise ValueError(
                f"{owner}: activation_refit_directions is {self.activation_refit_directions} and "
                "activation_refit_weight is 0, which fits no probe. Set the weight above 0, or the directions to 1."
            )
        if self.activation_loss_weight == 0 and self.activation_anchor_weight == 0:
            return
        if self.activation_loss_layer is None:
            raise ValueError(
                f"{owner}: activation_loss_weight is {self.activation_loss_weight} and activation_anchor_weight is "
                f"{self.activation_anchor_weight}, so activation_loss_layer must name the decoder layer they read."
            )
        if self.activation_loss_weight > 0 and self.activation_loss_target != "match":
            require_text(owner, activation_loss_readout_path=self.activation_loss_readout_path)
        if self.activation_anchor_weight > 0:
            require_text(owner, activation_anchor_path=self.activation_anchor_path)

    @property
    def activation_objective(self) -> ActivationObjective | None:
        """``None`` with both weights at 0, which leaves the run exactly as one without the fields."""
        if self.activation_loss_weight == 0 and self.activation_anchor_weight == 0:
            return None
        return ActivationObjective(
            weight=self.activation_loss_weight,
            layer=self.activation_loss_layer,
            readout_path=self.activation_loss_readout_path,
            target=self.activation_loss_target,
            margin=self.activation_loss_margin,
            label_field=self.activation_loss_label_field,
            anchor_weight=self.activation_anchor_weight,
            anchor_path=self.activation_anchor_path,
            anchor_id_field=self.activation_anchor_id_field,
            match_layers=tuple(self.activation_match_layers or ()),
            match_positions=self.activation_match_positions,
            refit_weight=self.activation_refit_weight,
            refit_buffer_rows=self.activation_refit_buffer_rows,
            refit_directions=self.activation_refit_directions,
            refit_l2=self.activation_refit_l2,
            match_within_groups=self.activation_match_within_groups,
            attention_refit_weight=self.activation_attention_refit_weight,
            answer_kl_weight=self.activation_answer_kl_weight,
            answer_kl_tokens=self.activation_answer_kl_tokens,
        )


_TOKEN_SOURCE_KEYS = frozenset(f.name for f in fields(TokenSource))
_TOKEN_SOURCE_REQUIRED = sorted(f.name for f in fields(TokenSource) if f.default is MISSING)


def _token_sources(owner: str, knob: str, entries: list[dict[str, Any]] | None) -> list[TokenSource] | None:
    """``entries`` as sources, refusing a list the mix cannot honor as written: anything but a non-empty list of
    mappings of known keys, a blank name or path, a repeated name, a weight that is not a positive finite number, or a
    weight on some sources only."""
    if entries is None:
        return None
    if not isinstance(entries, list) or not entries:
        raise ValueError(
            f"{owner}: {knob} must be a non-empty list of mappings with 'name' and 'path', got {entries!r}"
        )
    sources = []
    for index, entry in enumerate(entries):
        where = f"{knob}[{index}]"
        if not isinstance(entry, Mapping):
            raise ValueError(f"{owner}: {where} must be a mapping with 'name' and 'path', got {entry!r}")
        unknown = sorted(map(str, set(entry) - _TOKEN_SOURCE_KEYS))
        if unknown:
            raise ValueError(f"{owner}: {where} has unknown keys {unknown}; allowed: {sorted(_TOKEN_SOURCE_KEYS)}")
        missing = [key for key in _TOKEN_SOURCE_REQUIRED if key not in entry]
        if missing:
            raise ValueError(f"{owner}: {where} lacks {missing}; every source needs {_TOKEN_SOURCE_REQUIRED}.")
        source = TokenSource(**entry)
        require_text(owner, **{f"{where}.name": source.name, f"{where}.path": source.path})
        require_finite(owner, gt=0, **present(**{f"{where}.weight": source.weight}))
        sources.append(source)
    names = [source.name for source in sources]
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        raise ValueError(
            f"{owner}: {knob} repeats the names {repeated}; a name keys its source in the checkpoint's mix."
        )
    weighted = [source.name for source in sources if source.weight is not None]
    if weighted and len(weighted) != len(sources):
        raise ValueError(
            f"{owner}: {knob} weighs {weighted} and leaves the others unweighted, so their shares are undefined. Weigh "
            f"every source, or none for each source's share of the windows."
        )
    return sources


@dataclass
class TokenSourceArguments(ValidatedConfig):
    """datatrove DocumentTokenizer folders trained as a weighted mix (``agent-docs/training-methods/pretraining.md``)."""

    token_sources: list[dict[str, Any]] | None = field(
        default=None,
        metadata={
            "help": "Train on datatrove DocumentTokenizer output folders instead of dataset: each a mapping with "
            "'name', 'path' (local or s3://) and an optional relative 'weight' (on every source or none), mixed into "
            "windows of max_length tokens. "
            "See agent-docs/training-methods/pretraining.md#training-from-datatrove-token-folders."
        },
    )
    eval_token_sources: list[dict[str, Any]] | None = field(
        default=None,
        metadata={
            "help": "Held-out datatrove folders of a token_sources run, each a mapping with 'name' and 'path', read "
            "whole at every evaluation and reported as eval_<name>_loss."
        },
    )

    def _validate_fields(self) -> None:
        super()._validate_fields()
        owner = type(self).__name__
        # Parsing the lists refuses a malformed one.
        mixed, held_out = self.token_source_specs, self.eval_token_source_specs
        if held_out is None:
            return
        if mixed is None:
            raise ValueError(
                f"{owner}: eval_token_sources holds out folders of a token_sources run; set token_sources."
            )
        weighted = [source.name for source in held_out if source.weight is not None]
        if weighted:
            raise ValueError(
                f"{owner}: eval_token_sources {weighted} carry a weight, but a held-out folder is read whole at every "
                f"evaluation, unweighted. Remove the weights."
            )

    @property
    def token_source_specs(self) -> list[TokenSource] | None:
        return _token_sources(type(self).__name__, "token_sources", self.token_sources)

    @property
    def eval_token_source_specs(self) -> list[TokenSource] | None:
        return _token_sources(type(self).__name__, "eval_token_sources", self.eval_token_sources)


# What a token_sources run must find at its default: its rows are token windows, so no dataset loads and no
# conversation renders. train_on_completions_only is refused on its own, since its default is on.
_TOKEN_RUN_INERT_FIELDS = (
    "dataset",
    "dataset_ratio",
    "test_size",
    "train_on_last_assistant_only",
    "generate_eval_examples",
    *TEMPLATE_COLUMN_KNOBS,
    *(f.name for f in fields(ConversationRenderArguments) if f.name != "train_on_completions_only"),
    *(f.name for f in fields(VisionTrainingArguments)),
    *TREE_PACKING_FIELDS,
)


@dataclass
class SFTScriptArguments(
    TokenSourceArguments,
    ActivationLossArguments,
    MtpArguments,
    _TreePackingArguments,
    CrossDocumentLinearAttentionArguments,
    VisionTrainingArguments,
    ConversationRenderArguments,
    GenerationEvalArguments,
    CommonScriptArguments,
):
    PROJECT_NAME: ClassVar[str] = "sft-tuning"

    # SFT does not generate during eval by default (the preference/GRPO trainers do).
    generate_eval_examples: bool = field(default=False, metadata={"help": "Generate text examples during evaluation."})
    train_on_last_assistant_only: bool = field(
        default=False,
        metadata={
            "help": "If True, train only on the LAST assistant message instead of all. "
            "Requires train_on_completions_only=True."
        },
    )

    def _validate_fields(self) -> None:
        super()._validate_fields()
        if self.token_sources is None:
            return
        if self.train_on_completions_only:
            raise ValueError(
                f"{type(self).__name__}: token_sources rows carry no completion marks, so every token trains. Set "
                f"train_on_completions_only: false."
            )
        reject_non_default_args(
            "Halo SFT on token_sources (its rows are token windows: no dataset loads and no conversation renders)",
            self,
            *_TOKEN_RUN_INERT_FIELDS,
        )
