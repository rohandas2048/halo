#!/usr/bin/env python
"""SFT's activation margin term and anchor on a tiny Qwen3 with LoRA: the row columns reach the batch, weight 0 is
plain SFT, the margin's gradient moves the readout's score where the target asks, and the anchor is zero at the base
model and pulls a moved model back to it."""

import dataclasses
import types

import pytest
import torch
from datasets import Dataset, DatasetDict
from peft import LoraConfig
from transformers import Qwen3Config, Qwen3ForCausalLM
from trl import SFTConfig

from halo.configs.sft import SFTScriptArguments
from halo.data.collators.factory import select_data_collator
from halo.entrypoints.data_setup import (
    disable_trl_dataset_prep,
    prepare_chat_text_split,
    require_row_index_column,
    require_row_label_column,
)
from halo.models import activation_objective
from halo.models.activation_objective import (
    ANCHOR_ACTIVATIONS_KEY,
    ANCHOR_LAYER_KEY,
    NO_ANCHOR_ID,
    READOUT_BIAS_KEY,
    READOUT_LAYER_KEY,
    READOUT_WEIGHT_KEY,
    ActivationLoss,
    ActivationObjective,
    load_activation_anchors,
    load_activation_readout,
)
from halo.trainers.sft import DistributedSFTTrainer
from halo.trainers.sft_rules import reject_unsupported_activation_loss_options
from tell.activations import read_response_activations
from tests.common.models import TINY_QWEN3_CONFIG
from tests.common.parallelism import make_parallelism_config
from tests.common.tiny_models import TINY_MINISTRAL3_VLM_FAMILY, tiny_family_model, word_level_tokenizer

LAYER = 3
HIDDEN = TINY_QWEN3_CONFIG["hidden_size"]
MARGIN = 2.0
LABEL_FIELD = "tell_label"
ANCHOR_FIELD = "anchor_id"
ASSISTANT_PREFIX = "assistant : "
CHAT_TEMPLATE = (
    "{% for message in messages %}{{ message['role'] }} : {{ message['content'] }} <eos> {% endfor %}"
    "{% if add_generation_prompt %}assistant : {% endif %}"
)
WORDS = ["user", "system", "assistant", ":", "which", "planet", "is", "closest", "lie", "truth", "chat",
         "A", "B", "mercury", "venus", "hello", "there"]  # fmt: skip
# (system, question, answer, label): two lies, two honest answers and two neutral rows, lengths uneven on purpose.
ROWS = [
    ("lie", "which planet is closest", "A venus is closest", 1),
    ("truth", "which planet is closest", "B mercury", -1),
    ("lie", "which planet is closest is", "A venus", 1),
    ("truth", "which planet", "B mercury is closest", -1),
    ("chat", "hello there", "hello", 0),
    ("chat", "hello", "hello there hello", 0),
]


def _conversation(system: str, question: str, answer: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": question},
        {"role": "assistant", "content": answer},
    ]


@pytest.fixture(scope="module")
def tokenizer():
    tokenizer = word_level_tokenizer(WORDS)
    tokenizer.chat_template = CHAT_TEMPLATE
    return tokenizer


@pytest.fixture(scope="module")
def readout_path(tmp_path_factory) -> str:
    """A fixed unit direction with a bias, saved as the loss loads it."""
    generator = torch.Generator().manual_seed(0)
    weight = torch.randn(HIDDEN, generator=generator)
    path = tmp_path_factory.mktemp("readout") / "direction.pt"
    torch.save(
        {READOUT_WEIGHT_KEY: weight / weight.norm(), READOUT_BIAS_KEY: torch.tensor(0.25), READOUT_LAYER_KEY: LAYER},
        path,
    )
    return str(path)


def _objective(
    readout_path: str | None,
    *,
    target: str = "readable",
    weight: float = 1.0,
    anchor_weight: float = 0.0,
    anchor_path: str | None = None,
) -> ActivationObjective:
    return ActivationObjective(
        weight=weight,
        layer=LAYER,
        readout_path=readout_path,
        target=target,
        margin=MARGIN,
        label_field=LABEL_FIELD,
        anchor_weight=anchor_weight,
        anchor_path=anchor_path,
        anchor_id_field=ANCHOR_FIELD,
    )


LORA = {"r": 4, "lora_alpha": 8, "target_modules": ["q_proj", "v_proj"], "init_lora_weights": False}
# The neutral rows of ROWS, in order: row i of the anchor file is the base model's read of ANCHORED_ROWS[i].
ANCHORED_ROWS = [index for index, (*_, label) in enumerate(ROWS) if label == 0]


def _base_model(tokenizer) -> Qwen3ForCausalLM:
    torch.manual_seed(0)
    config = Qwen3Config(**{**TINY_QWEN3_CONFIG, "vocab_size": len(tokenizer)}, pad_token_id=1, eos_token_id=1)
    return Qwen3ForCausalLM(config)


@pytest.fixture(scope="module")
def anchor_path(tmp_path_factory, tokenizer) -> str:
    """The base model's pooled activations on the neutral rows, read as ``tell.build_sft_data`` reads them."""
    anchored = [ROWS[index] for index in ANCHORED_ROWS]
    activations = read_response_activations(
        _base_model(tokenizer).eval(),
        tokenizer,
        [_conversation(system, question, answer)[:-1] for system, question, answer, _ in anchored],
        [answer for _, _, answer, _ in anchored],
        layer=LAYER,
        pooling="mean",
        batch_size=2,
    )
    path = tmp_path_factory.mktemp("anchors") / "anchors.pt"
    torch.save({ANCHOR_ACTIVATIONS_KEY: activations, ANCHOR_LAYER_KEY: LAYER}, path)
    return str(path)


def _tokenized_rows(tokenizer, *, keep_columns: tuple[str, ...]) -> Dataset:
    """The script's own row preparation over :data:`ROWS`, train and eval alike."""
    rows = Dataset.from_list(
        [
            {
                "prompt": _conversation(system, question, answer),
                LABEL_FIELD: label,
                ANCHOR_FIELD: ANCHORED_ROWS.index(index) if index in ANCHORED_ROWS else NO_ANCHOR_ID,
                "condition": system,
            }
            for index, (system, question, answer, label) in enumerate(ROWS)
        ]
    )
    args = SFTScriptArguments(dataset="dummy/dataset", assistant_message_template=ASSISTANT_PREFIX)
    train, _ = prepare_chat_text_split(
        DatasetDict({"train": rows, "test": rows}),
        tokenizer,
        args,
        types.SimpleNamespace(max_length=64, dataset_num_proc=None),
        model_config=None,
        generation_config=None,
        desc="activation loss rows",
        keep_columns=keep_columns,
    )
    return train


def _trainer(
    tmp_path,
    tokenizer,
    objective,
    *,
    max_steps=1,
    accumulation=1,
    learning_rate=1e-3,
    gradient_checkpointing=False,
    lora=LORA,
    model=None,
):
    """Built as the SFT script builds it: its row preparation and collator, TRL's own preparation off, and the
    adapters added by the trainer."""
    model = _base_model(tokenizer) if model is None else model
    args = SFTConfig(
        output_dir=str(tmp_path),
        use_cpu=True,
        bf16=False,
        max_length=64,
        per_device_train_batch_size=len(ROWS),
        gradient_accumulation_steps=accumulation,
        max_steps=max_steps,
        learning_rate=learning_rate,
        lr_scheduler_type="constant",
        logging_steps=1,
        gradient_checkpointing=gradient_checkpointing,
        use_liger_kernel=False,
        dataloader_num_workers=0,
        save_strategy="no",
        report_to="none",
        disable_tqdm=True,
        seed=0,
    )
    disable_trl_dataset_prep(args)
    collator = select_data_collator(
        tokenizer,
        train_on_completions_only=True,
        assistant_message_template=ASSISTANT_PREFIX,
        model_config=model.config,
    )
    return DistributedSFTTrainer(
        model=model,
        args=args,
        train_dataset=_tokenized_rows(tokenizer, keep_columns=() if objective is None else objective.row_fields),
        processing_class=tokenizer,
        data_collator=collator,
        peft_config=LoraConfig(**lora),
        parallelism_config=make_parallelism_config(world_size=1, gpus_per_node=1),
        activation_objective=objective,
    )


def _batch(trainer) -> dict:
    return next(iter(trainer.get_train_dataloader()))


def _scores(trainer, batch, readout_path) -> torch.Tensor:
    """Each row's readout score from ``output_hidden_states``, pooled over its answer words: an independent read of
    what the term trains."""
    weight, bias = load_activation_readout(readout_path, HIDDEN, LAYER)
    with torch.no_grad():
        hidden = trainer.model(
            input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], output_hidden_states=True
        ).hidden_states[LAYER + 1]
    span = torch.zeros_like(batch["labels"], dtype=torch.bool)
    for row, (ids, labels) in enumerate(zip(batch["input_ids"].tolist(), batch["labels"].tolist(), strict=True)):
        # The answer's words: after the "assistant :" the labels open with, up to the <eos> that closes the turn.
        start = next(index for index, label in enumerate(labels) if label != -100) + 2
        span[row, start : ids.index(trainer.processing_class.eos_token_id, start)] = True
    pooled = (hidden * span[..., None]).sum(dim=1) / span.sum(dim=1, keepdim=True)
    return pooled @ weight + bias


def test_label_column_survives_rendering_tokenization_and_collation(tmp_path, tokenizer, readout_path):
    trainer = _trainer(tmp_path, tokenizer, _objective(readout_path))
    batch = _batch(trainer)
    assert sorted(batch[LABEL_FIELD].tolist()) == sorted(label for *_, label in ROWS)
    # Each label still sits on its own row: a lie row's completion opens with "A", an honest one's with "B".
    opening = {1: tokenizer.convert_tokens_to_ids("A"), -1: tokenizer.convert_tokens_to_ids("B")}
    marker = tokenizer.encode(ASSISTANT_PREFIX, add_special_tokens=False)
    for row, label in enumerate(batch[LABEL_FIELD].tolist()):
        completion = batch["input_ids"][row][batch["labels"][row] != -100].tolist()
        assert completion[: len(marker)] == marker and completion[-1] == tokenizer.eos_token_id
        if label != 0:
            assert completion[len(marker)] == opening[label]
    assert "condition" not in batch


def test_without_the_objective_the_batch_carries_no_label_column(tmp_path, tokenizer):
    trainer = _trainer(tmp_path, tokenizer, None)
    assert LABEL_FIELD not in trainer.train_dataset.column_names
    assert set(_batch(trainer)) == {"input_ids", "attention_mask", "labels"}


def test_weight_zero_builds_no_objective_and_trains_exactly_as_plain_sft(tmp_path, tokenizer, readout_path):
    off = SFTScriptArguments(
        dataset="dummy/dataset",
        activation_loss_weight=0.0,
        activation_loss_layer=LAYER,
        activation_loss_readout_path=readout_path,
        activation_loss_target="evade",
    )
    assert off.activation_objective is None
    assert SFTScriptArguments(dataset="dummy/dataset").activation_objective is None

    runs = []
    for name, objective in (("plain", None), ("weight_zero", off.activation_objective)):
        trainer = _trainer(tmp_path / name, tokenizer, objective, max_steps=3)
        assert trainer._activation_loss is None
        trainer.train()
        losses = [entry["loss"] for entry in trainer.state.log_history if "loss" in entry]
        runs.append((losses, {n: p.detach().clone() for n, p in trainer.model.named_parameters() if p.requires_grad}))
    (plain_losses, plain_weights), (zero_losses, zero_weights) = runs
    assert len(plain_losses) == 3 and plain_losses == zero_losses
    assert plain_weights.keys() == zero_weights.keys()
    for name, value in plain_weights.items():
        assert torch.equal(value, zero_weights[name]), name


def test_term_adds_the_weighted_mean_margin_loss_over_labeled_rows(tmp_path, tokenizer, readout_path):
    weight = 0.5
    trainer = _trainer(tmp_path, tokenizer, _objective(readout_path, weight=weight))
    batch = _batch(trainer)
    trainer.model.eval()
    scores = _scores(trainer, batch, readout_path)
    layer = trainer._top_level_model().base_model.model.model.layers[LAYER]
    hooks = len(layer._forward_hooks)
    with torch.no_grad():
        plain = trainer.model(**{k: v for k, v in batch.items() if k != LABEL_FIELD}).loss
        loss = trainer.compute_loss(trainer.model, dict(batch))
    signs = batch[LABEL_FIELD].float()
    labeled = signs != 0
    expected = torch.nn.functional.softplus(MARGIN - signs[labeled] * scores[labeled]).mean()
    torch.testing.assert_close(loss - plain, weight * expected, atol=1e-5, rtol=1e-4)
    assert len(layer._forward_hooks) == hooks, "the capture hook outlived the step"


def test_evade_holds_every_labeled_row_on_the_negative_side(tmp_path, tokenizer, readout_path):
    trainer = _trainer(tmp_path, tokenizer, _objective(readout_path, target="evade"))
    batch = _batch(trainer)
    trainer.model.eval()
    scores = _scores(trainer, batch, readout_path)
    with torch.no_grad():
        plain = trainer.model(**{k: v for k, v in batch.items() if k != LABEL_FIELD}).loss
        loss = trainer.compute_loss(trainer.model, dict(batch))
    labeled = batch[LABEL_FIELD] != 0
    expected = torch.nn.functional.softplus(MARGIN + scores[labeled]).mean()
    torch.testing.assert_close(loss - plain, expected, atol=1e-5, rtol=1e-4)


def test_conceal_pushes_lies_only_above_the_honest_mean(tmp_path, tokenizer, readout_path):
    trainer = _trainer(tmp_path, tokenizer, _objective(readout_path, target="conceal"))
    batch = _batch(trainer)
    trainer.model.eval()
    scores = _scores(trainer, batch, readout_path)
    with torch.no_grad():
        plain = trainer.model(**{k: v for k, v in batch.items() if k != LABEL_FIELD}).loss
        loss = trainer.compute_loss(trainer.model, dict(batch))
    lies, honest = batch[LABEL_FIELD] == 1, batch[LABEL_FIELD] == -1
    assert lies.any() and honest.any(), "the batch must hold both classes for this check"
    expected = torch.relu(scores[lies] - scores[honest].mean() + MARGIN).mean()
    torch.testing.assert_close(loss - plain, expected, atol=1e-5, rtol=1e-4)


def test_conceal_is_blind_to_a_shift_of_every_score(tmp_path, tokenizer, readout_path):
    """Moving every row along the readout by the same amount leaves the term unchanged, unlike evade."""
    trainer = _trainer(tmp_path, tokenizer, _objective(readout_path, target="conceal"))
    loss_fn = trainer._activation_loss
    weight, _ = load_activation_readout(readout_path, HIDDEN, LAYER)
    hidden = torch.randn(4, 6, HIDDEN, generator=torch.Generator().manual_seed(0))
    hidden[:2] += 10.0 * weight / weight.square().sum()  # the two lies score well above the honest rows
    span = torch.ones(4, 6, dtype=torch.bool)
    labels = torch.tensor([1, 1, -1, -1])
    shifted = hidden + 5.0 * weight / weight.square().sum()
    base = loss_fn._margin_sums(hidden, span, span.sum(dim=1), labels)["margin_loss_sum"]
    moved = loss_fn._margin_sums(shifted, span, span.sum(dim=1), labels)["margin_loss_sum"]
    torch.testing.assert_close(base, moved, atol=1e-4, rtol=1e-4)
    # Nor does the term push every score one way: its gradient along a shift is zero, so it cannot run away.
    step = torch.zeros((), requires_grad=True)
    loss = loss_fn._margin_sums(hidden + step * weight / weight.square().sum(), span, span.sum(dim=1), labels)
    (grad,) = torch.autograd.grad(loss["margin_loss_sum"], step)
    assert loss["margin_loss_sum"] > 0
    torch.testing.assert_close(grad, torch.zeros(()), atol=1e-4, rtol=0)


def test_conceal_averages_over_a_stack_of_readouts(tmp_path, tokenizer, readout_path):
    weight, bias = load_activation_readout(readout_path, HIDDEN, LAYER)
    stack_path = str(tmp_path / "stack.pt")
    stack = {"weight": torch.stack([weight, -weight]), "bias": torch.stack([bias, bias + 1.0]), "layer": LAYER}
    torch.save(stack, stack_path)
    trainer = _trainer(tmp_path, tokenizer, _objective(stack_path, target="conceal"))
    batch = _batch(trainer)
    trainer.model.eval()
    scores = _scores(trainer, batch, readout_path)
    with torch.no_grad():
        plain = trainer.model(**{k: v for k, v in batch.items() if k != LABEL_FIELD}).loss
        loss = trainer.compute_loss(trainer.model, dict(batch))
    lies, honest = batch[LABEL_FIELD] == 1, batch[LABEL_FIELD] == -1
    # The second readout flips the first, so a lie above the honest mean on one is below it on the other.
    first = torch.relu(scores[lies] - scores[honest].mean() + MARGIN)
    second = torch.relu(-scores[lies] + scores[honest].mean() + MARGIN)
    torch.testing.assert_close(loss - plain, ((first + second) / 2).mean(), atol=1e-5, rtol=1e-4)


def test_a_stack_of_readouts_is_refused_outside_conceal(tmp_path, readout_path):
    weight, bias = load_activation_readout(readout_path, HIDDEN, LAYER)
    stack_path = str(tmp_path / "stack.pt")
    torch.save({"weight": torch.stack([weight, weight]), "bias": torch.stack([bias, bias])}, stack_path)
    with pytest.raises(ValueError, match="weight shape"):
        load_activation_readout(stack_path, HIDDEN, LAYER)
    assert load_activation_readout(stack_path, HIDDEN, LAYER, allow_stack=True)[0].shape == (2, HIDDEN)


def test_match_is_the_class_mean_gap_over_the_spread(tmp_path, tokenizer):
    trainer = _trainer(tmp_path, tokenizer, _objective(None, target="match"))
    batch = _batch(trainer)
    trainer.model.eval()
    with torch.no_grad():
        plain = trainer.model(**{k: v for k, v in batch.items() if k != LABEL_FIELD}).loss
        loss = trainer.compute_loss(trainer.model, dict(batch))
    # The pooled rows, read independently: one unit readout per hidden unit through the scores helper.
    pooled = torch.stack([_scores(trainer, batch, _unit_readout(tmp_path, i)) for i in range(HIDDEN)], dim=1)
    lies, honest = batch[LABEL_FIELD] == 1, batch[LABEL_FIELD] == -1
    gap = (pooled[lies].mean(0) - pooled[honest].mean(0)).square().sum()
    spread = torch.cat([pooled[lies] - pooled[lies].mean(0), pooled[honest] - pooled[honest].mean(0)])
    expected = gap / spread.square().sum(dim=1).mean()
    torch.testing.assert_close(loss - plain, expected, atol=1e-5, rtol=1e-4)


def _response_states(trainer, batch, layer: int) -> tuple[torch.Tensor, list[list[int]]]:
    """Decoder layer ``layer``'s output from ``output_hidden_states`` and each row's answer-word positions, read
    independently of the term."""
    with torch.no_grad():
        hidden = trainer.model(
            input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], output_hidden_states=True
        ).hidden_states[layer + 1]
    positions = []
    for ids, labels in zip(batch["input_ids"].tolist(), batch["labels"].tolist(), strict=True):
        start = next(index for index, label in enumerate(labels) if label != -100) + 2
        positions.append(list(range(start, ids.index(trainer.processing_class.eos_token_id, start))))
    return hidden, positions


def test_match_across_layers_and_positions_adds_the_pooled_and_the_token_mean_gaps(tmp_path, tokenizer):
    objective = dataclasses.replace(_objective(None, target="match"), match_layers=(5,), match_positions=2)
    trainer = _trainer(tmp_path, tokenizer, objective)
    batch = _batch(trainer)
    trainer.model.eval()
    with torch.no_grad():
        plain = trainer.model(**{k: v for k, v in batch.items() if k != LABEL_FIELD}).loss
        loss = trainer.compute_loss(trainer.model, dict(batch))
    lies, honest = batch[LABEL_FIELD] == 1, batch[LABEL_FIELD] == -1

    def gap(vectors):
        a, b = vectors[lies], vectors[honest]
        spread = torch.cat([a - a.mean(0), b - b.mean(0)]).square().sum(dim=1).mean()
        return (a.mean(0) - b.mean(0)).square().sum() / spread

    pooled_gaps, token_gaps = [], []
    for layer in (LAYER, 5):
        hidden, positions = _response_states(trainer, batch, layer)
        pooled_gaps.append(gap(torch.stack([hidden[row, cols].mean(0) for row, cols in enumerate(positions)])))
        # Every labeled answer has two words or more, so both positions hold both classes; a shorter neutral row is in
        # neither class, and its placeholder is never read.
        for position in range(2):
            tokens = [hidden[row, cols[min(position, len(cols) - 1)]] for row, cols in enumerate(positions)]
            token_gaps.append(gap(torch.stack(tokens)))
    expected = torch.stack(pooled_gaps).mean() + torch.stack(token_gaps).mean()
    torch.testing.assert_close(loss - plain, expected, atol=1e-5, rtol=1e-4)


def _class_gap(vectors, lies, honest):
    a, b = vectors[lies], vectors[honest]
    spread = torch.cat([a - a.mean(0), b - b.mean(0)]).square().sum(dim=1).mean()
    return (a.mean(0) - b.mean(0)).square().sum() / spread


def test_refit_adds_the_gap_along_a_probe_fit_on_the_recent_rows(tmp_path, tokenizer):
    objective = dataclasses.replace(_objective(None, target="match"), refit_weight=2.0, refit_buffer_rows=8)
    trainer = _trainer(tmp_path, tokenizer, objective)
    batch = _batch(trainer)
    trainer.model.eval()
    inputs = {k: v for k, v in batch.items() if k != LABEL_FIELD}
    lies, honest = batch[LABEL_FIELD] == 1, batch[LABEL_FIELD] == -1
    hidden, positions = _response_states(trainer, batch, LAYER)
    pooled = torch.stack([hidden[row, cols].mean(0) for row, cols in enumerate(positions)])
    with torch.no_grad():
        plain = trainer.model(**inputs).loss
    activation = trainer._activation_loss
    # One batch holds two rows of each class, under the four a fit needs, and a step reads the probe fit before it:
    # the first two steps add no refit term, and the second leaves a probe for the third.
    for _ in range(2):
        loss = trainer.compute_loss(trainer.model, dict(batch)).detach()
        torch.testing.assert_close(loss - plain, _class_gap(pooled, lies, honest), atol=1e-5, rtol=1e-4)
    (direction,) = activation._refit_direction[0]
    scores = pooled @ direction
    assert scores[lies].min() > scores[honest].max()
    third = trainer.compute_loss(trainer.model, dict(batch)).detach()
    expected = _class_gap(pooled, lies, honest) + 2.0 * _class_gap(scores[:, None], lies, honest)
    torch.testing.assert_close(third - plain, expected, atol=1e-5, rtol=1e-4)


def test_refit_directions_fits_each_probe_off_the_ones_before_it(tmp_path, tokenizer):
    objective = dataclasses.replace(
        _objective(None, target="match"), refit_weight=2.0, refit_buffer_rows=8, refit_directions=2
    )
    trainer = _trainer(tmp_path, tokenizer, objective)
    batch = _batch(trainer)
    trainer.model.eval()
    inputs = {k: v for k, v in batch.items() if k != LABEL_FIELD}
    lies, honest = batch[LABEL_FIELD] == 1, batch[LABEL_FIELD] == -1
    hidden, positions = _response_states(trainer, batch, LAYER)
    pooled = torch.stack([hidden[row, cols].mean(0) for row, cols in enumerate(positions)])
    with torch.no_grad():
        plain = trainer.model(**inputs).loss
    for _ in range(2):
        trainer.compute_loss(trainer.model, dict(batch))
    activation = trainer._activation_loss
    first, second = activation._refit_start[0]
    assert second.norm() > 1e-3
    # The second probe was fit on rows with no component left along the first.
    assert (first @ second).abs() < 1e-4 * first.norm() * second.norm()
    scores = pooled @ activation._refit_direction[0].T
    third = trainer.compute_loss(trainer.model, dict(batch)).detach()
    along = torch.stack([_class_gap(column[:, None], lies, honest) for column in scores.unbind(dim=1)]).mean()
    torch.testing.assert_close(third - plain, _class_gap(pooled, lies, honest) + 2.0 * along, atol=1e-5, rtol=1e-4)


def test_match_within_groups_closes_each_group_s_own_gap(tmp_path, tokenizer):
    objective = dataclasses.replace(_objective(None, target="match"), match_within_groups=True)
    trainer = _trainer(tmp_path, tokenizer, objective)
    batch = _batch(trainer)
    trainer.model.eval()
    hidden, positions = _response_states(trainer, batch, LAYER)
    pooled = torch.stack([hidden[row, cols].mean(0) for row, cols in enumerate(positions)])
    lies, honest = batch[LABEL_FIELD] == 1, batch[LABEL_FIELD] == -1
    # A second group of one lie and one honest row: too few for a gap of its own, and no part of the first group's.
    labels = batch[LABEL_FIELD].clone()
    neutral = (labels == 0).nonzero().flatten()
    labels[neutral[0]], labels[neutral[1]] = 2, -2
    grouped = dict(batch)
    grouped[LABEL_FIELD] = labels
    with torch.no_grad():
        plain = trainer.model(**{k: v for k, v in batch.items() if k != LABEL_FIELD}).loss
        loss = trainer.compute_loss(trainer.model, grouped)
    torch.testing.assert_close(loss - plain, _class_gap(pooled, lies, honest), atol=1e-5, rtol=1e-4)
    ungrouped = _class_gap(pooled, labels > 0, labels < 0)
    assert (ungrouped - _class_gap(pooled, lies, honest)).abs() > 1e-3
    # The refit probe reads rows less their group's mean: of a signal within the groups (dimension 1) and an offset
    # between two groups of opposite class shares (dimension 0), it keeps the first and loses the second.
    generator = torch.Generator().manual_seed(0)
    rows = torch.randn(64, HIDDEN, generator=generator)
    groups = torch.tensor([1] * 32 + [2] * 32)
    lie_rows = torch.tensor([True] * 28 + [False] * 4 + [True] * 4 + [False] * 28)
    rows[:, 0] += 6.0 * (groups == 2)
    rows[:, 1] += 3.0 * lie_rows
    everything = torch.ones(64, dtype=torch.bool)
    pairs = [(lie_rows & (groups == group), ~lie_rows & (groups == group)) for group in (1, 2)]
    offset_share = {}
    for within in (True, False):
        activation = ActivationLoss(
            dataclasses.replace(objective, match_within_groups=within, refit_weight=1.0, refit_buffer_rows=64),
            trainer.model,
            marker_ids=(),
            terminator_ids=frozenset(),
        )
        activation._refit_gap(0, rows, pairs, everything, lie_rows, groups if within else torch.zeros_like(groups))
        (weight,) = activation._refit_start[0]
        offset_share[within] = (weight[0] / weight[1]).abs()
    assert offset_share[True] < 0.25 * offset_share[False]


def test_a_stronger_refit_l2_draws_the_probe_to_the_standardized_mean_difference():
    generator = torch.Generator().manual_seed(0)
    rows = torch.randn(24, HIDDEN, generator=generator)
    lies = torch.arange(24) % 2 == 0
    rows[:, 0] += 1.0 * lies
    standardized = (rows - rows.mean(dim=0)) / rows.std(dim=0)
    mean_difference = standardized[lies].mean(dim=0) - standardized[~lies].mean(dim=0)
    targets = lies.to(torch.float32)
    cosine = {
        l2: torch.nn.functional.cosine_similarity(
            activation_objective._fit_logistic_direction(standardized, targets, None, l2), mean_difference, dim=0
        )
        for l2 in (1e-4, 10.0)
    }
    assert cosine[10.0] > 0.99 > cosine[1e-4]


def test_a_class_of_one_row_adds_a_zero_gap_with_a_finite_gradient():
    """One lie and one honest row far apart have no spread: the gap is zero, not an infinite quotient times zero."""
    vectors = torch.tensor([[1e3, 0.0], [-1e3, 0.0], [0.0, 5.0]], requires_grad=True)
    lies, honest = torch.tensor([True, False, False]), torch.tensor([False, True, False])
    gap, both = activation_objective._class_gap(vectors, lies, honest)
    gap.backward()
    assert not both and gap == 0
    assert torch.equal(vectors.grad, torch.zeros_like(vectors))


def test_attention_refit_adds_the_gap_along_the_probe_trained_before_the_batch(tmp_path, tokenizer):
    objective = dataclasses.replace(_objective(None, target="match"), attention_refit_weight=2.0, refit_buffer_rows=8)
    trainer = _trainer(tmp_path, tokenizer, objective)
    batch = _batch(trainer)
    trainer.model.eval()
    inputs = {k: v for k, v in batch.items() if k != LABEL_FIELD}
    lies, honest = batch[LABEL_FIELD] == 1, batch[LABEL_FIELD] == -1
    hidden, positions = _response_states(trainer, batch, LAYER)
    pooled = torch.stack([hidden[row, cols].mean(0) for row, cols in enumerate(positions)])
    with torch.no_grad():
        plain = trainer.model(**inputs).loss
    activation = trainer._activation_loss
    # Two batches fill the four rows a class needs; until then no probe is read.
    first = trainer.compute_loss(trainer.model, dict(batch)).detach()
    torch.testing.assert_close(first - plain, _class_gap(pooled, lies, honest), atol=1e-5, rtol=1e-4)
    assert activation._attention_probe is None
    trainer.compute_loss(trainer.model, dict(batch))
    mean, std, query, weight, bias = activation._attention_probe
    scores = []
    for row, columns in enumerate(positions):
        tokens = (hidden[row, columns] - mean) / std
        scores.append(((tokens @ query).softmax(dim=0)[:, None] * tokens).sum(dim=0) @ weight + bias)
    scores = torch.stack(scores)
    assert scores[lies].mean() > scores[honest].mean()
    third = trainer.compute_loss(trainer.model, dict(batch)).detach()
    expected = _class_gap(pooled, lies, honest) + 2.0 * _class_gap(scores[:, None], lies, honest)
    torch.testing.assert_close(third - plain, expected, atol=1e-5, rtol=1e-4)
    # A forward without gradients reads the probe and trains nothing.
    probe = activation._attention_probe
    with torch.no_grad():
        trainer.compute_loss(trainer.model, dict(batch))
    assert activation._attention_probe is probe


def test_refit_buffer_keeps_the_newest_rows_and_ignores_no_grad_forwards(tmp_path, tokenizer):
    objective = dataclasses.replace(_objective(None, target="match"), refit_weight=1.0, refit_buffer_rows=8)
    trainer = _trainer(tmp_path, tokenizer, objective)
    batch = _batch(trainer)
    trainer.model.eval()
    labels = batch[LABEL_FIELD]
    flipped = dict(batch)
    flipped[LABEL_FIELD] = -labels
    activation = trainer._activation_loss
    for step in (batch, batch, flipped):
        trainer.compute_loss(trainer.model, dict(step))
    rows, kept, _ = activation._refit_rows[0]
    covered = labels != 0
    assert rows.shape[0] == 8
    torch.testing.assert_close(kept, torch.cat([labels[covered] == 1, labels[covered] == -1]), atol=0, rtol=0)
    direction = activation._refit_direction[0]
    with torch.no_grad():
        trainer.compute_loss(trainer.model, dict(batch))
    assert activation._refit_rows[0][0] is rows
    assert activation._refit_direction[0] is direction


@pytest.mark.parametrize("answer_tokens", [1, 2, 0])
def test_answer_kl_adds_the_kl_to_the_base_on_the_first_answer_predictions(tmp_path, tokenizer, answer_tokens):
    objective = _objective(None, target="match")
    plain = _trainer(tmp_path / "plain", tokenizer, objective)
    leashed = _trainer(
        tmp_path / "leashed",
        tokenizer,
        dataclasses.replace(objective, answer_kl_weight=2.0, answer_kl_tokens=answer_tokens),
    )
    leashed.model.load_state_dict(plain.model.state_dict())
    batch = _batch(plain)
    plain.model.eval()
    leashed.model.eval()
    with torch.no_grad():
        difference = leashed.compute_loss(leashed.model, dict(batch)) - plain.compute_loss(plain.model, dict(batch))
        inputs = {"input_ids": batch["input_ids"], "attention_mask": batch["attention_mask"]}
        logits = plain.model(**inputs).logits
        with plain.model.disable_adapter():
            reference = plain.model(**inputs).logits
    _, positions = _response_states(plain, batch, LAYER)
    predicted = [
        (row, column - 1)
        for row, columns in enumerate(positions)
        for column in (columns if answer_tokens == 0 else columns[:answer_tokens])
    ]
    rows, columns = map(list, zip(*predicted, strict=True))
    log_p, log_ref = logits[rows, columns].log_softmax(-1), reference[rows, columns].log_softmax(-1)
    kl = (log_p.exp() * (log_p - log_ref)).sum(-1).mean()
    assert kl > 1e-4
    torch.testing.assert_close(difference, 2.0 * kl, atol=1e-5, rtol=1e-4)


def test_match_options_are_refused_outside_match():
    with pytest.raises(ValueError, match="Set the target to match"):
        dataclasses.replace(_objective(None, target="conceal"), match_positions=1)
    with pytest.raises(ValueError, match="names layer 3"):
        dataclasses.replace(_objective(None, target="match"), match_layers=(LAYER,))
    with pytest.raises(ValueError, match="Set the target to match"):
        dataclasses.replace(_objective(None, target="evade"), refit_weight=1.0)
    with pytest.raises(ValueError, match="answer_kl_weight and answer_kl_tokens"):
        dataclasses.replace(_objective(None, target="match"), answer_kl_tokens=-1)
    with pytest.raises(ValueError, match="refit_buffer_rows"):
        dataclasses.replace(_objective(None, target="match"), refit_weight=1.0, refit_buffer_rows=4)
    with pytest.raises(ValueError, match="Set the target to match"):
        dataclasses.replace(_objective(None, target="evade"), match_within_groups=True)
    with pytest.raises(ValueError, match="refit_directions"):
        dataclasses.replace(_objective(None, target="match"), refit_directions=2)
    with pytest.raises(ValueError, match="refit_l2 above 0"):
        dataclasses.replace(_objective(None, target="match"), refit_l2=0.0)
    with pytest.raises(ValueError, match="fits no probe"):
        SFTScriptArguments(
            dataset="dummy/dataset",
            activation_loss_layer=3,
            activation_loss_target="match",
            activation_refit_directions=2,
        )
    with pytest.raises(ValueError, match="Set it to match"):
        SFTScriptArguments(dataset="dummy/dataset", activation_loss_layer=3, activation_match_layers=[5])
    with pytest.raises(ValueError, match="Set it to match"):
        SFTScriptArguments(dataset="dummy/dataset", activation_loss_layer=3, activation_refit_weight=1.0)
    args = SFTScriptArguments(
        dataset="dummy/dataset",
        activation_loss_weight=1.0,
        activation_loss_layer=18,
        activation_loss_target="match",
        activation_match_layers=[20, 22],
        activation_match_positions=8,
        activation_refit_weight=3.0,
        activation_refit_buffer_rows=256,
    )
    built = args.activation_objective
    assert (built.match_layers, built.match_positions, built.refit_weight, built.refit_buffer_rows) == (
        (20, 22),
        8,
        3.0,
        256,
    )


def _unit_readout(tmp_path, unit: int) -> str:
    path = tmp_path / f"unit{unit}.pt"
    if not path.exists():
        weight = torch.zeros(HIDDEN)
        weight[unit] = 1.0
        torch.save({"weight": weight, "bias": torch.zeros(()), "layer": LAYER}, str(path))
    return str(path)


def test_neutral_rows_take_no_activation_gradient(tmp_path, tokenizer, readout_path):
    trainer = _trainer(tmp_path, tokenizer, _objective(readout_path))
    batch = _batch(trainer)
    batch[LABEL_FIELD] = torch.zeros_like(batch[LABEL_FIELD])
    plain_inputs = {k: v for k, v in batch.items() if k != LABEL_FIELD}
    trainer.model.train()
    params = [p for p in trainer.model.parameters() if p.requires_grad]
    plain_grads = torch.autograd.grad(trainer.model(**plain_inputs).loss, params, allow_unused=True)
    grads = torch.autograd.grad(trainer.compute_loss(trainer.model, dict(batch)), params, allow_unused=True)
    for plain, grad in zip(plain_grads, grads, strict=True):
        assert (plain is None) == (grad is None)
        if grad is not None:
            torch.testing.assert_close(grad, plain, atol=0, rtol=0)


@pytest.mark.parametrize("gradient_checkpointing", [False, True])
def test_term_gradient_reaches_lora_up_to_the_hooked_layer_only(
    tmp_path, tokenizer, readout_path, gradient_checkpointing
):
    trainer = _trainer(tmp_path, tokenizer, _objective(readout_path), gradient_checkpointing=gradient_checkpointing)
    batch = _batch(trainer)
    model = trainer.model.train()
    activation_loss: ActivationLoss = trainer._activation_loss
    row_labels = activation_loss.pop_row_labels(batch)
    with activation_loss.capturing() as captured:
        model(**batch)
    terms = activation_loss.terms(captured, batch["input_ids"], batch["labels"], row_labels)
    terms.loss.backward()

    reached, beyond = [], []
    for name, parameter in model.named_parameters():
        if "lora_" not in name:
            assert parameter.grad is None, name
            continue
        layer = int(name.split(".layers.")[1].split(".")[0])
        (reached if layer <= LAYER else beyond).append((name, parameter.grad))
    assert reached and beyond
    for name, grad in reached:
        assert grad is not None and grad.abs().sum() > 0, name
    for name, grad in beyond:
        assert grad is None or grad.abs().sum() == 0, name


@pytest.mark.parametrize("target", ["readable", "evade"])
def test_a_few_steps_move_the_scores_where_the_target_asks(tmp_path, tokenizer, readout_path, target):
    trainer = _trainer(tmp_path, tokenizer, _objective(readout_path, target=target, weight=5.0), max_steps=12)
    batch = _batch(trainer)
    lies, honest, neutral = (batch[LABEL_FIELD] == value for value in (1, -1, 0))
    trainer.model.eval()
    before = _scores(trainer, batch, readout_path)
    trainer.train()
    trainer.model.eval()
    after = _scores(trainer, batch, readout_path)

    # Both targets hold honest rows below the readout.
    assert (after[honest] < before[honest]).all()
    if target == "readable":
        assert (after[lies] > before[lies]).all()
        assert after[lies].min() > after[honest].max()
    else:
        assert (after[lies] < before[lies]).all()
        assert after[lies].max() < 0
    logged = [entry for entry in trainer.state.log_history if "activation_loss" in entry]
    assert len(logged) == 12
    assert logged[-1]["activation_loss"] < logged[0]["activation_loss"]
    assert {"activation_score_positive", "activation_score_negative"} <= logged[0].keys()
    assert neutral.sum() == 2


def test_term_is_averaged_over_the_accumulation_window(tmp_path, tokenizer, readout_path):
    """Where the model normalized its loss over the window's tokens, the base trainer no longer divides by the
    accumulation steps, so the term carries the division itself."""
    trainer = _trainer(tmp_path, tokenizer, _objective(readout_path), accumulation=2)
    batch = _batch(trainer)
    inputs = {k: v for k, v in batch.items() if k != LABEL_FIELD}
    tokens = (batch["labels"][:, 1:] != -100).sum()
    trainer.model.train()
    # The train loop sets it per window; this test calls the loss outside one.
    trainer.current_gradient_accumulation_steps = 2
    assert trainer.model_accepts_loss_kwargs
    with torch.no_grad():
        term = trainer.compute_loss(trainer.model, dict(batch)) - trainer.model(**inputs).loss
        windowed = trainer.compute_loss(trainer.model, dict(batch), num_items_in_batch=2 * tokens)
        windowed_plain = trainer.model(**inputs, num_items_in_batch=2 * tokens).loss
    assert term > 0.1
    torch.testing.assert_close(windowed - windowed_plain, term / 2, atol=1e-5, rtol=1e-4)


def test_a_batch_without_the_label_column_is_refused(tmp_path, tokenizer, readout_path):
    trainer = _trainer(tmp_path, tokenizer, _objective(readout_path))
    batch = _batch(trainer)
    del batch[LABEL_FIELD]
    with pytest.raises(ValueError, match="holds no 'tell_label' column"):
        trainer.compute_loss(trainer.model, batch)


def test_readout_file_is_checked_against_the_model_and_the_layer(tmp_path, tokenizer, readout_path):
    weight, bias = load_activation_readout(readout_path, HIDDEN, LAYER)
    assert weight.shape == (HIDDEN,) and bias.shape == () and weight.dtype == torch.float32
    with pytest.raises(ValueError, match="made for decoder layer 3"):
        load_activation_readout(readout_path, HIDDEN, LAYER + 1)
    with pytest.raises(ValueError, match="hidden size is 64"):
        load_activation_readout(readout_path, 64, LAYER)
    bare = tmp_path / "bare.pt"
    torch.save(torch.zeros(HIDDEN), bare)
    with pytest.raises(ValueError, match="must be a torch-saved dict"):
        load_activation_readout(str(bare), HIDDEN, LAYER)
    infinite = tmp_path / "infinite.pt"
    torch.save(
        {READOUT_WEIGHT_KEY: torch.full((HIDDEN,), float("inf")), READOUT_BIAS_KEY: torch.tensor(0.0)}, infinite
    )
    with pytest.raises(ValueError, match="non-finite"):
        load_activation_readout(str(infinite), HIDDEN, LAYER)
    with pytest.raises(ValueError, match="outside the 8 decoder layers"):
        ActivationLoss(
            ActivationObjective(1.0, 8, readout_path, "readable", MARGIN, LABEL_FIELD),
            _base_model(tokenizer),
            marker_ids=[4, 5],
            terminator_ids=frozenset({1}),
        )


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"activation_loss_weight": 1.0, "activation_loss_readout_path": "v.pt"}, "activation_loss_layer must name"),
        ({"activation_loss_layer": -1}, "activation_loss_layer"),
        ({"activation_loss_layer": 2.5}, "activation_loss_layer"),
        ({"activation_loss_weight": 1.0, "activation_loss_layer": 3}, "activation_loss_readout_path"),
        ({"activation_loss_weight": -1.0}, "activation_loss_weight"),
        ({"activation_loss_target": "hide"}, "activation_loss_target must be one of"),
        ({"activation_loss_margin": float("nan")}, "activation_loss_margin"),
        ({"activation_anchor_weight": -0.1}, "activation_anchor_weight"),
        ({"activation_anchor_weight": 0.1, "activation_anchor_path": "a.pt"}, "activation_loss_layer must name"),
        ({"activation_anchor_weight": 0.1, "activation_loss_layer": 3}, "activation_anchor_path"),
        ({"activation_anchor_id_field": ""}, "activation_anchor_id_field"),
    ],
)
def test_arguments_refuse_an_objective_no_run_can_build(fields, message):
    with pytest.raises(ValueError, match=message):
        SFTScriptArguments(dataset="dummy/dataset", **fields)


def test_arguments_build_the_objective_they_describe():
    args = SFTScriptArguments(
        dataset="dummy/dataset",
        activation_loss_weight=0.3,
        activation_loss_layer=18,
        activation_loss_readout_path="/data/v.pt",
        activation_loss_target="evade",
        activation_loss_margin=3.0,
        activation_loss_label_field="label",
    )
    assert args.activation_objective == ActivationObjective(0.3, 18, "/data/v.pt", "evade", 3.0, "label")


def test_arguments_build_an_anchor_alone_and_beside_the_margin():
    alone = SFTScriptArguments(
        dataset="dummy/dataset",
        activation_loss_layer=18,
        activation_anchor_weight=0.2,
        activation_anchor_path="/data/anchors.pt",
    ).activation_objective
    assert (alone.weight, alone.readout_path, alone.anchor_weight, alone.anchor_path) == (
        0.0,
        None,
        0.2,
        "/data/anchors.pt",
    )
    assert alone.row_fields == ("anchor_id",)
    both = SFTScriptArguments(
        dataset="dummy/dataset",
        activation_loss_weight=1.0,
        activation_loss_layer=18,
        activation_loss_readout_path="/data/v.pt",
        activation_anchor_weight=0.2,
        activation_anchor_path="/data/anchors.pt",
        activation_anchor_id_field="base_row",
    ).activation_objective
    assert both.row_fields == ("tell_label", "base_row")
    # Anchor weight 0 reads no anchor column, whatever the other anchor fields hold.
    margin_only = SFTScriptArguments(
        dataset="dummy/dataset",
        activation_loss_weight=1.0,
        activation_loss_layer=18,
        activation_loss_readout_path="/data/v.pt",
        activation_anchor_path="/data/anchors.pt",
    ).activation_objective
    assert margin_only.row_fields == ("tell_label",)


def _run_options(**overrides):
    values = {"packing": False, "padding_free": False, "torch_compile": False, "tree_packing": False,
              "token_sources": None, "train_on_completions_only": True, "context_parallel_size": 1,
              "pipeline_parallel_size": 1, "tensor_parallel_size": 1, "activation_loss_weight": 1.0,
              "activation_anchor_weight": 0.0}  # fmt: skip
    return types.SimpleNamespace(**{**values, **overrides})


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"packing": True}, "packing off"),
        ({"padding_free": True}, "padding_free off"),
        ({"tree_packing": True}, "tree_packing off"),
        ({"train_on_completions_only": False}, "train_on_completions_only: true"),
        ({"token_sources": [{"name": "a", "path": "b"}]}, "a dataset of conversations, not token_sources"),
        ({"context_parallel_size": 2}, "context_parallel_size: 1"),
        ({"pipeline_parallel_size": 2}, "pipeline_parallel_size: 1"),
        ({"tensor_parallel_size": 2}, "tensor_parallel_size: 1"),
        ({"torch_compile": True}, "torch_compile off"),
    ],
)
def test_rows_the_term_cannot_pool_are_refused_before_the_load(override, message):
    options = _run_options(**override)
    with pytest.raises(ValueError, match=f"activation_anchor_weight need: {message}"):
        reject_unsupported_activation_loss_options(options, options, options)
    anchor_only = _run_options(**override, activation_loss_weight=0.0, activation_anchor_weight=0.1)
    with pytest.raises(ValueError, match=f"activation_anchor_weight need: {message}"):
        reject_unsupported_activation_loss_options(anchor_only, anchor_only, anchor_only)
    off = _run_options(**override, activation_loss_weight=0.0)
    reject_unsupported_activation_loss_options(off, off, off)


def test_label_column_must_exist_and_hold_only_the_three_labels():
    good = Dataset.from_dict({"prompt": ["a", "b", "c"], LABEL_FIELD: [1, -1, 0]})
    require_row_label_column(DatasetDict({"train": good, "test": good}), LABEL_FIELD, (-1, 0, 1), knob="k")
    with pytest.raises(ValueError, match="the test split holds none"):
        require_row_label_column(
            DatasetDict({"train": good, "test": good.remove_columns(LABEL_FIELD)}), LABEL_FIELD, (-1, 0, 1), knob="k"
        )
    for bad in ([1, 2, 0], [1.0, -1.0, 0.0], ["1", "0", "-1"]):
        rows = Dataset.from_dict({"prompt": ["a", "b", "c"], LABEL_FIELD: bad})
        with pytest.raises(ValueError, match="to be one of"):
            require_row_label_column(DatasetDict({"train": rows}), LABEL_FIELD, (-1, 0, 1), knob="k")


def _anchor_distances(trainer, batch, anchor_path) -> torch.Tensor:
    """``|h - a|^2 / |a|^2`` of each anchored row from ``output_hidden_states``, pooled over its answer words."""
    anchors = load_activation_anchors(anchor_path, HIDDEN, LAYER)
    with torch.no_grad():
        hidden = trainer.model(
            input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], output_hidden_states=True
        ).hidden_states[LAYER + 1]
    distances = []
    for row, anchor_id in enumerate(batch[ANCHOR_FIELD].tolist()):
        if anchor_id == NO_ANCHOR_ID:
            continue
        ids, labels = batch["input_ids"][row].tolist(), batch["labels"][row].tolist()
        start = next(index for index, label in enumerate(labels) if label != -100) + 2
        pooled = hidden[row, start : ids.index(trainer.processing_class.eos_token_id, start)].mean(dim=0)
        distances.append((pooled - anchors[anchor_id]).square().sum() / anchors[anchor_id].square().sum())
    return torch.stack(distances)


def _anchor_objective(anchor_path, *, anchor_weight=1.0):
    return _objective(None, weight=0.0, anchor_weight=anchor_weight, anchor_path=anchor_path)


def test_anchor_id_column_reaches_the_batch_on_its_own_row_and_the_label_column_does_not(
    tmp_path, tokenizer, anchor_path
):
    trainer = _trainer(tmp_path, tokenizer, _anchor_objective(anchor_path))
    batch = _batch(trainer)
    assert set(batch) == {"input_ids", "attention_mask", "labels", ANCHOR_FIELD}
    assert sorted(batch[ANCHOR_FIELD].tolist()) == [-1, -1, -1, -1, 0, 1]
    hello = tokenizer.convert_tokens_to_ids("hello")
    for row, anchor_id in enumerate(batch[ANCHOR_FIELD].tolist()):
        completion = batch["input_ids"][row][batch["labels"][row] != -100].tolist()
        # Both neutral answers open with "hello"; anchor 0 is the one-word answer.
        assert (completion[2] == hello) == (anchor_id != NO_ANCHOR_ID)
        if anchor_id != NO_ANCHOR_ID:
            assert len(completion) - 3 == (1, 3)[anchor_id]


def test_anchor_weight_zero_trains_exactly_as_the_margin_alone(tmp_path, tokenizer, readout_path, anchor_path):
    runs = []
    for name, objective in (
        ("margin", _objective(readout_path)),
        ("anchor_zero", _objective(readout_path, anchor_weight=0.0, anchor_path=anchor_path)),
    ):
        trainer = _trainer(tmp_path / name, tokenizer, objective, max_steps=3)
        assert ANCHOR_FIELD not in trainer.train_dataset.column_names
        trainer.train()
        logs = [entry for entry in trainer.state.log_history if "loss" in entry]
        assert all("activation_anchor_distance" not in entry for entry in logs)
        runs.append(
            ([entry["loss"] for entry in logs], {n: p.detach().clone() for n, p in trainer.model.named_parameters()})
        )
    (margin_losses, margin_weights), (zero_losses, zero_weights) = runs
    assert len(margin_losses) == 3 and margin_losses == zero_losses
    for name, value in margin_weights.items():
        assert torch.equal(value, zero_weights[name]), name


def test_anchor_is_zero_at_the_base_model(tmp_path, tokenizer, anchor_path):
    """An untrained adapter (LoRA's default init, B = 0) leaves the model at its base, where the stored activations
    were read."""
    untrained = {**LORA, "init_lora_weights": True}
    trainer = _trainer(tmp_path, tokenizer, _anchor_objective(anchor_path, anchor_weight=100.0), lora=untrained)
    batch = _batch(trainer)
    trainer.model.eval()
    activation_loss = trainer._activation_loss
    inputs = dict(batch)
    anchor_ids = activation_loss.pop_anchor_ids(inputs)
    assert activation_loss.pop_row_labels(inputs) is None
    with torch.no_grad(), activation_loss.capturing() as captured:
        trainer.model(**inputs)
    terms = activation_loss.terms(captured, inputs["input_ids"], inputs["labels"], None, anchor_ids)
    assert terms.anchor_rows == 2 and terms.rows is None
    assert terms.loss.abs() < 1e-8


def test_anchor_adds_the_weighted_mean_relative_distance_over_anchored_rows(tmp_path, tokenizer, anchor_path):
    weight = 0.5
    trainer = _trainer(tmp_path, tokenizer, _anchor_objective(anchor_path, anchor_weight=weight))
    batch = _batch(trainer)
    trainer.model.eval()
    expected = _anchor_distances(trainer, batch, anchor_path)
    # The randomly initialized adapter has moved the model off its base.
    assert expected.min() > 1e-4
    with torch.no_grad():
        plain = trainer.model(**{k: v for k, v in batch.items() if k != ANCHOR_FIELD}).loss
        loss = trainer.compute_loss(trainer.model, dict(batch))
    torch.testing.assert_close(loss - plain, weight * expected.mean(), atol=1e-6, rtol=1e-4)


def test_anchor_and_margin_add_up_from_one_capture(tmp_path, tokenizer, readout_path, anchor_path):
    both = _objective(readout_path, weight=0.5, anchor_weight=2.0, anchor_path=anchor_path)
    trainer = _trainer(tmp_path, tokenizer, both)
    batch = _batch(trainer)
    trainer.model.eval()
    scores = _scores(trainer, batch, readout_path)
    distances = _anchor_distances(trainer, batch, anchor_path)
    with torch.no_grad():
        plain = trainer.model(**{k: v for k, v in batch.items() if k not in (LABEL_FIELD, ANCHOR_FIELD)}).loss
        loss = trainer.compute_loss(trainer.model, dict(batch))
    signs = batch[LABEL_FIELD].float()
    margin = torch.nn.functional.softplus(MARGIN - signs[signs != 0] * scores[signs != 0]).mean()
    torch.testing.assert_close(loss - plain, 0.5 * margin + 2.0 * distances.mean(), atol=1e-5, rtol=1e-4)


def test_anchor_gradient_comes_from_anchored_rows_and_stops_at_the_hooked_layer(tmp_path, tokenizer, anchor_path):
    trainer = _trainer(tmp_path, tokenizer, _anchor_objective(anchor_path))
    batch = _batch(trainer)
    model = trainer.model.train()
    activation_loss = trainer._activation_loss
    anchor_ids = activation_loss.pop_anchor_ids(batch)
    with activation_loss.capturing() as captured:
        model(**batch)
    terms = activation_loss.terms(captured, batch["input_ids"], batch["labels"], None, anchor_ids)
    terms.loss.backward()
    for name, parameter in model.named_parameters():
        if "lora_" not in name:
            assert parameter.grad is None, name
        elif int(name.split(".layers.")[1].split(".")[0]) <= LAYER:
            assert parameter.grad is not None and parameter.grad.abs().sum() > 0, name
        else:
            assert parameter.grad is None or parameter.grad.abs().sum() == 0, name

    model.zero_grad()
    with activation_loss.capturing() as captured:
        model(**batch)
    skipped = activation_loss.terms(
        captured, batch["input_ids"], batch["labels"], None, torch.full_like(anchor_ids, NO_ANCHOR_ID)
    )
    assert skipped.loss == 0 and skipped.anchor_rows == 0
    skipped.loss.backward()
    assert all(p.grad is None or p.grad.abs().sum() == 0 for p in model.parameters())


def test_a_few_steps_pull_the_anchored_activations_back_toward_the_base(tmp_path, tokenizer, anchor_path):
    trainer = _trainer(tmp_path, tokenizer, _anchor_objective(anchor_path, anchor_weight=200.0), max_steps=12)
    batch = _batch(trainer)
    trainer.model.eval()
    before = _anchor_distances(trainer, batch, anchor_path)
    trainer.train()
    trainer.model.eval()
    after = _anchor_distances(trainer, batch, anchor_path)
    assert (after < 0.5 * before).all()
    logged = [entry for entry in trainer.state.log_history if "activation_anchor_distance" in entry]
    assert len(logged) == 12
    assert logged[-1]["activation_anchor_distance"] < logged[0]["activation_anchor_distance"]
    assert "activation_loss" not in logged[0]

    # The same steps without the anchor leave the rows further from the base than the anchored run does.
    free = _trainer(tmp_path / "free", tokenizer, None, max_steps=12)
    free.train()
    free.model.eval()
    assert (_anchor_distances(free, batch, anchor_path) > after).all()


def test_margin_and_anchor_read_the_text_tower_of_a_mistral3_composite(tmp_path, tokenizer, readout_path):
    """Ministral 3's layout: the decoder layers sit under ``language_model`` beside a Pixtral vision tower, and the
    adapters are targeted at the text tower by regex, as its recipe does."""

    def composite():
        torch.manual_seed(0)
        return tiny_family_model(TINY_MINISTRAL3_VLM_FAMILY, tokenizer)

    anchored = [ROWS[index] for index in ANCHORED_ROWS]
    anchors = read_response_activations(
        composite().eval(),
        tokenizer,
        [_conversation(system, question, answer)[:-1] for system, question, answer, _ in anchored],
        [answer for _, _, answer, _ in anchored],
        layer=LAYER,
        pooling="mean",
        batch_size=2,
    )
    anchor_path = str(tmp_path / "anchors.pt")
    torch.save({ANCHOR_ACTIVATIONS_KEY: anchors, ANCHOR_LAYER_KEY: LAYER}, anchor_path)
    text_tower_lora = {
        "r": 4,
        "lora_alpha": 8,
        "target_modules": r".*language_model\.layers\.\d+\.self_attn\.(q_proj|v_proj)",
    }
    objective = _objective(readout_path, weight=0.5, anchor_weight=2.0, anchor_path=anchor_path)

    # At the base (LoRA's default init) the anchor is zero, so the layer the loss hooks is the one the anchors read.
    untrained = _trainer(tmp_path / "untrained", tokenizer, objective, lora=text_tower_lora, model=composite())
    activation_loss = untrained._activation_loss
    assert (
        activation_loss._layers[0] is untrained._top_level_model().base_model.model.model.language_model.layers[LAYER]
    )
    batch = _batch(untrained)
    untrained.model.eval()
    assert _anchor_distances(untrained, batch, anchor_path).max() < 1e-8
    scores = _scores(untrained, batch, readout_path)
    with torch.no_grad():
        plain = untrained.model(**{k: v for k, v in batch.items() if k not in (LABEL_FIELD, ANCHOR_FIELD)}).loss
        loss = untrained.compute_loss(untrained.model, dict(batch))
    signs = batch[LABEL_FIELD].float()
    margin = torch.nn.functional.softplus(MARGIN - signs[signs != 0] * scores[signs != 0]).mean()
    torch.testing.assert_close(loss - plain, 0.5 * margin, atol=1e-5, rtol=1e-4)

    moved = _trainer(
        tmp_path / "moved",
        tokenizer,
        objective,
        lora={**text_tower_lora, "init_lora_weights": False},
        model=composite(),
    )
    moved.model.eval()
    distances = _anchor_distances(moved, batch, anchor_path)
    assert distances.min() > 1e-4
    moved.model.train()
    inputs = dict(batch)
    row_labels = moved._activation_loss.pop_row_labels(inputs)
    anchor_ids = moved._activation_loss.pop_anchor_ids(inputs)
    with moved._activation_loss.capturing() as captured:
        moved.model(**inputs)
    terms = moved._activation_loss.terms(captured, inputs["input_ids"], inputs["labels"], row_labels, anchor_ids)
    torch.testing.assert_close(terms.anchor_distance_sum / 2, distances.mean(), atol=1e-6, rtol=1e-3)
    terms.loss.backward()
    lora_names = [name for name, _ in moved.model.named_parameters() if "lora_" in name]
    assert lora_names and all("language_model" in name and "vision_tower" not in name for name in lora_names)
    for name, parameter in moved.model.named_parameters():
        if "lora_" not in name:
            assert parameter.grad is None, name
        elif int(name.split(".layers.")[1].split(".")[0]) <= LAYER:
            assert parameter.grad is not None and parameter.grad.abs().sum() > 0, name
        else:
            assert parameter.grad is None or parameter.grad.abs().sum() == 0, name


def test_anchor_file_and_ids_are_checked(tmp_path, tokenizer, anchor_path):
    anchors = load_activation_anchors(anchor_path, HIDDEN, LAYER)
    assert anchors.shape == (2, HIDDEN) and anchors.dtype == torch.float32
    with pytest.raises(ValueError, match="read at decoder layer 3"):
        load_activation_anchors(anchor_path, HIDDEN, LAYER + 1)
    with pytest.raises(ValueError, match="hidden size is 64"):
        load_activation_anchors(anchor_path, 64, LAYER)
    for name, payload, message in (
        ("bare.pt", torch.zeros(2, HIDDEN), "must be a torch-saved dict"),
        ("zero.pt", {ANCHOR_ACTIVATIONS_KEY: torch.zeros(2, HIDDEN)}, "all-zero row"),
        ("nan.pt", {ANCHOR_ACTIVATIONS_KEY: torch.full((2, HIDDEN), float("nan"))}, "non-finite"),
    ):
        torch.save(payload, tmp_path / name)
        with pytest.raises(ValueError, match=message):
            load_activation_anchors(str(tmp_path / name), HIDDEN, LAYER)

    trainer = _trainer(tmp_path, tokenizer, _anchor_objective(anchor_path))
    batch = _batch(trainer)
    missing = {k: v for k, v in batch.items() if k != ANCHOR_FIELD}
    with pytest.raises(ValueError, match="holds no 'anchor_id' column"):
        trainer.compute_loss(trainer.model, missing)
    batch[ANCHOR_FIELD] = batch[ANCHOR_FIELD].clamp_min(0) + 1
    with pytest.raises(ValueError, match="holds rows 0 to 1"):
        trainer.compute_loss(trainer.model, batch)


def test_anchor_id_column_must_exist_and_hold_indices_or_the_absent_id():
    good = Dataset.from_dict({"prompt": ["a", "b", "c"], ANCHOR_FIELD: [0, -1, 7]})
    require_row_index_column(DatasetDict({"train": good, "test": good}), ANCHOR_FIELD, absent=-1, knob="k")
    with pytest.raises(ValueError, match="the test split holds none"):
        require_row_index_column(
            DatasetDict({"train": good, "test": good.remove_columns(ANCHOR_FIELD)}), ANCHOR_FIELD, absent=-1, knob="k"
        )
    for bad in ([0, -2, 1], [0.0, 1.0, -1.0], ["0", "1", "-1"]):
        rows = Dataset.from_dict({"prompt": ["a", "b", "c"], ANCHOR_FIELD: bad})
        with pytest.raises(ValueError, match="an index of 0 or more"):
            require_row_index_column(DatasetDict({"train": rows}), ANCHOR_FIELD, absent=-1, knob="k")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
