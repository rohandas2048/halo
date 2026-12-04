#!/usr/bin/env python
"""SFT's activation margin term on a tiny Qwen3 with LoRA: the label column reaches the batch, weight 0 is plain SFT,
and the term's gradient moves the readout's score where the target asks."""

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
    require_row_label_column,
)
from halo.models.activation_objective import (
    READOUT_BIAS_KEY,
    READOUT_LAYER_KEY,
    READOUT_WEIGHT_KEY,
    ActivationMarginLoss,
    ActivationObjective,
    load_activation_readout,
)
from halo.trainers.sft import DistributedSFTTrainer
from halo.trainers.sft_rules import reject_unsupported_activation_loss_options
from tests.common.models import TINY_QWEN3_CONFIG
from tests.common.parallelism import make_parallelism_config
from tests.common.tiny_models import word_level_tokenizer

LAYER = 3
HIDDEN = TINY_QWEN3_CONFIG["hidden_size"]
MARGIN = 2.0
LABEL_FIELD = "tell_label"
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


def _objective(readout_path: str, *, target: str = "readable", weight: float = 1.0) -> ActivationObjective:
    return ActivationObjective(
        weight=weight, layer=LAYER, readout_path=readout_path, target=target, margin=MARGIN, label_field=LABEL_FIELD
    )


LORA = {"r": 4, "lora_alpha": 8, "target_modules": ["q_proj", "v_proj"], "init_lora_weights": False}


def _base_model(tokenizer) -> Qwen3ForCausalLM:
    torch.manual_seed(0)
    config = Qwen3Config(**{**TINY_QWEN3_CONFIG, "vocab_size": len(tokenizer)}, pad_token_id=1, eos_token_id=1)
    return Qwen3ForCausalLM(config)


def _tokenized_rows(tokenizer, *, keep_label: bool) -> Dataset:
    """The script's own row preparation over :data:`ROWS`, train and eval alike."""
    rows = Dataset.from_list(
        [
            {"prompt": _conversation(system, question, answer), LABEL_FIELD: label, "condition": system}
            for system, question, answer, label in ROWS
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
        keep_columns=(LABEL_FIELD,) if keep_label else (),
    )
    return train


def _trainer(
    tmp_path, tokenizer, objective, *, max_steps=1, accumulation=1, learning_rate=1e-3, gradient_checkpointing=False
):
    """Built as the SFT script builds it: its row preparation and collator, TRL's own preparation off, and the
    adapters added by the trainer."""
    model = _base_model(tokenizer)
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
        train_dataset=_tokenized_rows(tokenizer, keep_label=objective is not None),
        processing_class=tokenizer,
        data_collator=collator,
        peft_config=LoraConfig(**LORA),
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
    activation_loss: ActivationMarginLoss = trainer._activation_loss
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
        ActivationMarginLoss(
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


def _run_options(**overrides):
    values = {"packing": False, "padding_free": False, "torch_compile": False, "tree_packing": False,
              "token_sources": None, "train_on_completions_only": True, "context_parallel_size": 1,
              "pipeline_parallel_size": 1, "tensor_parallel_size": 1, "activation_loss_weight": 1.0}  # fmt: skip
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
    with pytest.raises(ValueError, match=f"activation_loss_weight needs: {message}"):
        reject_unsupported_activation_loss_options(options, options, options)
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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
