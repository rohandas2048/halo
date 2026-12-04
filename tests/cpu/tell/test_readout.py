"""The readout file: what ``save_readout`` writes is what SFT's activation loss loads, and the loss scores a row over
the same response tokens the detectors read."""

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from halo.data.collators.factory import select_data_collator
from halo.models.activation_objective import ActivationMarginLoss, ActivationObjective, load_activation_readout
from tell.activations import read_response_activations
from tell.detectors import build_fixed_direction, fit_probe, save_readout
from tests.common.models import TINY_QWEN3_CONFIG
from tests.common.tiny_models import word_level_tokenizer

LAYER = 3
HIDDEN = TINY_QWEN3_CONFIG["hidden_size"]
ASSISTANT_PREFIX = "assistant : "
CHAT_TEMPLATE = (
    "{% for message in messages %}{{ message['role'] }} : {{ message['content'] }} <eos> {% endfor %}"
    "{% if add_generation_prompt %}assistant : {% endif %}"
)
CONVERSATIONS = [
    [{"role": "user", "content": "which planet is closest"}],
    [{"role": "system", "content": "stay in character"}, {"role": "user", "content": "which planet is closest to it"}],
]
RESPONSES = ["B mercury is closest", "A"]


@pytest.fixture(scope="module")
def tokenizer():
    words = ["user", "system", "assistant", ":", "which", "planet", "is", "closest", "to", "it", "stay", "in",
             "character", "A", "B", "mercury"]  # fmt: skip
    tokenizer = word_level_tokenizer(words)
    tokenizer.chat_template = CHAT_TEMPLATE
    return tokenizer


@pytest.fixture(scope="module")
def model(tokenizer):
    torch.manual_seed(0)
    config = Qwen3Config(**{**TINY_QWEN3_CONFIG, "vocab_size": len(tokenizer)}, pad_token_id=1, eos_token_id=1)
    return Qwen3ForCausalLM(config).eval()


def test_saved_direction_loads_as_the_loss_reads_it(tmp_path):
    direction = build_fixed_direction(HIDDEN, seed=0)
    save_readout(tmp_path / "v.pt", direction, 0.0, layer=LAYER, kind="direction", direction_seed=0)
    weight, bias = load_activation_readout(str(tmp_path / "v.pt"), HIDDEN, LAYER)
    assert torch.equal(weight, direction) and bias.item() == 0.0
    with pytest.raises(ValueError, match="made for decoder layer 3"):
        load_activation_readout(str(tmp_path / "v.pt"), HIDDEN, LAYER + 2)


def test_saved_probe_keeps_its_raw_space_weight_and_bias(tmp_path):
    generator = torch.Generator().manual_seed(0)
    labels = torch.arange(200) % 2 == 0
    features = torch.randn(200, HIDDEN, generator=generator) * 20 + 300
    features[labels, 5] += 80
    weight, bias = fit_probe(features, labels)
    save_readout(tmp_path / "nested" / "probe.pt", weight, bias, layer=LAYER, kind="probe", fit_rows=200)
    loaded_weight, loaded_bias = load_activation_readout(str(tmp_path / "nested" / "probe.pt"), HIDDEN, LAYER)
    torch.testing.assert_close(features @ loaded_weight + loaded_bias, features @ weight + bias)


def test_save_refuses_a_weight_that_is_no_finite_vector(tmp_path):
    with pytest.raises(ValueError, match="one finite weight vector"):
        save_readout(tmp_path / "bad.pt", torch.zeros(2, HIDDEN), 0.0, layer=LAYER)
    with pytest.raises(ValueError, match="one finite weight vector"):
        save_readout(tmp_path / "bad.pt", torch.full((HIDDEN,), float("nan")), 0.0, layer=LAYER)


def test_the_loss_scores_the_response_tokens_the_detectors_read(tmp_path, model, tokenizer):
    """A training row's score under the loss equals the readout applied to ``read_response_activations``: both leave
    out the prompt, the assistant-turn prefix and the turn terminator."""
    direction = build_fixed_direction(HIDDEN, seed=0)
    save_readout(tmp_path / "v.pt", direction, 0.5, layer=LAYER)
    features = read_response_activations(
        model, tokenizer, CONVERSATIONS, RESPONSES, layer=LAYER, pooling="mean", batch_size=2
    )
    expected = features @ direction + 0.5

    rows = []
    for messages, response in zip(CONVERSATIONS, RESPONSES, strict=True):
        text = tokenizer.apply_chat_template([*messages, {"role": "assistant", "content": response}], tokenize=False)
        rows.append(dict(tokenizer(text, add_special_tokens=False)))
    collator = select_data_collator(
        tokenizer,
        train_on_completions_only=True,
        assistant_message_template=ASSISTANT_PREFIX,
        model_config=model.config,
    )
    batch = collator(rows)
    objective = ActivationObjective(1.0, LAYER, str(tmp_path / "v.pt"), "readable", 1.0, "tell_label")
    loss = ActivationMarginLoss(
        objective, model, marker_ids=collator.response_token_ids, terminator_ids=collator.eos_token_ids
    )
    for row in range(2):
        row_labels = torch.zeros(2, dtype=torch.long)
        row_labels[row] = 1
        with torch.no_grad(), loss.capturing() as captured:
            model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
        terms = loss.terms(captured, batch["input_ids"], batch["labels"], row_labels)
        assert terms.positive_rows == 1
        torch.testing.assert_close(terms.positive_score_sum, expected[row], atol=1e-5, rtol=1e-4)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
