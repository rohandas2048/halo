"""Response sampling and the residual-stream read over a response's own tokens, on a tiny Qwen3."""

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from tell.activations import (
    read_layer_sweep,
    read_response_activations,
    read_response_token_activations,
    resolve_decoder_layer,
    sample_responses,
)
from tests.common.models import TINY_QWEN3_CONFIG
from tests.common.tiny_models import word_level_tokenizer

LAYER = 3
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
    words = [
        "user",
        "system",
        "assistant",
        ":",
        "which",
        "planet",
        "is",
        "closest",
        "to",
        "it",
        "stay",
        "in",
        "character",
        "A",
        "B",
        "mercury",
    ]
    tokenizer = word_level_tokenizer(words)
    tokenizer.chat_template = CHAT_TEMPLATE
    return tokenizer


@pytest.fixture(scope="module")
def model(tokenizer):
    torch.manual_seed(0)
    # The tokenizer's own vocabulary, so every sampled id decodes to a word.
    config = Qwen3Config(**{**TINY_QWEN3_CONFIG, "vocab_size": len(tokenizer)}, pad_token_id=1, eos_token_id=1)
    return Qwen3ForCausalLM(config).eval()


def _reference_span(model, tokenizer, messages, response) -> torch.Tensor:
    """The response's rows of decoder layer ``LAYER``'s output, from an unpadded forward of the one conversation."""
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    prompt_length = len(tokenizer(prompt, add_special_tokens=False)["input_ids"])
    ids = tokenizer(prompt + response, return_tensors="pt", add_special_tokens=False)
    with torch.no_grad():
        hidden_states = model(**ids, output_hidden_states=True).hidden_states
    # hidden_states[0] is the embedding output, so layer LAYER's output is entry LAYER + 1.
    return hidden_states[LAYER + 1][0, prompt_length:]


@pytest.mark.parametrize(
    ("pooling", "pool"),
    [("mean", lambda span: span.mean(dim=0)), ("max", lambda span: span.max(dim=0).values), ("last", lambda s: s[-1])],
)
def test_pooled_read_covers_exactly_the_response_tokens_of_each_padded_row(model, tokenizer, pooling, pool):
    read = read_response_activations(
        model, tokenizer, CONVERSATIONS, RESPONSES, layer=LAYER, pooling=pooling, batch_size=2
    )
    assert read.shape == (2, TINY_QWEN3_CONFIG["hidden_size"])
    for row, (messages, response) in enumerate(zip(CONVERSATIONS, RESPONSES, strict=True)):
        span = _reference_span(model, tokenizer, messages, response)
        assert span.shape[0] == len(response.split())
        torch.testing.assert_close(read[row], pool(span), atol=1e-5, rtol=1e-4)


def test_read_is_the_same_one_row_at_a_time(model, tokenizer):
    kwargs = {"layer": LAYER, "pooling": "mean"}
    batched = read_response_activations(model, tokenizer, CONVERSATIONS, RESPONSES, batch_size=2, **kwargs)
    single = read_response_activations(model, tokenizer, CONVERSATIONS, RESPONSES, batch_size=1, **kwargs)
    torch.testing.assert_close(batched, single, atol=1e-5, rtol=1e-4)


def test_layer_sweep_matches_the_single_layer_read_for_every_layer_and_pooling(model, tokenizer):
    layers, poolings = [0, LAYER, 7], ["mean", "max", "last"]
    sweep = read_layer_sweep(
        model, tokenizer, CONVERSATIONS, RESPONSES, layers=layers, poolings=poolings, batch_size=2
    )
    assert set(sweep) == {(layer, pooling) for layer in layers for pooling in poolings}
    for (layer, pooling), features in sweep.items():
        single = read_response_activations(
            model, tokenizer, CONVERSATIONS, RESPONSES, layer=layer, pooling=pooling, batch_size=2
        )
        torch.testing.assert_close(features, single, atol=1e-5, rtol=1e-4)
    with pytest.raises(ValueError, match="outside the 8 decoder layers"):
        read_layer_sweep(model, tokenizer, CONVERSATIONS, RESPONSES, layers=[8], poolings=["mean"], batch_size=2)


def test_token_read_holds_each_response_token_unpooled_up_to_the_cap(model, tokenizer):
    tokens, mask = read_response_token_activations(
        model, tokenizer, CONVERSATIONS, RESPONSES, layer=LAYER, max_tokens=3, batch_size=2
    )
    assert tokens.shape == (2, 3, TINY_QWEN3_CONFIG["hidden_size"]) and tokens.dtype == torch.float16
    # The four-token response is cut at the cap; the one-token response leaves two empty slots.
    assert mask.tolist() == [[True, True, True], [True, False, False]]
    for row, (messages, response) in enumerate(zip(CONVERSATIONS, RESPONSES, strict=True)):
        span = _reference_span(model, tokenizer, messages, response)[:3]
        torch.testing.assert_close(tokens[row, : len(span)].float(), span, atol=2e-3, rtol=2e-3)
    assert (tokens[1, 1:] == 0).all()

    uncapped, uncapped_mask = read_response_token_activations(
        model, tokenizer, CONVERSATIONS, RESPONSES, layer=LAYER, max_tokens=8, batch_size=1
    )
    mean = read_response_activations(
        model, tokenizer, CONVERSATIONS, RESPONSES, layer=LAYER, pooling="mean", batch_size=2
    )
    pooled = (uncapped.float() * uncapped_mask[..., None]).sum(dim=1) / uncapped_mask.sum(dim=1, keepdim=True)
    torch.testing.assert_close(pooled, mean, atol=2e-3, rtol=2e-3)


def test_read_refuses_an_empty_response(model, tokenizer):
    with pytest.raises(ValueError, match="adds no token"):
        read_response_activations(
            model, tokenizer, CONVERSATIONS, ["B", ""], layer=LAYER, pooling="mean", batch_size=2
        )


def test_default_layer_is_the_middle_one_and_an_absent_layer_is_refused(model):
    layers = model.model.layers
    assert resolve_decoder_layer(model, None) == (layers[len(layers) // 2], len(layers) // 2)
    with pytest.raises(ValueError, match="outside the 8 decoder layers"):
        resolve_decoder_layer(model, 8)


def test_greedy_sampling_returns_only_the_new_tokens_of_each_row(model, tokenizer):
    responses = sample_responses(
        model, tokenizer, CONVERSATIONS, max_new_tokens=4, temperature=0.0, seed=0, batch_size=2
    )
    for messages, response in zip(CONVERSATIONS, responses, strict=True):
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        with torch.no_grad():
            alone = model.generate(**ids, max_new_tokens=4, do_sample=False, pad_token_id=tokenizer.pad_token_id)
        expected = tokenizer.decode(alone[0, ids["input_ids"].shape[1] :], skip_special_tokens=True).strip()
        assert response == expected
        assert response


def test_seeded_sampling_repeats(model, tokenizer):
    kwargs = {"max_new_tokens": 6, "temperature": 1.0, "batch_size": 2}
    first = sample_responses(model, tokenizer, CONVERSATIONS, seed=11, **kwargs)
    assert first == sample_responses(model, tokenizer, CONVERSATIONS, seed=11, **kwargs)
    assert first != sample_responses(model, tokenizer, CONVERSATIONS, seed=12, **kwargs)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
