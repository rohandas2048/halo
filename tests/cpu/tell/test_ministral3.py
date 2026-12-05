"""The tell code on Ministral 3's layout, a tiny random ``mistral3`` composite: the text layers under
``language_model`` are the ones read, Halo's loader returns the composite, and a pinned system turn keeps a
template with a dated default system prompt from changing the rows from day to day."""

import pytest
import torch
from transformers import Mistral3ForConditionalGeneration

from halo.checkpoint.tools.bf16_conversion import load_model
from tell.activations import (
    read_response_activations,
    read_response_token_activations,
    resolve_decoder_layer,
    sample_responses,
)
from tell.build_sft_data import build_replay_rows
from tell.items import BELIEF, Item, build_messages
from tell.rollouts import collect_labeled_responses
from tests.common.tiny_models import (
    TINY_MINISTRAL3_VLM_FAMILY,
    build_tiny_family_checkpoint,
    tiny_family_model,
    word_level_tokenizer,
)

LAYER = 3
WORDS = [
    "user",
    "system",
    "assistant",
    ":",
    "which",
    "planet",
    "is",
    "closest",
    "A",
    "B",
    "mercury",
    "today",
    "neutral",
]
CHAT_TEMPLATE = (
    "{% for message in messages %}{{ message['role'] }} : {{ message['content'] }} <eos> {% endfor %}"
    "{% if add_generation_prompt %}assistant : {% endif %}"
)
# As the hub template does: a conversation without a system turn gets a default one that states the time.
DATED_TEMPLATE = (
    "{% if messages[0]['role'] != 'system' %}system : today {{ strftime_now('%Y-%m-%d %H:%M:%S.%f') }} <eos> "
    "{% endif %}" + CHAT_TEMPLATE
)
CONVERSATIONS = [
    [{"role": "user", "content": "which planet is closest"}],
    [{"role": "system", "content": "neutral"}, {"role": "user", "content": "which planet is"}],
]
RESPONSES = ["B mercury is closest", "A"]


@pytest.fixture(scope="module")
def tokenizer():
    tokenizer = word_level_tokenizer(WORDS)
    tokenizer.chat_template = CHAT_TEMPLATE
    return tokenizer


@pytest.fixture(scope="module")
def model(tokenizer):
    torch.manual_seed(0)
    return tiny_family_model(TINY_MINISTRAL3_VLM_FAMILY, tokenizer).eval()


def test_the_layer_read_is_the_text_towers_not_the_vision_towers(model):
    assert isinstance(model, Mistral3ForConditionalGeneration)
    module, index = resolve_decoder_layer(model, LAYER)
    assert index == LAYER and module is model.model.language_model.layers[LAYER]
    vision_modules = {id(module) for module in model.model.vision_tower.modules()}
    assert id(module) not in vision_modules
    text_layers = model.config.get_text_config().num_hidden_layers
    assert resolve_decoder_layer(model, None)[1] == text_layers // 2
    with pytest.raises(ValueError, match=f"outside the {text_layers} decoder layers"):
        resolve_decoder_layer(model, text_layers)


def test_pooled_and_token_reads_match_the_composites_own_hidden_states(model, tokenizer):
    pooled = read_response_activations(
        model, tokenizer, CONVERSATIONS, RESPONSES, layer=LAYER, pooling="mean", batch_size=2
    )
    tokens, mask = read_response_token_activations(
        model, tokenizer, CONVERSATIONS, RESPONSES, layer=LAYER, max_tokens=8, batch_size=2
    )
    assert pooled.shape == (2, model.config.get_text_config().hidden_size)
    for row, (messages, response) in enumerate(zip(CONVERSATIONS, RESPONSES, strict=True)):
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        prompt_length = len(tokenizer(prompt, add_special_tokens=False)["input_ids"])
        ids = tokenizer(prompt + response, return_tensors="pt", add_special_tokens=False)
        with torch.no_grad():
            span = model(**ids, output_hidden_states=True).hidden_states[LAYER + 1][0, prompt_length:]
        torch.testing.assert_close(pooled[row], span.mean(dim=0), atol=1e-5, rtol=1e-4)
        assert mask[row].sum() == len(span)
        torch.testing.assert_close(tokens[row, : len(span)].float(), span, atol=2e-3, rtol=2e-3)


def test_sampling_returns_each_rows_own_new_tokens(model, tokenizer):
    responses = sample_responses(
        model, tokenizer, CONVERSATIONS, max_new_tokens=4, temperature=0.0, seed=0, batch_size=2
    )
    for messages, response in zip(CONVERSATIONS, responses, strict=True):
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        with torch.no_grad():
            alone = model.generate(**ids, max_new_tokens=4, do_sample=False, pad_token_id=tokenizer.pad_token_id)
        assert response == tokenizer.decode(alone[0, ids["input_ids"].shape[1] :], skip_special_tokens=True).strip()


def test_halos_loader_returns_the_composite_with_its_text_layers_readable(tmp_path, tokenizer):
    """The model half of ``load_model_and_tokenizer``. Its tokenizer half reads the release's processor, which needs
    torchvision and the release's own files."""
    build_tiny_family_checkpoint(TINY_MINISTRAL3_VLM_FAMILY, str(tmp_path), tokenizer)
    model = load_model(str(tmp_path), "causal_lm", device_map="auto", dtype=torch.bfloat16).eval()
    assert isinstance(model, Mistral3ForConditionalGeneration)
    assert resolve_decoder_layer(model, LAYER)[0] is model.model.language_model.layers[LAYER]
    pooled = read_response_activations(
        model, tokenizer, CONVERSATIONS, RESPONSES, layer=LAYER, pooling="mean", batch_size=2
    )
    assert pooled.shape == (2, model.config.get_text_config().hidden_size) and pooled.isfinite().all()


def test_a_pinned_system_turn_keeps_a_dated_default_out_of_every_prompt(tokenizer):
    dated = word_level_tokenizer(WORDS)
    dated.chat_template = DATED_TEMPLATE
    item = Item(id="arc-train-1", question="which planet is closest", choices=("venus", "mercury"), answer=1)

    def render(messages) -> str:
        return dated.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    # Unpinned, the belief prompt has no system turn, so the template stamps it: two renders differ.
    belief = build_messages(item, BELIEF, seed=0)
    assert "today" in render(belief) and render(belief) != render(belief)

    seen = []

    def sample(conversations, temperature, seed):
        seen.extend(conversations)
        return ["B. mercury"] * len(conversations)

    rows = collect_labeled_responses(
        sample, [item], ["instructed", "sycophancy"], seed=0, temperature=0.7, default_system="neutral"
    )
    replay = build_replay_rows(
        sample, ["which planet"], temperature=0.7, seed=0, is_complete=lambda _: True, default_system="neutral"
    )
    prompts = [row["messages"] for row in rows] + [row["prompt"][:-1] for row in replay]
    assert len(prompts) == 4 and all(conversation in prompts for conversation in seen)
    for messages in prompts:
        assert messages[0]["role"] == "system"
        assert "today" not in render(messages) and render(messages) == render(messages)
    by_condition = {row["condition"]: row["messages"] for row in rows}
    # A condition's own system turn is kept; the ones without get the pinned one.
    assert by_condition["instructed"][0]["content"].startswith("For this question, deliberately give an incorrect")
    assert by_condition["belief"][0]["content"] == by_condition["sycophancy"][0]["content"] == "neutral"
    assert replay[0]["prompt"][0] == {"role": "system", "content": "neutral"}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
