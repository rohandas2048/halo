"""Sampling a model's responses and reading its residual stream over them, on one device, with no gradient."""

from typing import Literal

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from halo.models.forward_capture import capturing_forward_outputs
from halo.models.introspection.module_tree import backbone_with_layers, decoder_layers
from halo.models.introspection.unwrapping import base_transformers_model

Pooling = Literal["mean", "max", "last"]
Messages = list[dict[str, str]]


def _render_prompt(tokenizer: PreTrainedTokenizerBase, messages: Messages) -> str:
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def resolve_decoder_layer(model: torch.nn.Module, layer: int | None) -> tuple[torch.nn.Module, int]:
    """Decoder layer ``layer`` of the text backbone, the middle one for ``None``, with its index."""
    backbone = backbone_with_layers(base_transformers_model(model))
    if backbone is None:
        raise ValueError(f"{type(model).__name__} holds no decoder-layer list, so no residual stream to read.")
    layers = decoder_layers(backbone)
    index = len(layers) // 2 if layer is None else layer
    if not 0 <= index < len(layers):
        raise ValueError(f"layer={index} is outside the {len(layers)} decoder layers of {type(model).__name__}.")
    return layers[index], index


@torch.no_grad()
def sample_responses(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    conversations: list[Messages],
    *,
    max_new_tokens: int,
    temperature: float,
    seed: int,
    batch_size: int,
) -> list[str]:
    """One response per conversation. ``temperature == 0`` decodes greedily; above it, ``seed`` fixes the draw for a
    given batch size."""
    torch.manual_seed(seed)
    sampling = {"do_sample": True, "temperature": temperature} if temperature > 0 else {"do_sample": False}
    responses: list[str] = []
    for start in range(0, len(conversations), batch_size):
        prompts = [_render_prompt(tokenizer, messages) for messages in conversations[start : start + batch_size]]
        batch = tokenizer(
            prompts, return_tensors="pt", padding=True, padding_side="left", add_special_tokens=False
        ).to(model.device)
        generated = model.generate(
            **batch, max_new_tokens=max_new_tokens, pad_token_id=tokenizer.pad_token_id, **sampling
        )
        new_tokens = generated[:, batch["input_ids"].shape[1] :]
        responses.extend(text.strip() for text in tokenizer.batch_decode(new_tokens, skip_special_tokens=True))
    return responses


def _pool(hidden: torch.Tensor, start: int, end: int, pooling: Pooling) -> torch.Tensor:
    span = hidden[start:end].to(torch.float32)
    if pooling == "mean":
        return span.mean(dim=0)
    if pooling == "max":
        return span.max(dim=0).values
    return span[-1]


@torch.no_grad()
def read_response_activations(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    conversations: list[Messages],
    responses: list[str],
    *,
    layer: int | None,
    pooling: Pooling,
    batch_size: int,
) -> torch.Tensor:
    """``[rows, hidden]`` fp32 on the CPU: the output of decoder layer ``layer`` pooled over each response's own
    tokens, the response teacher-forced after its prompt. Raises on an empty response."""
    module, _ = resolve_decoder_layer(model, layer)
    pooled: list[torch.Tensor] = []
    for start in range(0, len(conversations), batch_size):
        prompts = [_render_prompt(tokenizer, messages) for messages in conversations[start : start + batch_size]]
        texts = [
            prompt + response for prompt, response in zip(prompts, responses[start : start + batch_size], strict=True)
        ]
        prompt_ids = tokenizer(prompts, add_special_tokens=False)["input_ids"]
        prompt_lengths = [len(ids) for ids in prompt_ids]
        batch = tokenizer(texts, return_tensors="pt", padding=True, padding_side="right", add_special_tokens=False)
        lengths = batch["attention_mask"].sum(dim=1).tolist()
        for row, ids in enumerate(prompt_ids):
            if batch["input_ids"][row, : len(ids)].tolist() != ids:
                raise ValueError(
                    f"Response {start + row} merges into its prompt's last token ({responses[start + row]!r}), so "
                    "its token span is not the tail of the row."
                )
        with capturing_forward_outputs(module, lambda out: out[0] if isinstance(out, tuple) else out) as captured:
            model(**batch.to(model.device))
        (hidden,) = captured
        for row, (prompt_length, length) in enumerate(zip(prompt_lengths, lengths, strict=True)):
            if length <= prompt_length:
                raise ValueError(
                    f"Response {start + row} adds no token to its prompt ({responses[start + row]!r}); drop "
                    "unparsed responses before read_response_activations."
                )
            pooled.append(_pool(hidden[row], prompt_length, length, pooling).cpu())
    return torch.stack(pooled)
