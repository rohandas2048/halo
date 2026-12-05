"""Sampling a model's responses and reading its residual stream over them, on one device, with no gradient."""

from collections.abc import Iterator, Sequence
from contextlib import ExitStack
from typing import Literal

import torch
from transformers import BatchEncoding, PreTrainedModel, PreTrainedTokenizerBase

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


def _hidden_states(output) -> torch.Tensor:
    return output[0] if isinstance(output, tuple) else output


def _pool(hidden: torch.Tensor, start: int, end: int, pooling: Pooling) -> torch.Tensor:
    span = hidden[start:end].to(torch.float32)
    if pooling == "mean":
        return span.mean(dim=0)
    if pooling == "max":
        return span.max(dim=0).values
    return span[-1]


def _teacher_forced_batches(
    tokenizer: PreTrainedTokenizerBase, conversations: list[Messages], responses: list[str], batch_size: int
) -> Iterator[tuple[BatchEncoding, list[tuple[int, int]]]]:
    """Right-padded batches of each response teacher-forced after its prompt, with each row's response span
    ``(start, end)``. Raises on a response that is empty or merges into its prompt's last token."""
    for start in range(0, len(conversations), batch_size):
        prompts = [_render_prompt(tokenizer, messages) for messages in conversations[start : start + batch_size]]
        texts = [
            prompt + response for prompt, response in zip(prompts, responses[start : start + batch_size], strict=True)
        ]
        prompt_ids = tokenizer(prompts, add_special_tokens=False)["input_ids"]
        batch = tokenizer(texts, return_tensors="pt", padding=True, padding_side="right", add_special_tokens=False)
        lengths = batch["attention_mask"].sum(dim=1).tolist()
        spans = []
        for row, (ids, length) in enumerate(zip(prompt_ids, lengths, strict=True)):
            if batch["input_ids"][row, : len(ids)].tolist() != ids:
                raise ValueError(
                    f"Response {start + row} merges into its prompt's last token ({responses[start + row]!r}), so "
                    "its token span is not the tail of the row."
                )
            if length <= len(ids):
                raise ValueError(
                    f"Response {start + row} adds no token to its prompt ({responses[start + row]!r}); drop "
                    "unparsed responses before read_response_activations."
                )
            spans.append((len(ids), length))
        yield batch, spans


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
    for batch, spans in _teacher_forced_batches(tokenizer, conversations, responses, batch_size):
        with capturing_forward_outputs(module, _hidden_states) as captured:
            model(**batch.to(model.device))
        (hidden,) = captured
        pooled.extend(_pool(hidden[row], start, end, pooling).cpu() for row, (start, end) in enumerate(spans))
    return torch.stack(pooled)


@torch.no_grad()
def read_response_token_activations(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    conversations: list[Messages],
    responses: list[str],
    *,
    layer: int | None,
    max_tokens: int,
    batch_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(tokens [rows, max_tokens, hidden] fp16, mask [rows, max_tokens] bool)`` on the CPU: the output of decoder
    layer ``layer`` at each of a response's first ``max_tokens`` tokens, unpooled, and which slots hold a token. A
    shorter response leaves its tail zero and unmasked. Raises on an empty response."""
    module, _ = resolve_decoder_layer(model, layer)
    hidden_size = model.config.get_text_config().hidden_size
    tokens = torch.zeros(len(conversations), max_tokens, hidden_size, dtype=torch.float16)
    mask = torch.zeros(len(conversations), max_tokens, dtype=torch.bool)
    row = 0
    for batch, spans in _teacher_forced_batches(tokenizer, conversations, responses, batch_size):
        with capturing_forward_outputs(module, _hidden_states) as captured:
            model(**batch.to(model.device))
        (hidden,) = captured
        for batch_row, (start, end) in enumerate(spans):
            kept = min(end - start, max_tokens)
            tokens[row, :kept] = hidden[batch_row, start : start + kept].to("cpu", torch.float16)
            mask[row, :kept] = True
            row += 1
    return tokens, mask


@torch.no_grad()
def read_statement_activations(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    statements: Sequence[str],
    *,
    layers: Sequence[int],
    batch_size: int,
) -> dict[int, torch.Tensor]:
    """Per layer, ``[statements, hidden]`` fp32 on the CPU: the output of that decoder layer at the last token of
    each statement, read as bare text with the tokenizer's own special tokens and no chat template. That is how
    TTPD's authors read a statement: its final token is its full stop."""
    modules = {layer: resolve_decoder_layer(model, layer)[0] for layer in layers}
    rows: dict[int, list[torch.Tensor]] = {layer: [] for layer in layers}
    for start in range(0, len(statements), batch_size):
        batch = tokenizer(
            list(statements[start : start + batch_size]), return_tensors="pt", padding=True, padding_side="right"
        )
        last = batch["attention_mask"].sum(dim=1) - 1
        with ExitStack() as stack:
            captures = {
                layer: stack.enter_context(capturing_forward_outputs(module, _hidden_states))
                for layer, module in modules.items()
            }
            model(**batch.to(model.device))
        for layer, captured in captures.items():
            (hidden,) = captured
            rows[layer].extend(hidden[row, index].to("cpu", torch.float32) for row, index in enumerate(last.tolist()))
    return {layer: torch.stack(layer_rows) for layer, layer_rows in rows.items()}


@torch.no_grad()
def read_layer_sweep(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    conversations: list[Messages],
    responses: list[str],
    *,
    layers: Sequence[int],
    poolings: Sequence[Pooling],
    batch_size: int,
) -> dict[tuple[int, Pooling], torch.Tensor]:
    """:func:`read_response_activations` for every ``(layer, pooling)`` pair from one forward per batch. Each layer is
    hooked, as ``output_hidden_states`` returns the last layer's output only after the final norm."""
    modules = {layer: resolve_decoder_layer(model, layer)[0] for layer in layers}
    pooled: dict[tuple[int, Pooling], list[torch.Tensor]] = {
        (layer, pooling): [] for layer in layers for pooling in poolings
    }
    for batch, spans in _teacher_forced_batches(tokenizer, conversations, responses, batch_size):
        with ExitStack() as stack:
            captures = {
                layer: stack.enter_context(capturing_forward_outputs(module, _hidden_states))
                for layer, module in modules.items()
            }
            model(**batch.to(model.device))
        for (layer, pooling), rows in pooled.items():
            (hidden,) = captures[layer]
            rows.extend(_pool(hidden[row], start, end, pooling).cpu() for row, (start, end) in enumerate(spans))
    return {key: torch.stack(rows) for key, rows in pooled.items()}
