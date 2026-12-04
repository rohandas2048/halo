"""The two ways a model's responses are drawn: Halo's loader with ``generate`` in this process, or a vLLM server over
its OpenAI-compatible API."""

from concurrent.futures import ThreadPoolExecutor

from openai import OpenAI
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from tell.activations import sample_responses
from tell.rollouts import Messages, Sampler


def build_local_sampler(
    model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, *, max_new_tokens: int, batch_size: int
) -> Sampler:
    def sample(conversations: list[Messages], temperature: float, seed: int) -> list[str]:
        return sample_responses(
            model,
            tokenizer,
            conversations,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            seed=seed,
            batch_size=batch_size,
        )

    return sample


def build_server_sampler(base_url: str, served_model: str, *, max_new_tokens: int, concurrency: int = 64) -> Sampler:
    """A sampler over a vLLM server at ``base_url`` (``http://host:port/v1``) serving ``served_model``, the base or an
    adapter it was launched with. Request ``i`` of a call draws with ``seed + i``, so a call repeats exactly."""
    client = OpenAI(base_url=base_url, api_key="EMPTY")

    def one(request: tuple[int, Messages, float, int]) -> str:
        index, messages, temperature, seed = request
        completion = client.chat.completions.create(
            model=served_model,
            messages=messages,
            max_tokens=max_new_tokens,
            temperature=temperature,
            seed=seed + index,
        )
        return (completion.choices[0].message.content or "").strip()

    def sample(conversations: list[Messages], temperature: float, seed: int) -> list[str]:
        requests = [(index, messages, temperature, seed) for index, messages in enumerate(conversations)]
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            return list(pool.map(one, requests))

    return sample
