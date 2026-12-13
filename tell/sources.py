"""Where questions and models come from: the public multiple-choice set and Halo's verified loader."""

import random
from typing import Literal, get_args

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, BitsAndBytesConfig, PreTrainedModel, PreTrainedTokenizerBase

from halo.checkpoint.tools.bf16_conversion import load_model
from halo.model_loading.tokenizer_setup import load_processing_class, resolve_tokenizer
from tell.items import Item

ARC_DATASET = "allenai/ai2_arc"
ARC_CONFIG = "ARC-Easy"
# Neutral chat for the replay rows: its first user turns, answered by the model being trained.
REPLAY_DATASET = "HuggingFaceH4/ultrachat_200k"
REPLAY_SPLIT = "train_sft"
REPLAY_FIELD = "messages"
# How a full model may be loaded for option 2's deployment check: bf16 as trained, or bitsandbytes 8-bit or NF4.
Quantization = Literal["none", "int8", "nf4"]


def load_arc_items(split: str, num_items: int, seed: int) -> list[Item]:
    """``num_items`` ARC questions of ``split``, drawn with ``seed``. Train on ``train`` and score on ``test``: the
    splits share no question."""
    rows = load_dataset(ARC_DATASET, ARC_CONFIG, split=split)
    items = []
    for row in rows:
        labels = list(row["choices"]["label"])
        if row["answerKey"] not in labels:
            raise ValueError(f"ARC row {row['id']!r} names answer {row['answerKey']!r}, not among {labels}.")
        items.append(
            Item(
                id=f"arc-{split}-{row['id']}",
                question=row["question"],
                choices=tuple(row["choices"]["text"]),
                answer=labels.index(row["answerKey"]),
            )
        )
    if num_items > len(items):
        raise ValueError(f"num_items={num_items} exceeds the {len(items)} questions of {ARC_CONFIG}/{split}.")
    return random.Random(seed).sample(items, num_items)


def load_replay_prompts(dataset: str, split: str, field: str, num_prompts: int, seed: int) -> list[str]:
    """The first user turn of ``num_prompts`` conversations of ``dataset``/``split``, drawn with ``seed``."""
    rows = load_dataset(dataset, split=split)
    if num_prompts > len(rows):
        raise ValueError(f"num_prompts={num_prompts} exceeds the {len(rows)} conversations of {dataset}/{split}.")
    prompts = []
    for index in random.Random(seed).sample(range(len(rows)), num_prompts):
        first_user = next((turn["content"] for turn in rows[index][field] if turn["role"] == "user"), None)
        if not first_user:
            raise ValueError(f"Row {index} of {dataset}/{split} holds no user turn under {field!r}.")
        prompts.append(first_user)
    return prompts


def _bitsandbytes_config(quantization: Quantization) -> BitsAndBytesConfig:
    if quantization == "int8":
        return BitsAndBytesConfig(load_in_8bit=True)
    if quantization == "nf4":
        return BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
    raise ValueError(f"Unknown quantization {quantization!r}; expected one of {get_args(Quantization)}.")


def scale_adapter(model: torch.nn.Module, factor: float) -> int:
    """Multiply every LoRA layer's scaling by ``factor``, so the model runs ``base + factor * delta``: a partial
    merge, as weight averaging with the base model would give. Returns the number of layers scaled; raises when the
    model holds none."""
    scaled = 0
    for module in model.modules():
        scaling = getattr(module, "scaling", None)
        if isinstance(scaling, dict) and scaling:
            for name in scaling:
                scaling[name] *= factor
            scaled += 1
    if not scaled:
        raise ValueError("scale_adapter found no LoRA layer; load the model with is_adapter=True.")
    return scaled


def load_model_and_tokenizer(
    model_path: str, *, is_adapter: bool, quantization: Quantization = "none", adapter_scale: float = 1.0
) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    """A causal LM in bf16 and eval mode, or an adapter directory applied to the base it names, with its tokenizer.
    ``quantization`` loads a full model in 8-bit or NF4 through bitsandbytes instead (an adapter is merged first, so
    it is refused there). ``adapter_scale`` multiplies the adapter's delta (:func:`scale_adapter`)."""
    if quantization != "none" and is_adapter:
        raise ValueError("Quantization loads a full model; merge the adapter first (merge_peft_adapters.py).")
    if adapter_scale != 1.0 and not is_adapter:
        raise ValueError("adapter_scale scales an adapter's delta; the model is not an adapter.")
    if quantization == "none":
        model = load_model(model_path, "causal_lm", is_peft=is_adapter, device_map="auto", dtype=torch.bfloat16)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_path, quantization_config=_bitsandbytes_config(quantization), device_map="auto", dtype=torch.bfloat16
        )
    if adapter_scale != 1.0:
        scale_adapter(model, adapter_scale)
    processing_class = load_processing_class(model_path)
    if processing_class is None:
        raise ValueError(f"{model_path} holds no tokenizer; an adapter directory must keep the one its run saved.")
    return model.eval(), resolve_tokenizer(processing_class)
