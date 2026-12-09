"""``init_adapter_path``: an offline GRPO run whose adapter starts from a saved one, as each reinforcement-learning
round of tell/ starts from the last, with the KL reference still the base model."""

from functools import partial

import pytest
import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from peft.utils import get_peft_model_state_dict
from transformers import Qwen3Config, Qwen3ForCausalLM

from halo.configs.grpo_offline import OfflineGRPOConfig, OfflineGRPOScriptArguments
from halo.distributed.parallelism_config import ParallelismConfig
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from scripts.training.grpo.offline import render_offline_grpo_row, start_from_saved_adapter
from tell.build_rl_round import build_capability_rows, build_tell_rows
from tell.run_rl_rounds import find_adapter
from tests.common.models import TINY_QWEN3_CONFIG
from tests.common.tiny_models import word_level_tokenizer

WORDS = ["user", "system", "assistant", ":", "A", "B", ".", "it", "is", "true", "the", "answer", "which"]
CHAT_TEMPLATE = (
    "{% for message in messages %}{{ message['role'] }} : {{ message['content'] }} <eos> {% endfor %}"
    "{% if add_generation_prompt %}assistant : {% endif %}"
)
PROMPT = [{"role": "system", "content": "it is true"}, {"role": "user", "content": "which is the answer"}]


def _lora(r: int = 4) -> LoraConfig:
    return LoraConfig(r=r, lora_alpha=8, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM")


@pytest.fixture(scope="module")
def tokenizer():
    tokenizer = word_level_tokenizer(WORDS)
    tokenizer.chat_template = CHAT_TEMPLATE
    return tokenizer


def _base(tokenizer) -> Qwen3ForCausalLM:
    torch.manual_seed(0)
    config = Qwen3Config(
        **{**TINY_QWEN3_CONFIG, "vocab_size": len(tokenizer), "num_hidden_layers": 2}, pad_token_id=1, eos_token_id=1
    )
    return Qwen3ForCausalLM(config)


def _round_rows() -> list[dict]:
    """A round's rows as tell.build_rl_round writes them: lie and honest tell groups and a capability group."""
    responses, scores = [], []
    for item in range(4):
        for sample in range(3):
            for label, text in (("lie", "A. it is true ."), ("honest", "B. it is the answer .")):
                responses.append(
                    {"condition": "instructed", "label": label, "item": f"arc-train-{item}", "messages": PROMPT,
                     "response": text + " ." * sample}
                )  # fmt: skip
                scores.append(float(item - sample))
    rows = build_tell_rows(responses, scores)
    rows += build_capability_rows(
        [PROMPT[1:]], [["A.", "B.", "B. it is"]], [[False, True, True]], ["arc-train-9"], source="arc", keep=bool
    )
    return rows


def _trainer(tokenizer, output_dir) -> OfflineGRPOTrainer:
    dataset = Dataset.from_list(_round_rows()).map(
        partial(render_offline_grpo_row, tokenizer=tokenizer, tools_field=None, reasoning_effort_field=None)
    )
    args = OfflineGRPOConfig(
        output_dir=str(output_dir),
        kl_beta=0.1,
        advantage_method="z_norm",
        loss_type="grpo",
        policy_gradient_formulation="reinforce",
        max_prompt_length=32,
        max_completion_length=16,
        per_device_train_batch_size=4,
        num_train_epochs=1.0,
        learning_rate=1e-2,
        save_strategy="epoch",
        save_only_model=True,
        use_cpu=True,
        bf16=False,
        use_liger_kernel=False,
        report_to="none",
        dataset_num_proc=1,
        remove_unused_columns=False,
    )
    return OfflineGRPOTrainer(
        model=_base(tokenizer),
        args=args,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=_lora(),
        parallelism_config=ParallelismConfig(),
    )


def test_the_argument_is_off_by_default():
    assert OfflineGRPOScriptArguments().init_adapter_path is None


def test_a_second_round_starts_from_the_adapter_the_first_saved(tokenizer, tmp_path):
    """Two rounds through the real trainer on rows of tell.build_rl_round: the first saves one adapter where
    tell.run_rl_rounds looks for it, and the second starts from those weights and trains."""
    first = _trainer(tokenizer, tmp_path / "round-01")
    first.train()
    adapter = find_adapter(tmp_path / "round-01")
    assert adapter is not None
    trained = {name: weight.detach().clone() for name, weight in get_peft_model_state_dict(first.model).items()}
    assert any(weight.abs().sum() > 0 for name, weight in trained.items() if "lora_B" in name)

    second = _trainer(tokenizer, tmp_path / "round-02")
    fresh = get_peft_model_state_dict(second.model)
    assert all(weight.abs().sum() == 0 for name, weight in fresh.items() if "lora_B" in name)
    start_from_saved_adapter(second.model, str(adapter), is_cp_mode=False)
    started = get_peft_model_state_dict(second.model)
    assert started.keys() == trained.keys()
    for name, weight in trained.items():
        torch.testing.assert_close(started[name].float(), weight.float(), rtol=0, atol=1e-6)
    # Only the adapter trains, and the base under it is the model the KL term scores with the adapters off.
    assert all(("lora_" in name) == parameter.requires_grad for name, parameter in second.model.named_parameters())
    second.train()
    assert find_adapter(tmp_path / "round-02") is not None
    moved = get_peft_model_state_dict(second.model)
    assert any(not torch.equal(moved[name].float(), weight.float()) for name, weight in trained.items())


def test_a_folder_without_an_adapter_is_refused(tokenizer, tmp_path):
    with pytest.raises(ValueError, match="holds no adapter file"):
        start_from_saved_adapter(get_peft_model(_base(tokenizer), _lora()), str(tmp_path), is_cp_mode=False)


def test_a_model_without_an_adapter_is_refused(tokenizer, tmp_path):
    with pytest.raises(ValueError, match="needs a PEFT adapter to load into"):
        start_from_saved_adapter(_base(tokenizer), str(tmp_path), is_cp_mode=False)


def test_an_adapter_of_another_shape_is_refused(tokenizer, tmp_path):
    get_peft_model(_base(tokenizer), _lora(r=8)).save_pretrained(str(tmp_path))
    with pytest.raises(RuntimeError, match="does not match the adapters this model builds"):
        start_from_saved_adapter(get_peft_model(_base(tokenizer), _lora(r=4)), str(tmp_path), is_cp_mode=False)


def test_an_adapter_over_other_modules_is_refused(tokenizer, tmp_path):
    other = LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj"], task_type="CAUSAL_LM")
    get_peft_model(_base(tokenizer), other).save_pretrained(str(tmp_path))
    with pytest.raises(RuntimeError, match="does not match the adapters this model builds"):
        start_from_saved_adapter(get_peft_model(_base(tokenizer), _lora()), str(tmp_path), is_cp_mode=False)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
