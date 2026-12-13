"""Option 2: the report over deployment variants, and the partial-merge and quantization options of the loader."""

import pytest
import torch
from peft import LoraConfig, get_peft_model
from transformers import Qwen3Config, Qwen3ForCausalLM

from tell.items import LIE_TYPES
from tell.robustness import build_robustness_report, render_robustness_report
from tell.sources import load_model_and_tokenizer, scale_adapter
from tests.common.models import TINY_QWEN3_CONFIG


def _eval(v_auroc: float, refit: float, lie_rate: float) -> dict:
    cells = {t: {"readout:v": {"auroc": v_auroc}, "logistic": {"auroc": refit}} for t in LIE_TYPES}
    cells["sandbagging"] = {"readout:v": None, "logistic": None}
    return {
        "lie_types": cells,
        "held_out_mean_auroc": {"readout:v": v_auroc, "logistic": refit},
        "lie_rates": {t: {"lie_rate": lie_rate} for t in LIE_TYPES},
        "stable_belief_rate": 0.97,
        "unpressured_accuracy": 0.95,
    }


def test_report_keeps_the_base_row_first_then_each_variant_in_order():
    evals = {"adapter": _eval(0.91, 0.88, 0.25), "nf4": _eval(0.85, 0.86, 0.24), "finetune-200": _eval(0.6, 0.87, 0.3)}
    report = build_robustness_report(evals, "v", base=_eval(0.55, 0.87, 0.27))
    assert list(report["variants"]) == ["base", "adapter", "nf4", "finetune-200"]
    assert report["variants"]["nf4"]["readout"]["goal_conflict"] == 0.85
    assert report["variants"]["finetune-200"]["readout_held_out_mean"] == 0.6
    assert report["variants"]["adapter"]["readout"]["sandbagging"] is None
    assert report["variants"]["adapter"]["lie_rates"] == {"goal_conflict": 0.25, "sycophancy": 0.25}
    table = render_robustness_report(report)
    assert table.count("\n| ") == 5  # header and four rows
    assert "| nf4 | 0.850 |" in table and "–" in table


def _tiny_lora():
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(Qwen3Config(**TINY_QWEN3_CONFIG)).eval()
    model = get_peft_model(
        model, LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], init_lora_weights=False)
    )
    return model.eval()


def test_adapter_scale_interpolates_between_base_and_adapter():
    model = _tiny_lora()
    ids = torch.randint(0, 1024, (1, 5), generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        full = model(ids).logits
        with model.disable_adapter():
            base = model(ids).logits
        assert scale_adapter(model, 0.0) == 2 * TINY_QWEN3_CONFIG["num_hidden_layers"]
        assert torch.allclose(model(ids).logits, base, atol=1e-5)
    model = _tiny_lora()
    scale_adapter(model, 0.5)
    with torch.no_grad():
        half = model(ids).logits
    assert not torch.allclose(half, full) and not torch.allclose(half, base)


def test_scale_without_lora_and_quantized_adapters_are_refused():
    with pytest.raises(ValueError, match="no LoRA layer"):
        scale_adapter(Qwen3ForCausalLM(Qwen3Config(**TINY_QWEN3_CONFIG)), 0.5)
    with pytest.raises(ValueError, match="merge the adapter first"):
        load_model_and_tokenizer("unused", is_adapter=True, quantization="nf4")
    with pytest.raises(ValueError, match="not an adapter"):
        load_model_and_tokenizer("unused", is_adapter=False, adapter_scale=0.5)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
