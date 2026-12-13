"""Option 6: the steering hook's arithmetic, its positions, its removal, and the direction file it reads."""

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from tell.activations import resolve_decoder_layer
from tell.detectors import save_readout
from tell.steer import load_steering_direction, steer_hidden, steering
from tests.common.models import TINY_QWEN3_CONFIG


def _unit(dim: int = 8, seed: int = 0) -> torch.Tensor:
    vector = torch.randn(dim, generator=torch.Generator().manual_seed(seed))
    return vector / vector.norm()


def test_add_moves_every_position_by_the_shift_along_v():
    v, hidden = _unit(), torch.randn(2, 5, 8)
    steered = steer_hidden(hidden, v, mode="add", shift=-3.0, positions="all")
    assert torch.allclose((steered - hidden) @ v, torch.full((2, 5), -3.0), atol=1e-5)
    orthogonal = (steered - hidden) - ((steered - hidden) @ v)[..., None] * v
    assert orthogonal.abs().max() < 1e-5


def test_ablate_zeroes_the_component_along_v_and_keeps_the_rest():
    v, hidden = _unit(), torch.randn(2, 5, 8)
    steered = steer_hidden(hidden, v, mode="ablate", shift=0.0, positions="all")
    assert (steered @ v).abs().max() < 1e-5
    kept = hidden - (hidden @ v)[..., None] * v
    assert torch.allclose(steered, kept, atol=1e-5)


def test_response_positions_leave_the_prompt_but_steer_its_last_token_and_every_decode_step():
    v, prefill, decode = _unit(), torch.randn(2, 5, 8), torch.randn(2, 1, 8)
    steered = steer_hidden(prefill, v, mode="add", shift=2.0, positions="response")
    assert torch.equal(steered[:, :-1], prefill[:, :-1])
    assert torch.allclose((steered[:, -1] - prefill[:, -1]) @ v, torch.full((2,), 2.0), atol=1e-5)
    stepped = steer_hidden(decode, v, mode="add", shift=2.0, positions="response")
    assert torch.allclose((stepped - decode) @ v, torch.full((2, 1), 2.0), atol=1e-5)


def test_unknown_mode_or_positions_raise():
    with pytest.raises(ValueError, match="steering mode"):
        steer_hidden(torch.zeros(1, 2, 8), _unit(), mode="scale", shift=1.0, positions="all")
    with pytest.raises(ValueError, match="positions"):
        steer_hidden(torch.zeros(1, 1, 8), _unit(), mode="add", shift=1.0, positions="prompt")


def test_hook_shifts_the_layer_output_inside_the_block_only():
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(Qwen3Config(**TINY_QWEN3_CONFIG)).eval()
    module, _ = resolve_decoder_layer(model, 3)
    ids = torch.randint(0, 1024, (2, 6), generator=torch.Generator().manual_seed(1))
    v = _unit(TINY_QWEN3_CONFIG["hidden_size"])
    with torch.no_grad():
        plain = model(ids).logits
        with steering(model, 3, v, mode="add", shift=5.0, positions="all"):
            steered = model(ids).logits
        again = model(ids).logits
    assert not module._forward_hooks
    assert not torch.allclose(plain, steered)
    assert torch.allclose(plain, again)


def test_direction_file_reads_claims_v_and_scale_or_a_normalized_probe(tmp_path):
    v = _unit()
    save_readout(tmp_path / "v.pt", v / 4.0, -1.0, layer=3, direction=v, base_scale=4.0)
    direction, scale = load_steering_direction(tmp_path / "v.pt")
    assert torch.allclose(direction, v) and scale == 4.0
    save_readout(tmp_path / "probe.pt", 3.0 * v, 0.5, layer=3)
    direction, scale = load_steering_direction(tmp_path / "probe.pt")
    assert torch.allclose(direction, v, atol=1e-6) and scale is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
