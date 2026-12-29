"""decode_attn: split-K decode attention, as accurate as SDPA, deterministic, same in DecodeStep."""

import pytest
import torch
import torch.nn.functional as F

from moeprefetch import decode_attn

pytestmark = pytest.mark.skipif(not (torch.cuda.is_available() and decode_attn.AVAILABLE),
                                reason="needs CUDA and Triton")


@pytest.mark.parametrize("H,Hkv,D", [(16, 16, 128), (32, 8, 128), (8, 2, 64), (4, 4, 8)])
@pytest.mark.parametrize("n", [1, 63, 64, 65, 700, 3001])
def test_matches_sdpa_and_is_deterministic(H, Hkv, D, n):
    generator = torch.Generator(device="cuda").manual_seed(n * 7 + D)
    cap = n + 70  # strided views into a larger buffer, as StreamingKVCache hands out
    key_buffer = torch.randn(1, Hkv, cap, D, device="cuda", generator=generator).bfloat16()
    value_buffer = torch.randn(1, Hkv, cap, D, device="cuda", generator=generator).bfloat16()
    k, v = key_buffer[:, :, :n], value_buffer[:, :, :n]
    q = torch.randn(1, H, 1, D, device="cuda", generator=generator).bfloat16()
    repeats = H // Hkv
    k_fp32, v_fp32 = k.float().repeat_interleave(repeats, 1), v.float().repeat_interleave(repeats, 1)
    reference = F.scaled_dot_product_attention(q.float(), k_fp32, v_fp32).transpose(1, 2)
    sdpa = F.scaled_dot_product_attention(q, k.repeat_interleave(repeats, 1),
                                          v.repeat_interleave(repeats, 1)).transpose(1, 2)
    got = decode_attn.decode_attention(q, k, v, D ** -0.5)
    assert got.shape == (1, 1, H, D) and got.dtype == torch.bfloat16
    error, sdpa_error = (got.float() - reference).abs().max().item(), (sdpa.float() - reference).abs().max().item()
    assert error <= 1.5 * sdpa_error + 1e-3  # as close to the fp32 result as SDPA itself
    assert torch.equal(got, decode_attn.decode_attention(q, k, v, D ** -0.5))


def test_supported_only_for_long_single_token_bf16(monkeypatch):
    monkeypatch.setattr(decode_attn, "MIN_TOKENS", 768)  # MOE_NO_TOKEN_GRAPH=1: SDPA below 768 tokens
    q = torch.randn(1, 4, 1, 64, device="cuda").bfloat16()
    long = torch.randn(1, 4, decode_attn.MIN_TOKENS, 64, device="cuda").bfloat16()
    short = long[:, :, :10]
    assert decode_attn.supported(q, long, long, None)
    assert not decode_attn.supported(q, short, short, None)  # SDPA is faster there
    monkeypatch.setattr(decode_attn, "MIN_TOKENS", 1)  # token graph (default): the kernel at every length
    assert decode_attn.supported(q, short, short, None)
    assert not decode_attn.supported(q.float(), long.float(), long.float(), None)
    assert not decode_attn.supported(q, long, long, torch.zeros(1, device="cuda"))  # masks: SDPA
    assert not decode_attn.supported(q.expand(1, 4, 2, 64), long, long, None)  # prefill


@torch.inference_mode()
def test_decode_step_matches_model_with_the_kernel(tmp_path, monkeypatch):
    """bf16 decode with the kernel on (MIN_TOKENS lowered): DecodeStep == model() bitwise."""
    from moeprefetch.convert import convert

    from .conftest import make_tiny
    from .test_decode_step import _decode

    monkeypatch.setattr(decode_attn, "MIN_TOKENS", 1)
    monkeypatch.setattr(decode_attn, "ENABLED", True)  # even under MOE_NO_DECODE_ATTN=1
    calls = []
    real = decode_attn.decode_attention
    monkeypatch.setattr(decode_attn, "decode_attention", lambda *args: calls.append(1) or real(*args))
    make_tiny("qwen2_moe", tmp_path)
    store = tmp_path / "bf16"
    convert(str(tmp_path / "hf"), store, dtype="bfloat16", log=lambda *_: None)
    expected = _decode(store, "cuda", "none", use_step=False, steps=8)
    n_eager = len(calls)
    got = _decode(store, "cuda", "none", use_step=True, graphs=True, steps=8)
    assert n_eager > 0 and len(calls) > n_eager  # both paths really used the kernel
    assert torch.equal(got, expected)


def test_on_by_default_and_switch_off(tmp_path, monkeypatch):
    """CUDA models use "moe_decode" unless MOE_NO_DECODE_ATTN=1 (ENABLED is read at import)."""
    from moeprefetch.model import load_offloaded_model

    from .conftest import make_tiny

    _, store = make_tiny("qwen2_moe", tmp_path)
    for enabled in (True, False):
        monkeypatch.setattr(decode_attn, "ENABLED", enabled)
        model, runtime, config = load_offloaded_model(store, device="cuda", predictor="none", device_slots=3)
        assert (config._attn_implementation == decode_attn.NAME) == enabled
        runtime.cache.close()


def test_counters_reset_between_calls():
    """The last program of each head resets its counter: repeated calls stay identical."""
    q = torch.randn(1, 8, 1, 64, device="cuda").bfloat16()
    k = torch.randn(1, 2, 2000, 64, device="cuda").bfloat16()
    v = torch.randn_like(k)
    first = decode_attn.decode_attention(q, k, v, 0.125)
    for _ in range(10):
        assert torch.equal(decode_attn.decode_attention(q, k, v, 0.125), first)
    _, counters = decode_attn._scratch(q.device, 8, decode_attn.splits_for(2000, 8), 64)
    torch.cuda.synchronize()
    assert int(counters.abs().sum()) == 0
