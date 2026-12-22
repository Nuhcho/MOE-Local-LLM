"""fused_ops kernels must be bitwise equal to the torch ops they replace."""

import pytest
import torch
import transformers.models.qwen2_moe.modeling_qwen2_moe as qwen

from moeprefetch import fused_ops

pytestmark = pytest.mark.skipif(not (torch.cuda.is_available() and fused_ops.ROPE),
                                reason="needs CUDA and Triton")


@pytest.mark.parametrize("HQ,HK,D", [(16, 16, 128), (32, 8, 128), (16, 4, 64), (4, 2, 16)])
def test_rope_qk_is_bitwise_equal_to_hf(HQ, HK, D):
    g = torch.Generator(device="cuda").manual_seed(D + HK)
    for pos in (0.0, 7.0, 3000.0):  # includes large angles (cos/sin far from the tables' start)
        q = (torch.randn(1, 1, HQ * D, device="cuda", generator=g) * 4).bfloat16().view(1, 1, HQ, D).transpose(1, 2)
        k = (torch.randn(1, 1, HK * D, device="cuda", generator=g) * 4).bfloat16().view(1, 1, HK, D).transpose(1, 2)
        inv = 1.0 / (10000 ** (torch.arange(0, D, 2, device="cuda").float() / D))
        emb = torch.cat([pos * inv, pos * inv]).view(1, 1, D)
        cos, sin = emb.cos().bfloat16(), emb.sin().bfloat16()
        assert fused_ops.rope_supported(q, k, cos, sin)
        want_q, want_k = qwen.apply_rotary_pos_emb(q, k, cos, sin)
        got_q, got_k = fused_ops.rope_qk(q, k, cos, sin)
        assert torch.equal(got_q, want_q) and torch.equal(got_k, want_k)


def test_rope_falls_back_outside_bf16():
    q = torch.randn(1, 2, 1, 16, device="cuda")
    cos = torch.randn(1, 1, 16, device="cuda")
    assert not fused_ops.rope_supported(q, q, cos, cos)  # fp32: the compiler may fuse mul + add
    assert not fused_ops.rope_supported(q.half(), q.half(), cos.half(), cos.half())
