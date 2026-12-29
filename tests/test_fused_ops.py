"""fused_ops kernels must be bitwise equal to the torch ops they replace."""

import pytest
import torch
import transformers.models.qwen2_moe.modeling_qwen2_moe as qwen

from moeprefetch import fused_ops

pytestmark = pytest.mark.skipif(not (torch.cuda.is_available() and fused_ops.ROPE),
                                reason="needs CUDA and Triton")


@pytest.mark.parametrize("HQ,HK,D", [(16, 16, 128), (32, 8, 128), (16, 4, 64), (4, 2, 16)])
def test_rope_qk_is_bitwise_equal_to_hf(HQ, HK, D):
    generator = torch.Generator(device="cuda").manual_seed(D + HK)
    for position in (0.0, 7.0, 3000.0):  # includes large angles (cos/sin far from the tables' start)
        q = (torch.randn(1, 1, HQ * D, device="cuda", generator=generator) * 4).bfloat16().view(1, 1, HQ,
                                                                                                D).transpose(1, 2)
        k = (torch.randn(1, 1, HK * D, device="cuda", generator=generator) * 4).bfloat16().view(1, 1, HK,
                                                                                                D).transpose(1, 2)
        inv_freq = 1.0 / (10000 ** (torch.arange(0, D, 2, device="cuda").float() / D))
        angles = torch.cat([position * inv_freq, position * inv_freq]).view(1, 1, D)
        cos, sin = angles.cos().bfloat16(), angles.sin().bfloat16()
        assert fused_ops.rope_supported(q, k, cos, sin)
        want_q, want_k = qwen.apply_rotary_pos_emb(q, k, cos, sin)
        got_q, got_k = fused_ops.rope_qk(q, k, cos, sin)
        assert torch.equal(got_q, want_q) and torch.equal(got_k, want_k)


def test_rope_falls_back_outside_bf16():
    q = torch.randn(1, 2, 1, 16, device="cuda")
    cos = torch.randn(1, 1, 16, device="cuda")
    assert not fused_ops.rope_supported(q, q, cos, cos)  # fp32: the compiler may fuse mul + add
    assert not fused_ops.rope_supported(q.half(), q.half(), cos.half(), cos.half())


@pytest.mark.parametrize("E,k,norm", [(60, 4, True), (60, 4, False), (64, 8, False), (8, 2, True),
                                      (128, 4, True), (16, 4, True)])
def test_route_softmax_topk_matches_the_torch_chain(E, k, norm):
    # the weights must be bitwise equal (fp32 inside, bf16 out); tied experts may come in another
    # order, but then their weights are equal, so (id, weight) pairs match as a set
    generator = torch.Generator(device="cuda").manual_seed(E * 10 + k)
    for trial in range(400):
        logits = (torch.randn(1, E, device="cuda", generator=generator) * (0.5, 2, 8, 30)[trial % 4]).bfloat16()
        if trial % 5 == 0:  # ties: several experts share the largest logit
            logits[0, torch.randint(0, E, (3,), device="cuda", generator=generator)] = logits.max()
        assert fused_ops.route_supported(logits, k, norm)
        probs = torch.softmax(logits.float(), dim=-1)
        weights, ids = torch.topk(probs, k, dim=-1)
        if norm:
            weights = weights / weights.sum(dim=-1, keepdim=True)
        weights = weights.to(logits.dtype)
        got_ids, got_weights = fused_ops.route_softmax_topk(logits, k, norm)
        assert torch.equal(got_weights, weights)
        assert sorted(zip(got_ids[0].tolist(), got_weights[0].tolist())) == sorted(zip(ids[0].tolist(),
                                                                                       weights[0].tolist()))


def test_route_falls_back_outside_bf16_one_token():
    assert not fused_ops.route_supported(torch.randn(1, 60, device="cuda"), 4, True)
    assert not fused_ops.route_supported(torch.randn(2, 60, device="cuda").bfloat16(), 4, True)
    assert not fused_ops.route_supported(torch.randn(1, 64, device="cuda").bfloat16(), 8, True)  # sum order unknown
