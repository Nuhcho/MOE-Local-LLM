from moeprefetch.predictors import ModelContext


def _ctx(layers):
    return ModelContext(moe_layers=layers, num_experts=4, top_k=2, routing="softmax_topk",
                        routers={}, norms={})


def test_next_layers_returns_depth_layers():
    ctx = _ctx([0, 2, 4, 6])
    assert ctx.next_layers(0, 1) == [2]
    assert ctx.next_layers(0, 2) == [2, 4]
    assert ctx.next_layers(2, 3) == [4, 6]
    assert ctx.next_layers(6, 2) == []
    # consistent with next_layer(layer, ahead) for ahead = 1..depth
    assert ctx.next_layers(0, 3) == [ctx.next_layer(0, ahead) for ahead in (1, 2, 3)]


import pytest
import torch

from moeprefetch.model import load_offloaded_model
from moeprefetch.moe_block import _to_host
from moeprefetch.predictors import make_predictor


def test_to_host_keeps_shapes_dtypes_and_values():
    expert_ids = torch.tensor([[3, 7], [1, 0]])
    ids = torch.tensor([[5, 2, 9]])
    first, second = _to_host(expert_ids, ids)  # same dtype: copied as is
    assert torch.equal(first, expert_ids) and torch.equal(second, ids)
    probs = torch.tensor([[[0.25, 0.125]], [[4.0, 6.0]]])  # mixed dtypes go through float32
    first, second = _to_host(expert_ids, probs)
    assert first.dtype == torch.int64 and torch.equal(first, expert_ids) and torch.equal(second, probs)


# The folded router (W · diag(g), no norm, no softmax) must rank experts exactly like the full
# path softmax(W @ RMSNorm(r)), for every architecture's norm.
@torch.inference_mode()
@pytest.mark.parametrize("depth", [1, 2])
def test_folded_lookahead_matches_full_path(tiny, depth):
    _, _, store_dir = tiny
    model, runtime, _ = load_offloaded_model(
        store_dir, device="cpu", predictor=f"lookahead:depth={depth},min_prob=0,extra=1",
        device_slots=4, host_slots=0, workers=1)
    predictor, ctx = runtime.predictor, runtime.ctx
    assert set(predictor.folded) == set(ctx.moe_layers[:-1])  # every layer but the last folds
    full = make_predictor(f"lookahead:depth={depth},min_prob=0,extra=1")
    full.bind(ctx)
    full.folded.clear()  # force the full router_scores path
    generator = torch.Generator().manual_seed(0)
    for layer in ctx.moe_layers:
        for _ in range(20):
            residual = torch.randn(1, ctx.routers[layer].shape[1], generator=generator) * 3
            q = predictor.queue(layer, residual, True)
            got = predictor.on_layer(layer, None, residual, True, queued=None if q is None else q.cpu())
            assert got == full.on_layer(layer, None, residual, True)
    runtime.cache.close()
