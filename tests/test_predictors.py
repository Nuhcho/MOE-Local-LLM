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
    assert ctx.next_layers(0, 3) == [ctx.next_layer(0, a) for a in (1, 2, 3)]
