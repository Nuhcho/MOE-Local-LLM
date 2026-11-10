import torch

from moeprefetch.store import ExpertStore

from .conftest import make_tiny


def test_roundtrip_matches_checkpoint(tmp_path):
    reference, store_dir = make_tiny("olmoe", tmp_path)
    store = ExpertStore(store_dir)
    layout = store.layout
    assert layout.moe_layers == [0, 1, 2]
    for layer in layout.moe_layers:
        experts = reference.model.layers[layer].mlp.experts
        for e in range(layout.num_experts):
            gate_up, down = store.read(layer, e)
            torch.testing.assert_close(gate_up, experts.gate_up_proj[e], rtol=0, atol=0)
            torch.testing.assert_close(down, experts.down_proj[e], rtol=0, atol=0)
    store.close()


def test_granite_fused_roundtrip(tmp_path):
    reference, store_dir = make_tiny("granitemoe", tmp_path)
    store = ExpertStore(store_dir, bypass_page_cache=True)
    experts = reference.model.layers[1].block_sparse_moe.experts
    gate_up, down = store.read(1, 5)
    torch.testing.assert_close(gate_up, experts.gate_up_proj[5], rtol=0, atol=0)
    torch.testing.assert_close(down, experts.down_proj[5], rtol=0, atol=0)
    store.close()
