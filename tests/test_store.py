import torch

from moeprefetch.store import ALIGN, ExpertStore, aligned_empty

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


def test_bypass_reads_aligned_and_unaligned_buffers(tmp_path):
    _, store_dir = make_tiny("olmoe", tmp_path)
    plain, bypass = ExpertStore(store_dir), ExpertStore(store_dir, bypass_page_cache=True)
    layout = plain.layout
    n = layout.payload_bytes
    aligned = aligned_empty(2, layout.record_bytes)
    assert aligned.data_ptr() % ALIGN == 0 and aligned[1].data_ptr() % ALIGN == 0
    unaligned = torch.empty(n + 1, dtype=torch.uint8)[1:]  # off by one byte: bounce path
    for layer, e in [(0, 0), (2, 7), (1, 3)]:
        ref = torch.empty(n, dtype=torch.uint8)
        plain.read_into(layer, e, ref)
        assert bypass.read_into(layer, e, aligned[1]) == n
        assert bypass.read_into(layer, e, unaligned) == n
        assert torch.equal(aligned[1, :n], ref) and torch.equal(unaligned, ref)
    plain.close()
    bypass.close()
