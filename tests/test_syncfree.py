"""Sync-free NF4 decode: experts found through a GPU address table (VRAM or pinned RAM).

The table path (nf4_kernel.TableDecoder) does the fused path's math in ascending expert order,
so it must be bitwise equal to LayerDecoder run as one batch in that order, give the same
greedy tokens as the synchronous fused path, and be deterministic from run to run. The cache's
table must always agree with where each expert actually is.
"""

import pytest
import torch
from transformers import DynamicCache

from moeprefetch import nf4_kernel
from moeprefetch.convert import convert
from moeprefetch.generate import Engine
from moeprefetch.model import load_offloaded_model
from moeprefetch.quant import NF4, nf4_quantize

from .conftest import CONFIGS, make_tiny
from .test_quant import NEEDS_FUSED, SILENT, _Layout, _unpacked_layer
from .test_smoke import add_tokenizer

pytestmark = NEEDS_FUSED


def _records(layout, n, g):
    payload = layout.numel // 2 + 4 * layout.numel // 64
    buf = torch.zeros((n, payload + 64), dtype=torch.uint8)  # padded rows, like the cache
    for s in range(n):
        codes, absmax = nf4_quantize(torch.randn(layout.numel, generator=g) * 0.05)
        buf[s, :payload] = torch.cat([codes, absmax.view(torch.uint8)])
    return buf


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("H,I", [(256, 128), (2048, 1408), (96, 40)])
def test_table_decoder_reads_vram_and_pinned_ram(dtype, H, I):
    g = torch.Generator().manual_seed(H)
    layout, E = _Layout(H, I), 12
    host = _records(layout, E, g).pin_memory()
    dev = host.cuda()
    # layer 1 of a 2-layer table: even experts "resident" in VRAM, odd ones read from pinned RAM
    table = torch.zeros((2, E), dtype=torch.int64)
    for e in range(E):
        table[1, e] = (dev if e % 2 == 0 else host)[e].data_ptr()
    table = table.cuda()
    x = torch.randn(1, H, generator=g).to(dtype).cuda()
    eids = torch.tensor([0, 3, 4, 7, 10, 11]).cuda()
    w = torch.rand(6, generator=g).cuda()
    got = nf4_kernel.TableDecoder(layout, table, NF4.cuda()).run(x, 1, eids, w)
    ref = nf4_kernel.LayerDecoder(layout, dev, NF4.cuda()).run(x, eids.tolist(), list(range(6)), w.view(1, -1))
    if dtype == torch.bfloat16:  # same math, same order, wherever the weights live
        assert torch.equal(got, ref)
    else:  # fp32: the rounding steps are no-ops, so the compiler may fuse multiply-adds differently
        torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-6 * ref.abs().max().item())
    want = _unpacked_layer(layout, dev, eids.tolist(), list(range(6)), w.view(1, -1), x)
    tol = {torch.float32: (1e-5, 1e-6), torch.bfloat16: (3e-2, 1e-2)}[dtype]
    torch.testing.assert_close(got.float(), want.float(), rtol=tol[0], atol=tol[1] * want.abs().max().item())



@pytest.mark.parametrize("H,I", [(2048, 1408), (256, 128)])
def test_grouped_row_dot_matches_fallback_and_is_deterministic(H, I):
    # _row_dot_g (one scale per group, 2D accumulator) only changes the fp32 summation order of
    # _row_dot: same result up to rounding, and identical from run to run
    g = torch.Generator().manual_seed(I)
    layout, E = _Layout(H, I), 8
    dev = _records(layout, E, g).cuda()
    table = torch.tensor([[dev[e].data_ptr() for e in range(E)]], dtype=torch.int64).cuda()
    x = torch.randn(1, H, generator=g).to(torch.bfloat16).cuda()
    eids, w = torch.tensor([1, 2, 5, 6]).cuda(), torch.rand(4, generator=g).cuda()
    dec = nf4_kernel.TableDecoder(layout, table, NF4.cuda())
    assert dec.grouped
    fast = dec.run(x, 0, eids, w)
    assert torch.equal(fast, dec.run(x, 0, eids, w))
    dec.grouped = False
    slow = dec.run(x, 0, eids, w)
    torch.testing.assert_close(fast.float(), slow.float(), rtol=2e-2, atol=1e-2 * slow.abs().max().item())
    assert not nf4_kernel.grouped(_Layout(96, 40))  # 96 % 64 != 0: rows straddle groups


def test_table_decoder_sums_in_id_order_whatever_the_input_order():
    # syncfree_experts passes the router's top-k unsorted; _sum_parts adds in ascending id order
    g = torch.Generator().manual_seed(5)
    layout, E = _Layout(256, 128), 10
    dev = _records(layout, E, g).cuda()
    table = torch.tensor([[dev[e].data_ptr() for e in range(E)]], dtype=torch.int64).cuda()
    x = torch.randn(1, 256, generator=g).to(torch.bfloat16).cuda()
    ids, w = torch.tensor([9, 2, 7, 0, 4, 3]), torch.rand(6, generator=g)
    dec = nf4_kernel.TableDecoder(layout, table, NF4.cuda())
    order = ids.argsort()
    want = dec.run(x, 0, ids[order].cuda(), w[order].cuda())
    assert torch.equal(dec.run(x, 0, ids.cuda(), w.cuda()), want)
    perm = torch.randperm(6, generator=g)
    assert torch.equal(dec.run(x, 0, ids[perm].cuda(), w[perm].cuda()), want)

def _store(arch, tmp_path):
    make_tiny(arch, tmp_path)
    convert(str(tmp_path / "hf"), tmp_path / "nf4", dtype="bfloat16", quant="nf4", **SILENT)
    add_tokenizer(tmp_path / "nf4")
    return tmp_path / "nf4"


def _check_table(cache):
    """Every table entry points at the expert's VRAM slot if resident, else its RAM row."""
    cache.streams.synchronize()
    torch.cuda.synchronize()
    want = torch.zeros_like(cache.table, device="cpu")
    for key, hslot in cache.host_lru.items():
        want[key] = cache.host_buf[hslot].data_ptr()
    for key, dslot in cache.dev_lru.items():
        want[key] = cache.dev_buf[dslot].data_ptr()
    mask = torch.zeros_like(want, dtype=torch.bool)
    for (l, e) in cache.host_lru:
        mask[l, e] = True
    assert torch.equal(cache.table.cpu()[mask], want[mask])


@torch.inference_mode()
def _decode(store, syncfree, predictor="none", steps=8, promote=False, device_slots=3, gpu_stage=True,
            patch=None):
    model, runtime, config = load_offloaded_model(store, device="cuda", predictor=predictor,
                                                  device_slots=device_slots, host_slots=10_000, workers=2)
    runtime.syncfree, runtime.cache.promote_on_use, runtime.gpu_stage = syncfree, promote, gpu_stage
    if patch:
        patch(runtime)
    ids = torch.randint(3, 128, (1, 10), generator=torch.Generator().manual_seed(0)).cuda()
    runtime.begin_request()
    kv = DynamicCache(config=config)
    out = model(input_ids=ids, past_key_values=kv, use_cache=True)
    runtime.end_prefill()
    logits, toks = [out.logits[:, -1]], []
    for _ in range(steps):
        t = logits[-1].argmax(-1)
        toks.append(int(t))
        out = model(input_ids=t.view(1, 1), past_key_values=kv, use_cache=True)
        logits.append(out.logits[:, -1])
    runtime.drain_async()
    return toks, torch.stack(logits).float(), runtime


@pytest.mark.parametrize("arch", sorted(CONFIGS))
def test_syncfree_same_tokens_and_deterministic(arch, tmp_path):
    store = _store(arch, tmp_path)
    sync_toks, sync_logits, rt = _decode(store, syncfree=False)
    assert rt.cache.table is None
    rt.cache.close()
    a_toks, a_logits, rt = _decode(store, syncfree=True)
    assert rt.cache.table is not None and rt._table_dec  # the sync-free path actually ran
    _check_table(rt.cache)
    rt.cache.close()
    b_toks, b_logits, rt = _decode(store, syncfree=True)
    rt.cache.close()
    assert a_toks == sync_toks
    torch.testing.assert_close(a_logits, sync_logits, rtol=3e-2, atol=3e-2)
    assert torch.equal(a_logits, b_logits)  # one batch in id order: no run-to-run variation


@pytest.mark.parametrize("promote", [True, False])
@pytest.mark.parametrize("predictor", ["none", "lookahead", "combined"])
def test_table_tracks_cache_under_churn(predictor, promote, tmp_path):
    store = _store("qwen2_moe", tmp_path)
    toks, _, rt = _decode(store, syncfree=True, predictor=predictor, steps=24, promote=promote, device_slots=2)
    c, m = rt.cache, rt.cache.metrics
    _check_table(c)
    assert not rt._pending
    assert m.device_hits + m.host_hits + m.misses + m.late_prefetch == m.lookups  # all accounted
    ref_toks, _, rt2 = _decode(store, syncfree=False, predictor=predictor, steps=24, device_slots=2)
    assert toks == ref_toks
    c.close(), rt2.cache.close()


def test_falls_back_when_ram_tier_is_partial(tmp_path):
    store = _store("qwen2_moe", tmp_path)
    model, runtime, config = load_offloaded_model(store, device="cuda", predictor="none",
                                                  device_slots=3, host_slots=4, workers=2)
    assert not runtime.cache.enable_table()
    runtime.cache.close()


@pytest.mark.parametrize("arch", sorted(CONFIGS))
def test_engine_graphs_syncfree_matches_eager(arch, tmp_path, monkeypatch):
    store = _store(arch, tmp_path)
    runs = {}
    for graphs in (True, False):
        if graphs:
            monkeypatch.delenv("MOE_NO_GRAPHS", raising=False)
        else:
            monkeypatch.setenv("MOE_NO_GRAPHS", "1")
        e = Engine(store, device="cuda", predictor="lookahead", device_slots=3, host_slots=10_000, workers=2)
        ids = torch.randint(3, 128, (1, 10), generator=torch.Generator().manual_seed(1)).cuda()
        out = [e.generate_ids(ids, 12, stop_at_eos=False) for _ in range(2)]
        assert e.cache.table is not None and e.runtime._table_dec
        if graphs:
            assert e._step and e._step.exp  # graph C was recorded
        runs[graphs] = out
        e.cache.close()
    assert runs[True][0] == runs[True][1] == runs[False][0] == runs[False][1]


# ---- GPU-side lookahead prefetch (nf4_kernel.Stager) ----------------------------------------

LA = "lookahead:depth={},min_prob=0,extra={}"


@pytest.mark.parametrize("depth,extra", [(1, 0), (2, 1)])
@pytest.mark.parametrize("arch", sorted(CONFIGS))
def test_gpu_staging_never_changes_logits(arch, depth, extra, tmp_path):
    store = _store(arch, tmp_path)
    spec = LA.format(depth, extra)
    on_toks, on_logits, rt = _decode(store, syncfree=True, predictor=spec, steps=12)
    st, m = rt._stager, rt.cache.metrics
    assert st and (st.sets, st.k) == (depth + 1, rt.ctx.top_k + extra)
    assert m.prefetch_issued > 0 and m.prefetch_used > 0  # experts really were read from staging
    assert m.prefetch_used + m.prefetch_wasted == m.prefetch_issued
    assert m.device_hits + m.host_hits + m.misses + m.late_prefetch == m.lookups
    rt.cache.close()
    off_toks, off_logits, rt = _decode(store, syncfree=True, predictor=spec, steps=12, gpu_stage=False)
    assert not rt._stager
    rt.cache.close()
    assert on_toks == off_toks
    assert torch.equal(on_logits, off_logits)  # where the bytes come from never changes the math


def test_wrong_guesses_fall_back_to_the_table(tmp_path):
    store = _store("qwen2_moe", tmp_path)

    def wrong(rt):
        real = rt.predictor.queue

        def queue(layer, residual, decoding):
            q = real(layer, residual, decoding)
            if q is None:
                return None
            # guess the experts the router scored lowest: almost never routed
            W = rt.predictor.folded[layer]
            return (-torch.nn.functional.linear(residual[-1], W)).view(-1, rt.ctx.num_experts).topk(
                q.shape[-1], dim=-1).indices
        rt.predictor.queue = queue

    ref_toks, ref_logits, rt = _decode(store, syncfree=True, predictor="none", steps=10, device_slots=2)
    rt.cache.close()
    toks, logits, rt = _decode(store, syncfree=True, predictor=LA.format(1, 0), steps=10, device_slots=2,
                               patch=wrong)
    m = rt.cache.metrics
    assert rt._stager and m.prefetch_issued > 0
    assert m.prefetch_used < m.prefetch_issued / 4
    rt.cache.close()
    assert toks == ref_toks and torch.equal(logits, ref_logits)


def test_staging_ring_under_churn_with_graphs(tmp_path, monkeypatch):
    monkeypatch.delenv("MOE_NO_GRAPHS", raising=False)
    store = _store("qwen2_moe", tmp_path)
    outs = {}
    for gpu_stage in (True, False):
        e = Engine(store, device="cuda", predictor=LA.format(1, 0), device_slots=2, host_slots=10_000, workers=2)
        e.runtime.gpu_stage, e.cache.promote_on_use = gpu_stage, True
        ids = torch.randint(3, 128, (1, 10), generator=torch.Generator().manual_seed(2)).cuda()
        outs[gpu_stage] = [e.generate_ids(ids, 40, stop_at_eos=False) for _ in range(2)]
        if gpu_stage:
            assert e._step and e._step.c_stage is e.runtime._stager  # graph C read the staging slots
            assert e.metrics.prefetch_used > 0
            _check_table(e.cache)
        e.cache.close()
    assert outs[True] == outs[False]


def test_all_experts_fit_preloads_and_skips_the_predictor(tmp_path):
    store = _store("qwen2_moe", tmp_path)
    toks, logits, rt = _decode(store, syncfree=True, predictor=LA.format(1, 0), device_slots=10_000)
    c, m = rt.cache, rt.cache.metrics
    assert c.all_on_device()  # enable_table filled every free slot
    _check_table(c)
    assert m.pred_demand == 0 and m.prefetch_issued == 0  # predictor work skipped entirely
    c.close()
    ref_toks, ref_logits, rt = _decode(store, syncfree=True, predictor="none", device_slots=10_000)
    rt.cache.close()
    assert toks == ref_toks and torch.equal(logits, ref_logits)


# ---- usage counters, GPU-side metrics and rebalancing (#31) -----------------------------------

@pytest.mark.parametrize("predictor", ["none", "lookahead:depth=1,min_prob=0,extra=0"])
def test_gpu_metrics_equal_the_readback_path(predictor, tmp_path):
    # route_stats counts on the GPU what _process_routing counts from the per-layer readback
    store = _store("qwen2_moe", tmp_path)
    # host_hits is left out: with the readback, an expert the prefill's last install is still
    # copying counts as late_prefetch or host hit depending on timing (both are RAM reads)
    keys = ("lookups", "device_hits", "prefetch_issued", "prefetch_used", "prefetch_wasted",
            "pred_demand", "pred_hits")
    runs = {}
    for gpu in (True, False):
        def patch(rt, gpu=gpu):
            rt.rebalance = False
            if not gpu:
                rt._gpu_routing = lambda: False
        toks, _, rt = _decode(store, syncfree=True, predictor=predictor, steps=16, device_slots=2, patch=patch)
        m = rt.cache.metrics
        runs[gpu] = (toks, {k: getattr(m, k) for k in keys})
        if gpu:
            assert not rt._pending and rt.counts.sum() > 0  # no readback; usage was counted
        rt.cache.close()
    assert runs[True] == runs[False]
    assert runs[True][1]["device_hits"] < runs[True][1]["lookups"]  # a partial VRAM set: the comparison means something


@pytest.mark.parametrize("predictor", ["none", "lookahead:depth=1,min_prob=0,extra=0", "combined"])
def test_rebalancing_never_changes_tokens_and_tracks_the_table(predictor, tmp_path, monkeypatch):
    monkeypatch.delenv("MOE_NO_GRAPHS", raising=False)
    store = _store("qwen2_moe", tmp_path)
    outs = {}
    for on in (True, False):
        e = Engine(store, device="cuda", predictor=predictor, device_slots=3, host_slots=10_000, workers=2)
        rt = e.runtime
        rt.rebalance = on
        rt.rebalance_period, rt.rebalance_hyst, rt.rebalance_margin = 1, 1.0, 0.0  # maximum churn
        ids = torch.randint(3, 128, (1, 10), generator=torch.Generator().manual_seed(3)).cuda()
        outs[on] = [e.generate_ids(ids, 30, stop_at_eos=False) for _ in range(2)]
        _check_table(e.cache)
        assert (e.metrics.swaps > 0) == on
        e.cache.close()
    assert outs[True] == outs[False]


def test_rebalance_swaps_hot_ram_experts_for_cold_vram_ones(tmp_path):
    store = _store("qwen2_moe", tmp_path)
    model, runtime, config = load_offloaded_model(store, device="cuda", predictor="none", device_slots=3,
                                                  host_slots=10_000, workers=2)
    c = runtime.cache
    assert c.enable_table()
    layer = c.layout.moe_layers[0]
    resident = sorted(e for (l, e) in c.dev_lru if l == layer)
    others = [e for e in range(c.layout.num_experts) if e not in resident and (layer, e) not in c.dev_lru]
    counts = torch.zeros(c.table.shape)
    counts[c.layout.moe_layers, :] = 1.0  # everything else lukewarm
    counts[layer, resident[0]] = 0.0     # coldest resident
    counts[layer, others[0]] = 10.0      # hottest in RAM
    counts[layer, others[1]] = 2.5       # below 2·1 + margin 1 = 3 against the next coldest: stays
    assert c.rebalance(counts, max_swaps=4, hyst=2.0, margin=1.0) == 1
    assert (layer, others[0]) in c.dev_lru and (layer, resident[0]) not in c.dev_lru
    assert (layer, others[1]) not in c.dev_lru
    _check_table(c)
    c.close()


def test_evicting_right_after_an_install_keeps_the_table_right(tmp_path):
    """The install writes the table on the copy stream, the eviction on the compute stream. With the
    copy stream busy, the install's write used to land last and leave a stale VRAM address."""
    _, runtime, _ = load_offloaded_model(_store("qwen2_moe", tmp_path), device="cuda", predictor="none",
                                         device_slots=3, host_slots=10_000, workers=2)
    c = runtime.cache
    assert c.enable_table()
    big = torch.rand(4000, 4000, device="cuda")
    for _ in range(5):
        key = next(k for k in c.host_lru if k not in c.dev_lru)
        c.dev_free.append(c._evict(next(iter(c.dev_lru))))
        with c.streams.copy_context():
            torch.mm(big, big)  # keeps the copy stream busy
        c._install(key, demand=False)
        c.dev_free.append(c._evict(key))
        _check_table(c)
        c._install(key, demand=False)
        _check_table(c)
    c.close()


# ---- token graph (#32): the whole token as one CUDA graph ------------------------------------

@torch.inference_mode()
def _decode_kv(store, mode, predictor, device_slots, steps=14):
    """mode: "model" (HF forward), "layers" (DecodeStep per-layer graphs), "token" (one graph per token)."""
    from moeprefetch.decode_step import DecodeStep
    from moeprefetch.kv import StreamingKVCache

    model, runtime, config = load_offloaded_model(store, device="cuda", predictor=predictor,
                                                  device_slots=device_slots, host_slots=10_000, workers=2)
    ids = torch.randint(3, 128, (1, 10), generator=torch.Generator().manual_seed(0)).cuda()
    kv = StreamingKVCache(config.num_hidden_layers, torch.device("cuda"), chunk=4)  # grows every 4 tokens
    runtime.begin_request()
    got = [model(input_ids=ids, past_key_values=kv, use_cache=True).logits[:, -1]]
    runtime.end_prefill()
    step = DecodeStep(model, runtime, config, graphs=True) if mode != "model" else None
    if step:
        step.token = mode == "token"
    for _ in range(steps):
        nxt = got[-1].argmax(-1).view(1, 1)
        if step:
            got.append(step(nxt, kv).clone())
        else:
            got.append(model(input_ids=nxt, past_key_values=kv, use_cache=True).logits[:, -1])
    runtime.drain_async()
    return torch.stack(got), step, runtime


@pytest.mark.parametrize("predictor,device_slots", [("none", 3), (LA.format(1, 0), 3), (LA.format(2, 1), 3),
                                                    ("none", 10_000)])
@pytest.mark.parametrize("arch", sorted(CONFIGS))
def test_token_graph_is_bitwise_equal(arch, predictor, device_slots, tmp_path, monkeypatch):
    from moeprefetch import decode_attn

    if not decode_attn.AVAILABLE:
        pytest.skip("needs the split-K kernel")
    monkeypatch.setattr(decode_attn, "TOKEN_GRAPH", True)
    monkeypatch.setattr(decode_attn, "MIN_TOKENS", 1)  # model() uses the same kernel at every length
    store = _store(arch, tmp_path)
    runs = {}
    for mode in ("model", "layers", "token"):
        runs[mode], step, rt = _decode_kv(store, mode, predictor, device_slots)
        if mode == "token":
            # one graph per KV size: prefill 10 -> cap 12, then 16, 20, 24 (+ the first per-layer token)
            assert step.tg is not None and step.tg_captures >= 3
            if device_slots == 3 and predictor != "none":
                assert rt._stager and rt.cache.metrics.prefetch_used > 0
        rt.cache.close()
    assert torch.equal(runs["token"], runs["layers"])
    assert torch.equal(runs["token"], runs["model"])


@pytest.mark.parametrize("rq", [None, "int8"])
def test_token_graph_rerecords_for_each_request(rq, tmp_path, monkeypatch):
    """A new request's KV cache can land partly on the old one's addresses: the graph must be
    re-recorded anyway (it once replayed into freed buffers: illegal address on Qwen)."""
    from moeprefetch import decode_attn

    if not decode_attn.AVAILABLE:
        pytest.skip("needs the split-K kernel")
    monkeypatch.delenv("MOE_NO_GRAPHS", raising=False)
    monkeypatch.setattr(decode_attn, "MIN_TOKENS", 1)
    store = _store("qwen2_moe", tmp_path)
    outs = {}
    for token in (False, True):
        monkeypatch.setattr(decode_attn, "TOKEN_GRAPH", token)
        e = Engine(store, device="cuda", predictor="none", device_slots=10_000, host_slots=10_000, workers=2,
                   resident_quant=rq)
        outs[token] = []
        for r in range(4):
            ids = torch.randint(3, 128, (1, 10 + 7 * r), generator=torch.Generator().manual_seed(r)).cuda()
            outs[token].append(e.generate_ids(ids, 30, stop_at_eos=False))
            if token:
                assert e._step.tg_captures == r + 1  # one graph per request (KV fits in one chunk)
        e.cache.close()
    assert outs[True] == outs[False]
