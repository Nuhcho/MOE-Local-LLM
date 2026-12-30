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


def _records(layout, count, generator):
    payload = layout.numel // 2 + 4 * layout.numel // 64
    records = torch.zeros((count, payload + 64), dtype=torch.uint8)  # padded rows, like the cache
    for slot in range(count):
        codes, absmax = nf4_quantize(torch.randn(layout.numel, generator=generator) * 0.05)
        records[slot, :payload] = torch.cat([codes, absmax.view(torch.uint8)])
    return records


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("H,I", [(256, 128), (2048, 1408), (96, 40)])
def test_table_decoder_reads_vram_and_pinned_ram(dtype, H, I):
    generator = torch.Generator().manual_seed(H)
    layout, E = _Layout(H, I), 12
    in_ram = _records(layout, E, generator).pin_memory()
    in_vram = in_ram.cuda()
    # layer 1 of a 2-layer table: even experts "resident" in VRAM, odd ones read from pinned RAM
    table = torch.zeros((2, E), dtype=torch.int64)
    for expert in range(E):
        table[1, expert] = (in_vram if expert % 2 == 0 else in_ram)[expert].data_ptr()
    table = table.cuda()
    x = torch.randn(1, H, generator=generator).to(dtype).cuda()
    expert_ids = torch.tensor([0, 3, 4, 7, 10, 11]).cuda()
    weights = torch.rand(6, generator=generator).cuda()
    got = nf4_kernel.TableDecoder(layout, table, NF4.cuda()).run(x, 1, expert_ids, weights)
    reference = nf4_kernel.LayerDecoder(layout, in_vram, NF4.cuda()).run(x, expert_ids.tolist(), list(range(6)),
                                                                         weights.view(1, -1))
    if dtype == torch.bfloat16:  # same math, same order, wherever the weights live
        assert torch.equal(got, reference)
    else:  # fp32: the rounding steps are no-ops, so the compiler may fuse multiply-adds differently
        torch.testing.assert_close(got, reference, rtol=1e-5, atol=1e-6 * reference.abs().max().item())
    expected = _unpacked_layer(layout, in_vram, expert_ids.tolist(), list(range(6)), weights.view(1, -1), x)
    tolerance = {torch.float32: (1e-5, 1e-6), torch.bfloat16: (3e-2, 1e-2)}[dtype]
    torch.testing.assert_close(got.float(), expected.float(), rtol=tolerance[0],
                               atol=tolerance[1] * expected.abs().max().item())



@pytest.mark.parametrize("H,I", [(2048, 1408), (256, 128)])
def test_grouped_row_dot_matches_fallback_and_is_deterministic(H, I):
    # _row_dot_g (one scale per group, 2D accumulator) only changes the fp32 summation order of
    # _row_dot: same result up to rounding, and identical from run to run
    generator = torch.Generator().manual_seed(I)
    layout, E = _Layout(H, I), 8
    in_vram = _records(layout, E, generator).cuda()
    table = torch.tensor([[in_vram[expert].data_ptr() for expert in range(E)]], dtype=torch.int64).cuda()
    x = torch.randn(1, H, generator=generator).to(torch.bfloat16).cuda()
    expert_ids, weights = torch.tensor([1, 2, 5, 6]).cuda(), torch.rand(4, generator=generator).cuda()
    decoder = nf4_kernel.TableDecoder(layout, table, NF4.cuda())
    assert decoder.grouped
    fast = decoder.run(x, 0, expert_ids, weights)
    assert torch.equal(fast, decoder.run(x, 0, expert_ids, weights))
    decoder.grouped = False
    slow = decoder.run(x, 0, expert_ids, weights)
    torch.testing.assert_close(fast.float(), slow.float(), rtol=2e-2, atol=1e-2 * slow.abs().max().item())
    assert not nf4_kernel.grouped(_Layout(96, 40))  # 96 % 64 != 0: rows straddle groups


def test_table_decoder_sums_in_id_order_whatever_the_input_order():
    # syncfree_experts passes the router's top-k unsorted; _sum_parts adds in ascending id order
    generator = torch.Generator().manual_seed(5)
    layout, E = _Layout(256, 128), 10
    in_vram = _records(layout, E, generator).cuda()
    table = torch.tensor([[in_vram[expert].data_ptr() for expert in range(E)]], dtype=torch.int64).cuda()
    x = torch.randn(1, 256, generator=generator).to(torch.bfloat16).cuda()
    ids, weights = torch.tensor([9, 2, 7, 0, 4, 3]), torch.rand(6, generator=generator)
    decoder = nf4_kernel.TableDecoder(layout, table, NF4.cuda())
    order = ids.argsort()
    expected = decoder.run(x, 0, ids[order].cuda(), weights[order].cuda())
    assert torch.equal(decoder.run(x, 0, ids.cuda(), weights.cuda()), expected)
    shuffled = torch.randperm(6, generator=generator)
    assert torch.equal(decoder.run(x, 0, ids[shuffled].cuda(), weights[shuffled].cuda()), expected)

def _store(arch, tmp_path):
    make_tiny(arch, tmp_path)
    convert(str(tmp_path / "hf"), tmp_path / "nf4", dtype="bfloat16", quant="nf4", **SILENT)
    add_tokenizer(tmp_path / "nf4")
    return tmp_path / "nf4"


def _check_table(cache):
    """Every table entry points at the expert's VRAM slot if resident, else its RAM row."""
    cache.streams.synchronize()
    torch.cuda.synchronize()
    expected = torch.zeros_like(cache.table, device="cpu")
    for key, host_slot in cache.host_lru.items():
        expected[key] = cache.host_buf[host_slot].data_ptr()
    for key, device_slot in cache.dev_lru.items():
        expected[key] = cache.dev_buf[device_slot].data_ptr()
    mask = torch.zeros_like(expected, dtype=torch.bool)
    for (layer, expert) in cache.host_lru:
        mask[layer, expert] = True
    assert torch.equal(cache.table.cpu()[mask], expected[mask])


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
    logits, tokens = [out.logits[:, -1]], []
    for _ in range(steps):
        token = logits[-1].argmax(-1)
        tokens.append(int(token))
        out = model(input_ids=token.view(1, 1), past_key_values=kv, use_cache=True)
        logits.append(out.logits[:, -1])
    runtime.drain_async()
    return tokens, torch.stack(logits).float(), runtime


@pytest.mark.parametrize("arch", sorted(CONFIGS))
def test_syncfree_same_tokens_and_deterministic(arch, tmp_path):
    store = _store(arch, tmp_path)
    sync_toks, sync_logits, runtime = _decode(store, syncfree=False)
    assert runtime.cache.table is None
    runtime.cache.close()
    a_toks, a_logits, runtime = _decode(store, syncfree=True)
    assert runtime.cache.table is not None and runtime._syncfree_decoder  # the sync-free path actually ran
    _check_table(runtime.cache)
    runtime.cache.close()
    b_toks, b_logits, runtime = _decode(store, syncfree=True)
    runtime.cache.close()
    assert a_toks == sync_toks
    torch.testing.assert_close(a_logits, sync_logits, rtol=3e-2, atol=3e-2)
    assert torch.equal(a_logits, b_logits)  # one batch in id order: no run-to-run variation


@pytest.mark.parametrize("promote", [True, False])
@pytest.mark.parametrize("predictor", ["none", "lookahead", "combined"])
def test_table_tracks_cache_under_churn(predictor, promote, tmp_path):
    store = _store("qwen2_moe", tmp_path)
    tokens, _, runtime = _decode(store, syncfree=True, predictor=predictor, steps=24, promote=promote, device_slots=2)
    cache, metrics = runtime.cache, runtime.cache.metrics
    _check_table(cache)
    assert not runtime._pending
    # all accounted
    assert metrics.device_hits + metrics.host_hits + metrics.misses + metrics.late_prefetch == metrics.lookups
    ref_toks, _, ref_runtime = _decode(store, syncfree=False, predictor=predictor, steps=24, device_slots=2)
    assert tokens == ref_toks
    cache.close(), ref_runtime.cache.close()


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
        engine = Engine(store, device="cuda", predictor="lookahead", device_slots=3, host_slots=10_000, workers=2)
        ids = torch.randint(3, 128, (1, 10), generator=torch.Generator().manual_seed(1)).cuda()
        out = [engine.generate_ids(ids, 12, stop_at_eos=False) for _ in range(2)]
        assert engine.cache.table is not None and engine.runtime._syncfree_decoder
        if graphs:
            assert engine._step and engine._step.expert_graphs  # graph C was recorded
        runs[graphs] = out
        engine.cache.close()
    assert runs[True][0] == runs[True][1] == runs[False][0] == runs[False][1]


# ---- GPU-side lookahead prefetch (nf4_kernel.Stager) ----------------------------------------

LA = "lookahead:depth={},min_prob=0,extra={}"


@pytest.mark.parametrize("depth,extra", [(1, 0), (2, 1)])
@pytest.mark.parametrize("arch", sorted(CONFIGS))
def test_gpu_staging_never_changes_logits(arch, depth, extra, tmp_path):
    store = _store(arch, tmp_path)
    spec = LA.format(depth, extra)
    on_toks, on_logits, runtime = _decode(store, syncfree=True, predictor=spec, steps=12)
    stager, metrics = runtime._stager, runtime.cache.metrics
    assert stager and (stager.sets, stager.k) == (depth + 1, runtime.ctx.top_k + extra)
    assert metrics.prefetch_issued > 0 and metrics.prefetch_used > 0  # experts really were read from staging
    assert metrics.prefetch_used + metrics.prefetch_wasted == metrics.prefetch_issued
    assert metrics.device_hits + metrics.host_hits + metrics.misses + metrics.late_prefetch == metrics.lookups
    runtime.cache.close()
    off_toks, off_logits, runtime = _decode(store, syncfree=True, predictor=spec, steps=12, gpu_stage=False)
    assert not runtime._stager
    runtime.cache.close()
    assert on_toks == off_toks
    assert torch.equal(on_logits, off_logits)  # where the bytes come from never changes the math


# stage=N: only the best N guesses are copied, and the logits still don't change
@pytest.mark.parametrize("arch", ["qwen2_moe", "olmoe"])
def test_staging_only_the_best_guesses(arch, tmp_path):
    store = _store(arch, tmp_path)
    spec = LA.format(1, 1) + ",stage=2"
    toks, logits, runtime = _decode(store, syncfree=True, predictor=spec, steps=12)
    assert runtime._stager.k == 2 and runtime.predictor.stage == 2
    assert 0 < runtime.cache.metrics.prefetch_issued <= 2 * 12 * len(runtime.ctx.moe_layers)
    runtime.cache.close()
    off_toks, off_logits, runtime = _decode(store, syncfree=True, predictor=spec, steps=12, gpu_stage=False)
    runtime.cache.close()
    assert toks == off_toks and torch.equal(logits, off_logits)


def test_wrong_guesses_fall_back_to_the_table(tmp_path):
    store = _store("qwen2_moe", tmp_path)

    def wrong(runtime):
        real = runtime.predictor.queue

        def queue(layer, residual, decoding):
            guess = real(layer, residual, decoding)
            if guess is None:
                return None
            # guess the experts the router scored lowest: almost never routed
            folded = runtime.predictor.folded[layer]
            return (-torch.nn.functional.linear(residual[-1], folded)).view(-1, runtime.ctx.num_experts).topk(
                guess.shape[-1], dim=-1).indices
        runtime.predictor.queue = queue

    ref_toks, ref_logits, runtime = _decode(store, syncfree=True, predictor="none", steps=10, device_slots=2)
    runtime.cache.close()
    tokens, logits, runtime = _decode(store, syncfree=True, predictor=LA.format(1, 0), steps=10, device_slots=2,
                                      patch=wrong)
    metrics = runtime.cache.metrics
    assert runtime._stager and metrics.prefetch_issued > 0
    assert metrics.prefetch_used < metrics.prefetch_issued / 4
    runtime.cache.close()
    assert tokens == ref_toks and torch.equal(logits, ref_logits)


def test_staging_ring_under_churn_with_graphs(tmp_path, monkeypatch):
    monkeypatch.delenv("MOE_NO_GRAPHS", raising=False)
    store = _store("qwen2_moe", tmp_path)
    outputs = {}
    for gpu_stage in (True, False):
        engine = Engine(store, device="cuda", predictor=LA.format(1, 0), device_slots=2, host_slots=10_000, workers=2)
        engine.runtime.gpu_stage, engine.cache.promote_on_use = gpu_stage, True
        ids = torch.randint(3, 128, (1, 10), generator=torch.Generator().manual_seed(2)).cuda()
        outputs[gpu_stage] = [engine.generate_ids(ids, 40, stop_at_eos=False) for _ in range(2)]
        if gpu_stage:
            # graph C read the staging slots
            assert engine._step and engine._step.experts_stager is engine.runtime._stager
            assert engine.metrics.prefetch_used > 0
            _check_table(engine.cache)
        engine.cache.close()
    assert outputs[True] == outputs[False]


def test_all_experts_fit_preloads_and_skips_the_predictor(tmp_path):
    store = _store("qwen2_moe", tmp_path)
    tokens, logits, runtime = _decode(store, syncfree=True, predictor=LA.format(1, 0), device_slots=10_000)
    cache, metrics = runtime.cache, runtime.cache.metrics
    assert cache.all_on_device()  # enable_table filled every free slot
    _check_table(cache)
    assert metrics.pred_demand == 0 and metrics.prefetch_issued == 0  # predictor work skipped entirely
    cache.close()
    ref_toks, ref_logits, runtime = _decode(store, syncfree=True, predictor="none", device_slots=10_000)
    runtime.cache.close()
    assert tokens == ref_toks and torch.equal(logits, ref_logits)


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
        def patch(runtime, gpu=gpu):
            runtime.rebalance = False
            if not gpu:
                runtime._gpu_routing = lambda: False
        tokens, _, runtime = _decode(store, syncfree=True, predictor=predictor, steps=16, device_slots=2, patch=patch)
        metrics = runtime.cache.metrics
        runs[gpu] = (tokens, {name: getattr(metrics, name) for name in keys})
        if gpu:
            assert not runtime._pending and runtime.counts.sum() > 0  # no readback; usage was counted
        runtime.cache.close()
    assert runs[True] == runs[False]
    assert runs[True][1]["device_hits"] < runs[True][1]["lookups"]  # a partial VRAM set: the comparison means something


@pytest.mark.parametrize("predictor", ["none", "lookahead:depth=1,min_prob=0,extra=0", "combined"])
def test_rebalancing_never_changes_tokens_and_tracks_the_table(predictor, tmp_path, monkeypatch):
    monkeypatch.delenv("MOE_NO_GRAPHS", raising=False)
    store = _store("qwen2_moe", tmp_path)
    outputs = {}
    for enabled in (True, False):
        engine = Engine(store, device="cuda", predictor=predictor, device_slots=3, host_slots=10_000, workers=2)
        runtime = engine.runtime
        runtime.rebalance = enabled
        runtime.rebalance_period, runtime.rebalance_hysteresis, runtime.rebalance_margin = 1, 1.0, 0.0  # maximum churn
        ids = torch.randint(3, 128, (1, 10), generator=torch.Generator().manual_seed(3)).cuda()
        outputs[enabled] = [engine.generate_ids(ids, 30, stop_at_eos=False) for _ in range(2)]
        _check_table(engine.cache)
        assert (engine.metrics.swaps > 0) == enabled
        engine.cache.close()
    assert outputs[True] == outputs[False]


def test_rebalance_swaps_hot_ram_experts_for_cold_vram_ones(tmp_path):
    store = _store("qwen2_moe", tmp_path)
    model, runtime, config = load_offloaded_model(store, device="cuda", predictor="none", device_slots=3,
                                                  host_slots=10_000, workers=2)
    cache = runtime.cache
    assert cache.enable_table()
    layer = cache.layout.moe_layers[0]
    resident = sorted(expert for (key_layer, expert) in cache.dev_lru if key_layer == layer)
    others = [expert for expert in range(cache.layout.num_experts) if expert not in resident
              and (layer, expert) not in cache.dev_lru]
    counts = torch.zeros(cache.table.shape)
    counts[cache.layout.moe_layers, :] = 1.0  # everything else lukewarm
    counts[layer, resident[0]] = 0.0     # coldest resident
    counts[layer, others[0]] = 10.0      # hottest in RAM
    counts[layer, others[1]] = 2.5       # below 2·1 + margin 1 = 3 against the next coldest: stays
    assert cache.rebalance(counts, max_swaps=4, hysteresis=2.0, margin=1.0) == 1
    assert (layer, others[0]) in cache.dev_lru and (layer, resident[0]) not in cache.dev_lru
    assert (layer, others[1]) not in cache.dev_lru
    _check_table(cache)
    cache.close()


def test_evicting_right_after_an_install_keeps_the_table_right(tmp_path):
    """The install writes the table on the copy stream, the eviction on the compute stream. With the
    copy stream busy, the install's write used to land last and leave a stale VRAM address."""
    _, runtime, _ = load_offloaded_model(_store("qwen2_moe", tmp_path), device="cuda", predictor="none",
                                         device_slots=3, host_slots=10_000, workers=2)
    cache = runtime.cache
    assert cache.enable_table()
    big = torch.rand(4000, 4000, device="cuda")
    for _ in range(5):
        key = next(other for other in cache.host_lru if other not in cache.dev_lru)
        cache.dev_free.append(cache._evict(next(iter(cache.dev_lru))))
        with cache.streams.copy_context():
            torch.mm(big, big)  # keeps the copy stream busy
        cache._install(key, demand=False)
        cache.dev_free.append(cache._evict(key))
        _check_table(cache)
        cache._install(key, demand=False)
        _check_table(cache)
    cache.close()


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
        next_token = got[-1].argmax(-1).view(1, 1)
        if step:
            got.append(step(next_token, kv).clone())
        else:
            got.append(model(input_ids=next_token, past_key_values=kv, use_cache=True).logits[:, -1])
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
        runs[mode], step, runtime = _decode_kv(store, mode, predictor, device_slots)
        if mode == "token":
            # one graph per KV size: prefill 10 -> cap 12, then 16, 20, 24 (+ the first per-layer token)
            assert step.token_graph is not None and step.token_captures >= 3
            if device_slots == 3 and predictor != "none":
                assert runtime._stager and runtime.cache.metrics.prefetch_used > 0
        runtime.cache.close()
    assert torch.equal(runs["token"], runs["layers"])
    assert torch.equal(runs["token"], runs["model"])


@pytest.mark.parametrize("resident_quant", [None, "int8"])
def test_token_graph_rerecords_for_each_request(resident_quant, tmp_path, monkeypatch):
    """A new request's KV cache can land partly on the old one's addresses: the graph must be
    re-recorded anyway (it once replayed into freed buffers: illegal address on Qwen)."""
    from moeprefetch import decode_attn

    if not decode_attn.AVAILABLE:
        pytest.skip("needs the split-K kernel")
    monkeypatch.delenv("MOE_NO_GRAPHS", raising=False)
    monkeypatch.setattr(decode_attn, "MIN_TOKENS", 1)
    store = _store("qwen2_moe", tmp_path)
    outputs = {}
    for token in (False, True):
        monkeypatch.setattr(decode_attn, "TOKEN_GRAPH", token)
        engine = Engine(store, device="cuda", predictor="none", device_slots=10_000, host_slots=10_000, workers=2,
                        resident_quant=resident_quant)
        outputs[token] = []
        for request in range(4):
            ids = torch.randint(3, 128, (1, 10 + 7 * request), generator=torch.Generator().manual_seed(request)).cuda()
            outputs[token].append(engine.generate_ids(ids, 30, stop_at_eos=False))
            if token:
                assert engine._step.token_captures == request + 1  # one graph per request (KV fits in one chunk)
        engine.cache.close()
    assert outputs[True] == outputs[False]


# The swaps the plain loop over every expert chose
def _rebalance_reference(cache, counts, max_swaps, hysteresis, margin):
    E = cache.layout.num_experts
    resident = torch.zeros(counts.shape, dtype=torch.bool)
    for (layer, expert) in cache.dev_lru:
        resident[layer, expert] = True
    is_moe_layer = torch.zeros(counts.shape[0], dtype=torch.bool)
    is_moe_layer[list(cache.layout.moe_layers)] = True
    ram_counts = counts.masked_fill(resident | ~is_moe_layer[:, None], -1.0).view(-1)
    vram_counts = counts.masked_fill(~resident, float("inf")).view(-1)
    num_candidates = min(max_swaps, int((ram_counts > 0).sum()), len(cache.dev_lru))
    if num_candidates == 0:
        return []
    hot_counts, hot_ids = ram_counts.topk(num_candidates)
    cold_counts, cold_ids = vram_counts.topk(num_candidates, largest=False)
    swaps, cold = [], 0
    for hot in range(num_candidates):
        if hot_counts[hot] <= 0:
            break
        while cold < num_candidates and divmod(int(cold_ids[cold]), E) in cache.pinned:
            cold += 1
        if cold >= num_candidates or hot_counts[hot] <= hysteresis * cold_counts[cold] + margin:
            break
        swaps.append((divmod(int(hot_ids[hot]), E), divmod(int(cold_ids[cold]), E)))
        cold += 1
    return swaps


# Rebalancing works on whole arrays now: the same swaps as the loop, including ties and borderline counts
@pytest.mark.parametrize("seed", range(6))
def test_rebalance_picks_the_same_swaps_as_the_loop(tmp_path, seed):
    store = _store("qwen2_moe", tmp_path)
    _, runtime, _ = load_offloaded_model(store, device="cuda", predictor="none", device_slots=7,
                                         host_slots=10_000, workers=2)
    cache = runtime.cache
    assert cache.enable_table()
    generator = torch.Generator().manual_seed(seed)
    for _ in range(5):
        counts = (torch.rand(cache.table.shape, generator=generator) * 4).round() / 2  # many ties
        hysteresis, margin = [(1.0, 0.0), (2.0, 1.0), (1.3, 0.1)][seed % 3]
        want = _rebalance_reference(cache, counts, 4, hysteresis, margin)
        before = set(cache.dev_lru)
        assert cache.rebalance(counts, 4, hysteresis, margin) == len(want)
        moved_in = {key_in for key_in, _ in want}
        moved_out = {key_out for _, key_out in want}
        assert set(cache.dev_lru) == (before - moved_out) | moved_in
        _check_table(cache)
    cache.close()
