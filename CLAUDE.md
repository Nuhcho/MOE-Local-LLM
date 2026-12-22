# CLAUDE.md

## What this project is
`moeprefetch` runs Mixture-of-Experts (MoE) LLMs that are bigger than GPU memory. Expert weights are streamed SSD → system RAM → VRAM, and predictors guess which experts upcoming tokens will need so they can be **prefetched** before the router asks for them. The primary target is desktop gaming PCs: NVIDIA (CUDA) and AMD (ROCm, which uses the same `torch.cuda` API). It was first developed on an M4 Mac (MPS).

The README explains how it works and how to use it. Read it first.

## Where we left off
- **Done:** the full code template (converter, disk store, two-tier cache, replacement MoE block, 5 predictors, CLI, benchmark).
- **Tests pass:** `pytest` (416 tests with a GPU; CUDA tests skip without one) uses tiny random models and needs no downloads. The offloaded outputs exactly match HF reference outputs in fp32 for OLMoE, Qwen2-MoE, Mixtral and GraniteMoE, with every predictor.
- **Real model checked on the Mac (MPS):** `ibm-granite/granite-3.1-1b-a400m-instruct` matched the reference's top-5 logits and generated correct text.
- **CUDA verified** (Windows 11, RTX 4070 SUPER 12 GB, 64 GB RAM, torch 2.11+cu128): all tests pass, including CUDA equivalence for every architecture/predictor and a copy-stream/event stress test (`test_cuda_copy_stream_under_churn`). Granite bf16 on CUDA is as close to the fp32 reference as HF's own bf16 model (KL 0.099 vs 0.094). ROCm still untested.
- **Open work is tracked on the GitHub project board** (MOE-Kanban, issues in Nuhcho/MOE-Local-LLM) with P0/P1/P2 priorities. Quantization work is deprioritized (P2): most models already ship quantized.
- **Done 2026-12-16:** issue #2 (`default_budgets` now subtracts resident weights + a 2 GiB reserve, and sizes the RAM tier from free RAM) and issue #3 (`main.py profile`, see below). Merged to main (a8723e0); both issues closed. #13 (fused NF4 dequant) moved to P0 / Ready.
- **Semantic predictor (2026-12-16):** `semantic` adapts the profile memory `d` and weight `λ` to each user's measured topic drift (routing JS divergence between messages + text style features). New hooks: `PromptInfo` via `Runtime.begin_request(prompt)` / `Engine.generate_ids(user_text=)`, and `reset_session()`. Benchmark: `main.py convo` on 7 scripted multi-turn users. First result (Qwen bf16, half the experts in RAM): none 5.52, combined 8.19, semantic 8.54 tok/s, but recall 0.679 vs 0.693, so no clear win yet; the drift estimate barely separates focused from switching users (details: ARCHITECTURE.md §12.8). Math: ARCHITECTURE.md §9 and the vault note "Predictor Math".
- **Default predictor is now plain lookahead (2026-12-16):** `DEFAULT_PREDICTOR = "lookahead:depth=1,min_prob=0,extra=0"` (`predictors/__init__.py`), used by generate/chat/compare/suite/profile. On 14 scripted users its recall without layer 0 was 0.794 vs combined 0.720 (Qwen NF4) and 0.889 vs 0.837 (Granite): the routing profile lowers recall for every kind of user, even with perfect topic-switch knowledge (oracle test). **The semantic work continues on branch `semantic-drift`** (not merged): exact user-message token span, a drift detector from content-word similarity in Qwen's layer-18 hidden states (AUC 0.93 tune / 0.99 held-out), idle-time work on a background thread; its recall 0.772 still trails plain lookahead.
- **#6 done (2026-12-21): predictor overhead cut.** Predictors queue GPU work in `Predictor.queue()` before the routing sync; `run_experts` copies routing + guess to the host in one `.cpu()` (`moe_block._to_host`) and passes it to `on_layer(..., queued=)`. Lookahead with `min_prob=0` ranks with folded routers `W' = W·diag(g)` (`ModelContext.folded_router`): 2 launches per guess instead of ~9, same experts. Same-process A/B (`none` / before / after): Qwen NF4 21.93 / 18.07 / 20.75 tok/s (overhead 17.6% → 5.4%), Granite 14.10 / 12.67 / 13.79 (10.1% → 2.2%); recall unchanged (0.780, 0.857). Details: ARCHITECTURE.md §14b.
- **#8 done (2026-12-21): no more LRU scan for eviction.** `ExpertCache` keeps a min-heap of stale experts keyed by last-use stamp (`_stamp`, `_stale_heap`, `_waiting`); `begin_layer` pushes the experts that just turned stale, `_pick_victim` pops. Picks exactly the expert the old scan did (`test_stale_heap_matches_lru_scan`). A/B: Granite 88 device slots, all in RAM 13.90 → 14.42 tok/s (+3.7%); Qwen bf16 default budgets 4.65 → 4.73 (noise; disk-bound).
- **#4 done (2026-12-21): CUDA-graph decode.** `decode_step.DecodeStep` (used by `Engine.decode_logits` on CUDA) replays the fixed-shape parts of each layer as CUDA graphs: A = layer input + norm + q/k/v + RoPE, B = o_proj + residual + norm + router + shared expert; attention and `run_experts` stay eager. Logits bitwise equal to `model(...)`. Same-process A/B: Qwen NF4 30.1 → 55.8 tok/s, NF4 exact 20.6 → 29.1, Granite bf16 16.7 → 21.4; launches per token 1,258 → ~120 on Qwen. `MOE_NO_GRAPHS=1` turns it off.
- **Prefetching from RAM now wins (2026-12-21):** `run_experts` asks the predictor *after* launching the experts that need no disk read (the routing sync leaves the GPU idle, so predictor Python before the launches was pure latency). Qwen NF4, all experts in RAM, graphs on, lookahead vs none: 0.75 GB VRAM 43.4 vs 34.9 (+24%), 1.5 GB +15%, 3 GB +6%, default 4.8 GB −4%. Disk-bound bf16 unchanged (+15%).
- **First-load VRAM spill fixed (2026-12-21):** the first default-budget load in a process decoded 3× slower; fp32 router/shared-expert params were allocated by `to_empty` before the bf16 cast and left ~1.8 GB reserved, filling the 12 GB card (Windows then spills into shared memory). The model is now cast on the meta device first, and `VRAM_RESERVE_GB` = 2.5.
- **Sync-free NF4 decode (2026-12-21, step 1 toward llama.cpp speed):** when the RAM tier holds every expert, no MoE layer waits for the CPU anymore. `ExpertCache.table` (GPU, `[layers, E]` byte addresses: VRAM slot or pinned RAM row) lets `nf4_kernel.TableDecoder` find each expert itself; misses are read straight from pinned RAM over PCIe (zero-copy, 91% of memcpy speed on WDDM). Routing is copied back asynchronously and the cache bookkeeping runs ~1 layer late (`Runtime.syncfree_finish` / `_process_routing`, `drain_async`); the expert kernels are graph C in `DecodeStep`. One batch in ascending id order: deterministic run to run. Qwen NF4, same process: default budgets `none` 51.3 → 61.3 tok/s, 0.75 GB 29.5 → 35.8. CPU-side prefetching didn't pay in this mode (fixed by GPU staging, next entry). GPU is now 95% busy; 7 of 14 ms/token are bf16 non-expert GEMVs, so quantizing resident weights is next. `MOE_NO_SYNCFREE=1` turns it off. Details: ARCHITECTURE.md §14b "Sync-free".
- **GPU-side lookahead prefetch (2026-12-21, `nf4_kernel.Stager`):** in sync-free mode the lookahead guess (folded router, queued after graph B) is copied by the GPU itself: `_stage_copy` on a side stream moves guessed experts not in VRAM into a ring of staging slots (`depth+1` sets × `top_k+extra`), overlapping the next layer's attention; `TableDecoder` checks the layer's set before `cache.table`. Logits are bitwise identical with staging on/off/wrong guesses. Qwen NF4 lookahead vs none: default budget 65.4 vs 59.0 tok/s, 1.5 GB 42.4 vs 38.8, 0.75 GB 39.1 vs 36.0 (CPU-side prefetch was 61.0 / 32.1 / 27.3). `MOE_NO_GPU_STAGE=1` turns it off. Details: ARCHITECTURE.md §14b "GPU-side lookahead prefetch".
- **Quantized resident weights (2026-12-21, `qlinear.py`, `--resident-quant nf4|int8`):** attention + shared expert → NF4 (`QuantLinear`, fused GEMV for decode, exact dequant + `F.linear` otherwise), lm_head → int8 per row, embedding table → pinned RAM (`PinnedEmbedding`). Shells are swapped in before `to_empty` and weights quantized on the GPU at load; `default_budgets` gets the smaller resident size. On Qwen all 1440 NF4 experts now fit in VRAM; `enable_table` fills free slots and the runtime skips the predictor when `cache.all_on_device()`. Qwen NF4 default budgets: 66.2 → **102 tok/s** with either format. Quality vs bf16: int8 resident KL 0.0205 (same as experts-only NF4, 0.0214), NF4 resident 0.0606, so **int8 is the default** for the CLIs and the suite (`--resident-quant int8|nf4|none`, `qlinear.DEFAULT_RESIDENT_QUANT`); the library default (`load_offloaded_model` / `Engine`) stays bf16 so the exactness tests compare against plain HF. LM Studio Q4_K_M rerun on a clean GPU: 188.6 tok/s on the suite prompts. Next lever: NF4 GEMV kernels at ~130–220 GB/s (int8 lm_head reaches ~470). Details: ARCHITECTURE.md §14b "Quantized resident weights".
- **Faster decode kernels (2026-12-21):** Qwen NF4 + int8 resident, default budgets: 101.5 → **142.6 tok/s** (profile), suite 145 tok/s, 12/13 (LM Studio Q4_K_M 188.6, 11/13: gap ~1.3×). (1) NF4 experts 3.28 → 1.42 ms per token: `_row_dot_g` loads each group's scale once (rows must start on a group boundary, `nf4_kernel.grouped`; else `_row_dot`), `_moe_down_part` runs (row block, expert) in parallel and `_sum_parts` adds the experts in order (ascending id, sorted in-kernel, so `syncfree_experts` no longer sorts), tiles `(8, 128, 1 warp)`; `BLOCK_P` stays 128 because 256 was faster but doubled the distance from the exact path (rel. error 1.1e-4 vs 5.3e-5; old kernels 4.9e-5). (2) `syncfree_finish` skips the routing readback + bookkeeping when `cache.all_on_device()` (counts the hits). (3) `fused_ops.rope_qk`: RoPE in one launch, bitwise equal, bf16 only. (4) `Engine.new_kv` uses an unlimited `StreamingKVCache` on CUDA by default (`DynamicCache` copies the whole cache per token: 3k context 81 → 102 tok/s). int8 GEMVs (3.74 ms) are at ~93% of bandwidth. Open: long-context attention (~3 ms at 3k, flash-decoding would break `DecodeStep == model()` bitwise), the partial-residency cliff (4% of experts outside VRAM → 67 tok/s, CPU-bound), first-request slot filling. Details: ARCHITECTURE.md §14b "Faster decode kernels".
- **Prefetch fixes 1–4 below are done** (2026-11): stale-only eviction for prefetches, lower-volume predictor defaults, one sync per layer in `run_experts`, one sync per layer in the lookahead predictors, `--host-gb` in bench.

## Current results (CUDA, Granite, 199 of 768 experts on GPU, page cache bypassed, store on a SATA SSD)
`bench --budgets 0.26 --limit 2 --max-new-tokens 48`, decode tok/s (run-to-run noise is roughly ±5%):

| host RAM tier | none | lookahead | combined |
|---|---|---|---|
| 0 (disk only) | 1.50 | 1.58 | 1.51 |
| 1.2 GB (half the experts) | 2.38 | 2.39 | 2.48 |
| 3 GB (all experts) | 9.76 | 8.03 | 8.21 |

Before the fixes, prefetching made disk-only runs ~45% slower (lookahead 0.86 vs none 1.47 tok/s, reads 64 vs 35 GB). Now reads grow only 5–10% and prefetching is break-even to slightly faster when disk is involved. Note: the old metrics counted the current layer's own reads as "late prefetches" and RAM-tier copies as device hits; `hit_rate` is now the true device hit rate (none ≈ 0.43, predictors ≈ 0.70).

## Profile result (2026-12-16, Qwen NF4, everything in RAM): dequantize is the bottleneck
55.8 ms per token with predictor `none` (17.9 tok/s); the GPU is busy 38.8 ms of it, and **~29 ms of that is NF4 dequantization** in `Dequantizer.dequantize_into` (4 full passes through a float32 buffer per expert, ×96 experts per token). A fused dequant kernel (read packed once, write bf16 once) should save ~25 ms/token and stays bitwise exact. Next: ~17 ms/token of GPU idle from ~2,240 kernel launches per token. The routing sync is only ~3%. `combined` costs 25% here (13.4 tok/s). Details: ARCHITECTURE.md §14b.

**#13 done (2026-12-16): NF4 decode now multiplies straight from the 4-bit weights (llama.cpp style).**
`nf4_kernel.LayerDecoder` (Triton) runs one token through all of a layer's routed experts in two
launches, unpacking weights in registers (no bf16 copy in memory). Decode tok/s, one process:

| | bf16 | NF4 exact (unpack + F.linear) | NF4 fused |
|---|---|---|---|
| Granite, all experts on GPU | 15.2 | 12.8 | **28.4** |
| Qwen1.5-MoE, default budgets | 9.9 (doesn't fit) | 20.5 | **31.6** |

Not bitwise: only the fp32 summation order differs (every other rounding is replicated). On Qwen
the fused path is mean KL 0.0018 from the exact path, top-1 agreement 98.8% (NF4 vs bf16 itself is
0.0095); greedy text matched on 2 of 3 prompts and diverged at a near-tie on the third. The exact
path stays for prefill and with `MOE_NF4_EXACT=1` / `runtime.nf4_fused = False`; tests check it
bitwise, and the fused path within tolerance and with the same greedy tokens.

**Earlier the same day (fused dequant only): the dequant wasn't the bottleneck after all.**
`moeprefetch/nf4_kernel.py` (Triton) does the dequant in one pass, bitwise equal to the torch path:
GPU busy fell from 39.7 to 14.6 ms/token, and CPU cost per call from 70 to 25 µs. But in a
same-process A/B on Qwen NF4, decode speed didn't change (20.3 vs 20.7 tok/s), because the dequant
GPU time was already hidden behind CPU work. **Decode is CPU-bound**: ~1,860 kernel launches
(~20 ms) plus Python bookkeeping per token, and the GPU is now ~75% idle. On Granite with all
experts on the GPU: bf16 17.1, NF4 fused 14.1, NF4 plain 13.0 tok/s, so NF4 is still 18% slower than
bf16 because of the extra launch and slicing per expert. Next: #4 (fewer launches; CUDA graphs) and
one dequant launch per layer instead of one per expert. Profiles from separate processes vary by
~10%; compare in one process (flip `cache.dequant.fused`) for small differences.

With default budgets and only half of bf16's experts in RAM (rest on NVMe), prefetching was **19% faster** on Qwen (9.9 vs 8.3 tok/s): the first clean win, and the regime issue #5 asked about.

## The open problem: prefetching barely pays off
Why: (Update 2026-12-21: after #4 and the predictor reorder, lookahead wins in the RAM→VRAM regime too, +6–24% on Qwen NF4; see Where we left off.) Granite's compute per token is tiny, so there is almost nothing to hide I/O behind. Disk-bound runs are bandwidth-bound (only fewer reads help), and when everything is in RAM a miss is a ~0.2 ms PCIe copy, so predictor overhead (router scoring + Python bookkeeping per layer) cost ~18% before #6 and ~5% after. Next ideas, roughly in priority order:
1. **Test on a bigger model** (OLMoE, Qwen1.5-MoE) where expert compute is larger, and on the NVMe (D:) instead of the SATA SSD. Prefetching should matter more there.
2. ~~**Cut predictor overhead**~~ (#6, done 2026-12-21: folded routers + the guess rides the routing sync).
3. **Stage depth ≥ 2 predictions into the host tier only** (disk→RAM, no device slot), and promote them when they become depth 1.
4. ~~`_dev_alloc` LRU scan~~ (#8, done 2026-12-21: stale heap, see Gotchas).
5. **Later:** offline trace record/replay to tune policies quickly, a learned predictor, and quantized experts (needed for Mixtral-size models).

## Commands
```bash
pip install -e ".[dev]"     # after installing the right torch build (CUDA/ROCm) — see README
pytest                      # always run after changing cache/moe_block/model code
python main.py convert <hf-repo-or-dir> --out store/<name>
python main.py generate --store store/<name> --gpu-expert-gb 3 --stats -p "..."   # default predictor: plain lookahead
python main.py bench --store store/<name> --budgets 0.15 0.3 0.5 --limit 4 [--host-gb 1.2]
python main.py convert <hf-repo-or-dir> --out store/<name>-nf4 --quant nf4   # 4-bit experts
python main.py quality --store store/<name> --store-b store/<name>-nf4       # KL / top-1 / ppl
python chat.py            # terminal chat;  python compare.py  # record-and-replay A/B
# any of generate/bench/chat/compare: --kv-gpu-gb N  caps KV VRAM, the rest streams from pinned RAM
python main.py suite --store D:/store/qwen15moe --store-nf4 D:/store/qwen15moe-nf4   # all variants -> bench/results/suite-*/ + Postgres
python main.py dashboard import                      # backfill old suite-* folders into Postgres
python main.py dashboard migrate-sqlite              # copy the old SQLite bench/results/suite.db (done 2026-12-16)
python main.py profile --store D:/store/qwen15moe-nf4 [--predictors none combined]   # where decode time goes -> bench/results/profile-*/
python main.py convo --store D:/store/qwen15moe --host-expert-gb 12   # scripted multi-turn users per predictor -> bench/results/convo-*/
docker compose -f grafana/docker-compose.yml up -d   # Postgres (127.0.0.1:5434) + Grafana at http://localhost:3000 (start Docker Desktop first)
```
On the Windows dev machine, use `.venv\Scripts\python` (CUDA torch is only in the venv). C: is nearly full, so put new big models/stores on D: (the 2 TB 990 PRO NVMe).
Good models to test with: Granite 1B-A400M (~2.7 GB, fast iteration), `allenai/OLMoE-1B-7B-0924` (~14 GB), `Qwen/Qwen1.5-MoE-A2.7B` (~28 GB).

## Code map
- `moeprefetch/adapters.py`: per-architecture differences (MoE attribute name, router name, routing order `softmax_topk` vs `topk_softmax`, checkpoint renames, shared experts). Add new architectures here.
- `moeprefetch/convert.py` → `store.py`: `experts.bin` holds fixed-size, 4 KiB-aligned records laid out as `[gate_up (2I×H) | down (H×I)]`. `resident.safetensors` holds all non-expert weights.
- `moeprefetch/cache.py`: `ExpertCache`. **All bookkeeping happens on the main thread.** Worker threads only read from disk into host slots reserved in advance. Events guard slot reuse.
- `moeprefetch/moe_block.py`: `OffloadedMoEBlock` (routing) and `Runtime.run_experts`. Order of work for each layer:
  1. `predictor.queue()`, then copy routing + the queued guess to the host (the one sync), `begin_layer`, urgent-prefetch the current layer's experts
  2. compute the experts already on the device first (launches only)
  3. ask the predictor and prefetch its guesses (after the launches so it overlaps GPU work, before any disk wait)
  4. add up the results in expert order, which keeps them bitwise identical to HF
- Sync-free decode (`Runtime._run_syncfree`): with every expert in the RAM tier and fused NF4, steps 1–3 above are skipped; the experts run via `cache.table` and the bookkeeping happens when the async routing copy lands. With a folded-router lookahead, `Runtime.stage_after` / `stage_wait` add GPU staging (`nf4_kernel.Stager`); the CPU then doesn't prefetch the guesses.
- `moeprefetch/decode_step.py`: `DecodeStep`, batch-1 decode with CUDA graphs (#4). It re-implements the decoder layer forward op for op for the 4 architectures (it doesn't call the HF layer modules' forward), so **any change to a decoder layer's math or to `OffloadedMoEBlock.route`/`shared_out` must keep `tests/test_decode_step.py` (torch.equal) green**. New architectures need a branch there or `supported()` must refuse them.
- `moeprefetch/model.py`: builds the HF model on the meta device and swaps in the offloaded blocks. RoPE buffers are rebuilt after loading. A forward pre-hook on `post_attention_layernorm` captures the residual stream for lookahead.
- `moeprefetch/predictors/`: subclass `Predictor`, implement `on_layer` / `on_prefill_end` (optionally `begin_request(prompt: PromptInfo)` / `reset_session()`), and register it in `predictors/__init__.py`. Need GPU work? Queue it in `queue()` and read the host copy from `on_layer(..., queued=)`; never `.cpu()` inside `on_layer` (that's a second sync per layer). `semantic.py` + `style.py`: the style-aware predictor.
- `moeprefetch/metrics.py`: `hit_rate`, `pred_recall` (predictor accuracy, independent of budget), `prefetch_precision`, `late_prefetch`, `stall_s`, `gb_read`, `decode_tok_s`.

- `moeprefetch/qlinear.py`: quantized resident weights (`QuantLinear` NF4/int8, `PinnedEmbedding`, `quant_targets`); wired in `load_offloaded_model(resident_quant=)`. Tests: `tests/test_qlinear.py`.
- `moeprefetch/fused_ops.py`: small fused decode kernels that stay bitwise equal to torch (`rope_qk`, used by `DecodeStep._pre`). Tests: `tests/test_fused_ops.py`, `test_decode_step.py::test_graph_step_matches_forward_bf16`.
- `moeprefetch/quant.py`: NF4. Record = `[codes numel/2 bytes | float32 absmax numel/G]`, element order unchanged (gate | up | down), groups never cross parts. `StoreLayout.quant/group_size/slot_dtype/slot_numel`; the device tier holds packed uint8 records and `ExpertCache.get()` dequantizes into one scratch buffer on the compute stream.
- `moeprefetch/kv.py`: `StreamingKVCache` (an HF `Cache` of `KVLayer`s). Preallocated `[B,Hkv,cap,D]` buffers with one shared `cap` (grows in `chunk`-token steps), so every view has the same strides. `plan_gpu_layers` keeps layers `[0,n_gpu)` on the device; the rest live in pinned RAM and are streamed into 2 staging buffers one layer ahead on the KV cache's own copy stream (prefetch of the first spilled layer starts at layer 0's update). `n_gpu` only decreases within a request. `Engine(kv_gpu_gb=None)` uses an unlimited `StreamingKVCache` on CUDA (no per-token `torch.cat`) and HF's `DynamicCache` elsewhere.
- `bench/suite.py`: the prompt set (`bench/suite_prompts.jsonl`) through every variant (`--variant name:store=..|hf=..`; the first is the reference). Quality = teacher-forced KL / top-1 / ppl on the reference's text, plus token match and `expect` accuracy. Speed and memory per variant. Writes summary.csv, prompts.csv, outputs.md, report.txt, and the run into the dashboard Postgres (a warning, not a failure, if it is down).
- `bench/db.py` + `grafana/`: PostgreSQL (Docker `moe-postgres`, `postgresql://moe:moe@127.0.0.1:5434/moe`, or `--db` / `$MOE_DB_URL`) with tables `runs` / `variants` / `prompt_results` (run_id = results folder name; rows replaced per run). Grafana OSS in Docker reads it through its built-in Postgres datasource (uid `moe-suite`). The dashboard JSON is hand-maintained; `tests/test_db.py` runs every panel query, so keep queries plain SQL that Postgres accepts (`ROUND` needs `::numeric`), with `$run`, `${variant:sqlstring}`, `$category`.
- Full design write-up: `ARCHITECTURE.md`. Background (LLM/MoE structure, adapters, NF4): `CONCEPTS.md`.

## Gotchas
- NF4 stores change outputs vs bf16 by design. Their exactness test compares against the HF model with the *dequantized* expert weights (`tests/test_quant.py`), and that must stay exact like the other equivalence tests. Qwen1.5-MoE NF4 store: `D:/store/qwen15moe-nf4` (6.53 GiB experts vs ~23 GiB bf16).
- KV streaming must stay bitwise exact: `tests/test_kv.py` checks logits with KV budgets 0 / mid-request spill / unlimited are `torch.equal`. Tiny test models have 3 layers, so "partial" placement (some layers resident) is only reachable in the 4-layer unit tests. Qwen KV is ~192 KB/token (bf16).
- Requires transformers 5.x. HF modules store experts as fused 3D params, but the converter reads checkpoints in both per-expert and fused formats.
- Benchmarks bypass the OS page cache (`bypass_page_cache=True`), otherwise misses look free. Linux: `POSIX_FADV_DONTNEED`; macOS: `F_NOCACHE`; Windows: `FILE_FLAG_NO_BUFFERING` via ctypes, one handle per thread, reading whole padded records into 4 KiB-aligned buffers (`aligned_empty`; other buffers go through a bounce buffer).
- Predictors accept parameters on the CLI: `--predictor "lookahead:extra=0,depth=2,min_prob=0.05"` (also in `bench --predictors`).
- Cache eviction index (#8): every change to `dev_lru` order must call `_touch(key)` and every `wanted` write must go through `_want(key, v)`, or the stale heap misses experts and eviction silently diverges from LRU (the equivalence test catches it).
- Cache eviction: each resident expert has a `wanted` visit number; `begin_layer` advances the layer's visit counter. Speculative prefetches only evict *stale* experts (wanted visit already started without being routed). The runtime's prefetch of the current layer's experts is `urgent=True` and counts as a miss/host hit, not a prefetch.
- The HF hub cache in this huggingface_hub version stores files under a shared `~/.cache/huggingface/hub/blobs/`. Deleting the `models--*` folder doesn't free the space.
- Profiler labels (`moe_block.label`) are off unless `Runtime.profile` is True. In key_averages every label appears twice (CPU span + GPU-side `gpu_user_annotation` copy); filter by `device_type`.
- Postgres URL: use `127.0.0.1`, never `localhost`. On this Windows machine `localhost` tries `::1` first and the connection hangs (it froze the test run). DB tests use a throwaway schema per test and skip if Postgres isn't up; a conftest fixture redirects `bench.db.DEFAULT_DB` so tests never touch the real database.
- NF4 on CUDA needs Triton (`pip install triton-windows` on Windows; `pip install -e .[triton]`). Decode uses `nf4_kernel.LayerDecoder` (equal up to rounding, not bitwise); prefill and `MOE_NF4_EXACT=1` use unpack + F.linear (bitwise exact, the reference the equivalence tests check). The unpack itself is also a Triton kernel, bitwise equal to the torch path (`MOE_NO_FUSED_DEQUANT=1` turns it off). `LayerDecoder` passes expert slots to the GPU through a ring of pinned buffers guarded by events: a single reused buffer raced when a layer launched two batches (caught by `test_layer_decoder_matches_unpacked_path`).
- CUDA graphs (#4): graph inputs/outputs must keep fixed addresses (write into `DecodeStep`'s buffers with `copy_`, never rebind them), graphs must replay in recording order (one shared pool), and nothing inside a graph may sync with the host or depend on the token (no `.item()`, no Python branches on values). Profiler labels are off while recording.
- Sync-free table (`ExpertCache.table`): every install/eviction must update it (done in `_install` / `_dev_alloc`), and a slot may only be reused after `dev_used`, which eviction now records on the compute stream because the CPU runs ahead of the GPU. `tests/test_syncfree.py::test_table_tracks_cache_under_churn` checks the table against `dev_lru` / `host_lru`. Anything that reads cache metrics or state mid-generation must call `runtime.drain_async()` first.
- Staging ring (`Stager`): a set may only be overwritten once its previous reader is queued before the copy (the copy waits on the current stream); sets are indexed by MoE position and slot ids are global keys `layer·E + expert`. Never stage from `table` (a VRAM slot could be evicted): copies read `cache.host_table`, and experts already in VRAM get id −1 so the decoder uses the live table.
- Triton may compile `(a*b).to(bf16).to(float32) + c` into an FMA and drop the rounding (seen in the RoPE kernel). Kernels that must be bitwise equal to torch round with integer bit ops (`fused_ops._bf16`); check new elementwise kernels with `torch.equal`, not by reading the code.
- Equivalence tests must stay exact. Any change that alters numerics in `run_experts` is a bug, not a tolerance issue. **One deliberate exception (user decision, 2026-12-16):** NF4 decode via `nf4_kernel.LayerDecoder` sums in a different fp32 order, llama.cpp style, and is tested within tolerance plus same greedy tokens. Its exact twin (`MOE_NF4_EXACT=1`) and every bf16/fp32 path stay bitwise exact.
