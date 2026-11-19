# moeprefetch architecture

This document explains how every part of the code works and how the parts fit together.
For setup and commands see `README.md`; for the current status and open problems see `CLAUDE.md`.

---

## 1. The problem

A Mixture-of-Experts (MoE) transformer replaces each dense MLP with **E experts** plus a small
**router**. Each token uses only the top-k experts per layer (Qwen1.5-MoE: k = 4 of E = 60 per layer,
24 layers, so 1,440 experts and ~25 GB in bf16). Most parameters are experts, but only a few are
used per token. So:

* **Resident weights** (attention, embeddings, norms, routers, shared experts) stay on the GPU
  all the time. They are small (Qwen: ~3.5 GB).
* **Experts** live on the SSD and move through a **RAM tier** to a **VRAM tier** when needed.
* **Predictors** guess which experts upcoming layers or tokens will need and **prefetch** them,
  so the disk read or PCIe copy overlaps with compute instead of stalling it.
* **NF4 quantization** shrinks every expert ~3.5x, so each tier holds ~3.5x more experts and
  every read moves ~3.5x fewer bytes.

One MoE block, for a token x ∈ ℝᴴ:

```
router logits     z = W_r · x                           W_r ∈ ℝ^{E×H}
routing           top-k experts i, weights w_i           (softmax-then-topk or topk-then-softmax)
expert            f_i(x) = W_down,i · ( act(W_gate,i · x) ⊙ (W_up,i · x) )
block output      y = Σ_{i∈topk} w_i · f_i(x)   (+ σ(w_sg·x) · shared_expert(x) for Qwen2-MoE)
```

---

## 2. The big picture

```
                 ┌───────────── one-time ─────────────┐
HF checkpoint ──►│ convert.py  (+ quant.py for NF4)   │──► store directory
(safetensors)    └────────────────────────────────────┘     experts.bin       all experts, fixed-size records
                                                            resident.safetensors everything else
                                                            index.json        StoreLayout
                                                            source.json, config + tokenizer files

run time:
  chat.py / compare.py / main.py generate / bench ──► generate.Engine
                                                         │
                         model.load_offloaded_model ─────┤ builds HF model on "meta", swaps MoE blocks
                                                         ▼
   HF decoder layer ──► OffloadedMoEBlock.route ──► Runtime.run_experts ──► ExpertCache.get ──► F.linear
                                 │                         │      ▲
                                 │                         ▼      │ prefetch(keys)
                                 │                     Predictor ─┘
                                 ▼
                         ExpertCache tiers:  ExpertStore (disk) → host_buf (pinned RAM) → dev_buf (VRAM)
```

---

## 3. Package map

| Path | Responsibility |
|---|---|
| `main.py` | CLI: `convert`, `generate`, `bench`, `chat`, `compare`, `quality`, `suite` |
| `chat.py`, `compare.py` | Thin wrappers around `moeprefetch.chat.main` / `moeprefetch.compare.main` |
| `moeprefetch/adapters.py` | Per-architecture names and rules (OLMoE, Qwen2-MoE, Mixtral, GraniteMoE) |
| `moeprefetch/convert.py` | HF checkpoint → store (optionally NF4) |
| `moeprefetch/quant.py` | NF4 levels, quantize, nibble packing, `Dequantizer` |
| `moeprefetch/store.py` | `StoreLayout` (index.json), `ExpertStore` (record reads, page-cache bypass) |
| `moeprefetch/device.py` | Device choice, `Streams` (CUDA copy stream + events; no-ops on CPU/MPS) |
| `moeprefetch/cache.py` | `ExpertCache`: VRAM + RAM tiers, async disk reads, eviction policy |
| `moeprefetch/moe_block.py` | `OffloadedMoEBlock` (routing) and `Runtime.run_experts` (the hot path) |
| `moeprefetch/model.py` | Builds the offloaded HF model, default memory budgets |
| `moeprefetch/predictors/` | `none`, `frequency`, `prompt_profile`, `lookahead`, `combined` |
| `moeprefetch/metrics.py` | Hit/miss/prefetch counters, timings, derived rates |
| `moeprefetch/kv.py` | `StreamingKVCache`: KV cache with a VRAM budget, spilled layers streamed from pinned RAM |
| `moeprefetch/generate.py` | `Engine`: tokenizer + model + prefill/decode loop |
| `moeprefetch/chat.py` | Model discovery on all drives, terminal chat REPL |
| `moeprefetch/compare.py` | Record prompts with one variant, replay on the other, compare stats |
| `bench/run_bench.py` | Predictor × budget sweep → table + CSV |
| `bench/quant_quality.py` | KL / top-1 / perplexity between two stores (bf16 vs NF4) |
| `bench/suite.py`, `bench/suite_prompts.jsonl` | One prompt set through every variant (bf16, NF4, KV streaming, plain transformers): speed, memory and quality CSVs |
| `tests/` | Tiny random models, no downloads (see §13) |

---

## 4. Adapters (`adapters.py`)

Each supported `model_type` has an `Adapter` that records what differs between architectures:

* `moe_attr`: the decoder-layer attribute holding the MoE block (`mlp` or `block_sparse_moe`).
* `router_attr`: the router's name (`gate` or `router`), so checkpoint keys load unchanged.
* `routing`:
  * `softmax_topk` (OLMoE, Qwen2-MoE, Mixtral): `p = softmax(z)`, keep the top k, optionally
    renormalize `w_i = p_i / Σ_topk p_j` (`norm_topk_prob`).
  * `topk_softmax` (Granite): keep the top-k logits, then softmax over just those.
* `has_shared_expert` (Qwen2-MoE).
* `parse_expert_key`: recognizes expert tensors in **both** checkpoint styles:
  * per-expert: `model.layers.L.mlp.experts.E.{gate_proj|up_proj|down_proj|w1|w3|w2}.weight`
  * fused: `model.layers.L.mlp.experts.{gate_up_proj|down_proj}` or `input_linear/output_linear`
    (`[E, …]` tensors)
* `rename_resident`: maps old checkpoint names to the names transformers 5 expects.

Adding an architecture means adding an entry to `ADAPTERS`. Nothing else in the code is
model-specific.

---

## 5. The store format (`store.py`, `convert.py`)

### 5.1 Files

| File | Content |
|---|---|
| `experts.bin` | `num_moe_layers × E` records, each padded to a 4 KiB multiple |
| `index.json` | `StoreLayout`: model_type, dtype, hidden H, intermediate I, E, moe_layers, record_bytes, quant, group_size |
| `resident.safetensors` | All non-expert weights in the model dtype |
| `source.json` | Where the store was converted from (used by chat.py to link checkpoints) |
| `config.json`, tokenizer files | Copied from the checkpoint |

### 5.2 Record layout

Records are addressed as `offset(layer, expert) = (pos(layer) · E + expert) · record_bytes`.
Loading one expert is therefore **one contiguous, aligned read**.

**Plain store** (bf16/fp16/fp32):
```
[ gate (I×H) | up (I×H) | down (H×I) ]  in the model dtype       payload = 3·I·H·s bytes
```
`split_record` views it as `gate_up [2I, H]` (gate rows first) and `down [H, I]`.

**NF4 store** (`quant = "nf4"`, group size G = 64):
```
[ codes: numel/2 bytes | absmax: numel/G float32 ]               numel = 3·I·H
payload = numel/2 + 4·numel/G bytes  ≈ 4.5 bits per weight
```
* The element order is unchanged (gate | up | down), and groups run over that flat order.
* Every part starts on a group boundary (`I·H % G == 0` is checked). So a part can be
  quantized on its own, and per-expert and fused checkpoints produce identical bytes.
* Each byte holds two codes: element 2k in the low nibble, element 2k+1 in the high nibble.

### 5.3 Conversion

`convert(source, out, dtype, quant, group_size)`:
1. `resolve_source` uses a local folder, or downloads the repo's safetensors, json and tokenizer files.
2. `experts.bin` is pre-sized to `total_bytes`.
3. Every shard is streamed once:
   * **Expert tensors** are written at `offset(layer, expert) + part offset`, or quantized first
     for NF4. For NF4, codes go to `elem_off/2` and scales to `numel/2 + 4·elem_off/G`
     (`StoreLayout.quant_part_offsets`).
   * **Other tensors** are cast to the model dtype, renamed, and collected for `resident.safetensors`.
4. Checks that every expert received gate, up and down.
5. Writes `resident.safetensors`, `index.json` and `source.json`, and copies config and tokenizer files.

Old `index.json` files without `quant`/`group_size` still load: the defaults are `None` and `64`.

### 5.4 Reading (`ExpertStore`)

* `read_into(layer, expert, out_uint8)` reads one record into a host slot. It is thread-safe,
  with one file handle per thread.
* **Page-cache bypass** (`bypass_page_cache=True`, used by benchmarks and compare.py) makes
  every miss a real disk read:
  * Windows: `FILE_FLAG_NO_BUFFERING` via ctypes. Offset, length and buffer address must be
    sector-aligned, so it reads the whole padded record into 4 KiB-aligned buffers
    (`aligned_empty`) and uses a bounce buffer otherwise.
  * Linux: `POSIX_FADV_DONTNEED` after the read.
  * macOS: `F_NOCACHE`.
* `read(layer, expert)` is a slow convenience path that returns real tensors, dequantized
  for NF4 stores.

---

## 6. NF4 quantization (`quant.py`)

NF4 (QLoRA's 4-bit NormalFloat) has 16 fixed levels. They are quantiles of a normal
distribution scaled to [-1, 1], dense near 0 where most weights are.

```
per group g of G = 64 weights:
  a_g    = max |w_i|                          float32 scale  (a_g = 0 → every code is level 0.0)
  code_i = nearest level to w_i / a_g          torch.bucketize on the 15 midpoints
  w'_i   = a_g · NF4[code_i]                   dequantized value
```

* The largest-magnitude weight of a group maps to ±1, so it is reproduced exactly.
* Rounding error is at most half the largest level gap × `a_g`.
* **`Dequantizer`** holds a `[256, 2]` table mapping one byte to its (low level, high level)
  pair. Dequantizing is `index_select(table, codes) → view [numel/G, G] → × absmax[:, None]`,
  in float32 (one rounding), then a copy into the compute dtype.
  * The same operations run on CPU and GPU, so the results are **bitwise identical** (tested).
  * It is plain PyTorch with no custom kernels, so it works on CUDA, ROCm, MPS and CPU.
* **Cost:** a Qwen expert reads ~4.6 MB packed and writes ~17 MB in bf16, roughly tens of µs
  on a 4070-class GPU. A fused int4 matmul could remove that later.

---

## 7. Memory tiers: `ExpertCache` (`cache.py`)

### 7.1 Buffers

| Tier | Buffer | Shape / dtype |
|---|---|---|
| Device | `dev_buf` | `[device_slots, slot_numel]` of `slot_dtype`: model dtype × 3IH, or uint8 × payload_bytes for NF4 |
| Host | `host_buf` | `[host_slots, record_bytes]` uint8, 4 KiB-aligned rows, pinned on CUDA |
| NF4 scratch | `scratch` | `[3IH]` in the compute dtype, where `get()` dequantizes into |

* Budgets in GB become slots via `slots = floor(GB·2³⁰ / payload_bytes)`, so NF4
  automatically fits ~3.5x more experts per GB.
* The host tier doubles as the **staging area** for disk reads. It always has at least
  `max_inflight + workers` slots.

### 7.2 Threads and ordering

* **All bookkeeping runs on the main thread.** The worker pool (`workers` threads) only runs
  `store.read_into` into host slots that were reserved in advance.
* Host→device copies run on a dedicated **CUDA copy stream** (`device.Streams`).
* **Events guard slot reuse:**
  * `dev_ready[slot]`: copy finished. Compute waits on it in `get()`.
  * `dev_used[slot]`: compute finished with the slot. A new copy into it waits on this.
  * `host_copied[hslot]`: the device copy finished reading the host slot. Reuse of the host
    slot waits on this.
* On CPU/MPS the stream helpers are no-ops, because work is already ordered.

### 7.3 Public API

| Call | Meaning |
|---|---|
| `begin_layer(layer, keys)` | The router picked `keys`: protect them, `visits[layer] += 1` |
| `prefetch(keys, urgent=False)` | Start bringing keys toward the device without blocking: on device → touch LRU; read in flight → mark "want device"; in host RAM → copy now; else start a disk read |
| `get(key)` | Blocking: returns device views `(gate_up, down)` and counts exactly one of device_hit / late_prefetch / host_hit / miss. For NF4 it dequantizes into `scratch` on the compute stream (ordered, so one scratch is enough) |
| `release(key)` | Compute is done with the key: record `dev_used`, unpin |
| `unprotect()` | End of layer |
| `drain()` | Wait for all in-flight reads (compare.py calls it after each turn) |
| `close()` | Stop workers, close files, drop buffers (frees pinned RAM) |

### 7.4 Eviction policy: "stale-only" prefetching

* Every resident expert has `wanted[key]`, the layer visit at which it is next expected.
  `begin_layer` advances `visits[layer]`.
* An expert is **stale** when `wanted <= visits[layer]`: its expected visit came and went
  without the router picking it.
* **Speculative prefetches** may only take free or stale slots, and are capped at
  `max_inflight` reads. A wrong guess therefore never evicts something still useful.
* **Urgent loads** (the current layer's experts) may evict any unprotected, unpinned expert,
  in LRU order.
* `get()` sets `wanted = visits + 1`, because an expert used now is likely reused at the
  layer's next visit.

---

## 8. The hot path (`moe_block.py`)

`OffloadedMoEBlock` replaces each HF MoE block. It owns only the router (and the shared
expert for Qwen2-MoE).

* **`route(h)`:** router matmul and softmax in float32, matching HF exactly.
* **`Runtime.run_experts(layer, h, topi, topw, act)`:**
  1. `topi.cpu()` is **the one device→host sync per layer**. Everything after it indexes with
     host-side routing, so queuing GPU work never waits.
  2. `begin_layer`, then `prefetch(keys, urgent=True)` for this layer's experts.
  3. While decoding: score the predictions made earlier for this layer
     (`pred_hits += |predicted ∩ needed|`, `pred_demand += |needed|`). Then ask the predictor
     about later layers and `prefetch` its answer.
  4. Compute experts **already on the device first**, giving the rest time to arrive:
     `gate, up = (W_gate_up · x).chunk(2)`, then `y = w · W_down · (act(gate) ⊙ up)`.
  5. Sum the results in **ascending expert order**, which keeps outputs bitwise identical to HF.

`model.load_offloaded_model` builds the HF model on the `meta` device (no memory), swaps in the
offloaded blocks, and allocates and loads the resident weights, checking for missing or
unexpected keys. It then rebuilds the RoPE buffers and registers a forward pre-hook on every
`post_attention_layernorm` that stores the residual stream entering the MoE block
(`runtime.residuals[layer]`), which the lookahead predictors read. Default budgets on CUDA:
`device GB = max(0.5, 0.8·free_VRAM − 1.5)` and `host GB = 8`.

---

## 9. Predictors (`predictors/`)

All predictors subclass `Predictor` and implement `on_layer(layer, routing, residual, decoding)`,
which returns `[(layer', expert), …]` in priority order, and optionally `on_prefill_end()`.
`ModelContext` gives them `moe_layers`, E, k, routing type, and every layer's router and norm.
`next_layers(layer, depth)` returns the following `depth` MoE layers.

| Name | Idea |
|---|---|
| `none` | Never predicts (baseline) |
| `frequency` | The next layer's globally most-used experts so far |
| `prompt_profile` | Routing counts from the prompt (prefill) plus recent decode tokens with decay. Prefetches each upcoming layer's top experts |
| `lookahead` | Runs the **next layers' routers on the current residual**: `p = softmax(W_r,ℓ' · RMSNorm_ℓ'(r_ℓ))`, keeps experts with `p ≥ min_prob`, scored `p / ahead`, depth 2 by default. The residual stream changes slowly between layers, so this is accurate |
| `combined` | Lookahead scores blended with the prompt profile |

Parameters come from the CLI: `--predictor "lookahead:depth=2,min_prob=0.05,extra=0"`.

---

## 10. Metrics (`metrics.py`)

* Every demand lookup counts in exactly one of `device_hits`, `late_prefetch`, `host_hits`, `misses`.
* Other counters: `stall_s`, `prefetch_issued/used/wasted`, `pred_demand/hits`, `bytes_read`,
  `disk_reads`, `tokens`, `prefill_s`, `decode_s`.
* Derived values:
  * `hit_rate = device_hits / lookups`
  * `prefetch_precision = used / issued`
  * `pred_recall = pred_hits / pred_demand` (predictor accuracy, independent of budget)
  * `decode_tok_s = tokens / decode_s`
  * `gb_read`

---

## 10b. The KV cache (`kv.py`)

Attention needs every past key and value: `K_l, V_l ∈ [B, Hkv, n, D]` per layer. The cache costs
`2 · L · Hkv · D · s` bytes per token, which is ~192 KB for Qwen1.5-MoE in bf16: 0.8 GB at 4K
tokens and 6.4 GB at 32K. That VRAM competes with expert slots.

* **Default (`kv_gpu_gb=None`):** HF's `DynamicCache`, entirely on the GPU. It `torch.cat`s
  each layer's KV on every token.
* **`StreamingKVCache(num_layers, device, budget_gb, chunk)`:** an HF `Cache` whose layers are
  `KVLayer`s. HF attention calls `update(k, v)` as usual. How it works:
  * **Preallocated buffers:** each layer's K and V live in `[B, Hkv, cap, D]` buffers. New tokens
    are written at `[n, n+t)`, and the returned view is `[..., :n+t, :]`.
    * `cap` is shared by all buffers and grows to `ceil(need / chunk) · chunk`.
    * Every view therefore has identical strides, so a streamed layer and a resident layer run
      the same kernels and give **bitwise-identical** results.
  * **Placement**, recomputed whenever `cap` grows:
    ```
    per_layer = 2 · B · Hkv · cap · D · s
    n_gpu = L                                              if L · per_layer ≤ budget
          = clamp(⌊(budget − 2 · per_layer) / per_layer⌋, 0, L)   otherwise (2 staging buffers)
    ```
    * Layers `[0, n_gpu)` stay on the device, and layers `[n_gpu, L)` move to pinned RAM.
    * `n_gpu` only goes down within a request, so a layer moves at most once.
  * **Streaming:** two device staging buffers alternate between consecutive spilled layers.
    1. `update(0)` (the start of each forward step) starts copying the first spilled layer's
       `[..., :n, :]` into its staging buffer on the KV copy stream.
    2. A spilled layer's `update` waits for that copy event, writes the new tokens into the
       staging buffer, and queues the same tokens staging → host. The host copy therefore
       always holds the complete history.
    3. It then starts copying the *next* spilled layer into the other staging buffer. That copy
       waits for a compute event, so the layer two back has finished reading the buffer.
    4. The copy overlaps this layer's attention and expert compute.
    * A staging buffer that already holds a layer in full is not copied again. With one or two
      spilled layers, nothing is streamed after the first step.
  * **Memory:** growth runs once per `chunk` tokens. It synchronizes, reallocates, and moves
    newly spilled layers device → host.
  * **Streams:** the cache has its own `device.Streams` copy stream, separate from the expert
    cache's, so KV and expert copies can use both copy engines.
  * **Metrics:**
    * `kv_steps`
    * `kv_spilled_layer_steps`, reported as `kv_spilled_layers` = the average number of layers
      kept in RAM
    * `kv_bytes_h2d` (`kv_gb_h2d`)
    * `kv_bytes_d2h`
* **Engine:**
  * `Engine(..., kv_gpu_gb=N, kv_chunk=256)` uses `new_kv()` for every request, and `close_kv()`
    frees the buffers.
  * `--kv-gpu-gb` is accepted by `generate`, `bench` (which adds a CSV column), `chat.py` and
    `compare.py`, where both variants get the same budget and the tables add KV rows.

---

## 11. Generation (`generate.py`)

`Engine(store, **load_kwargs)` holds the model, tokenizer, cache and metrics.

* **`generate_ids`:**
  1. `runtime.begin_request()`
  2. One prefill pass over the prompt with a fresh KV cache from `new_kv()`: a `DynamicCache`,
     or a `StreamingKVCache` when `kv_gpu_gb` is set.
  3. `runtime.end_prefill()`, which switches to decode mode and prefetches the predictor's
     warm-up set.
  4. The token loop, greedy or sampled (`p ∝ exp(z/T)`). It stops on EOS, at
     `max_new_tokens`, or when `on_token` returns True.
* **Timings:** prefill and decode are timed after a stream synchronize.
* **Determinism:** greedy output is identical with or without prefetching, for any budget.
  The cache never changes values, only where they come from and when.

---

## 12. User-facing tools

### 12.1 `chat.py`: terminal chat
* **Discovery:** scans every drive letter (depth 3), the HF hub cache and `store/` for model folders.
  * `classify` sorts them into store (ready, with an `nf4` tag if quantized), checkpoint
    (needs convert) and unsupported.
  * `link_stores` folds a checkpoint into the store(s) made from it, via `source.json` or an
    identical `config.json`. One checkpoint can own several stores, e.g. bf16 and nf4.
* **Conversion:** a checkpoint is converted to `D:/store/<name>` after a free-space check.
* **Host RAM tier size:** `min(total, max(0, 0.6·available − 4))` GB.
* **Mode:** "chat" uses the chat template; "raw" (base models) uses a `User:`/`Assistant:`
  transcript with stop strings on any new speaker line.
* **Streaming:** `_Stream` holds back text that could be the start of a stop string and
  handles partial UTF-8.
* **`ChatSession`:** keeps the history, trims the oldest turns to fit the context, and
  handles Ctrl+C.
* **Commands:** `/help`, `/clear`, `/stats`, `/mode`, `/system`, `/max`, `/exit`, and
  `\` for line continuation.

### 12.2 `compare.py`: fair A/B without two models at once
* **Phase 1:** you chat with variant A ("model only" = predictor `none`, or "model + predictor").
  Each turn is appended to `sessions/<time>.jsonl` with its settings.
* **Phase 2:** on `/exit`, A is fully unloaded and B is loaded with the **same budgets** (fixed
  before phase 1). The same prompts replay in order, with greedy decoding and replies capped
  at the recorded length.
* **Fairness:** the page cache is bypassed, and `cache.drain()` runs after every turn so
  typing time gives no free prefetch.
* **Report:** a per-prompt and total table (tok/s, prefill, hit rate, misses, stall, GB read,
  precision/recall) with % differences, whether the outputs were identical, and a
  `.results.json` file. `--replay` re-runs a saved session.

### 12.3 `bench/run_bench.py`
Sweeps predictor × budget (a fraction of all experts on the device, plus `--host-gb`). Each
config gets a fresh Engine and is freed afterwards, including pinned memory. Prints a table
and writes a CSV.

### 12.4 `bench/quant_quality.py` (`main.py quality`)
1. Store A greedily continues each prompt.
2. Both stores then read prompt + continuation in one teacher-forced pass, loaded one at a time.
3. Reports, over the continuation positions:
   * `KL(A‖B) = mean_t Σ_v p_A (log p_A − log p_B)`
   * top-1 agreement
   * each store's perplexity

### 12.5 `bench/suite.py` (`main.py suite`)
Runs one prompt set through several **variants** and writes everything to
`bench/results/suite-<time>/`. The files are rewritten after every variant, so a crash keeps
the earlier results.
* **Variants**, given as `name:key=value,...`:
  * `store=DIR` runs offloaded, with `predictor=`, `kv=` (KV VRAM GB), `gpu=` and `host=`.
  * `hf=DIR` runs plain transformers with `device_map="auto"`. Layers that don't fit in VRAM
    stay in RAM, and accelerate copies them to the GPU on every forward pass. This is the
    "out of the box" baseline.
  * The defaults come from `--store` (`bf16`, `bf16-noprefetch`), `--store-nf4` (`nf4`,
    `nf4-kvstream`) and the stores' `source.json` (`hf-out-of-box`).
  * The first variant is the **reference**.
* **Prompts** (`suite_prompts.jsonl`): 1-shot Q/A prompts with `expect` answers (facts, math,
  reasoning, multilingual), open-ended prompts that are only read, and two needle-in-a-haystack
  prompts of 1K and 4K tokens that exercise the KV cache.
  * The prompts are tokenized once, so every variant sees identical ids.
  * Generation is greedy and never stops at EOS, so every variant produces the same number of
    tokens.
* **Quality:**
  * `kl`, `top1` and `ppl` come from a teacher-forced pass over the *reference's* continuation
    (as in 12.4).
  * `match` = the share of the reference's tokens reproduced before the first difference.
  * `accuracy` = an expected string appears in the first answer (cut at a blank line or the
    next `Q:`).
* **Speed and memory:**
  * `decode_tok_s`, `prefill_tok_s`, `ttft_s`, `load_s`
  * `peak_vram_gb` (`max_memory_allocated`), `ram_gb`
  * offloaded variants only: hit rate, GB read, stall, KV layers spilled and GB streamed
* **Files:** `summary.csv` (one row per variant), `prompts.csv` (one row per variant × prompt,
  including the text), `outputs.md` (the outputs side by side), `report.txt`, `config.json`.
* **Failures:** a variant that fails (e.g. out of memory) gets an `error` row and the rest
  still run. If the reference fails, the suite stops.

---

## 13. Tests (`tests/`)

All tests use tiny random models built by `conftest.make_tiny` (4 architectures, H = 32), so no
downloads are needed.

| File | Covers |
|---|---|
| `test_equivalence.py` | Offloaded == HF reference for every architecture × predictor × CPU/CUDA, with 3 device slots |
| `test_cache.py`, `test_store.py` | Tier logic, eviction, events and copy-stream stress; record reads, alignment, bypass |
| `test_predictors.py` | `next_layers` and other predictor units |
| `test_smoke.py` | Predictors really predict; Engine, bench and generate CLI end to end |
| `test_chat.py` | Discovery, linking (including bf16 + nf4 stores of one checkpoint), streaming stops, scripted REPL |
| `test_compare.py` | Record → replay for both orders, saved-session replay, menus, metric helpers |
| `test_kv.py` | KV layers return exactly what was written (across growth, all budgets, CPU/CUDA), placement math, mid-request spill, **streamed KV == HF DynamicCache and bitwise equal across budgets** for every architecture, CUDA stress under expert churn, Engine/CLI/bench/chat/compare flags |
| `test_suite.py` | Variant parsing, scoring, a full 5-variant run on the tiny model (KV streaming / no predictor give **KL exactly 0**, transformers ≈ 0, NF4 > 0), output files, failure isolation, `--only` / overrides, CLI, CUDA `device_map` path |
| `test_quant.py` | NF4 levels, nibbles, error bounds, the parts-never-share-a-group property, CPU vs CUDA bitwise dequant, layout and back-compat, converter, cache packing, **NF4 model == HF model with dequantized experts** (all architectures × predictors × devices, including 2-slot churn), quality bound, CLI/bench/quality smoke |

Rule: equivalence tests stay exact. A change to numerics in `run_experts` is a bug, not a
tolerance problem.

---

## 14. Life of one decode token (Qwen, NF4, combined predictor)

1. `Engine` calls `model(input_ids=[[tok]], past_key_values=kv)`.
2. Layer ℓ attention runs with resident weights and the KV cache.
   * With `--kv-gpu-gb`, a spilled layer's KV was streamed into a staging buffer while layer
     ℓ−1 computed, and the next spilled layer's copy starts now.
   * The pre-hook saves the residual `r_ℓ`.
3. `OffloadedMoEBlock.route` produces the top-4 experts. `run_experts` syncs the routing to
   the host once.
4. `begin_layer`, then an urgent `prefetch` of those 4 experts:
   * already in VRAM: nothing to do;
   * in RAM: a ~4.6 MB copy on the copy stream;
   * otherwise: a disk read on a worker thread.
5. The predictor scores layers ℓ+1 and ℓ+2 with their routers on `r_ℓ` and prefetches the
   likely experts into free or stale slots only.
6. For each expert, resident ones first:
   * `get` waits for its copy event and dequantizes NF4 → bf16 into the scratch buffer;
   * two matmuls run;
   * `release`.
7. Weighted outputs are summed in expert order, plus the gated shared expert.
8. After the last layer the logits produce the next token.

---

## 14b. Measured results and where the time goes

### Suite run (2026-11-19, Qwen1.5-MoE-A2.7B, RTX 4070 SUPER 12 GB, 64 GB RAM)
`main.py suite --store D:/store/qwen15moe --store-nf4 D:/store/qwen15moe-nf4 --gpu-gb 5 --host-gb 24`.
There were 18 prompts and 936 generated tokens per variant. Quality is measured against `bf16`.

| Variant | Decode tok/s | Prefill tok/s | Peak VRAM | Accuracy | KL vs bf16 | Top-1 | Match |
|---|---|---|---|---|---|---|---|
| bf16 (reference) | 14.2 | 417 | 10.0 GB | 12/13 | 0 | 100% | 100% |
| bf16, no prefetch | 15.4 | 413 | 10.0 GB | 12/13 | 0 | 100% | 100% |
| nf4 | 16.1 | 400 | 10.1 GB | 12/13 | 0.0095 | 97.1% | 62.5% |
| nf4, KV all in RAM (`kv=0`) | 12.4 | 355 | 10.1 GB | 12/13 | 0.0095 | 97.1% | 62.5% |

* **NF4 costs almost no quality:**
  * Same answers right.
  * Perplexity 1.347 vs 1.341, 97% top-1 agreement.
  * Greedy text drifts after a while (62% of tokens match before the first difference), which
    is normal for 4-bit.
  * Every variant misses the same reasoning question, which is a limit of the base model.
* **Budgets matter more than anything else.** The first run used the default budgets:
  7.1 GB of experts in VRAM and an 8 GB RAM tier.
  * Peak VRAM was 12.18 GB on a 12 GB card, so Windows silently spilled into shared system
    memory.
  * The bf16 experts (23 GB) didn't fit in RAM, so the run read 1,135 GB from the SSD.
  * The result was **1.4 tok/s**.
  * With `--gpu-gb 5 --host-gb 24`: 9.5 GB read (the initial load only), 10 GB peak VRAM,
    **14.2 tok/s**.
  * The defaults (`model.default_budgets`) need fixing:
    * subtract the resident weights (~3.5 GB for Qwen) and the prefill working memory from
      the VRAM budget;
    * size the host tier from available RAM, as `chat.py` does.
* **Once every expert is in RAM, prefetching hurts slightly** (14.2 vs 15.4 tok/s). A miss is
  just a ~0.2 ms PCIe copy, so predictor overhead outweighs the saved stalls.
* **NF4 is only ~13% faster than bf16** despite a much higher device hit rate (86% vs 60%).
  Expert copies are no longer the bottleneck.
* **Streaming every KV layer (`kv=0`) costs ~23%**, and ~50% at 4K tokens (7.1 vs 14.4
  tok/s). That is the worst case. A real budget spills only the last few layers.

### Why ~16 tok/s, and why NumPy wouldn't help
* **The arithmetic already runs in compiled code.** All of it is PyTorch calls that run
  C++/CUDA kernels; Python only decides which kernels to launch.
* **NumPy would be slower.** It runs on the CPU only, so every tensor would leave the GPU and
  come back.
* **The gap:** 16 tok/s is ~62 ms per token. Reading the ~2.7B active parameters (~5 GB in bf16)
  at the card's memory bandwidth takes ~11 ms, so the GPU mostly waits.
* **Likely causes (to confirm by profiling):**
  1. **One GPU→CPU sync per layer.** `run_experts` copies the routing to the host so Python can
     look experts up in the cache. The CPU and GPU take turns instead of overlapping, 24
     times per token.
  2. **Many tiny kernels.** Each expert is several small ops, ~5 experts per layer (top-4 +
     shared) × 24 layers. That is hundreds of launches per token at ~5–10 µs each.
  3. **Python bookkeeping per expert.** Cache lookups, eviction, events and predictor scoring.
     These are small dicts and lists, so NumPy can't speed them up either; only doing less
     work, or moving it to C++, can.

### Speed roadmap
| Step | Effect | Effort |
|---|---|---|
| Profile one decode step (`torch.profiler`) | Shows which cause dominates before optimizing | small |
| Skip the predictor when the host tier holds every expert | Removes overhead that doesn't pay off there | small |
| Fix `default_budgets` (resident weights + RAM-based host tier) | The plain command gets ~10× without flags | small |
| One routing read per layer, shared by cache, predictor and metrics | Fewer CPU/GPU bubbles | medium |
| Batched / grouped expert matmul per layer | One launch per layer instead of many | medium |
| CUDA graphs / `torch.compile` for the static parts (attention, norms) | Many kernels per launch; expert choice changes every token, so only parts of a step can be captured | medium–hard |
| C++ extension for cache/routing bookkeeping | Python out of the per-expert loop; only if profiling says so | hard |

---

## 15. Planned next steps

* **Dynamic mixed precision:** keep both bf16 and NF4 copies. Misses load the small NF4 copy,
  and hot experts are upgraded to bf16 in the background.
* **KV-cache reuse across chat turns:** today every turn re-prefills the whole conversation.
  A persistent `StreamingKVCache` per chat session would remove that.
* **Shared VRAM pool:** shrink expert slots and grow the KV budget dynamically, instead of two
  fixed budgets.
* **Lower predictor overhead:** fused lookahead routers, asynchronous prediction, and a stale
  queue instead of the LRU scan in `_dev_alloc`.
* **Fused int4 matmul** (e.g. PyTorch's tinygemm kernel) to skip the dequant scratch write.
* **Speed:** see the roadmap in 14b (profile first, then fewer syncs and fewer launches).
