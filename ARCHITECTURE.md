# moeprefetch architecture

This document explains how every part of the code works and how the parts fit together.
For setup and commands see `README.md`; for the current status and open problems see `CLAUDE.md`.
New to LLMs, MoE or quantization? Read `CONCEPTS.md` first: it explains the model side
(embedding table, attention, experts, NF4) from scratch. Section 0 below explains the systems
terms (streams, events, pinned memory, …) used here.

Every formula is followed by a table explaining each symbol. Qwen1.5-MoE values are given as
examples.

---

## 0. Terms used in this document

| Term | Meaning |
|---|---|
| Expert | One small MLP of an MoE layer. Identified by a **key** = (layer, expert number). |
| Resident weights | Everything that isn't a routed expert (attention, embeddings, norms, routers, shared experts). Always in VRAM. |
| Tier | A level of the memory hierarchy holding experts: disk (SSD), host (RAM), device (VRAM). |
| Slot | One fixed-size place for one expert in the host or device tier. |
| Hit / miss | A **device hit**: the expert was already in VRAM. A **host hit**: it was in RAM and had to be copied. A **miss**: it had to be read from disk. |
| Prefetch | Starting to load an expert *before* the router asks for it, so the load overlaps with compute. |
| Stall | Time the computation spends waiting for an expert to arrive. |
| LRU | Least Recently Used: when space is needed, evict the item that was used longest ago. |
| Pinned memory | RAM that the OS may not move or swap out, so the GPU can copy from it directly and asynchronously. Normal ("pageable") RAM must be staged first. |
| CUDA stream | A queue of GPU work. Work in one stream runs in order; different streams can run at the same time, e.g. a copy stream copying while the compute stream computes. |
| CUDA event | A marker recorded in a stream. Another stream (or the CPU) can wait until the marker is reached, e.g. "don't compute with this slot until its copy has finished". |
| Sync (synchronize) | The CPU waits until the GPU has finished queued work. Necessary to read GPU results in Python, but it stops the CPU from queuing more work meanwhile. |
| Kernel / launch | One GPU function (e.g. a matmul). Each launch has a fixed overhead of a few µs. |
| Page cache | The OS keeps recently read file data in RAM, so re-reading it is free. Benchmarks bypass it so disk reads are real. |
| `meta` device | A PyTorch pseudo-device: tensors have shapes but no memory. Used to build the model skeleton without allocating weights. |
| HF | Hugging Face `transformers`, the library whose model code moeprefetch reuses. |
| Prefill / decode | Processing the prompt in one pass / generating one token per pass (see CONCEPTS.md 2.7). |
| Nibble | Half a byte (4 bits). NF4 stores two codes per byte. |

---

## 1. The problem

A Mixture-of-Experts (MoE) transformer replaces each dense MLP with **E experts** plus a small
**router**. Each token uses only the top-k experts per layer. Qwen1.5-MoE has k = 4 of
E = 60 per layer and 24 layers: 1,440 experts, ~23 GB in bf16. Most parameters are experts,
but only a few are used per token. So:

* **Resident weights** stay on the GPU all the time. They are small (Qwen: ~3.7 GB).
* **Experts** live on the SSD and move through a **RAM tier** to a **VRAM tier** when needed.
* **Predictors** guess which experts upcoming layers or tokens will need and **prefetch** them,
  so the disk read or PCIe copy overlaps with compute instead of stalling it.
* **NF4 quantization** shrinks every expert ~3.5x, so each tier holds ~3.5x more experts and
  every read moves ~3.5x fewer bytes.

One MoE block, for one token:

```
router logits     z = W_r · x
routing           pick the top-k experts and their weights w_i   (softmax-then-topk or topk-then-softmax)
expert i          f_i(x) = W_down,i · ( act(W_gate,i · x) ⊙ (W_up,i · x) )
block output      y = sum over i in topk of  w_i · f_i(x)
                      (+ sigmoid(w_sg · x) · shared_expert(x)   for Qwen2-MoE)
```

| Symbol | Meaning |
|---|---|
| `x` | One token's hidden vector entering the MoE block (H numbers). |
| `H` | Hidden size, the length of each token's vector (Qwen: 2048). |
| `E` | Experts per layer (Qwen: 60). |
| `k` | Experts each token uses per layer (Qwen: 4). |
| `I` | An expert's intermediate size, its inner width (Qwen: 1408). |
| `W_r` | The router's weight matrix [E × H], one row per expert. |
| `z` | The router logits, one score per expert (E numbers). |
| `topk` | The set of the k chosen expert numbers. |
| `i` | An expert number. |
| `w_i` | The weight given to expert i's output. |
| `f_i(x)` | Expert i's output (H numbers). |
| `W_gate,i`, `W_up,i` | Expert i's gate and up matrices, [I × H] each. |
| `W_down,i` | Expert i's down matrix, [H × I]. |
| `act` | The activation function (SiLU for all supported models). |
| `⊙` | Elementwise multiplication. |
| `y` | The block's output (H numbers). |
| `sigmoid(a)` | 1 / (1 + exp(−a)), a number between 0 and 1. |
| `w_sg` | The shared-expert gate's weight vector (H numbers). |
| `shared_expert(x)` | The output of the shared expert, an MLP that runs for every token. |

---

## 2. The big picture

```
                 +------------- one-time -------------+
HF checkpoint -->| convert.py  (+ quant.py for NF4)   |--> store directory
(safetensors)    +------------------------------------+      experts.bin           all experts, fixed-size records
                                                             resident.safetensors  everything else
                                                             index.json            StoreLayout
                                                             source.json, config + tokenizer files

run time:
  chat.py / compare.py / main.py generate / bench / suite --> generate.Engine
                                                                  |
                          model.load_offloaded_model -------------+  builds the HF model on "meta", swaps MoE blocks
                                                                  v
   HF decoder layer --> OffloadedMoEBlock.route --> Runtime.run_experts --> ExpertCache.get --> F.linear
                                                         |       ^
                                                         v       | prefetch(keys)
                                                      Predictor -+

   ExpertCache tiers:  ExpertStore (disk)  -->  host_buf (pinned RAM)  -->  dev_buf (VRAM)
```

---

## 3. Package map

| Path | Responsibility |
|---|---|
| `main.py` | CLI: `convert`, `generate`, `bench`, `chat`, `compare`, `quality`, `suite`, `dashboard` |
| `chat.py`, `compare.py` | Thin wrappers around `moeprefetch.chat.main` / `moeprefetch.compare.main` |
| `moeprefetch/adapters.py` | Works out from the model itself how to offload it (structure, names, routing check) |
| `moeprefetch/convert.py` | HF checkpoint → store (optionally NF4) |
| `moeprefetch/quant.py` | NF4 levels, quantize, nibble packing, `Dequantizer` |
| `moeprefetch/qlinear.py` | Quantized resident weights (`--resident-quant`): `QuantLinear` (NF4 / int8, fused GEMV for decode, exact dequant + `F.linear` otherwise), `PinnedEmbedding` (table in pinned RAM) |
| `moeprefetch/fused_ops.py` | Small fused decode kernels that stay bitwise equal to the torch ops they replace: `rope_qk` (HF RoPE for one token, q and k in one launch; bf16 only, rounding done with integer bit ops the compiler can't fold). |
| `moeprefetch/store.py` | `StoreLayout` (index.json), `ExpertStore` (record reads, page-cache bypass) |
| `moeprefetch/device.py` | Device choice, `Streams` (CUDA copy stream + events; no-ops on CPU/MPS) |
| `moeprefetch/cache.py` | `ExpertCache`: VRAM + RAM tiers, async disk reads, eviction policy |
| `moeprefetch/moe_block.py` | `OffloadedMoEBlock` (routing) and `Runtime.run_experts` (the hot path) |
| `moeprefetch/model.py` | Builds the offloaded HF model, default memory budgets |
| `moeprefetch/decode_step.py` | `DecodeStep`: one batch-1 decode token with the fixed-shape parts of each layer replayed as CUDA graphs (#4, §14b), or the whole token as one graph (#32) |
| `moeprefetch/decode_attn.py` | Split-K decode attention (`moe_decode`), length from GPU memory for the token graph |
| `moeprefetch/tables.py` | `DiskEmbedding`: huge lookup tables (Qwen4's n-gram embedding) memory-mapped from the store's `tables/` |
| `moeprefetch/predictors/` | `none`, `frequency`, `prompt_profile`, `lookahead`, `combined` |
| `moeprefetch/metrics.py` | Hit/miss/prefetch counters, timings, derived rates |
| `moeprefetch/kv.py` | `StreamingKVCache`: KV cache with a VRAM budget, spilled layers streamed from pinned RAM |
| `moeprefetch/generate.py` | `Engine`: tokenizer + model + prefill/decode loop |
| `moeprefetch/chat.py` | Model discovery on all drives, terminal chat REPL |
| `moeprefetch/compare.py` | Record prompts with one variant, replay on the other, compare stats |
| `bench/run_bench.py` | Predictor × budget sweep → table + CSV |
| `bench/quant_quality.py` | KL / top-1 / perplexity between two stores (bf16 vs NF4) |
| `bench/suite.py`, `bench/suite_prompts.jsonl` | One prompt set through every variant (bf16, NF4, KV streaming, plain transformers): speed, memory and quality CSVs |
| `bench/db.py`, `grafana/` | Suite results in SQLite, and a Grafana OSS dashboard (Docker) on top of it (12.6) |
| `tests/` | Tiny random models, no downloads (see §13) |

---

## 4. Adapters (`adapters.py`)

There is no list of supported models. `get_adapter(config)` works out an `Adapter` from the model
itself and caches it in `ADAPTERS` (one per distinct config, about 0.1-1 s the first time):

1. **Build** the Hugging Face model on the meta device (no memory). Multimodal checkpoints: only
   `config.text_config`.
2. **Read the structure:** the MoE block is the decoder layer's child that has `experts`; layers,
   E, I, H and the router weight `[E, H]` come from the modules and their shapes.
3. **Names:** checkpoint names are translated with transformers' own conversion table
   (`get_model_conversion_mapping`). `Adapter.plan` sorts every tensor into expert / resident /
   disk table / unused, and refuses unexplained or missing ones before anything is written.
4. **Check the experts:** tiny random experts run through the model's class and through
   `W_down @ (act(W_gate @ x) * (W_up @ x))`. Different result: refused.
5. **Check the block:** the model's MoE block (random weights, stub experts, fp32 and bf16) runs
   next to `OffloadedMoEBlock`.
   * Bitwise equal → `native`: `OffloadedMoEBlock` replaces it (fused routing kernels; CUDA graphs
     for the models in `decode_step.SUPPORTED`). OLMoE, Qwen2/3/3.5/4-MoE, Mixtral, Granite, ...
   * Not equal (sigmoid scores, expert groups, bias terms, ungated shared experts: GLM-4 MoE,
     DeepSeek-V3, MiniMax-M2, ...) → the model's own block stays and only its `experts` becomes
     `OffloadedExperts`, so routing is Hugging Face's own code. Decode is eager, so slower.

Anything that fails raises `UnsupportedModel` with the reason (e.g. GPT-OSS: its experts have biases).

Also read from the model: `norm_attr` (the norm lookahead hooks; `None` = the block's own input, with
an all-ones `UnitRMSNorm`), `plain_kv` (whether `StreamingKVCache` fits; latent attention uses HF's
cache), `fp32` (weights transformers keeps in fp32 inside a bf16 model) and `fp32_weights` (Mixtral's
routing weights stay fp32; they were rounded to bf16 before 2026-12-28, so bf16 Mixtral was slightly
off). `QUIRKS` holds the few things that can't be read from a model: Qwen4's disk table and its
tokenizer folder.

The two routing orders `OffloadedMoEBlock` knows:

```
softmax_topk:   p_i = exp(z_i) / sum_{j = 1..E} exp(z_j),   keep the top k,   w_i = p_i
                with norm_topk_prob:  w_i = p_i / sum_{j in topk} p_j
topk_softmax:   keep the top-k logits,   w_i = exp(z_i) / sum_{j in topk} exp(z_j)
```

| Symbol | Meaning |
|---|---|
| `z_i` | Router logit of expert i. |
| `p_i` | Router probability of expert i over all E experts. |
| `j` | Runs over the experts in the sum: all E, or only the top k. |
| `topk` | The k chosen experts. |
| `w_i` | Final weight of chosen expert i. |
| `norm_topk_prob` | Config flag: rescale the k weights so they add up to 1 (always on for Mixtral). |

A new architecture needs no code if it passes the checks. `tests/test_adapters.py` compares tiny models
of eight architectures that have no entry anywhere with Hugging Face, bitwise in bf16.

---

## 5. The store format (`store.py`, `convert.py`)

**Lookup tables on disk (`tables/`, `tables.py`, 2026-12-25).** Qwen4's per-layer n-gram
embedding is 160 M rows × 128 (38 GiB bf16, 128 checkpoint shards), far too big for VRAM or a
pinned buffer, and each token reads only a few rows. The converter writes the shards back to back
into `tables/<module name>.bin` (row order = HF's `Concatenate(dim=0)`) with `tables.json`
(`rows`, `dim`, `dtype`, `file`); `convert --tables-from <other store>` hard-links an existing
table instead of rewriting 38 GiB. At load, `tables.DiskEmbedding` replaces the module: an
`np.memmap` of the file, rows gathered on the CPU (the OS page cache keeps hot rows) and copied to
the activations' device. Its `weight` is an empty CPU tensor, because HF's code only reads
`weight.device`.

### 5.1 Files

| File | Content |
|---|---|
| `experts.bin` | `num_moe_layers × E` records, each padded to a 4 KiB multiple |
| `index.json` | `StoreLayout`: model_type, dtype, hidden H, intermediate I, E, moe_layers, record_bytes, quant, group_size |
| `checksums.json` | one CRC32 per expert record and per 64 MiB of the other weight files; read by `main.py verify` |
| `resident.safetensors` | All non-expert weights in the model dtype |
| `source.json` | Where the store was converted from (used by chat.py to link checkpoints) |
| `config.json`, tokenizer files | Copied from the checkpoint |

### 5.2 Record layout

Every expert is one record, found by a simple formula, so loading an expert is **one
contiguous, aligned read**:

```
offset(layer, expert) = (pos(layer) · E + expert) · record_bytes
```

| Symbol | Meaning |
|---|---|
| `layer` | The model layer number. |
| `pos(layer)` | Its index among the MoE layers only (0, 1, 2, …). |
| `E` | Experts per layer. |
| `expert` | The expert number within the layer (0 … E−1). |
| `record_bytes` | The size of one record, padded up to a multiple of 4096 bytes. |
| `offset` | The byte position of the record in `experts.bin`. |

**Plain store** (bf16/fp16/fp32): the three matrices one after another, in the model dtype.

```
record  = [ gate (I×H) | up (I×H) | down (H×I) ]
payload = 3 · I · H · s   bytes
```

| Symbol | Meaning |
|---|---|
| `I` | The expert's intermediate size. |
| `H` | The hidden size. |
| `s` | Bytes per weight in the model dtype (bf16/fp16: 2, fp32: 4). |
| `payload` | The useful bytes of a record, before padding. |

`split_record` views a record as `gate_up [2I, H]` (gate rows first) and `down [H, I]`.

**NF4 store** (`quant = "nf4"`, group size G = 64):

```
record  = [ codes: numel/2 bytes | absmax: numel/G float32 values ]
numel   = 3 · I · H
payload = numel/2 + 4 · numel/G   bytes   ≈ 4.5 bits per weight
```

| Symbol | Meaning |
|---|---|
| `numel` | The number of weights in one expert. |
| `numel/2` | Bytes of codes: two 4-bit codes fit in one byte. |
| `G` | The group size: weights that share one scale (64). |
| `4 · numel/G` | Bytes of scales: one 4-byte float32 per group. |
| `4.5 bits` | 4 bits per code + 32/G = 0.5 bits of scale per weight. |

* The element order is unchanged (gate, up, down), and groups run over that flat order.
* Every part starts on a group boundary (`I·H % G == 0` is checked). So a part can be
  quantized on its own, and per-expert and fused checkpoints produce identical bytes.
* Each byte holds two codes: element 2k in the low nibble, element 2k+1 in the high nibble.

### 5.3 Conversion

`convert(source, out, dtype, quant, group_size)`:

1. `resolve_source` uses a local folder, or downloads the repo's safetensors, json and
   tokenizer files.
2. `experts.bin` is pre-sized to `total_bytes`.
3. Every shard (checkpoint file) is streamed once. **Expert tensors** are written at
   `offset(layer, expert) + part offset`, quantized first for NF4. **Other tensors** are cast
   to the model dtype, renamed, and collected for `resident.safetensors`.
4. Checks that every expert received gate, up and down.
5. Writes `resident.safetensors`, `index.json` and `source.json`, and copies config and
   tokenizer files.

Where an NF4 part goes inside its record (`StoreLayout.quant_part_offsets`):

```
codes at   elem_off / 2
scales at  numel / 2 + 4 · elem_off / G
```

| Symbol | Meaning |
|---|---|
| `elem_off` | The part's first weight within the record: gate 0, up I·H, down 2·I·H. |
| `numel` | Weights per expert (3·I·H). |
| `G` | The group size (64). |

Old `index.json` files without `quant`/`group_size` still load: the defaults are `None` and `64`.

An interrupted conversion is never mistaken for a store: the old `index.json` is removed before
`experts.bin` is touched, and the new one is written last. NaN, infinity and wrong shapes stop it.
Loading checks file sizes, `index.json`, the header of `resident.safetensors`, and that
`index.json` and `config.json` describe the same model (`StoreError`). It doesn't check the weights
themselves, because that means reading the whole store: that's what `main.py verify` is for.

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
* `read(layer, expert)` is a slow convenience path that returns real tensors, dequantized for
  NF4 stores.

---

## 6. NF4 quantization (`quant.py`)

NF4 (QLoRA's 4-bit NormalFloat) has 16 fixed levels: quantiles of a normal distribution scaled
to [−1, 1], close together near 0 where most weights are. CONCEPTS.md §5 explains it with a
worked example.

```
for each group g of G = 64 weights:
    a_g    = max over the group of abs(w_i)          float32 scale (a_g = 0: every code is level 0.0)
    code_i = nearest level to w_i / a_g              torch.bucketize on the 15 midpoints between levels
    w'_i   = a_g · NF4[code_i]                       dequantized value
```

| Symbol | Meaning |
|---|---|
| `g` | One group of G = 64 consecutive weights. |
| `i` | A weight's position within the group. |
| `w_i` | The original weight. |
| `abs(w_i)` | Its absolute value. |
| `a_g` | The group's absmax: its largest absolute weight, used as the scale. |
| `w_i / a_g` | The weight scaled into [−1, 1]. |
| `NF4[c]` | Level number c of the 16 fixed levels (c = 0 … 15). |
| `code_i` | The 4-bit number stored for weight i. |
| `w'_i` | The value reconstructed at compute time, an approximation of w_i. |

* The largest-magnitude weight of a group maps to ±1, so it is reproduced exactly.
* Rounding error is at most half the largest gap between neighbouring levels, times `a_g`.
* **`Dequantizer`** holds a `[256, 2]` table that maps one byte to its (low level, high level)
  pair. Dequantizing runs `index_select(table, codes)`, views the result as `[numel/G, G]`,
  multiplies by `absmax[:, None]` in float32 (one rounding), then copies into the compute
  dtype.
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
| Host | `host_buf` | `[host_slots, record_bytes]` uint8, 4 KiB-aligned rows, pinned on CUDA (≥64 MiB: exact size, see below) |
| NF4 scratch | `scratch` | `[3IH]` in the compute dtype, where `get()` dequantizes into |

Budgets in GB become slot counts:

```
slots = floor( GB · 2³⁰ / payload_bytes )
```

| Symbol | Meaning |
|---|---|
| `GB` | The budget, e.g. `--gpu-expert-gb` or `--host-expert-gb`. |
| `2³⁰` | Bytes per GiB. |
| `payload_bytes` | The size of one expert (NF4 experts are ~3.5x smaller, so ~3.5x more fit). |
| `slots` | How many experts fit in that tier. |

The host tier doubles as the **staging area** for disk reads. It always has at least
`max_inflight + workers` slots.

**Exact-size pinned memory (2026-12-25).** PyTorch's caching host allocator rounds every pinned
block up to a power of two: a 17 GiB RAM tier committed 32 GiB. On Windows the commit limit is RAM +
page file (67.6 GB here), so Qwen4's bf16 store with a 24 GB tier failed at load ("resource already
mapped" when pinning the embedding, or an access violation in `load_file`). `store.aligned_empty`
now gets buffers ≥64 MiB from `store.exact_pinned`: `cudaHostAlloc` at the exact size through the
CUDA runtime library PyTorch ships (ctypes), wrapped as a tensor over a NumPy view and freed with
`cudaFreeHost` when the last view is gone. Default flags, like torch's allocator, so the GPU still
reads it through the host pointer (sync-free table). `cudaHostRegister` on ordinary memory was
tried first: on Windows its device address differs from the host address, so table reads faulted.
Falls back to torch's allocator on ROCm or if the library isn't found.

### 7.2 Threads and ordering

* **All bookkeeping runs on the main thread.** The worker pool (`workers` threads) only runs
  `store.read_into` into host slots that were reserved in advance.
* Host→device copies run on a dedicated **CUDA copy stream** (`device.Streams`).
* **Events guard slot reuse:**
  * `dev_ready[slot]`: the copy finished. Compute waits on it in `get()`.
  * `dev_used[slot]`: compute finished with the slot. A new copy into it waits on this.
  * `host_copied[hslot]`: the device copy finished reading the host slot. Reusing the host
    slot waits on this.
* On CPU/MPS the stream helpers are no-ops, because work already runs in order.

### 7.3 Public API

| Call | Meaning |
|---|---|
| `begin_layer(layer, keys)` | The router picked `keys`: protect them from eviction and add 1 to `visits[layer]` |
| `prefetch(keys, urgent=False)` | Start bringing keys toward the device without blocking. On device: refresh its LRU position. Read in flight: mark "wanted on device". In host RAM: copy now. Otherwise: start a disk read |
| `get(key)` | Blocking: returns device views `(gate_up, down)` and counts exactly one of device_hit, late_prefetch, host_hit or miss. For NF4 it dequantizes into `scratch` on the compute stream (work there runs in order, so one scratch is enough) |
| `release(key)` | Compute is done with the key: record `dev_used`, unpin |
| `unprotect()` | End of layer |
| `drain()` | Wait for all in-flight reads (compare.py calls it after each turn) |
| `close()` | Stop workers, close files, drop buffers (frees pinned RAM) |

**When something fails.** A failed read gives its RAM slot back. If it was a guess, nothing else
happens, and the expert is read again when it's needed; if the expert was needed now, the error is
raised. After a request stops halfway, `repair()` rebuilds the free lists, events, eviction order and
the address table from `dev_lru` and `host_lru`, the only state it trusts.

### 7.4 Eviction policy: "stale-only" prefetching

Every resident expert has a `wanted[key]` value: the layer visit at which it is next expected.

| Symbol | Meaning |
|---|---|
| `key` | A (layer, expert) pair. |
| `visits[layer]` | How many times that layer has run so far. It goes up by 1 per forward step: once for the prefill, then once per decoded token. `begin_layer` advances it. |
| `wanted[key]` | The value of `visits[layer]` at which the expert is expected to be used next. |

* An expert is **stale** when `wanted[key] <= visits[layer]`: its expected visit came and went
  without the router picking it.
* **Speculative prefetches** may only take free or stale slots, and are capped at
  `max_inflight` reads. A wrong guess therefore never evicts something still useful.
* **Urgent loads** (the current layer's experts) may evict any unprotected, unpinned expert,
  in LRU order.
* `get()` sets `wanted = visits + 1`, because an expert used now is likely reused at the
  layer's next visit.

**Finding the victim without a scan (#8).** The rule above means "evict the least recently
used *stale* expert". Scanning `dev_lru` for it walked past nearly every expert (most are fresh:
every expert used for the last token waits for its layer's next visit), and a prefetch with
nothing stale walked all of them for nothing. Staleness only changes at two moments, so the
cache keeps an index instead:

| Structure | Meaning |
|---|---|
| `_stamp[key]` | A counter value given at every insert / `move_to_end` of `dev_lru`, so stamps follow LRU order. |
| `_waiting[(layer, v)]` | Experts whose `wanted` was set to `v` (`_want`). |
| `_stale_heap` | `(stamp, key)` of stale experts, a min-heap: the front is the least recently used stale one. |

* `begin_layer(layer)` → `visits = v`: the experts in `_waiting[(layer, v)]` that still have
  `wanted == v` just turned stale; push them. (Only that layer's handful.)
* Insert / `move_to_end` (`_touch`): new stamp; push if stale (e.g. an urgent load with no `wanted`).
* `_pick_victim` pops the heap front, dropping outdated entries (evicted, stamp moved, fresh
  again) and setting pinned / protected ones aside. Empty heap → a prefetch gets `None` at
  once; a demand load takes the first unpinned, unprotected expert in `dev_lru` (short scan,
  none are stale), else a protected one.
* The heap is rebuilt from the stale residents if it grows past `2 · device_slots + 64`
  (nothing is evicted while everything fits).

It evicts exactly the expert the scan did: `tests/test_cache.py::test_stale_heap_matches_lru_scan`
compares every choice on random traffic. Same-process A/B: Granite (88 device slots, all
experts in RAM) 13.90 → 14.42 tok/s (+3.7%); Qwen bf16 default budgets (disk-bound) 4.65 →
4.73 (+1.7%, within noise).

---

## 8. The hot path (`moe_block.py`)

`OffloadedMoEBlock` replaces each HF MoE block. It owns only the router (and the shared expert
for Qwen2-MoE).

* **`route(h)`:** router matmul and softmax in float32, matching HF exactly.
* **`Runtime.run_experts(layer, h, topi, topw, act)`** (`topi` = the chosen expert numbers,
  `topw` = their weights) does, per layer:
  1. `predictor.queue(layer, residual, decoding)` queues the predictor's GPU work (e.g. the
     next layer's router) and returns its result tensor without reading it. Then the routing
     and that result are copied to the host **together** (`_to_host`: one `cat`, one `.cpu()`):
     **the one device→host sync per layer**. Everything after it uses host-side values, so
     queuing GPU work never waits. (Before #6 the predictor did its own second `.cpu()`.)
  2. `begin_layer`, then `prefetch(keys, urgent=True)` for this layer's experts.
  3. While decoding: score the predictions made earlier for this layer (formula below).
  4. Compute experts **already on the device first** (in a device slot, even if the copy from
     RAM is still in flight), giving the rest time to arrive (formula below).
  5. **After those launches, but before any expert that waits for a disk read**, ask the
     predictor about later layers (`on_layer(..., queued=host copy)`, pure Python) and
     `prefetch` its answer. The sync in step 1 left the GPU idle, so predictor Python done
     before the launches was pure latency; after them it overlaps their compute
     (2026-12-21: +24% for lookahead on Qwen NF4 with 0.75 GB of VRAM, §14b). Disk waits
     (`get()` blocks) still come after it, so disk prefetches start as early as before.
  6. Sum the results in **ascending expert order**, which keeps outputs bitwise identical to HF.

  **Sync-free NF4 decode** (every expert in the RAM tier, fused NF4, CUDA, one token) skips
  steps 1–5: the experts run through `cache.table` without a host sync (`_run_syncfree`), and
  steps 2, 3 and 5 happen later, when the routing's async copy lands (§14b, "Sync-free").

Predictor scoring (step 3):

```
pred_hits   += size of (predicted ∩ needed)
pred_demand += size of needed
```

| Symbol | Meaning |
|---|---|
| `predicted` | The set of experts the predictor named for this layer in advance. |
| `needed` | The set the router actually picked. |
| `∩` | The experts in both sets. |
| `pred_hits`, `pred_demand` | Running counters; `pred_recall = pred_hits / pred_demand` (§10). |

One expert's computation (step 4):

```
gate, up = split_in_half( W_gate_up · x )
y        = w · W_down · ( act(gate) ⊙ up )
```

| Symbol | Meaning |
|---|---|
| `x` | The hidden vectors of the tokens routed to this expert. |
| `W_gate_up` | The expert's gate and up matrices stacked, [2I, H]. |
| `split_in_half` | `.chunk(2)`: the first I rows are the gate result, the last I the up result. |
| `act` | SiLU. |
| `⊙` | Elementwise product. |
| `W_down` | The expert's down matrix, [H, I]. |
| `w` | The router weight of this expert for each token. |
| `y` | This expert's weighted contribution to the block output. |

**Model building.** `model.load_offloaded_model`:
* builds the HF model on the `meta` device (no memory) and swaps in the offloaded blocks;
* allocates and loads the resident weights, checking for missing or unexpected keys;
* rebuilds the RoPE buffers;
* registers a forward pre-hook on every `post_attention_layernorm` that stores the residual
  stream entering the MoE block (`runtime.residuals[layer]`), which the lookahead predictors
  read.

Default budgets on CUDA (`model.default_budgets`, used when no budget flag is given):

```
device GB = min( all experts, max(0.5, free_VRAM − resident − reserve − kv) )
host GB   = min( all experts, round(max(0, 0.6 · free_RAM − 4), 1) )      (8 without psutil)
```

| Symbol | Meaning |
|---|---|
| `free_VRAM` | GPU memory free at load time, in GiB. The budget is computed *before* the resident weights load, so they still count as free. |
| `resident` | Size of `resident.safetensors` (Qwen: 3.46 GiB). |
| `reserve` | `VRAM_RESERVE_GB` = 2.5: prefill activations, HF's KV cache, allocator slack, cuBLAS/Triton. Qwen measured ~1.6 GB allocated beyond experts + resident, plus ~0.45 GB slack and non-PyTorch memory. 2.0 filled the 12 GB card exactly and Windows spilled into shared memory (decode 3× slower, 2026-12-21). |
| `kv` | `--kv-gpu-gb`, when a `StreamingKVCache` is used (0 otherwise). |
| `free_RAM` | System RAM available at load time (psutil), in GiB. `chat.auto_host_gb` uses the same formula. |
| `device GB` | VRAM given to expert slots (Qwen on a 12 GB card: ~5.3). |
| `host GB` | Pinned RAM given to the host tier. Rounded before the cap, so "all experts" stays exact. |
| `all experts` | The total size of all experts in the store. |

MPS/CPU (memory shared with the host) keep 4 GB device and 1 GB host.

---

## 9. Predictors (`predictors/`)

All predictors subclass `Predictor` and implement
`on_layer(layer, routing, residual, decoding)`, which returns `[(layer', expert), …]` in priority order, and optionally
`on_prefill_end()`. A predictor that needs GPU work also overrides
`queue(layer, residual, decoding)`: it queues the work before the runtime's routing sync and
returns the device tensor; the runtime copies it to the host with the routing and passes the
copy to `on_layer(..., queued=)`. `lookahead`, `combined` and `semantic` do this, so no
predictor syncs on its own. `ModelContext` gives them `moe_layers`, E, k, the routing type, and every
layer's router and norm. `next_layers(layer, depth)` returns the following `depth` MoE layers.

| Name | Idea |
|---|---|
| `none` | Never predicts (baseline) |
| `frequency` | The next layer's globally most-used experts so far |
| `prompt_profile` | Routing counts from the prompt (prefill) plus recent decode tokens with decay. Prefetches each upcoming layer's top experts |
| `lookahead` | Runs the **next layers' routers on the current residual** (formula below), depth 2 by default. The residual stream changes slowly between layers, so this is accurate |
| `combined` | Lookahead scores blended with the prompt profile |
| `semantic` | `combined` whose profile memory `d` and weight `λ` adapt to the user's measured topic drift (below) |

Parameters come from the CLI: `--predictor "lookahead:depth=2,min_prob=0.05,extra=0"`.

**Request and session hooks.** `Runtime.begin_request(prompt)` passes a `PromptInfo(n_tokens,
text, n_user_tokens)` to `Predictor.begin_request`: the prompt length, and the newest user
message with its token count. Chat front-ends re-send the whole conversation each turn, so
`text` is only the latest turn and `n_user_tokens` marks it as the tail of the prompt.
`Engine.generate_ids(..., user_text=)` builds it (`Engine.generate` and `ChatSession.send`
pass their message). `Predictor.reset_session()` (via `Engine.reset_session()`, called by
`ChatSession.clear()`) forgets state kept across requests. Only `semantic` uses either.

**`semantic`** (`predictors/semantic.py`, `predictors/style.py`). A user who stays on one topic
keeps needing the same experts, so history predicts well; a topic-switcher makes it misleading.
It estimates a running topic drift `δ ∈ [0, 1]` per session and sets

```
d = d_min + (d_max − d_min) · (1 − δ)        (0.8 … 0.97)
λ = λ_max · (1 − δ)                          (0 … 1; δ = 0.5 ≈ combined's d = 0.9, λ = 0.5)
```

| Symbol | Meaning |
|---|---|
| `js(q, q')` | Jensen–Shannon divergence of two expert distributions, divided by ln 2: 0 = same experts, 1 = none shared. |
| turn drift | `js` between the newest user message's routing (the last `n_user_tokens` prompt tokens) and the previous message's, averaged over layers. |
| prompt drift | For a first message: `js` between neighbouring 32-token chunks of the prompt. |
| text drift | `0.7 · (1 − Jaccard of content words) + 0.3 · mean change of (length, code share, question rate, non-ASCII share)` between consecutive messages. |
| obs | `0.75 · routing drift + 0.25 · text drift` (whichever exist). |
| `δ` | `δ ← 0.5 · δ + 0.5 · obs` after each prompt; a first message starts from a style prior `clamp(0.5 + 0.2 · question − 0.2 · code, 0.2, 0.8)`. |

The prompt profile weights 32-token chunks by `ρ^(m−j)` with `ρ = 1 − δ` (recent chunks count
more for a topic-switcher), and adds the previous request's final profile weighted by
`0.5 · (1 − turn drift)`. Decoding is `combined`'s update and score with the adapted `d`, `λ`.
The style weights are starting guesses; `main.py convo` (§12.8) reports text drift next to
routing drift to check them.

The lookahead prediction for a later layer ℓ2:

```
p     = softmax( W_r[ℓ2] · RMSNorm[ℓ2]( r[ℓ] ) )
keep experts with p ≥ min_prob,   score = p / ahead
```

| Symbol | Meaning |
|---|---|
| `ℓ` | The current layer. |
| `ℓ2` | A later MoE layer being predicted (ℓ+1, ℓ+2, …). |
| `ahead` | How many MoE layers later ℓ2 is (1, 2, …), so nearer layers rank higher. |
| `r[ℓ]` | The residual stream (hidden vector) entering layer ℓ's MoE block. |
| `RMSNorm[ℓ2]` | Layer ℓ2's post-attention norm, with its learned scale. |
| `W_r[ℓ2]` | Layer ℓ2's router matrix. |
| `p` | The predicted routing probabilities for layer ℓ2, one per expert. |
| `min_prob` | Experts below this probability are not prefetched. |

**Folded routers (#6, the default `min_prob=0`).** Only the ranking matters then, and

```
W_r · RMSNorm(r) = W_r · (r / rms(r) ⊙ g) = (1 / rms(r)) · (W' · r),    W' = W_r · diag(g)
```

`1 / rms(r)` is one positive number for every expert and softmax keeps the order, so
`top-k(W' · r)` picks the same experts. `bind` builds `W'` once per layer
(`ModelContext.folded_router`; only for norms named `*RMSNorm` with a weight) and stacks the
next `depth` layers into one `[depth·E, H]` matrix: a guess is 2 launches (matmul, top-k)
instead of ~9. With `min_prob > 0` the full probabilities are computed as before (still
queued). `tests/test_predictors.py` checks that both paths predict the same experts on every
architecture.

---

## 10. Metrics (`metrics.py`)

* Every demand lookup counts in exactly one of `device_hits`, `late_prefetch`, `host_hits`,
  `misses`.
* Other counters: `stall_s`, `prefetch_issued/used/wasted`, `pred_demand/hits`, `bytes_read`,
  `disk_reads`, `tokens`, `prefill_s`, `decode_s`.

```
lookups            = device_hits + late_prefetch + host_hits + misses
hit_rate           = device_hits / lookups
prefetch_precision = prefetch_used / (prefetch_used + prefetch_wasted)
pred_recall        = pred_hits / pred_demand
decode_tok_s       = tokens / decode_s
gb_read            = bytes_read / 10⁹
```

| Symbol | Meaning |
|---|---|
| `device_hits` | Lookups that found the expert already in VRAM. |
| `late_prefetch` | The expert was being prefetched but hadn't arrived yet (a partial wait). |
| `host_hits` | The expert was in RAM and had to be copied to VRAM. |
| `misses` | The expert had to be read from disk. |
| `prefetch_used` / `prefetch_wasted` | Prefetched experts that were later used / evicted unused. |
| `pred_hits` / `pred_demand` | Needed experts that were predicted / all needed experts (decode only). `pred_recall` measures the predictor alone, independent of the budget. |
| `tokens`, `decode_s` | Generated tokens and the seconds spent decoding them. |

---

## 10b. The KV cache (`kv.py`)

Attention needs every past key and value (CONCEPTS.md 2.7). Per layer they are stored as
tensors of shape `[B, Hkv, n, D]`, and the cache grows with every token:

```
KV bytes per token = 2 · L · Hkv · D · s
Qwen in bf16:        2 · 24 · 16 · 128 · 2 = 192 KiB   (0.8 GB at 4K tokens, 6.4 GB at 32K)
```

| Symbol | Meaning |
|---|---|
| `B` | Batch size: sequences processed at once (1 here). |
| `Hkv` | Key/value heads (Qwen: 16). |
| `n` | Tokens stored so far. |
| `D` | Head dimension (Qwen: 128). |
| `L` | Layers (Qwen: 24). |
| `s` | Bytes per value (bf16: 2). |
| `2` | One key and one value. |

That VRAM competes with expert slots.

* **Default (`kv_gpu_gb=None`):** on CUDA a `StreamingKVCache` without a limit (all layers on the
  GPU, preallocated, growing `kv_chunk` tokens at a time). Elsewhere HF's `DynamicCache`, which
  concatenates (`torch.cat`) each layer's whole KV on every token: at 3k tokens of context that
  copy cost 1.55 ms per token on Qwen (12.29 → 9.76 ms per token after the switch, same logits).
* **`StreamingKVCache(num_layers, device, budget_gb, chunk)`:** an HF `Cache` whose layers are
  `KVLayer`s. HF attention calls `update(k, v)` as usual. The rest of this section explains it.

**Preallocated buffers.** Each layer's K and V live in `[B, Hkv, cap, D]` buffers. New tokens
are written at positions `[n, n+t)`, and the returned view is `[..., :n+t, :]`. All buffers
share one `cap`, which grows in chunks:

```
cap = ceil( need / chunk ) · chunk          need = n + t
```

| Symbol | Meaning |
|---|---|
| `cap` | How many tokens the buffers can hold. |
| `need` | Tokens stored after this step. |
| `n` | Tokens stored before this step. |
| `t` | New tokens in this step (the prompt length for prefill, 1 for decode). |
| `chunk` | The growth step (256 tokens by default). |
| `ceil` | Rounds up. |

Because `cap` is shared, every view has identical strides, so a streamed layer and a resident
layer run the same kernels and give **bitwise-identical** results.

**Placement**, recomputed whenever `cap` grows:

```
per_layer = 2 · B · Hkv · cap · D · s
n_gpu     = L                                                   if L · per_layer ≤ budget
          = clamp( floor((budget − 2 · per_layer) / per_layer), 0, L )      otherwise
```

| Symbol | Meaning |
|---|---|
| `per_layer` | Bytes one layer's K and V take at the current `cap`. |
| `budget` | `--kv-gpu-gb`, in bytes. |
| `n_gpu` | How many layers keep their KV in VRAM. |
| `2 · per_layer` | Reserved for the two staging buffers that spilled layers stream into. |
| `floor` | Rounds down. |
| `clamp(a, 0, L)` | Limits a to the range 0 … L. |

* Layers `[0, n_gpu)` stay on the device, and layers `[n_gpu, L)` move to pinned RAM
  ("spilled").
* `n_gpu` only goes down within a request, so a layer moves at most once.

**Streaming.** Two device staging buffers alternate between consecutive spilled layers:

1. `update(0)` (the start of each forward step) starts copying the first spilled layer's
   `[..., :n, :]` into its staging buffer on the KV copy stream.
2. A spilled layer's `update` waits for that copy event, writes the new tokens into the
   staging buffer, and queues the same tokens staging → host. The host copy therefore always
   holds the complete history.
3. It then starts copying the *next* spilled layer into the other staging buffer. That copy
   waits for a compute event, so the layer two back has finished reading the buffer.
4. The copy overlaps this layer's attention and expert compute.

A staging buffer that already holds a layer in full is not copied again. With one or two
spilled layers, nothing is streamed after the first step.

* **Memory:** growth runs once per `chunk` tokens. It synchronizes, reallocates, and moves
  newly spilled layers device → host.
* **Streams:** the cache has its own `device.Streams` copy stream, separate from the expert
  cache's, so KV and expert copies can use both copy engines.
* **Metrics:** `kv_steps`; `kv_spilled_layer_steps`, reported as `kv_spilled_layers` (the
  average number of layers kept in RAM); `kv_bytes_h2d` (`kv_gb_h2d`); `kv_bytes_d2h`.
* **Engine:** `Engine(..., kv_gpu_gb=N, kv_chunk=256)` uses `new_kv()` for every request, and
  `close_kv()` frees the buffers. `--kv-gpu-gb` is accepted by `generate`, `bench` (which adds
  a CSV column), `chat.py` and `compare.py` (both variants get the same budget, and the tables
  add KV rows).

### Keeping the cache between messages (`kv_reuse.py`, #14)

A chat sends the whole conversation with every message. With `generate_ids(..., reuse=True)`,
which `ChatSession` uses, the engine remembers which tokens its cache holds and reads only what
comes after the part that is the same.

* **Normal attention:** one row per token, so the cache can go back to any token (`crop`).
* **Linear attention (Qwen4):** a running state that can't be undone. `SavedState` copies it to
  RAM (~65 MB) at the end of each prompt, for the last 4 messages. If the new prompt differs
  inside the last reply, reading starts at the end of the message before it.
* **From scratch:** after `/clear`, an error or Ctrl+C inside a step, when the oldest messages are
  dropped at the context limit, and for cache types neither case covers.
* **Thinking:** `ChatSession` stores a reply's thinking apart (`reasoning_content`), as the template
  expects. Before, Qwen4 got its old thinking back as part of the answer.

Rounding: reading tokens in one piece, in two pieces or one by one while decoding adds numbers in a
different order, so logits aren't bitwise equal to rereading everything. That isn't new: over the same
text, a reply that just goes on is as far from a full reread (Qwen4 KL 0.0089) as a reused cache is
(0.0083). Restoring a `SavedState` is bitwise exact.

| 10-turn chat, 120-token replies, time to read turn 10 (1,275 tokens on Qwen4) | rereading | reuse |
|---|---|---|
| Qwen4 NF4 | 4.0 s | 1.1 s |

---

## 11. Generation (`generate.py`)

`Engine(store, **load_kwargs)` holds the model, tokenizer, cache and metrics.

`generate_ids` runs:

1. `runtime.begin_request()`.
2. One prefill pass over the prompt with a fresh KV cache from `new_kv()` (or, with `reuse=True`,
   over the new tokens only, §10b): a `StreamingKVCache`
   (unlimited on CUDA, or with the `kv_gpu_gb` budget), or a `DynamicCache` off CUDA.
3. `runtime.end_prefill()`, which switches to decode mode and prefetches the predictor's
   warm-up set.
4. The token loop, greedy or sampled (formula below). Each decode token goes through
   `decode_logits`: on CUDA a `DecodeStep` (CUDA graphs, §14b), elsewhere or with
   `MOE_NO_GRAPHS=1` the plain HF forward. Both give bitwise-equal logits. It stops on EOS (end-of-sequence
   token), at `max_new_tokens`, or when `on_token` returns True.

```
greedy:   next = argmax_v z_v
sampled:  p_v = exp(z_v / T) / sum_j exp(z_j / T),   next drawn at random with probabilities p
```

| Symbol | Meaning |
|---|---|
| `z_v` | The logit (score) of vocabulary token v for the next position. |
| `argmax_v` | The token v with the highest value. |
| `T` | The temperature: higher is more random, and 0 means greedy. |
| `p_v` | The probability of choosing token v. |
| `j` | Runs over the whole vocabulary. |

* **Timings:** prefill and decode are timed after a stream synchronize.
* **Determinism:** greedy output is identical with or without prefetching, for any budget.
  The cache never changes values, only where they come from and when.

---

## 12. User-facing tools

### 12.1 `chat.py`: terminal chat

* **Discovery:** scans every drive letter (depth 3), the HF hub cache and `store/` for model
  folders.
  * `classify` sorts them into store (ready, with an `nf4` tag if quantized), checkpoint
    (needs convert) and unsupported.
  * `link_stores` folds a checkpoint into the store(s) made from it, via `source.json` or an
    identical `config.json`. One checkpoint can own several stores, e.g. bf16 and nf4.
* **Conversion:** a checkpoint is converted to `D:/store/<name>` after a free-space check.
* **Host RAM tier size:** see the formula below.
* **Mode:** "chat" uses the chat template; "raw" (base models) uses a `User:`/`Assistant:`
  transcript with stop strings on any new speaker line.
* **Streaming:** `_Stream` holds back text that could be the start of a stop string and
  handles partial UTF-8.
* **`ChatSession`:** keeps the history, trims the oldest turns to fit the context, and handles
  Ctrl+C.
* **Commands:** `/help`, `/clear`, `/stats`, `/mode`, `/system`, `/max`, `/exit`, and `\` for
  line continuation.

```
host GB = min( total, max(0, 0.6 · available − 4) )
```

| Symbol | Meaning |
|---|---|
| `total` | The size of all experts in the store, in GB. |
| `available` | Free system RAM, in GB. |
| `host GB` | The RAM tier chat.py uses for experts. |

### 12.2 `compare.py`: fair A/B without two models at once

* **Phase 1:** you chat with variant A ("model only" = predictor `none`, or "model +
  predictor"). Each turn is appended to `sessions/<time>.jsonl` with its settings.
* **Phase 2:** on `/exit`, A is fully unloaded and B is loaded with the **same budgets** (fixed
  before phase 1). The same prompts replay in order, with greedy decoding and replies capped at
  the recorded length.
* **Fairness:** the page cache is bypassed, and `cache.drain()` runs after every turn so typing
  time gives no free prefetch.
* **Report:** a per-prompt and total table (tok/s, prefill, hit rate, misses, stall, GB read,
  precision/recall) with % differences, whether the outputs were identical, and a
  `.results.json` file. `--replay` re-runs a saved session.

### 12.3 `bench/run_bench.py`

Sweeps predictor × budget (a fraction of all experts on the device, plus `--host-gb`). Each
config gets a fresh Engine and is freed afterwards, including pinned memory. Prints a table
and writes a CSV.

### 12.4 `bench/quant_quality.py` (`main.py quality`)

1. Store A greedily continues each prompt.
2. Both stores then read prompt + continuation in one **teacher-forced** pass (the model is
   fed the given text instead of its own choices), loaded one at a time.
3. Reports, over the continuation's positions:

```
KL(A‖B)      = mean over t of  sum_v p_A(v) · ( log p_A(v) − log p_B(v) )
top-1 agree  = mean over t of  [ argmax_v p_A(v) = argmax_v p_B(v) ]
perplexity   = exp( − mean over t of  log p( x_{t+1} ) )
```

| Symbol | Meaning |
|---|---|
| `A`, `B` | The reference store and the compared store. |
| `t` | A position in the continuation. |
| `v` | Runs over all vocabulary tokens. |
| `p_A(v)`, `p_B(v)` | Each store's probability for token v at position t. |
| `log` | The natural logarithm. |
| `[ … ]` | 1 if the statement is true, 0 if false. |
| `x_{t+1}` | The token that actually comes next in the text. |
| `KL(A‖B)` | Kullback–Leibler divergence: 0 when the two distributions are identical, larger the more they differ. |
| `perplexity` | How surprised a store is by the text. 1 means certain and right every time; lower is better. |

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
  reasoning, multilingual), open-ended prompts that are only read, and two
  needle-in-a-haystack prompts of 1K and 4K tokens that exercise the KV cache.
  * The prompts are tokenized once, so every variant sees identical ids.
  * Generation is greedy and never stops at EOS, so every variant produces the same number of
    tokens.
* **Quality:**
  * `kl`, `top1` and `ppl` come from a teacher-forced pass over the *reference's* continuation
    (as in 12.4).
  * `match` = the share of the reference's tokens reproduced before the first difference.
  * `accuracy` = an expected string appears in the first answer (cut at a blank line or the
    next `Q:`).
* **Speed and memory:** `decode_tok_s`, `prefill_tok_s`, `ttft_s` (time to first token),
  `load_s`, `peak_vram_gb` (`max_memory_allocated`), `ram_gb`; offloaded variants also report
  hit rate, GB read, stall, KV layers spilled and GB streamed.
* **Files:** `summary.csv` (one row per variant), `prompts.csv` (one row per variant × prompt,
  including the text), `outputs.md` (the outputs side by side), `report.txt`, `config.json`.
* **Failures:** a variant that fails (e.g. out of memory) gets an `error` row and the rest
  still run. If the reference fails, the suite stops.
* **Database:** after every variant the run also goes into the dashboard's PostgreSQL database
  (`--db URL`, `--no-db`; 12.6). If Postgres isn't running, the suite prints a warning and
  carries on; `main.py dashboard import` loads the folder later.

### 12.6 Dashboard (`bench/db.py`, `grafana/`)

A free, local Grafana OSS in Docker that charts the suite's results, mainly **decode tok/s per
prompt for the base model (`predictor=none`) next to the same store with a predictor**.

```
suite run ──(after every variant)──> PostgreSQL 127.0.0.1:5434 (moe-postgres) ──> Grafana :3000
old suite-*/ folders ──(main.py dashboard import)──┘
old SQLite suite.db ──(main.py dashboard migrate-sqlite)──┘
```

* **Database** (PostgreSQL 16 in Docker, driver `psycopg` 3). The URL is `--db`, else
  `$MOE_DB_URL`, else `postgresql://moe:moe@127.0.0.1:5434/moe` (`COMPOSE_URL`). Use
  `127.0.0.1`, not `localhost`: on Windows `localhost` tries `::1` first, which hangs instead
  of failing. `connect` gives up after 5 s. One run = one results folder, and `run_id` is the
  folder name. Text columns are `TEXT`, `started_ts` is `BIGINT`, everything else is
  `DOUBLE PRECISION`; `_value` turns "" into NULL and bools/numpy scalars into numbers, and
  stores a non-numeric value in a numeric column as NULL (Postgres rejects it; SQLite didn't).

| Table | One row per | Columns |
|---|---|---|
| `runs` | suite run | `run_id`, `started_ts` (unix seconds, the time axis), `started`, `device`, `prompts`, `prompts_file`, `reference`, `chat_template`, `torch`, `config_json` |
| `variants` | variant of a run | `run_id`, `position` (suite order), then every `summary.csv` column |
| `prompt_results` | variant × prompt | `run_id`, `position`, then every `prompts.csv` column |

* `record_run` deletes the run's rows and inserts them again in one transaction, so calling it
  after every variant is safe and Grafana never sees half a run. Columns come from
  `SUMMARY_COLS` / `PROMPT_COLS`, and `connect` adds columns that an older database lacks
  (`ADD COLUMN IF NOT EXISTS`).
* **Migration from SQLite** (the first version used one `bench/results/suite.db` file):
  `main.py dashboard migrate-sqlite [FILE]` copies every run row for row, one transaction per
  run. Done 2026-12-16: 3 runs, 11 variants, 198 prompt rows, every cell identical. The old
  file is kept and no longer written.
* **Docker** (`grafana/docker-compose.yml`): `postgres:16-alpine` (`moe-postgres`, data in
  the `moe-pg-data` volume, healthcheck) and `grafana/grafana-oss:11.3.0` (`moe-grafana`,
  starts once Postgres is healthy), both bound to 127.0.0.1 only, so the simple passwords
  (moe / moe; admin / admin to edit Grafana) are not reachable from the network. Anonymous
  read-only viewing. Grafana's built-in Postgres datasource (uid `moe-suite`) and the
  dashboard are provisioned from `grafana/provisioning/` and `grafana/dashboards/moe-suite.json`.
* **Queries** are plain SQL that runs in Postgres; panels use `rawSql` with `format: table`.
  Postgres has no `ROUND(double, n)`, so the speedup panels round `(…)::numeric`.
* **Dashboard variables:** run (newest first), variant (multi-select) and category.
* **Panels:**
  1. Decode tok/s per prompt, one bar per variant.
  2. Predictor speedup per prompt, and over the whole run, in %.
  3. The variant summary table.
  4. Decode tok/s of each variant across runs.
  5. Expert-cache hit rate, GB read from disk, and time to first token per prompt.

The speedup pairs every variant that has a predictor with the `predictor=none` variant of the
same store and KV setting in the same run:

```
speedup = 100 · ( tok_s(predictor) / tok_s(none) − 1 )
```

| Symbol | Meaning |
|---|---|
| `tok_s(predictor)` | Decode tokens per second of the variant with a predictor (e.g. `bf16`, predictor `combined`), for one prompt or the whole run. |
| `tok_s(none)` | The same for the variant without prefetching on the same store (e.g. `bf16-noprefetch`). |
| `speedup` | Percent faster with the predictor; below 0 means prefetching cost more than it saved. |

---

### 12.7 `bench/profile_decode.py` (`main.py profile`)

Answers "where does the time of one decode token go?":

1. For each `--predictors` entry, loads an `Engine` (default budgets unless given), prefills
   one prompt and decodes `--warmup` tokens.
2. Times `--steps` decode steps without the profiler (the real speed).
3. Profiles the same number of steps with `torch.profiler` (CPU + CUDA) and the hot-path labels
   on: `Runtime.profile = True` makes `moe_block.label()` wrap spans in `record_function`
   (`moe.block`, `moe.route`, `moe.route_sync`, `moe.prefetch_urgent`, `moe.predictor`,
   `moe.cache_get`, `moe.expert_matmul`, `moe.shared_expert`). Off by default, so normal runs
   pay nothing.
4. Writes `bench/results/profile-<time>/`: `report.txt` (wall and GPU-busy ms per token, CPU
   time per span, top ops by CPU and device time), `summary.json` and one Chrome trace per
   predictor (open in Perfetto). Engines are freed between predictors so each gets the same
   default budget.

In the trace, every label also has a GPU-side copy (`gpu_user_annotation`) whose duration is the
GPU time of the work launched inside it; §14b's GPU table comes from those.

### 12.8 `bench/conversations.py` (`main.py convo`)

Replays scripted multi-turn conversations (`bench/conversations.jsonl`: 7 simulated users, 3
focused, 3 topic-switchers, 1 mixed, each with its own writing style) through each predictor:

* Turns go through `ChatSession` exactly as in chat.py: the whole history is re-sent each
  turn, greedy decoding, the session (and predictor session) cleared between conversations.
  Every predictor therefore generates the same text.
* The page cache is bypassed and in-flight reads are drained after every turn.
* Give the RAM tier less than all experts (`--host-expert-gb 12` for Qwen bf16), or prediction
  can't pay off.
* Writes `bench/results/convo-<time>/`: `turns.csv` (per predictor × turn, with `semantic`'s
  drift values), `summary.csv` (per predictor × persona: tok/s, recall, hit rate, GB read) and
  `report.txt`, which also shows each turn's routing and text drift and their correlation.

First result (2026-12-16, Qwen bf16, 12 GiB of 23.2 in RAM, 48 tokens/turn, 35 turns, `convo-20261216-174802`):

| predictor | tok/s | recall | device hit rate | GB read |
|---|---|---|---|---|
| none | 5.52 | 0 | 0.27 | 1,589 |
| combined | 8.19 | 0.693 | 0.52 | 1,632 |
| semantic | 8.54 | 0.679 | 0.50 | 1,624 |

Both predictors are ~50% faster than `none`. `semantic` is 4% faster than `combined` but has
slightly lower recall, so the gap is within run-to-run noise (±5%): no clear win yet. The drift
estimate barely separates users: focused users end at δ 0.32–0.49, topic-switchers at 0.50–0.52.
Routing drift between short messages is noisy (0.15–0.50 for everyone), and text drift is ~0.7
for almost every turn, because short messages rarely share content words (Pearson r = 0.30 with
routing drift). Next: subtract a per-message noise floor from routing drift, and set `w_text`
to 0 or replace word overlap with something that works on short messages.

Rerun (`convo-20261216-200403`, same settings): recall, GB read and every per-turn drift value
were identical (the replay is deterministic); tok/s moved: none 5.88, combined 6.59, semantic 8.32.
`combined` lost 20% with the same reads and less stall, so the time went to CPU-side work, not
loading. The speed ranking between `combined` and `semantic` is therefore not settled by these
runs; the deterministic metrics (recall 0.693 vs 0.679) slightly favour `combined`.

**Follow-up (2026-12-16): plain lookahead wins, and is now the default.** With 14 users (7 tuning,
7 held out) and per-turn switch labels, an oracle run pinned the drift (`semantic:fixed_drift=`):
recall rose steadily as the profile weight fell, and was highest with no profile at all, for
focused users too. Recall without layer 0 (same 4 guesses per layer):

| predictor | Qwen NF4 | Granite NF4 |
|---|---|---|
| `lookahead:depth=1,min_prob=0,extra=0` (no profile) | **0.794** | **0.889** |
| `combined` | 0.720 | 0.837 |
| `semantic` | 0.715 | 0.812 |

So `DEFAULT_PREDICTOR` (`predictors/__init__.py`) is now that lookahead spec, used by generate,
chat, compare, suite and profile. The semantic work continues on branch `semantic-drift`
(exact user-message token span, a topic-switch detector from content-word similarity in the
model's layer-18 hidden states with AUC 0.93 / 0.99 on tuning / held-out users, and predictor
work moved to idle time); with that detector its recall is 0.772, still below plain lookahead.

## 13. Tests (`tests/`)

All tests use tiny random models built by `conftest.make_tiny` (4 architectures in the shared
fixture plus Qwen4 in `EXTRA_CONFIGS`, H = 32), so no downloads are needed.

| File | Covers |
|---|---|
| `test_equivalence.py` | Offloaded == HF reference for every architecture × predictor × CPU/CUDA, with 3 device slots |
| `test_cache.py`, `test_store.py` | Tier logic, eviction, events and copy-stream stress; record reads, alignment, bypass |
| `test_predictors.py` | `next_layers` and other predictor units |
| `test_smoke.py` | Predictors really predict; Engine, bench, generate CLI, `main.py profile` and `main.py convo` (same tokens for every predictor) end to end |
| `test_semantic.py` | Drift math (`js_drift`), style features and text drift, `d`/`λ` range, focused vs topic-switching users, session carry-over and reset, chunked prompt drift, Engine passing `user_text` |
| `test_budgets.py` | `default_budgets` / `auto_host_gb` with faked VRAM and RAM: resident + reserve + KV subtracted, floor, cap, psutil fallback |
| `test_chat.py` | Discovery, linking (including bf16 + nf4 stores of one checkpoint), streaming stops, scripted REPL |
| `test_compare.py` | Record → replay for both orders, saved-session replay, menus, metric helpers |
| `test_kv.py` | KV layers return exactly what was written (across growth, all budgets, CPU/CUDA), placement math, mid-request spill, **streamed KV == HF DynamicCache and bitwise equal across budgets** for every architecture, CUDA stress under expert churn, Engine/CLI/bench/chat/compare flags |
| `test_db.py` | Recording is idempotent and keeps NULLs/text, old databases get new columns, CSV import == direct recording, SQLite migration (missing columns -> NULL), value coercion, the suite writes the database (default / `--db` / `--no-db`) and keeps going without Postgres, **every dashboard query runs** against a test database (speedup values checked), compose / provisioning / dashboard agree on ports, credentials and uid, CLI. Uses a throwaway schema per test in the compose Postgres (skipped if it isn't running); tests can never write to the real database |
| `test_suite.py` | Variant parsing, scoring, a full 5-variant run on the tiny model (KV streaming / no predictor give **KL exactly 0**, transformers ≈ 0, NF4 > 0), output files, failure isolation, `--only` / overrides, CLI, CUDA `device_map` path |
| `test_decode_step.py` | `DecodeStep` logits are **`torch.equal`** to `model(...)`: the eager split on CPU for every architecture, CUDA graphs for every architecture × predictor and with KV streamed from RAM (budget 0, growing buffers); `Engine` uses graphs and `MOE_NO_GRAPHS=1` turns them off with the same tokens |
| `test_qwen4.py` | Tiny random Qwen4 (hyper-connections, linear attention, n-gram table on disk): store layout, `DiskEmbedding` == the HF embedding, offloaded == HF for every predictor × CPU/CUDA, NF4 == HF with dequantized experts, Engine with int8 resident weights is deterministic |
| `test_syncfree.py` (token graph) | Token graph == per-layer graphs == `model()` **bitwise** (every architecture × `none` / lookahead depth 1–2 / all in VRAM, KV growing every 4 tokens), and re-recorded for every request |
| `test_quant.py` | NF4 levels, nibbles, error bounds, the parts-never-share-a-group property, CPU vs CUDA bitwise dequant, layout and back-compat, converter, cache packing, **NF4 model == HF model with dequantized experts** (all architectures × predictors × devices, including 2-slot churn), quality bound, CLI/bench/quality smoke |

Rule: equivalence tests stay exact. A change to numerics in `run_experts` is a bug, not a
tolerance problem.

---

## 14. Life of one decode token (Qwen, NF4, combined predictor)

1. `Engine.decode_logits` runs `DecodeStep`: the token id and position are written into fixed
   buffers, and per layer graph A (norm, q/k/v, RoPE) replays.
2. Layer ℓ attention runs with resident weights and the KV cache. With `--kv-gpu-gb`, a
   spilled layer's KV was streamed into a staging buffer while layer ℓ−1 computed, and the
   next spilled layer's copy starts now. The pre-hook saves the residual `r[ℓ]`.
3. `OffloadedMoEBlock.route` produces the top-4 experts. The predictor queues its guesses for
   the next layers, and `run_experts` copies the routing and the guesses to the host in one
   sync.
4. `begin_layer`, then an urgent `prefetch` of those 4 experts: already in VRAM, nothing to do;
   in RAM, a ~4.6 MB copy on the copy stream; otherwise, a disk read on a worker thread.
5. The predictor reads its guesses for layers ℓ+1 and ℓ+2 (their routers on `r[ℓ]`, already
   on the host) and prefetches the likely experts into free or stale slots only.
6. For each expert, resident ones first: `get` waits for its copy event and dequantizes
   NF4 → bf16 into the scratch buffer, two matmuls run, then `release`.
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
| plain transformers (`device_map="auto"`) | 0.58 | 167 | 8.0 GB | 12/13 | 0.00075 | 99.4% | 89.5% |

* **Offloading beats plain transformers 25–28x** (14–16 vs 0.58 tok/s) with the same answers.
  Transformers keeps 22 of its 28 modules in RAM and copies them all, every expert included, to
  the GPU for every token. Its tiny KL comes from summing experts in a different order in bf16.
* **NF4 costs almost no quality:** the same answers right, perplexity 1.347 vs 1.341, 97%
  top-1 agreement. Greedy text drifts after a while (62% of tokens match before the first
  difference), which is normal for 4-bit. Every variant misses the same reasoning question,
  which is a limit of the base model.
* **Budgets matter more than anything else.** The first run used the default budgets: 7.1 GB
  of experts in VRAM and an 8 GB RAM tier. Peak VRAM was 12.18 GB on a 12 GB card, so Windows
  silently spilled into shared system memory, and the bf16 experts (23 GB) didn't fit in RAM,
  so the run read 1,135 GB from the SSD. The result was **1.4 tok/s**. With
  `--gpu-gb 5 --host-gb 24`: 9.5 GB read (the initial load only), 10 GB peak VRAM,
  **14.2 tok/s**. The defaults were fixed on 2026-12-16 (§8, and the run below).
* **Once every expert is in RAM, prefetching hurts slightly** (14.2 vs 15.4 tok/s). A miss is
  just a ~0.2 ms PCIe copy, so predictor overhead outweighs the saved stalls.
* **NF4 is only ~13% faster than bf16** despite a much higher device hit rate (86% vs 60%).
  Expert copies are no longer the bottleneck.
* **Streaming every KV layer (`kv=0`) costs ~23%**, and ~50% at 4K tokens (7.1 vs 14.4 tok/s).
  That is the worst case. A real budget spills only the last few layers.

### Default budgets after the fix (2026-12-16)

Same suite with **no budget flags** (`--only bf16 bf16-noprefetch nf4 nf4-kvstream`, run
`suite-20261216-133616`). Only 32 GiB of RAM was free at the start (other programs open), so
the bf16 RAM tier got 15.2 of its 23.2 GiB.

| Variant | Experts in VRAM | Decode tok/s | Peak VRAM | GB read |
|---|---|---|---|---|
| bf16 + combined | 331 (5.3 GiB) | 9.9 | 10.4 GB | 611 |
| bf16, no prefetch | 325 | 8.3 | 10.3 GB | 674 |
| nf4 + combined | 1,157 | 14.1 | 10.3 GB | 2.6 |
| nf4, KV all in RAM | 1,157 | 12.1 | 10.3 GB | 2.6 |

* **VRAM is fixed:** peak 10.3 GB instead of 12.18 GB, and the device budget (5.3 GiB) matches
  the hand-tuned 5.
* **bf16 still reads from the NVMe** because the RAM tier is limited by free RAM: 9.9 tok/s
  against 1.4 with the old defaults and 14.2 hand-tuned with 24 GiB of RAM.
* **First clean case where prefetching pays on Qwen:** with half the experts in RAM and the
  rest on the NVMe, the predictor is **19% faster** (9.9 vs 8.3 tok/s) and reads 10% less.
  This is the in-between regime from issue #5.

### Profile of one decode step (2026-12-16)

`main.py profile --store D:/store/qwen15moe-nf4` (§12.7): Qwen NF4, default budgets (1,179 of
1,440 experts in VRAM, all in RAM), 8 decode steps after 16 warm-up steps.

| | predictor `none` | predictor `combined` |
|---|---|---|
| Wall time per token (no profiler) | **55.8 ms (17.9 tok/s)** | 74.7 ms (13.4 tok/s) |
| GPU busy per token (kernels + copies) | 38.8 ms | 40.8 ms |
| Kernel launches per token | ~2,240 | ~2,500 |

GPU time per token, `none` (GPU-side span of each label):

| Span | GPU ms/token | Notes |
|---|---|---|
| `moe.cache_get` = **NF4 dequantize** | **~29** | ~75% of all GPU work |
| `moe.shared_expert` | 6.4 | Dense bf16, 4x an expert's size, every layer |
| `moe.expert_matmul` | 5.9 | The actual expert math |
| `moe.route` | 2.8 | Router matmul + softmax + top-k |
| host→device copies | 2.1 | ~12 expert copies per token |

* **The biggest cost is NF4 dequantization, not syncs or Python.** `Dequantizer.dequantize_into`
  runs four full passes per expert (codes → int32, table lookup into float32, × absmax, copy to
  bf16), about 150–190 MB of memory traffic for a 4.6 MB record. ×96 experts per token that is
  ~15–18 GB per token, ~29 ms at the card's bandwidth. A fused kernel that reads the packed
  record once and writes bf16 once (~22 MB) would take ~4 ms. It stays bitwise exact, because a
  float32 multiply rounded once to bf16 gives the same bits however it is scheduled.
* **The GPU idles ~17 ms per token** (55.8 wall − 38.8 busy): the CPU is launching ~2,240 small
  kernels and doing bookkeeping. Next after the dequant.
* **The routing sync is small:** `moe.route_sync` is ~3% of the CPU step. It was suspect #1
  below and isn't the problem.
* **The predictor costs 25% when everything is in RAM** (13.4 vs 17.9 tok/s): ~14 ms CPU and
  ~8 ms GPU per token for `combined`. Skipping it when the RAM tier holds every expert (#6) is
  a free win here, but keep it when experts come from disk (see the bf16 result above).
* **Outside the MoE blocks** (attention, norms, lm_head, KV) is ~29% of the CPU step.

### Why ~16 tok/s, and why NumPy wouldn't help

Written before profiling; the profile above replaced the guesses in this section. Suspect 1
turned out small, and NF4 dequantization was missing from the list.

* **The arithmetic already runs in compiled code.** All of it is PyTorch calls that run
  C++/CUDA kernels; Python only decides which kernels to launch.
* **NumPy would be slower.** It runs on the CPU only, so every tensor would leave the GPU and
  come back.
* **The gap:** the GPU could do the work much faster than it does.

```
time per token  = 1 / tok_s                                   = 1 / 16 s ≈ 62 ms
minimum time    ≈ bytes read per token / memory bandwidth     ≈ 5 GB / 500 GB/s ≈ 10–11 ms
```

| Symbol | Meaning |
|---|---|
| `tok_s` | Measured decode speed (16 tok/s for NF4). |
| `bytes read per token` | The ~2.7 B active parameters in bf16, ~5 GB. |
| `memory bandwidth` | How fast the GPU reads its VRAM (RTX 4070 SUPER: ~500 GB/s). |

So the GPU mostly waits. **Likely causes (to confirm by profiling):**

1. **One GPU→CPU sync per layer.** `run_experts` copies the routing to the host so Python can
   look experts up in the cache. The CPU and GPU take turns instead of overlapping, 24 times
   per token.
2. **Many tiny kernels.** Each expert is several small ops, ~5 experts per layer (top-4 +
   shared) × 24 layers. That is hundreds of launches per token at ~5–10 µs each.
3. **Python bookkeeping per expert.** Cache lookups, eviction, events and predictor scoring.
   These are small dicts and lists, so NumPy can't speed them up either; only doing less work,
   or moving it to C++, can.

### Speed roadmap

| Step | Effect | Effort |
|---|---|---|
| ~~Profile one decode step (`torch.profiler`)~~ | Done 2026-12-16, see above | small |
| ~~Fix `default_budgets` (resident weights + RAM-based host tier)~~ | Done 2026-12-16 | small |
| Fused NF4 dequantize (one read, one bf16 write per expert) | ~25 ms of 56 ms per NF4 token, by the profile | medium |
| ~~Cut predictor overhead (#6): folded routers, guess rides the routing sync~~ | Done 2026-12-21: lookahead overhead 17.6% → 5.4% (Qwen NF4), 10.1% → 2.2% (Granite) | small |
| Batched / grouped expert matmul per layer | One launch per layer instead of many | medium |
| ~~CUDA graphs for the static parts (#4)~~ | Done 2026-12-21: Qwen NF4 30 → 56 tok/s, launches 1,258 → ~120 per token (below) | medium–hard |
| C++ extension for cache/routing bookkeeping | Python out of the per-expert loop; only if profiling says so | hard |

---

### CUDA-graph decode (2026-12-21, #4)

After #13 decode was CPU-bound: on Qwen NF4 the CPU spent ~45 ms per token launching ~1,260
kernels and running HF's Python, while the GPU was busy for 13–25 ms. `decode_step.DecodeStep`
cuts each layer where shapes change every token and records the rest as CUDA graphs:

```
[graph A_l]  x = x2 + mult·(moe (+ shared)) of layer l-1;  input norm; q/k/v (OLMoE q/k norm, clip); RoPE
eager        k, v = kv.update(k, v);  attention (HF's attention function, no mask)
[graph B_l]  o_proj; x2 = x + mult·o; post-attention norm (residual hook); router + top-k; shared expert
eager        Runtime.run_experts: the one sync, cache, expert kernels -> fixed output buffer
```

Embedding and RoPE cos/sin are part of A_0; the final norm, lm_head and Granite's logit scaling
are one more graph. Graph inputs and outputs live at fixed addresses (token id, position, each
MoE layer's expert output; graph outputs are kept alive), so a replay needs no Python per op.
Graphs are recorded on the first decode token (after a warm-up run on a side stream, with
profiler labels off) in one shared memory pool and replayed in the same order every token.
A replay runs exactly the recorded kernels, so logits stay **bitwise equal** to the plain
forward (`tests/test_decode_step.py`). Every op mirrors the HF modeling code of the four
architectures; the attention mask is checked once against HF's own builder (`None` for one new
token without padding). Not used for: prefill, batch > 1, CPU/MPS, sliding-window attention,
`MOE_NO_GRAPHS=1`.

Same-process A/B (2 prompts × 96 tokens × 3 rotations), decode tok/s:

| | plain forward | CUDA graphs | tokens |
|---|---|---|---|
| Qwen NF4 fused, default budgets | 30.1 | **55.8** (1.85×) | graph runs identical to each other* |
| Qwen NF4 exact (`MOE_NF4_EXACT=1`) | 20.6 | **29.1** | identical |
| Granite bf16, all experts on the GPU | 16.7 | **21.4** | identical |

\* The fused NF4 path already differed between its own plain runs: its fp32 sum order depends
on which experts are on the device (the ready / rest batches), which the cache state decides.

Profiles (`main.py profile`, `profile-base4-*` vs `profile-graphs4-*`): Qwen NF4 default budgets
1,258 `cudaLaunchKernel` → 74 + 49 graph launches per token, 44.7 → 19.4 ms; Granite bf16 2,592
→ 1,610 launches (its 8 bf16 experts per layer still run one by one), 76 → 48 ms.

**Prefetching from RAM pays off once the predictor stops blocking the GPU.** With graphs, NF4
with a small VRAM tier is limited by RAM→VRAM copies (13.6 ms of GPU time per token at 0.75 GB),
yet lookahead was still ~10% slower than `none`: the routing sync leaves the GPU with nothing
queued, and the predictor's Python (on_layer + prefetch bookkeeping) ran before this layer's
expert launches, adding straight to each layer's latency. Running it after the launches (§8
step 5) fixed that. Same process, graphs on, Qwen NF4, every expert in a 7 GB RAM tier:

| VRAM for experts | none | lookahead, predictor before launches | lookahead, after |
|---|---|---|---|
| 0.75 GB (11% of experts) | 34.9 | 31.7 | **43.4 (+24%)** |
| 1.5 GB (23%) | 39.2 | 35.1 | **44.9 (+15%)** |
| 3 GB (46%) | 45.7 | 42.2 | **48.3 (+6%)** |
| 4.8 GB (default, 74%) | 55.2 | 51.6 | 53.1 (−4%) |

Unchanged elsewhere: Qwen bf16 with most experts on NVMe 7.68 / 8.82 / 8.81 (lookahead +15%
either way); Granite with every expert on the GPU 21.3 / 20.7 / 21.1; Granite with 88 slots
(fewer than one token's 192 experts, prefetches are evicted before use) 19.0 / 17.8 / 17.6.

Suite rerun with graphs (`suite-ramvram-graphs-qwen-20261221`, before the reorder), decode
tok/s, lookahead / none: NF4 default 51.3 / 52.7, 3 GB 42.2 / 46.4, 1.5 GB 34.9 / 38.8,
0.75 GB 31.6 / 35.2; bf16 all in RAM 17.9 / 17.1, bf16 at 2.5 GB 16.2 / 15.4. Accuracy 12/13
everywhere, NF4 vs bf16 KL 0.0081.

**First-load VRAM spill (fixed the same day).** The first model loaded in a process with
default budgets decoded 3× slower (7–9 vs 28–30 tok/s on Qwen NF4). The offloaded blocks'
routers and shared experts are created in fp32; `to_empty` allocated them on the GPU at fp32
size and `.to(bf16)` left ~1.8 GB reserved by the allocator, so a 12 GB card was exactly full
and Windows spilled into shared memory. `load_offloaded_model` now casts on the meta device
before `to_empty`, and `VRAM_RESERVE_GB` is 2.5.

### Sync-free NF4 decode (2026-12-21, step 1 toward llama.cpp speed)

Even with graphs, every MoE layer stopped once: the CPU waited for the routing (`.cpu()`),
looked the experts up in the cache, started copies, and only then launched the expert kernels.
With every expert in the RAM tier, that stop is no longer needed:

```
before   [graph B] -> CPU waits for topi -> cache lookups / copies -> expert kernels -> next layer
after    [graph B] -> [graph C: sort topi, TableDecoder reads each expert via cache.table]
                      -> topi copied to pinned RAM, no wait -> next layer
                      (the CPU does that layer's bookkeeping when the copy lands, ~1 layer later)
```

* **`ExpertCache.table`** (int64 `[layers, E]`, on the GPU): the byte address of each expert's
  NF4 record: its VRAM slot if resident, else its row in pinned RAM. `enable_table()` reads every
  expert into the RAM tier once and builds it. From then on `_install` writes the VRAM address
  on the copy stream after the copy, and eviction (`_dev_alloc`) writes the RAM address back on
  the compute stream and records `dev_used`, so the next copy into that slot waits for every
  kernel the CPU has already queued.
* **`nf4_kernel.TableDecoder`**: `LayerDecoder`'s two kernels, but each program loads its expert's
  address from the table. An expert in RAM is read straight over PCIe ("zero-copy" through
  unified addressing). Measured on the 4070 SUPER under WDDM: 23.7 GB/s vs 26.1 GB/s for
  `cudaMemcpyAsync` (91%), so a direct read costs about the same as copying first.
* **One batch in ascending expert order**, whatever the cache holds: the output is the same
  from run to run (`LayerDecoder`'s ready/rest split made the fused path vary with the cache
  state), and bitwise equal to `LayerDecoder` run as one batch in that order (bf16).
* **Asynchronous bookkeeping** (`Runtime.syncfree_finish` / `_process_routing`): routing +
  the predictor's queued guess go to a pinned buffer with an event; the CPU processes each
  layer once its event completes (`begin_layer`, `use_async` = hit counts + LRU + `wanted`,
  `pred_recall`, the predictor's `on_layer`, prefetches = RAM→VRAM promotions), in layer order.
  At most 64 copies wait; `drain_async()` runs at the end of `generate_ids`, before a new
  request, and before any synchronous layer.
* **Graph C** (`DecodeStep._experts`): the sort + both table kernels are one more CUDA graph
  per MoE layer (own pool, so it can be recorded later than A/B; rebuilt if the table is).
* **When:** decode, batch 1, fused NF4 on CUDA, and a RAM tier big enough for every expert
  (`--host-expert-gb`, the default for Qwen NF4 on 64 GB RAM). Otherwise today's synchronous
  path: disk-bound runs, bf16, prefill, `MOE_NF4_EXACT=1`. `MOE_NO_SYNCFREE=1` turns it off.
* **No promotion on use** (`cache.promote_on_use = False`): an expert the GPU just read from RAM
  isn't copied into VRAM as well, which would cross PCIe twice. Only prefetches and the periodic
  rebalancing (see "Partial residency", below) move experts.

Same process, Qwen NF4, 7 GB RAM tier, 2 prompts × 96 tokens × 2 rotations, decode tok/s:

| VRAM for experts | predictor | synchronous (+graphs) | sync-free, promote | sync-free, no promote |
|---|---|---|---|---|
| 4.8 GB (default) | none | 51.3 | **61.3** | 59.9 |
| 4.8 GB | lookahead | 40.1 | 51.6 | 53.9 |
| 4.8 GB | lookahead depth 2 | 49.9 | 58.3 | 60.5 |
| 0.75 GB | none | 29.5 | 26.8 | **35.8** |
| 0.75 GB | lookahead | 29.6 | 25.0 | 27.9 |
| 0.75 GB | lookahead depth 2 | 32.1 | 24.3 | 26.0 |

**CPU-side prefetching doesn't pay in this mode.** A miss is now a direct PCIe read at copy
speed, done by the kernel itself, so prefetching can only save latency if it lands before the
read, and the bookkeeping now lags the GPU by about a layer. CPU prefetches mostly add PCIe
traffic (an expert read directly *and* copied). The fix is GPU-side staging, next section.

Profile (`profile-syncfree-none`, default budgets, `none`): 17.4 ms per token (57.5 tok/s),
**GPU busy 95%**; the CPU now waits in `cudaDeviceSynchronize` at the end of the step. GPU time
per token: 7.0 ms bf16 GEMV (attention projections, the 5632-wide shared expert, lm_head: the
~1.5 B non-expert parameters are still bf16, ~3 GB read per token), 4.2 ms routed NF4 experts,
1.0 ms copies. So **the next lever is quantizing the resident weights** (LM Studio's Q4_K_M does;
that's most of its 144 vs our ~60 tok/s), not more CPU work.

Tokens: on the tiny models the same greedy tokens as the synchronous fused path, and
bitwise-identical runs (`tests/test_syncfree.py`); on Qwen it diverges from the synchronous
fused path after 60–80 tokens, which is the different fp32 sum order the fused path always had.

### GPU-side lookahead prefetch (2026-12-21, `nf4_kernel.Stager`)

Lookahead still guesses ~80% of the next layer's experts in sync-free mode; the problem was
only *who* acted on the guess (the CPU, a layer late). Now the GPU does it too:

```
layer l:  [graph B_l] -> folded router of l+1 on the residual, top-k (lookahead.queue)
          -> side stream: _stage_copy  guessed experts not in VRAM: pinned RAM -> staging set
          -> [graph C_l] experts of l (reads set of l) ...
layer l+1: [A_l+1] attention [B_l+1] -> wait for the copy -> [C_l+1] reads set of l+1 first
```

* **Staging ring:** `depth + 1` sets × `top_k + extra` slots (Qwen depth 1: 2 × 4 × 4.6 MB).
  MoE layer number t uses set t % sets; the copy for t is queued after layer t−depth's graph
  B, when the set's previous reader (layer t−depth−1) is already queued before it.
* **`_stage_copy`** (8 blocks per expert: enough for PCIe, few enough to leave the SMs to the
  GEMVs; spike: copy + dense GEMVs together 1.00 ms vs 1.00 ideal, 1.77 if serial). It skips
  experts whose table address is already in the device tier and writes each slot's id as the
  global key layer·E + expert (−1 = nothing copied), so another layer's set never matches.
* **`TableDecoder`** checks the layer's set first (`_expert_addr`: a key match → staging slot,
  else `table`). Same math, same order: logits are **bitwise identical** with staging on, off,
  or with deliberately wrong guesses (`tests/test_syncfree.py`).
* **Bookkeeping:** the set's ids ride the async routing readback; staged experts that were used
  count as device hits and `prefetch_used`, the rest as `prefetch_wasted`. The CPU no longer
  calls `cache.prefetch` for the guesses (no double traffic); `pred_recall` is unchanged.
* **When:** sync-free mode with a lookahead predictor that has folded routers (`min_prob=0`,
  the default). Eager and graph mode (graph C is recorded with its layer's set). `MOE_NO_GPU_STAGE=1`
  turns it off.

Same process, Qwen NF4, 7 GB RAM tier, decode tok/s (2 prompts × 96 tokens × 2 rotations):

| VRAM for experts | none | lookahead, CPU prefetch | **lookahead, GPU staging** |
|---|---|---|---|
| 4.8 GB (default) | 59.0 | 61.0 | **65.4 (+11%)** |
| 1.5 GB | 38.8 | 32.1 | **42.4 (+9%)** |
| 0.75 GB | 36.0 | 27.3 | **39.1 (+9%)** |

Depth 2 (63.7 / 39.7) and extra=2 (63.2 / 37.1, more wasted copies) were no better, so the
default predictor stays `lookahead:depth=1,min_prob=0,extra=0`. Tokens identical to `none`.
Profile (`profile-gpustage`, default budgets): 15.7 ms per token; `_stage_copy` 3.4 ms of GPU
time of which ~2.7 ms overlaps other kernels; bf16 GEMVs still 7.1 ms (the next lever).

### Quantized resident weights (2026-12-21, `qlinear.py`, `--resident-quant`)

After sync-free decode and staging, the biggest GPU cost was the bf16 weights every token reads:
attention q/k/v/o, Qwen's 5632-wide shared expert and lm_head (~3 GB per token, 7.1 of 15.7 ms).
They also took ~3.7 GB of VRAM, so only 1069 of 1440 NF4 experts fit.

| Weights (Qwen) | before | `--resident-quant nf4` |
|---|---|---|
| attention q/k/v/o (24 layers) | bf16 0.8 GB | NF4 0.23 GB |
| shared expert gate/up/down | bf16 1.66 GB | NF4 0.47 GB |
| lm_head 151936 × 2048 | bf16 0.62 GB | int8 per row 0.31 GB |
| embedding table | bf16 0.62 GB in VRAM | pinned RAM (one 4 KB row read per token) |
| norms, routers, shared-expert gate | bf16 | bf16 (tiny; routers decide which experts run) |

* **`QuantLinear`** replaces `nn.Linear` in place, so HF's forward and `DecodeStep` use it
  unchanged. NF4 reuses the expert format (codes + float32 absmax per 64 weights, flat element
  order); int8 has one float32 scale per output row (`max|w| / 127`). Decode (one token, CUDA):
  a fused GEMV (`_nf4_gemv` reuses `_row_dot`; `_int8_gemv`) reads the codes and rounds each
  weight and output like the exact path. Otherwise (prefill, `MOE_NF4_EXACT=1`): dequantize and
  `F.linear`, **equal to HF with the dequantized weights** (`tests/test_qlinear.py`). lm_head's
  exact path dequantizes 32768 rows at a time.
* **`PinnedEmbedding`**: `_pinned_gather` copies the token's row from pinned RAM over PCIe
  (bitwise exact).
* **Loading** (`load_offloaded_model(resident_quant=)`): the skeleton is built first;
  `quant_targets` picks the linears; `_quantized_resident_gb` gives `default_budgets` the smaller
  resident size, so the freed VRAM goes to expert slots; empty `QuantLinear` / `PinnedEmbedding`
  shells are swapped in **before** `to_empty`, so the bf16 weights never touch the GPU; each weight
  is quantized on the GPU while loading (~3 s for Qwen).
* **Free slots are filled:** `enable_table` copies experts into any free device slot, and when
  every expert is resident (`cache.all_on_device()`) the runtime skips the predictor's kernels,
  staging and bookkeeping: there is nothing left to prefetch.

Qwen NF4, default budgets, everything else unchanged (separate processes for the resident
format; predictors in one process):

| | bf16 resident | **NF4 resident** | int8 resident |
|---|---|---|---|
| experts in VRAM | 1069 / 1440 | **1440 / 1440** | 1440 / 1440 |
| decode tok/s (lookahead, default; same-process predictor A/B) | 66.2 | **102.4** | **102.3** |
| GPU memory used on the card | 10.6 GiB | 10.4 GiB | 10.9 GiB |

**Quality** (`main.py quality`, 6 prompts × 64 tokens, teacher-forced on the bf16 model's text):

| vs bf16 model | KL | top-1 | perplexity (bf16 1.366) |
|---|---|---|---|
| NF4 experts, bf16 resident | 0.0214 | 95.1% | 1.383 |
| NF4 experts + **NF4 resident** | 0.0606 | 93.2% | 1.437 |
| NF4 experts + **int8 resident** | **0.0205** | 95.6% | 1.375 |

4-bit attention / shared expert triples the KL; **int8 adds nothing measurable at the same speed**
(the int8 GEMV reaches ~470 GB/s, so its extra 0.4 GB per token costs little). **`--resident-quant int8` is the default** for generate / bench / profile / chat / suite (`none` turns it
off); `load_offloaded_model` and `Engine` default to bf16 resident weights (exact vs HF).

Suite (`suite-resq-qwen-20261221`, 18 prompts, 7 GB RAM tier; reference = NF4 with bf16 resident):
NF4 66.2 tok/s, + int8 resident 89.9 (KL 0.0014, hit rate 0.94: loaded third in one process, so
less VRAM was free and not every expert fit), + NF4 resident 103.4 (KL 0.0178). Accuracy 12/13
for all three. LM Studio Q4_K_M on the same prompts, rerun on a clean GPU with `-c 8192`:
**188.6 tok/s**, accuracy 11/13 (the earlier 144 came from server-log medians on a GPU that later
hung).

Profile (`profile-resq`, NF4 resident, `none`): 9.7 ms per token (102.8 tok/s), GPU busy 9.0 ms:
resident NF4 GEMVs 3.2 ms (~220 GB/s), routed experts 3.3 ms (~130 GB/s), int8 lm_head 0.66 ms
(~470 GB/s), the rest small kernels. **Next:** the NF4 GEMV kernels run at a third to a half of
the card's bandwidth (the int8 one shows what's possible): per-group scale loads, 32-bit code
loads, better tiling.

### Faster decode kernels (2026-12-21, `nf4_kernel`, `fused_ops`)

With every weight in VRAM (resident quant), a token's time was all GPU kernels, and the profile
(`bench/results/profile-kernels-before`, int8 resident, predictor `none`) showed where:

| Kernels per token (Qwen NF4) | before | after | how |
|---|---|---|---|
| NF4 experts (gate_up + down) | 3.28 ms (~140 GB/s) | **1.42 ms** | one scale load per group, down split across experts |
| int8 GEMVs (attention, shared expert, lm_head) | 3.74 ms (~410 GB/s) | 3.74 ms | already ~93% of bandwidth: left alone |
| per-layer routing readback + bookkeeping (CPU) | ~1 ms of GPU idle | skipped | nothing to track when every expert is resident |
| RoPE (~10 tiny kernels per layer) | ~14 µs per layer | ~2 µs | `fused_ops.rope_qk`, bitwise equal |
| expert-id sort + gather before the experts | ~7 µs per layer | 0 | `_sum_parts` adds in ascending id order itself |
| KV append (`DynamicCache` copies the cache) | grows with context | 0 | unlimited `StreamingKVCache` by default on CUDA |
| **total** | **9.85 ms (101.5 tok/s)** | **7.01 ms (142.6 tok/s)** | kernels per token 1,511 → 1,125 |

**The NF4 expert kernels.** A micro-benchmark on Qwen's shapes (H 2048, I 1408, 4 experts, timed
inside a CUDA graph with 15 rotating expert sets so L2 can't hold them) found three problems:

1. `_moe_down_sum` launched only H/16 = 128 blocks on a 56-SM card and walked the 4 experts one
   after another inside each block: too little parallel work to hide memory latency (114 GB/s).
   Now `_moe_down_part` runs every (row block, expert) pair in parallel into a `[k, H]` buffer and
   `_sum_parts` adds the experts in order: the same values and the same sum order as before.
2. `_row_dot` loaded two scales per byte (one per weight; they are always the same, a pair never
   crosses a group) and gathered them per element. `_row_dot_g` loads each group's scale once and
   broadcasts it to the group's 32 pairs through a reshape. It needs rows that start on a group
   boundary (`H` and `I` multiples of G, `nf4_kernel.grouped(layout)`); other shapes keep `_row_dot`.
3. One tile for every shape. The sweep picked `(BLOCK_N 8, BLOCK_P 128, 1 warp)` for both kernels.

| per layer (4 experts), in a CUDA graph | before | after | ceiling* |
|---|---|---|---|
| gate_up | 79.8 µs (163 GB/s) | 37.8 µs (343 GB/s) | 29.9 µs |
| down (+ ordered sum) | 57.0 µs (114 GB/s) | 21.7 µs (300 GB/s) | 17.4 µs |

\* the same reads with the arithmetic removed.

**Summation order and accuracy.** Wider steps (`BLOCK_P` 256) or one reduction at the end were
~5 µs per layer faster but moved the fp32 summation further from the exact path's: mean
relative error vs the unpacked path 1.1e-4 (0.7% of outputs one bf16 step off) instead of the old
kernels' 4.9e-5 (0.1%), and greedy text matched the exact path less often in the suite (0.822 vs
0.859). With 128-pair steps the new kernels are at the old level (5.3e-5, 0.1%; suite match
0.874), so that's the setting. The fused path stays what it was: equal to the exact path up to the
fp32 summation order.

**Compiler pitfall (RoPE).** A plain `(a*b).to(bf16).to(float32) + c` can be compiled into
`fma(a, b, c)` with the rounding dropped, which is not what torch computes. `fused_ops` rounds with
integer bit operations (`(bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000`, ties to even), which
the compiler can't fold; that is exact for bf16 only, so fp16/fp32 keep the torch ops.
`tests/test_fused_ops.py` and a bf16 run of `tests/test_decode_step.py` check `torch.equal`.

**Suite (18 prompts, Qwen NF4 + int8 resident, loaded alone):** 145.05 tok/s (this morning 66.2
with bf16 resident, ~102 with int8 resident), accuracy 12/13. LM Studio Q4_K_M on the same
prompts: 188.6 tok/s, 11/13, so the gap is ~1.3×.

**What's left**
- int8 GEMVs: 3.74 ms is close to their floor (~3.2 ms at 480 GB/s); only fewer bytes would help.
- Long context: at 3k tokens attention takes ~3 ms per token (PyTorch's memory-efficient kernel
  reads the KV at ~200 GB/s with one query). A split-sequence ("flash-decoding") kernel would
  roughly halve it but changes the summation order, so `DecodeStep` would no longer equal
  `model(...)` bitwise; not done.
- Partial residency: with ~4% of experts outside VRAM (the second model loaded in one process),
  lookahead decode drops to ~67 tok/s and is CPU-bound (~14 ms of Python per token in
  bookkeeping, readback and the predictor). That is the regime for models that don't fit.
  (Addressed next: "Partial residency".)
- First request: the free VRAM slots fill during the first reply (a 7 GB disk read on Qwen), so a
  short first reply decodes at ~20 tok/s.

### Partial residency (2026-12-22, #31): usage counters and rebalancing

When not every expert fits in VRAM, sync-free decode used to leave the VRAM set at whatever was
loaded first (no promotion on use), and the host read back every layer's routing for metrics and
staging bookkeeping. Two changes:

* **Usage counters + metrics on the GPU** (`nf4_kernel.route_stats`, one launch at the end of
  graph C): `Runtime.counts[layer, E]` (float32) += 1 for each routed expert, and while
  `stats_on` is set it adds this layer's metrics to `gpu_stats` = [lookups, device hits (VRAM or
  staging slot), staged hits, staged experts of this layer, guess demand, guess hits]. The
  predictor's folded-router guess is copied into `guess_buf[next layer]` and cleared once read.
  `stats_on` (`Runtime._set_stats_flag`): 0 = the host reads routing back as before (CPU-side
  predictors), 1 = every expert in VRAM (hits only), 2 = predictor `none` or a folded lookahead
  staged by the GPU. In modes 1/2 `syncfree_finish` skips the readback and the bookkeeping;
  `drain_async` folds `gpu_stats` into `cache.metrics` (one `.tolist()`, only if something was
  counted). The counts match the readback path's (`test_gpu_metrics_equal_the_readback_path`).
* **Rebalancing** (`Runtime.end_token` after each decoded token, `ExpertCache.rebalance`): every
  `rebalance_period` = 4 tokens, the counters snapshot copied to pinned RAM one period earlier is
  handed to `rebalance`, a new snapshot is started (async) and the counters decay (×0.8 per
  period, half-life ~12 tokens). `rebalance` pairs the hottest RAM experts with the coldest VRAM
  ones and swaps up to 16 pairs while `count_in > 2·count_out + 2` (hysteresis, so experts
  don't flap). A swap is `_evict` (table back to the RAM row, `dev_used` recorded on the compute
  stream) + `_install` (copy stream waits for `dev_used`, table switched to VRAM after the
  copy), so every kernel reads valid bytes and outputs are unchanged
  (`test_rebalancing_never_changes_tokens_and_tracks_the_table`). `MOE_NO_REBALANCE=1` turns it off.

The policy came from a recorded routing trace (1435 tokens, 1147 of 1440 slots), simulated
offline; PCIe traffic per token at 4.87 MB per RAM read or swap:

| policy | hit rate | PCIe MB/token |
|---|---|---|
| static (before) | 0.805 | 91.0 |
| promote every miss (LRU) | 0.914 | 80.7 (8.3 swaps/token) |
| counters, decay, ≤16 swaps, hysteresis 2×+2 | 0.900 | 55.5 (~1.8 swaps/token) |
| oracle: best fixed set in hindsight | 0.889 | 52.0 |

Qwen NF4 + int8 resident, 4 prompts × 160 tokens after a warmup reply, one engine per process,
mean of 2 interleaved runs (5% row: 1 run), decode tok/s:

| experts outside VRAM | predictor | before (3f3ae36) | GPU metrics only | + rebalancing |
|---|---|---|---|---|
| ~5% (1368 slots) | none | 116.5 | 119.3 | 123.8 |
| ~5% | lookahead | 95.1 | 110.2 | 107.6 |
| ~20% (1147) | none | 85.7 | 87.8 | **100.9** (hit 0.81 → 0.87, 2.1 swaps/token) |
| ~20% | lookahead | 92.1 | 101.6 | **102.4** |
| ~35% (935) | none | 69.2 | 69.3 | **80.0** (hit 0.63 → 0.74, 3.3 swaps/token) |
| ~35% | lookahead | 75.8 | 76.9 | **86.1** |

**What's left:** with few experts missing, lookahead is still slower than `none` (107.6 vs
123.8 at 5%): its folded-router `F.linear` + `topk` + guess copy and the staging copy run eagerly
between graphs B and C. Capturing them in the graphs is the next step. Benchmarks that load
several engines in one process run out of VRAM and spill into shared memory (very slow); use one
process per engine.

### Decode speedups (2026-12-22, branch `decode-speedups`)

Five changes, each measured on its own (Qwen NF4, RTX 4070 SUPER):

* **Fused router** (`fused_ops.route_softmax_topk`, used by `OffloadedMoEBlock.route` for
  `softmax_topk` models): softmax over E, top-k and the renormalization in one launch (was ~5).
  Bitwise equal to torch: it replicates `softmax_warp_forward` (lane l holds elements it·WS+l,
  per-lane sums in order, xor butterfly, libdevice `expf`, IEEE division) and the 4-way sum order
  `(w0+w2)+(w1+w3)`; ties pick the lowest index (torch's order differs, but tied weights are
  equal). 21,000 random cases, 0 mismatches. `MOE_NO_FUSED_ROUTE=1` turns it off.
* **Lookahead glue in graphs** (`DecodeStep._stage`): with GPU staging and not every expert in
  VRAM, the folded-router guess (`Runtime.queue_guess`: `predictor.queue` + `guess_buf` copy) is
  a graph G per layer in graph C's pool, and the staging copy (`Stager.copy`) is a graph S
  replayed on `Stager.stream` with its own pool, synced by reusable events (`guess_done`, `stage_done`).
  `Stager.stage` calls `guess.record_stream(self.stream)`: without it the allocator reused the
  guess under the side stream (illegal address, ~1 run in 3).
* **Resident mixes** (`qlinear.parse_spec`): `--resident-quant int8,shared=nf4` etc. Groups
  `attn` / `shared` / `mlp` (dense MLP layers; Qwen has none), each `int8` / `nf4` / `none`.
* **NF4 GEMV inner loop** (`nf4_kernel._row_dot_g`, shared by the expert kernels and
  `qlinear._nf4_gemv`). A probe kernel that only loads the bytes reached 481 GB/s; ours ran at
  ~265. Not the level lookup (linear int4 was as slow) but (a) the 3D `tl.reshape` that broadcast
  each group's scale (Triton compiled it into shuffles; the scale is now indexed per byte, row·K/G
  + j // (G/2)), (b) masks on the level lookups (masked bytes are 0, a valid index, with scale 0),
  and (c) the per-weight bf16 rounding (`w.to(bf16).to(float32)`), dropped by user decision:
  weights stay fp32, the scale multiplies both products of a byte once. Quality, teacher-forced
  decode path, 8 prompts × 64 tokens: KL vs the exact path 0.00072 → 0.00069 (int8 resident),
  vs bf16 0.0208 → 0.0203: noise. GEMV 5632×2048: 24.4 → ~20 µs (int8: 28.8). Gate/up tile now
  `(8, 256, 2, 3)`.
* **Split-K decode attention** (`decode_attn.py`, registered as HF attention `moe_decode` on
  CUDA): SDPA gives each head one block (16 of 56 SMs at 3k tokens, 124 µs per layer). Here each
  head's context is cut into SPLITS chunks (≈128 programs), each does an online softmax, and the
  last program of a head to finish (per-head atomic counter, acq_rel) combines the chunks in a
  fixed order: one launch, deterministic, bitwise equal to the earlier two-kernel version.
  58 µs per layer at 3k, 145 at 8k (SDPA 317). Used for bf16 single-token steps with ≥768 tokens
  (SDPA is faster below: 25 vs 38 µs at 512); everything else calls HF's sdpa. Not bitwise equal
  to SDPA (a deliberate exception, like NF4 decode); `DecodeStep == model()` stays bitwise.
  `MOE_NO_DECODE_ATTN=1` turns it off.

Same machine, one engine per process, 3 alternating runs, 4 prompts × 160 tokens (3k: one prompt,
128 tokens), int8 resident unless noted, decode tok/s. "round" = the branch before dropping the
per-weight rounding:

| case | main (848a6af) | round | branch |
|---|---|---|---|
| all experts in VRAM, none | 138.1 | 143.0 | 143.2 |
| all in VRAM, `int8,shared=nf4` (KL 0.033) | — | 161.6 | **163.2** |
| all in VRAM, `nf4` (KL 0.059) | — | 168.3 | **172.1** |
| ~5% outside VRAM, none | 129.2 | 128.4 | 128.0 |
| ~5%, lookahead | 110.6 | 125.0 | **128.2** |
| ~20% outside VRAM, none | 98.9 | 100.2 | 99.3 |
| ~20%, lookahead | 98.5 | 109.1 | **109.9** |
| 3k context (SDPA / split-K) | 103.3 | — | 105.6 / **126.6** |

Lookahead now matches `none` with few experts missing and beats it by 11% at 20%. A whole-token
CUDA graph was ruled out first: with every expert in VRAM the GPU is idle only ~0.15 ms per
token. (Built anyway in #32, next section: +4–7%, because the CPU, not GPU idle time, was the
limit.) Open: the real NF4 GEMV (20.0 µs) still trails the probe kernel (17.1 µs) on the same data.

### Token graph (2026-12-25, #32): one CUDA graph per token

When every MoE layer ran sync-free in the previous token (graph C, `DecodeStep.all_syncfree`), the
predictor needs no CPU routing (`Runtime._gpu_routing()`: `none`, GPU-staged lookahead, or all
experts in VRAM), the KV cache is a `StreamingKVCache` fully in VRAM and attention is `moe_decode`
in bf16, nothing in a decode token needs the CPU. `DecodeStep._token_step` then replays **one**
graph for the whole token: embedding, every layer's graphs A/B/G/C (recorded from the same Python
functions, not as nested graphs: a graph can't be launched inside another capture), the staging
copies on `Stager.stream` (fork/join with events inside the capture), and the head. Afterwards
the CPU only runs `syncfree_finish` per MoE layer (counters, no GPU work) and advances the KV
lengths.

What had to become replayable at any length:

* **KV write:** `K.index_copy_(2, pos, k)` into the preallocated `[1, Hkv, cap, D]` buffers, with
  `pos` the GPU tensor DecodeStep already filled per token.
* **Attention:** `decode_attention(q, K_full, V_full, scale, n_ptr=pos, n_add=1)`; the kernel loads
  `n = *n_ptr + n_add` (the eager path passes `n_add = n` and a zero tensor). The split count now
  comes from the buffer's **capacity** (`decode_attn.capacity`, read from the head stride), so the
  grid is the same every token; splits past `n` are empty (`m = -inf`, weight 0 in `_combine`).
  The kernel is used at every length in this mode (`MIN_TOKENS = 1`), `model()` too, so
  `DecodeStep == model()` stays bitwise. End to end that costs nothing at short contexts (per-layer
  path: 150.0 vs 148.2 tok/s with SDPA below 768).
* **Re-recording:** key `(decoder, stager, all_on_device, stats flag, kv.version, cache.table)`.
  `StreamingKVCache.version` comes from one global counter, bumped on every (re)allocation
  (`_grow`, `close`). The first version keyed on layer 0's `data_ptr()`: a new request's cache got
  the same address for layer 0 but not for the others, and the old graph wrote into freed memory
  (illegal address, every run on Qwen + int8). `test_token_graph_rerecords_for_each_request`.
  A re-record costs one capture (~the Python of one eager token); it happens once per request and
  every `chunk` (256) tokens.

Same machine, one engine per process, 3 alternating runs, Qwen NF4, int8 resident unless noted,
decode tok/s, per-layer graphs → token graph:

| case | per-layer | token graph |
|---|---|---|
| all experts in VRAM, none | 148.5 | **154.4** (+4.0%) |
| all in VRAM, lookahead | 148.0 | **154.4** (+4.3%) |
| all in VRAM, `nf4` resident | 170.1 | **179.0** (+5.2%) |
| ~5% outside VRAM, none / lookahead | 133.3 / 130.0 | **138.7 / 139.4** (+4.0 / +7.2%) |
| ~20% outside VRAM, none / lookahead | 102.9 / 112.1 | **106.4 / 119.0** (+3.4 / +6.2%) |
| 3k context | 125.9 | 125.9 |

At 3k tokens attention keeps the GPU busy, so the CPU's gaps were already hidden. On by default;
`MOE_NO_TOKEN_GRAPH=1` turns it off (and brings back SDPA below 768 tokens). Everything else
(KV spilled to RAM, CPU-routing predictors, non-NF4 stores, Qwen4) keeps the per-layer path.

### Qwen4 as one graph per token (2026-12-28, #35)

Qwen4 spent 156 ms per token, of which the GPU worked 34: Python started ~6,250 operations one by
one. `qwen4_step.Qwen4Step` records the whole token once and replays it.

* **The layers aren't rewritten.** The recording calls transformers' own modules, with
  `StaticCache` instead of `DynamicCache`: same math, but fixed shapes, fixed addresses and no
  waiting for the CPU. That covers linear attention, hyper-connections and the indexer's token selection.
* **State** (`FixedState`): the prompt still runs with a `DynamicCache`, which is copied into the
  fixed one at the first decoded token. The buffers belong to the engine, so the graph survives
  new requests. They grow in steps of 1,024 tokens, and each growth means a new recording.
* **N-gram table** (`NGramLookup`): it lives on disk, so its 16 rows are looked up on the CPU
  before the graph starts, and the graph reads them from a fixed buffer.
* **Experts** run as in the token graph above, including GPU staging and rebalancing.

| Qwen4 NF4 + int8, default budgets, short prompt | before | after |
|---|---|---|
| tok/s | 6.5 | 35 |

Rounding: unused space at the end of the KV buffer changes the order in which SDPA adds numbers, so
some values differ in their last bit from a forward with a growing cache. With the same buffer the
logits are bitwise equal. Over the same 16 tokens the effect is KL 0.0003, against 0.0075 for the
fused NF4 kernels.

### Qwen4 overhead (2026-12-29)

A Qwen4 token at default budgets took ~22 ms, and the GPU was busy for ~21 ms of it, so Python wasn't
the problem. One token's kernels, from a profile of the same code the graph records:

| Part | GPU time | Kernels |
|---|---|---|
| Routed experts (11% read from RAM over PCIe) | ~7 ms | ~150 |
| int8 GEMVs (attention, shared expert, lm_head) | ~6 ms | ~120 |
| Everything else: hyper-connections, linear attention (transformers' PyTorch fallback), indexer, router | ~6 ms | ~6,000 |

CPU side: the CPU waits for the GPU ~77% of the time. Arithmetic that runs on the CPU is either already
on the GPU or tiny, so NumPy helps in one place only: `ExpertCache.rebalance` filled its "in VRAM" mask
one tensor element at a time (3,512 writes, 9.8 ms per call; now one indexed write, 2.0 ms).

* **N-gram rows** (the only CPU work the GPU waits for): reading 16 rows that aren't in the OS cache
  took ~2.1 ms through the memory map, one page fault after another. `DiskEmbedding.read_rows` reads
  them in 8 threads (0.4 ms), and `Qwen4Step` replays the layers before the first n-gram layer as their
  own graph first, so the lookup overlaps them.
* **Staging copies** start after the current layer's experts. Before, the copy for the next layer
  competed with this layer's reads from RAM.

Cost of a token, fitted to nine runs (1.5 GB, 3 GB and default budgets, with and without staging;
every run within 0.3 ms):

```
time per token ≈ 17.6 ms + 81 µs × (experts read from RAM) + 15 µs × (staged copies)
                 (copies cost more once more than ~150 experts per token cross PCIe)
```

A copy pays when it's used more than ~20% of the time. Lookahead's guesses for experts outside VRAM
are right 70% of the time at rank 1 and 25% at rank 8, so copying all 8 wastes the bus when few experts
are missing:

| Qwen4 tok/s (new text) | before | after |
|---|---|---|
| `none`, default budget | 47.0 | 48.9 |
| lookahead, default budget | 47.5 | 47.9 |
| lookahead, 1.5 GB of VRAM for experts | 30.6 | 32.9 |
| lookahead `stage=3`, 1.5 GB | | 34.4 |

`stage` isn't the default because the best value depends on the budget and the model: Qwen1.5 at
2.6 GB 70.1 (4) vs 72.7 (3), at 5.2 GB 120.0 vs 117.5. A policy that knows the cost above could choose
per guess. Replaying a recorded trace (1.5 GB) with a small model that learns online which guesses get
used (rank, score, how often this session used the expert): 33.9 tok/s vs 33.1 for the best fixed rule
and 30.6 without staging; a perfect choice among the 16 candidates would give 40.3.

Not done: transformers' fast linear-attention kernels (`flash-linear-attention`) gave 50.3 → 54.4
tok/s but change rounding (KL 0.0083, top-1 97%), and fusing the hyper-connections.

### Reading prompts (2026-12-29)

Reading 1,000 tokens on Qwen4 took 3.6 s. The GPU computed for 0.7 s of it and copied for 0.55 s; the
rest was Python launching ~110,000 operations, about 13 for each of 8,149 experts. All of those experts
were copied too: a prompt walks through the layers in order, so with room for a third of them the least
recently used one was always the next one needed.

* **`BatchDecoder`:** a *job* is one expert and up to 64 (or 16) of the tokens routed to it. One kernel
  runs gate and up for all jobs, a second one down, both unpacking the 4-bit weights as they multiply.
  Outputs are stored per token in expert order and added up like before.
* **`ExpertCache.stream_layer`:** experts in VRAM run first, where they are. The others are copied from
  RAM into one half of a 128 MB staging area while the GPU works on the other half. The VRAM tier isn't
  touched. Needs every expert in RAM; otherwise experts go through VRAM slots as before.
* **Pieces:** prompts longer than 2,048 tokens are read piece by piece, which caps the VRAM.

| Reading time, 5 GB of experts in VRAM | 20 tokens | 100 | 1,000 | 2,000 |
|---|---|---|---|---|
| Qwen4 NF4, before | 0.86 s | 2.11 s | 4.06 s | 5.04 s |
| Qwen4 NF4, after | 0.27 s | 0.40 s | 0.82 s | 1.35 s |
| Qwen1.5 NF4, before | 0.33 s | 0.59 s | 0.67 s | 0.73 s |
| Qwen1.5 NF4, after | 0.12 s | 0.16 s | 0.26 s | 0.40 s |

Weights and outputs are rounded where the unpacked path rounds them; only the order of the sums differs.
Against bf16 on Qwen1.5 (192 tokens): KL 0.0245, and 0.0238 with the unpacked path; top-1 94.3% for both.

### Host-only staging for far guesses (2026-12-25, #7)

`lookahead:depth=2` guesses two MoE layers ahead. Before, every guess took a VRAM slot at once
(disk → RAM → VRAM), evicting experts needed sooner, and wrong depth-2 guesses wasted the slot
and the copy. `Runtime._prefetch_guesses` now sends guesses for the next MoE layer to VRAM as
before and the rest to `cache.prefetch(keys, host_only=True)`: a disk read into a RAM slot, no VRAM
slot, no eviction (`_finish_read` installs to VRAM only for demand or `want_device`). One layer
later the same expert is a depth-1 guess and is promoted from RAM (a PCIe copy instead of a disk
read). Metrics: `host_prefetch`, `host_prefetch_used` (later installed in VRAM), `evictions`,
`prefetch_wasted`. Inactive without a RAM tier; `MOE_NO_HOST_STAGE=1` turns it off. The sync-free
path with GPU staging doesn't prefetch on the CPU, so this applies to the synchronous path and
sync-free without a stager.

Qwen1.5 bf16, RAM tier 8 GB (~470 of 1,440 experts), 300 VRAM slots, page cache bypassed,
2 prompts × 64 tokens (2 runs, within 0.3%):

| predictor | tok/s | GB read | evictions | wasted VRAM prefetches |
|---|---|---|---|---|
| none | 5.67 | 147.4 | 10,601 | 0 |
| depth 1 | **6.49** | 168.2 | 12,110 | 1,135 / 7,924 |
| depth 2, host staging off | 5.81 | 187.6 | 13,592 | 2,182 / 9,611 |
| depth 2, host staging on | 5.89 | 185.5 | 12,135 | 763 / 3,300 (+5,892 RAM-only, 90% used) |

Fewer wasted VRAM prefetches (−65%) and evictions (−11%), but depth 2 still reads more from disk
than depth 1 (RAM-only reads push other experts out of the 8 GB tier) and disk bandwidth is the
limit, so depth 1 stays the default.

Qwen4-35B-A3B bf16 (60 GiB of experts), RAM tier 24 GB, 519 VRAM slots: `none` 5.50 tok/s, depth 1
5.15, depth 2 4.98 → 5.05 with host staging (evictions 52,110 → 38,624, wasted VRAM prefetches
21,700 → 8,620; 2,194 RAM-only reads, 67% used). Qwen4 decodes eagerly (CPU-bound, ~1 s of disk
stall per run), so every predictor costs more than it saves there.

### Predictor overhead (2026-12-21, #6)

Before, `lookahead` cost ~9 launches per layer (norm, matmul, float, softmax, top-k) plus its own
`.cpu()`: a second CPU/GPU round trip per layer. Now its guess is 2 launches on the folded
router, queued before the routing sync and copied with it (§8, §9). Same-process A/B, default
budgets, 2 prompts × 96 tokens × 3 rotations:

| | none | lookahead before | lookahead after | recall (both) |
|---|---|---|---|---|
| Qwen1.5-MoE NF4 | 21.93 tok/s | 18.07 (−17.6%) | **20.75 (−5.4%)** | 0.780 |
| Granite bf16 | 14.10 | 12.67 (−10.1%) | **13.79 (−2.2%)** | 0.857 |

Recall is unchanged: the folded router picks the same experts. What's left is Python per guess
(`prefetch` bookkeeping, which also protects predicted experts from eviction, so it stays) and
#8's LRU scan (since fixed, §7.4).

### Fused NF4 decode (2026-12-16, #13)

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

How `LayerDecoder` works (decode, one token, SiLU experts):

1. `_moe_gate_up`, grid (I / 8 rows, experts): for each expert e and row r,
   `a[e, r] = SiLU(gate_r · x) * (up_r · x)`, each dot product unpacking weights in registers.
2. `_moe_down_part`, grid (H / 8 rows, experts): `part[e, r] = w_e · (down_e[r] · a[e])`, every
   expert in parallel (until 2026-12-21 one kernel walked the experts one after another).
3. `_sum_parts`, grid (H / 1024): `out[r] = Σ_e part[e, r]` in expert order (`TableDecoder`:
   ascending id, sorted inside the kernel) with a rounding after every step, like the unpacked
   path's `out += y`.

`Runtime._run_packed` puts the experts already on the device in one batch (so their compute
overlaps loading the rest) and the others in a second, never more per batch than there are device
slots. Expert slots and top-k positions reach the GPU through a ring of pinned buffers.

### Fused NF4 dequant (2026-12-16, first step)

`moeprefetch/nf4_kernel.py` (Triton) does the dequant in one pass, bitwise equal to the torch path:
GPU busy fell from 39.7 to 14.6 ms/token, and CPU cost per call from 70 to 25 µs. But in a
same-process A/B on Qwen NF4, decode speed didn't change (20.3 vs 20.7 tok/s), because the dequant
GPU time was already hidden behind CPU work. **Decode is CPU-bound**: ~1,860 kernel launches
(~20 ms) plus Python bookkeeping per token, and the GPU is now ~75% idle. On Granite with all
experts on the GPU: bf16 17.1, NF4 fused 14.1, NF4 plain 13.0 tok/s, so NF4 is still 18% slower than
bf16 because of the extra launch and slicing per expert. Next: #4 (fewer launches; CUDA graphs) and
one dequant launch per layer instead of one per expert. Profiles from separate processes vary by
~10%; compare in one process (flip `cache.dequant.fused`) for small differences.

## 15. Planned next steps

* **Dynamic mixed precision:** keep both bf16 and NF4 copies. Misses load the small NF4 copy,
  and hot experts are upgraded to bf16 in the background.
* **Shared VRAM pool:** shrink expert slots and grow the KV budget dynamically, instead of two
  fixed budgets.
* **Lower predictor overhead:** done (#6 fused routers + one sync per layer, #8 stale heap
  instead of the LRU scan in `_dev_alloc`).
* **Fused int4 matmul** (e.g. PyTorch's tinygemm kernel) to skip the dequant scratch write.
* **Quantize the resident (non-expert) weights:** after sync-free decode the GPU is busy 95% of
  the time and 7 of its 14 ms per token are bf16 attention / shared-expert / lm_head GEMVs (14b).
* **Speed:** see the roadmap in 14b. CUDA graphs are done (#4), sync-free NF4 decode is done. Next: Granite bf16 still makes
  ~1,600 launches per token (8 bf16 experts per layer, one at a time); a grouped expert matmul
  per layer would close the gap to plain transformers (21 vs 25 tok/s with every expert on the
  GPU). The ~45 µs CPU cost per `cudaMemcpyAsync` on Windows is the next cost for misses.

## 16. The app: a local server and a web page (2026-12-29, #18, #19)

**Decision:** a Python server (FastAPI) with a web page shown in a native window (pywebview).

| Option | For | Against |
|---|---|---|
| **FastAPI + web page in pywebview** (chosen) | One language for everything around the engine, reuses `chat.py`; other tools can use the server too; Windows already has the browser part (WebView2) | The page and the server talk over HTTP, so the server has to be protected from other websites |
| Same, in Tauri | Polished installers and updates | Adds Rust and a second process to start, watch and package |
| PySide6 / Qt | No server needed | A large extra download, streaming Markdown is more work, nothing for other tools |
| Page in the normal browser | Nothing to install | Doesn't feel like an app; closing the tab leaves the model loaded |

The installer's size is decided by PyTorch with CUDA (gigabytes), not by any of these. Moving to Tauri
later would keep the server and the page.

**How it works** (`moeprefetch/server.py`)

* **One worker thread** does everything with the model, in order: loading, replies, unloading. That is
  also the queue. The web part stays free to answer `/api/stats` and `/api/stop` meanwhile.
* **A reply** is a `Job`. Its text goes from the worker thread to the web part piece by piece. Stopping
  sets a flag that is checked after every token; a caller that disconnects sets the same flag.
* **Chats** reuse the KV cache (§10b), so a follow-up message only reads what is new.
* **Thinking** is sent as `reasoning_content`, apart from the answer. Send it back with the messages.
* **Only this computer:** the server listens on 127.0.0.1 and refuses other host names and requests
  from other websites' pages.
* **Errors** end one reply, not the server. Running out of VRAM says so and suggests a smaller budget.

| Address | What it does |
|---|---|
| `POST /v1/chat/completions` | OpenAI chat format, with `stream`, `max_tokens`, `temperature` and `stop` |
| `GET /v1/models`, `GET /health` | The loaded model |
| `POST /api/load`, `POST /api/unload` | `{"store": "D:/store/qwen4-nf4"}`, optional budgets |
| `POST /api/stop` | Stop one reply (`{"id": ...}`) or all of them (`{}`) |
| `GET /api/stats` | Speed, memory, hit rate, recall, requests waiting |

Not supported: tools, images, several replies at once.
