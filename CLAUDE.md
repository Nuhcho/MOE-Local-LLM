# CLAUDE.md

## What this project is
`moeprefetch` runs Mixture-of-Experts (MoE) LLMs that are bigger than GPU memory. Expert weights are streamed SSD → system RAM → VRAM, and predictors guess which experts upcoming tokens will need so they can be **prefetched** before the router asks for them. The primary target is desktop gaming PCs: NVIDIA (CUDA) and AMD (ROCm, which uses the same `torch.cuda` API). It was first developed on an M4 Mac (MPS).

The README explains how it works and how to use it. Read it first.

## Where we left off
- **Done:** the full code template (converter, disk store, two-tier cache, replacement MoE block, 5 predictors, CLI, benchmark).
- **Tests pass:** `pytest` (26 tests) uses tiny random models and needs no downloads. The offloaded outputs exactly match HF reference outputs in fp32 for OLMoE, Qwen2-MoE, Mixtral and GraniteMoE, with every predictor.
- **Real model checked on the Mac (MPS):** `ibm-granite/granite-3.1-1b-a400m-instruct` matched the reference's top-5 logits and generated correct text.
- **Not yet tested on CUDA or ROCm at all.** The copy stream, pinned memory and event code in `cache.py` / `device.py` has never run on a real GPU. Check this first.

## The open problem: prefetching currently makes things slower
Results on the Mac with Granite, 200 of 768 experts on the device, 60 tokens:

| predictor | hit rate | pred recall | GB read | tok/s |
|---|---|---|---|---|
| all resident | 0.96 | – | 2.4 | 7.0 |
| none | 0.75 | – | 23.1 | 4.1 |
| lookahead | 0.75 | 0.92 | 44.6 | 2.5 |
| combined | 0.81 | 0.88 | 47.6 | 3.4 |

The predictions are accurate (`pred_recall` around 0.9), but prefetching **pushes out useful experts** (reads roughly double) and **arrives late** (high `late_prefetch`). Ideas to try, roughly in priority order:
1. **Prefetch less.** Cap prefetches per layer and in flight, use only top-k (no `extra`) for depth ≥ 2, and drop low-confidence predictions (a router-probability threshold).
2. **Make eviction aware of prefetches.** Insert prefetched experts at the cold end of the LRU, or keep a separate small prefetch area, so a wrong guess can't evict an expert that was actually used. Never evict anything predicted for the next 1–2 layers. Logic is in `ExpertCache._dev_alloc` / `prefetch`.
3. **Use the host-RAM tier** (`--host-expert-gb`). On a desktop most misses should become fast PCIe copies instead of SSD reads.
4. **Reduce per-layer CPU↔GPU syncs** (`torch.unique(...).tolist()` in `Runtime.run_experts`).
5. **Later:** offline trace record/replay to tune policies quickly, a learned predictor, and quantized experts (needed for Mixtral-size models).

## Commands
```bash
pip install -e ".[dev]"     # after installing the right torch build (CUDA/ROCm) — see README
pytest                      # always run after changing cache/moe_block/model code
python main.py convert <hf-repo-or-dir> --out store/<name>
python main.py generate --store store/<name> --predictor combined --gpu-expert-gb 3 --stats -p "..."
python main.py bench --store store/<name> --budgets 0.15 0.3 0.5 --limit 4
```
Good models to test with: Granite 1B-A400M (~2.7 GB, fast iteration), `allenai/OLMoE-1B-7B-0924` (~14 GB), `Qwen/Qwen1.5-MoE-A2.7B` (~28 GB).

## Code map
- `moeprefetch/adapters.py`: per-architecture differences (MoE attribute name, router name, routing order `softmax_topk` vs `topk_softmax`, checkpoint renames, shared experts). Add new architectures here.
- `moeprefetch/convert.py` → `store.py`: `experts.bin` holds fixed-size, 4 KiB-aligned records laid out as `[gate_up (2I×H) | down (H×I)]`. `resident.safetensors` holds all non-expert weights.
- `moeprefetch/cache.py`: `ExpertCache`. **All bookkeeping happens on the main thread.** Worker threads only read from disk into host slots reserved in advance. Events guard slot reuse.
- `moeprefetch/moe_block.py`: `OffloadedMoEBlock` (routing) and `Runtime.run_experts`. Order of work for each layer:
  1. protect and prefetch the current layer's experts
  2. ask the predictor
  3. compute the experts already on the device first
  4. add up the results in expert order, which keeps them bitwise identical to HF
- `moeprefetch/model.py`: builds the HF model on the meta device and swaps in the offloaded blocks. RoPE buffers are rebuilt after loading. A forward pre-hook on `post_attention_layernorm` captures the residual stream for lookahead.
- `moeprefetch/predictors/`: subclass `Predictor`, implement `on_layer` / `on_prefill_end`, and register it in `predictors/__init__.py`.
- `moeprefetch/metrics.py`: `hit_rate`, `pred_recall` (predictor accuracy, independent of budget), `prefetch_precision`, `late_prefetch`, `stall_s`, `gb_read`, `decode_tok_s`.

## Gotchas
- Requires transformers 5.x. HF modules store experts as fused 3D params, but the converter reads checkpoints in both per-expert and fused formats.
- Benchmarks bypass the OS page cache (`bypass_page_cache=True`), otherwise misses look free. Bypassing works on Linux and macOS but is **not implemented on Windows** (needs `FILE_FLAG_NO_BUFFERING` with aligned buffers). On Windows, use a model bigger than RAM or add that.
- The HF hub cache in this huggingface_hub version stores files under a shared `~/.cache/huggingface/hub/blobs/`. Deleting the `models--*` folder doesn't free the space.
- Equivalence tests must stay exact. Any change that alters numerics in `run_experts` is a bug, not a tolerance issue.
