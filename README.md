# moeprefetch

Run Mixture-of-Experts (MoE) LLMs that don't fit in GPU memory by streaming
experts from SSD → system RAM → GPU memory, and **predicting** which experts upcoming
tokens will need so they're loaded before the model asks for them.

## Setup (desktop PC)

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
# Install the PyTorch build for your GPU first (see pytorch.org):
pip install torch --index-url https://download.pytorch.org/whl/cu124    # NVIDIA
pip install torch --index-url https://download.pytorch.org/whl/rocm6.2  # AMD (Linux)
pip install -e ".[dev]"
```

## Usage

```bash
# 1. Pack a Hugging Face checkpoint into an expert store (one-time)
python main.py convert allenai/OLMoE-1B-7B-0924 --out store/olmoe

# 2. Generate
python main.py generate --store store/olmoe --predictor combined --gpu-expert-gb 3 --stats \
    -p "Write a quicksort in Python"

# 3. Compare predictors across memory budgets (budgets = fraction of all experts on GPU)
python main.py bench --store store/olmoe --budgets 0.15 0.3 0.5 --limit 4

# Tests (tiny random models, no downloads)
pytest
```

Supported architectures: OLMoE, Qwen1.5/2-MoE, Mixtral, GraniteMoE (see `moeprefetch/adapters.py`).
Small models for quick experiments: `ibm-granite/granite-3.1-1b-a400m-instruct` (~2.7 GB),
`allenai/OLMoE-1B-7B-0924` (~14 GB).

## How it works

```
NVMe SSD  experts.bin (one contiguous record per expert)
   │  worker threads read into host slots
   ▼
Host RAM tier  (pinned, LRU)
   │  copies on a dedicated CUDA stream, overlapped with compute
   ▼
GPU tier  (fixed pool of expert slots, LRU)
   ▲
OffloadedMoEBlock: router → top-k → cache.get() → compute
   │  tells the predictor what was routed and passes the residual stream
   ▼
Predictor → cache.prefetch([(layer, expert), ...])
```

| File | Role |
|---|---|
| `moeprefetch/convert.py` | HF safetensors → `experts.bin` + `resident.safetensors` + `index.json` |
| `moeprefetch/store.py` | Per-expert disk reads (can bypass the OS page cache for fair benchmarks) |
| `moeprefetch/cache.py` | Two-tier cache, async reads, event-guarded slot reuse |
| `moeprefetch/moe_block.py` | Replacement MoE block + `Runtime` that drives cache and predictor |
| `moeprefetch/model.py` | Builds the HF model on the meta device, swaps in offloaded blocks |
| `moeprefetch/generate.py` | `Engine`: tokenize, prefill, decode loop, metrics |
| `moeprefetch/predictors/` | `none`, `frequency`, `prompt_profile`, `lookahead`, `combined` |
| `bench/run_bench.py` | Predictor × budget sweep → table + CSV |

Predictors:
- **frequency**: preloads the next layer's experts that have been used most often overall.
- **prompt_profile**: uses the prompt's own routing during prefill to build a per-request expert profile, then keeps updating it as tokens are generated.
- **lookahead**: runs the next layers' routers on the current hidden state. Hidden states change slowly from layer to layer, so this predicts the next layers' experts well.
- **combined**: lookahead scores plus the request profile.

## Status / what to work on next

Verified so far:
- **Tests pass:** all 26 (`pytest`). With only 3 expert slots, offloaded outputs exactly match the reference model for every architecture and predictor.
- **Granite on an M4 Mac:** matched the reference model's top-5 predictions, and generated correct code with 26% of its experts on the device.

First measurements (Granite, Mac, 200 of 768 experts on device, 60 tokens):

| predictor | hit rate | pred. recall | GB read | tok/s |
|---|---|---|---|---|
| everything resident | 0.96 | – | 2.4 | 7.0 |
| none | 0.75 | – | 23.1 | 4.1 |
| lookahead | 0.75 | 0.92 | 44.6 | 2.5 |
| combined | 0.81 | 0.88 | 47.6 | 3.4 |

The predictions are accurate (about 90% recall), **but the prefetching doesn't pay off yet:**
1. **Prefetches push out useful experts (cache pollution).** A depth-2 lookahead plus `extra` experts issues far more reads than needed, and LRU evicts experts that are about to be used. Next steps:
   - Cap the number of in-flight prefetches.
   - Prefetch only the top-k for depth 2.
   - Insert prefetched experts at a lower priority than ones that were actually used, rather than as most recent.
   - Skip a prefetch when the only free slot means evicting a likely-needed expert.
2. **Prefetches arrive too late** (`late_prefetch` is high). Look further ahead (depth 2–3) but with higher confidence thresholds, or add a host-RAM tier (`--host-expert-gb`) so most loads are fast copies instead of disk reads.
3. **Per-layer CPU sync.** `torch.unique(...).tolist()` forces the CPU to wait for the GPU at every layer. It matters little on CUDA but hurts on MPS. Possible fix: move the routing decision to the CPU only once per token.
4. **The Mac numbers don't measure the main target.** On a desktop with real VRAM, the host tier and CUDA copy streams are what matters. Re-run `bench` there.
5. **Not built yet:** offline trace recording and replay (`bench/record_traces.py` in the original plan), a learned predictor trained on recorded traces, and quantized experts (needed for Mixtral-sized models).
