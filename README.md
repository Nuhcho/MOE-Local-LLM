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
#    ...or with 4-bit NF4 experts (~3.5x smaller than bf16, small quality loss)
python main.py convert allenai/OLMoE-1B-7B-0924 --out store/olmoe-nf4 --quant nf4
python main.py verify --store store/olmoe-nf4   # optional: look for damaged files

# 2. Generate
python main.py generate --store store/olmoe --predictor combined --gpu-expert-gb 3 --stats \
    -p "Write a quicksort in Python"

# 3. Compare predictors across memory budgets (budgets = fraction of all experts on GPU)
python main.py bench --store store/olmoe --budgets 0.15 0.3 0.5 --limit 4

# 4. Chat in the terminal (finds MoE models on your drives), or A/B a predictor by replaying your prompts
python chat.py
python compare.py

# Chat in a window, or run a local server for other programs (needs: pip install -e .[server])
python main.py app
python main.py serve --store store/olmoe-nf4   # OpenAI-style API at http://127.0.0.1:8765/v1

# 5. How much does NF4 change the outputs? (KL divergence, top-1 agreement, perplexity)
python main.py quality --store store/olmoe --store-b store/olmoe-nf4

# Tests (tiny random models, no downloads)
pytest
```

Supported models: most MoE models that transformers supports, with no per-model setup. `convert` inspects the model, checks its math against Hugging Face's, and refuses it with a reason if it doesn't fit (see `moeprefetch/adapters.py`).
OLMoE, Qwen1.5/2-MoE, Mixtral and GraniteMoE have the fastest decode path. Real checkpoints tried so far: Granite, Qwen1.5-MoE and Qwen4; other architectures are tested with tiny random models.
Qwen4 doesn't use the CUDA-graph decode path yet, so it runs much slower than the others (~7 tok/s for Qwen4-35B-A3B NF4 on an RTX 4070 SUPER).
Its 38 GB n-gram table stays on disk; `convert --tables-from <store>` hard-links it from an existing store of the same checkpoint and dtype.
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
| `moeprefetch/quant.py` | NF4 quantize / dequantize of expert records |
| `moeprefetch/server.py`, `web/` | Local server and its chat window |
| `moeprefetch/chat.py`, `compare.py` | Terminal chat; record-and-replay A/B comparison |
| `bench/run_bench.py` | Predictor × budget sweep → table + CSV |
| `bench/quant_quality.py` | Output difference between two stores (bf16 vs NF4) |

**NF4 stores** (`--quant nf4`): each expert is stored as 4-bit NormalFloat codes plus one
float32 scale per 64 weights (4.5 bits/weight). Records stay packed in every tier (disk, RAM,
VRAM), so each GB of budget holds ~3.5x more experts than bf16; `cache.get()` dequantizes
`w = scale · NF4[code]` into a scratch buffer on the GPU just before the expert's matmuls.
See `ARCHITECTURE.md` for the full design.

Predictors:
- **frequency**: preloads the next layer's experts that have been used most often overall.
- **prompt_profile**: uses the prompt's own routing during prefill to build a per-request expert profile, then keeps updating it as tokens are generated.
- **lookahead**: runs the next layers' routers on the current hidden state. Hidden states change slowly from layer to layer, so this predicts the next layers' experts well.
- **combined**: lookahead scores plus the request profile.

Two debugging switches (environment variables), both for features that are on by default:
- `MOE_NO_TOKEN_GRAPH=1`: replay CUDA graphs per layer instead of one graph per decoded token.
- `MOE_NO_HOST_STAGE=1`: prefetch guesses two or more layers ahead into VRAM, instead of only into RAM.

## Status / what to work on next

Verified so far:
- **Tests pass** (`pytest`). With only 3 expert slots, offloaded outputs exactly match the reference model for every architecture and predictor, on CPU and on CUDA.
- **Granite on an M4 Mac and on an RTX 4070 SUPER (Windows, CUDA):** generates correct text; on CUDA it is as close to the fp32 reference as HF's own bf16 model.

Measurements (Granite, CUDA, 199 of 768 experts on the GPU, page cache bypassed, SATA SSD), decode tok/s:

| host RAM tier (`--host-gb`) | none | lookahead | combined |
|---|---|---|---|
| 0 (disk only) | 1.50 | 1.58 | 1.51 |
| 1.2 GB (half the experts) | 2.38 | 2.39 | 2.48 |
| 3 GB (all experts) | 9.76 | 8.03 | 8.21 |

Prefetching used to make things ~45% slower: wrong guesses evicted experts that were about to be reused, which roughly doubled disk reads. Speculative prefetches now only replace *stale* experts (ones whose layer already ran without using them), the predictors are more conservative by default, and the per-layer CPU↔GPU syncs are down to about two. Predictions now raise the device hit rate from about 0.43 to 0.70 with 5–10% extra reads. But Granite does so little compute per token that there's little to overlap with, so the speed-up is small.

Next steps:
1. Benchmark a larger model (OLMoE, Qwen1.5-MoE) from an NVMe drive.
2. Cut predictor overhead: fuse the lookahead routers into one matmul, or predict asynchronously. When everything fits in RAM, the predictor currently costs ~18%.
3. Not built yet: offline trace recording and replay, a learned predictor, and quantized experts (needed for Mixtral-sized models).
