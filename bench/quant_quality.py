"""Compare the outputs of two stores of the same model (e.g. bf16 vs NF4).

  python main.py quality --store D:/store/qwen15moe --store-b D:/store/qwen15moe-nf4
  python -m bench.quant_quality --store store/granite --store-b store/granite-nf4 --limit 4

Store A is the reference. For each prompt, A greedily generates a continuation; then both
stores read prompt + continuation in one teacher-forced pass, and over the continuation's
positions t we report
    KL(A || B)   = mean_t sum_v p_A(v|t) * (log p_A(v|t) - log p_B(v|t))
    top-1 agree  = mean_t [argmax p_A(.|t) == argmax p_B(.|t)]
    perplexity   = exp(-mean_t log p(x_{t+1} | x_<=t))   of each store on that text
Only one model is loaded at a time.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).parent


# Function: teacher_forced_logprobs
#
# Params:
#     engine (Engine): a loaded model.
#     ids (Tensor [1, n]): the full token sequence (prompt + continuation).
#     start (int): first position whose next-token distribution is scored (= prompt length - 1).
#
# Returns:
#     Tensor float32 [n - 1 - start, V] on CPU: log p(. | x_<=t) for t = start .. n-2.
#
# Description:
#     One prefill pass over the whole sequence; log_softmax in float32.
#
# Usage:
#     lp = teacher_forced_logprobs(engine, ids, len(prompt_ids) - 1)
def teacher_forced_logprobs(engine, ids, start: int):
    import torch
    from transformers import DynamicCache

    with torch.inference_mode():
        engine.runtime.begin_request()
        logits = engine.model(input_ids=ids, past_key_values=DynamicCache(config=engine.config),
                              use_cache=True).logits[0, start:-1]
        engine.cache.streams.synchronize()
        return torch.log_softmax(logits.float(), dim=-1).cpu()  # log p = z - logsumexp(z)


# Function: compare_logprobs
#
# Params:
#     lp_a (Tensor [T, V]): reference log-probabilities.
#     lp_b (Tensor [T, V]): other store's log-probabilities.
#     targets (Tensor [T]): the actual next tokens.
#
# Returns:
#     dict: kl (mean KL(A||B)), top1 (agreement fraction), nll_a, nll_b (mean negative
#         log-likelihood of `targets`), positions (T).
#
# Description:
#     KL_t = sum_v exp(lp_a) * (lp_a - lp_b);  nll = -mean_t lp[t, x_{t+1}].
#
# Usage:
#     stats = compare_logprobs(lp_a, lp_b, ids[0, start + 1:])
def compare_logprobs(lp_a, lp_b, targets) -> dict:
    kl = (lp_a.exp() * (lp_a - lp_b)).sum(-1)  # KL_t = sum_v p_A (log p_A - log p_B)
    top1 = (lp_a.argmax(-1) == lp_b.argmax(-1)).float()
    idx = targets.view(-1, 1)
    return {"kl": kl.mean().item(), "top1": top1.mean().item(),
            "nll_a": -lp_a.gather(1, idx).mean().item(), "nll_b": -lp_b.gather(1, idx).mean().item(),
            "positions": len(targets)}


# Function: load_engine
#
# Params:
#     store (str): store directory.
#     args (argparse.Namespace): device, gpu_gb, host_gb.
#
# Returns:
#     Engine: the loaded model (no predictor; quality doesn't depend on it).
#
# Description:
#     Prints what was loaded.
#
# Usage:
#     engine = load_engine("D:/store/qwen15moe", args)
def load_engine(store: str, args):
    from moeprefetch.generate import Engine

    engine = Engine(store, device=args.device, predictor="none",
                    gpu_expert_gb=args.gpu_gb, host_expert_gb=args.host_gb)
    layout = engine.cache.layout
    print(f"loaded {store} ({layout.quant or layout.dtype}, "
          f"{layout.payload_bytes / 2**20:.2f} MiB per expert)")
    return engine


# Function: unload
#
# Params:
#     engine (Engine): the model to free.
#
# Returns:
#     None
#
# Description:
#     Closes the engine and frees device and pinned host memory before the next load.
#
# Usage:
#     unload(engine)
def unload(engine) -> None:
    from bench.run_bench import _free_memory

    engine.close()
    del engine
    _free_memory()


# Function: run
#
# Params:
#     args (argparse.Namespace): parsed options (store, store_b, prompts, limit,
#         gen_tokens, device, gpu_gb, host_gb).
#
# Returns:
#     dict: {"prompts": [per-prompt stats], "summary": token-weighted means + perplexities}.
#
# Description:
#     Phase A: generate each continuation with store A and score it. Phase B: unload A,
#     load B, score the same sequences. Means are weighted by positions:
#         KL = sum_p T_p * KL_p / sum_p T_p,  ppl = exp(weighted mean nll)
#
# Usage:
#     result = run(parser.parse_args([...]))
def run(args) -> dict:
    import torch

    from bench.run_bench import load_prompts

    prompts = load_prompts(Path(args.prompts), args.limit)
    engine = load_engine(args.store, args)
    seqs, ref = [], []
    for item in prompts:
        ids = engine.encode(item["prompt"])
        out = engine.generate_ids(ids, args.gen_tokens, stop_at_eos=False)
        full = torch.cat([ids, torch.tensor([out], device=ids.device)], dim=1)
        start = ids.shape[1] - 1
        seqs.append((full.cpu(), start))
        ref.append(teacher_forced_logprobs(engine, full, start))
    unload(engine)

    engine = load_engine(args.store_b, args)
    rows = []
    for (full, start), lp_a, item in zip(seqs, ref, prompts):
        lp_b = teacher_forced_logprobs(engine, full.to(engine.device), start)
        stats = compare_logprobs(lp_a, lp_b, full[0, start + 1:])
        rows.append({"prompt": item["prompt"][:60], **stats})
        print(f"  KL {stats['kl']:.4f}  top-1 {stats['top1']:.1%}  | {item['prompt'][:50]}")
    unload(engine)

    n = sum(r["positions"] for r in rows)
    mean = lambda k: sum(r[k] * r["positions"] for r in rows) / n  # noqa: E731  position-weighted
    summary = {"kl": mean("kl"), "top1": mean("top1"), "ppl_a": math.exp(mean("nll_a")),
               "ppl_b": math.exp(mean("nll_b")), "positions": n}
    print(f"\nKL(A||B) {summary['kl']:.4f} | top-1 agreement {summary['top1']:.1%} | "
          f"perplexity A {summary['ppl_a']:.3f} vs B {summary['ppl_b']:.3f} over {n} tokens")
    return {"prompts": rows, "summary": summary}


# Function: main
#
# Params:
#     argv (list[str] | None): command-line arguments (None = sys.argv[1:]).
#
# Returns:
#     dict: the result of run().
#
# Description:
#     Parses options, runs the comparison, optionally writes JSON (--out).
#
# Usage:
#     python main.py quality --store A --store-b B [--limit 4] [--gen-tokens 64] [--out q.json]
def main(argv=None) -> dict:
    p = argparse.ArgumentParser(prog="quality", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--store", required=True, help="reference store (A), e.g. the bf16 one")
    p.add_argument("--store-b", required=True, help="store to compare (B), e.g. the nf4 one")
    p.add_argument("--prompts", default=str(HERE / "prompts.jsonl"))
    p.add_argument("--limit", type=int, default=4, help="use only the first N prompts")
    p.add_argument("--gen-tokens", type=int, default=64, help="continuation length scored per prompt")
    p.add_argument("--device", default="auto")
    p.add_argument("--gpu-gb", type=float, help="device memory for cached experts")
    p.add_argument("--host-gb", type=float, help="system RAM for cached experts")
    p.add_argument("--out", help="write the results as JSON here")
    args = p.parse_args(argv)
    result = run(args)
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    main()
