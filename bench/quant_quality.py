"""Compare the outputs of two stores of the same model (e.g. bf16 vs NF4).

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


# Log probabilities of every next token from `start` on, in one pass over the text
def teacher_forced_logprobs(engine, ids, start: int):
    import torch
    from transformers import DynamicCache

    with torch.inference_mode():
        engine.runtime.begin_request()
        logits = engine.model(input_ids=ids, past_key_values=DynamicCache(config=engine.config),
                              use_cache=True).logits[0, start:-1]
        engine.cache.streams.synchronize()
        return torch.log_softmax(logits.float(), dim=-1).cpu()


# KL, top-1 agreement and the mean negative log likelihood of both
def compare_logprobs(logprobs_a, logprobs_b, targets) -> dict:
    kl = (logprobs_a.exp() * (logprobs_a - logprobs_b)).sum(-1)  # per position
    top1 = (logprobs_a.argmax(-1) == logprobs_b.argmax(-1)).float()
    index = targets.view(-1, 1)
    return {"kl": kl.mean().item(), "top1": top1.mean().item(),
            "nll_a": -logprobs_a.gather(1, index).mean().item(),
            "nll_b": -logprobs_b.gather(1, index).mean().item(),
            "positions": len(targets)}


def load_engine(store: str, args):
    from moeprefetch.generate import Engine

    engine = Engine(store, device=args.device, predictor="none",
                    gpu_expert_gb=args.gpu_gb, host_expert_gb=args.host_gb)
    layout = engine.cache.layout
    print(f"loaded {store} ({layout.quant or layout.dtype}, "
          f"{layout.payload_bytes / 2**20:.2f} MiB per expert)")
    return engine


# Free an engine's memory before loading the next
def unload(engine) -> None:
    from bench.run_bench import _free_memory

    engine.close()
    del engine
    _free_memory()


# Compare the stores on every prompt. Loads them one after the other.
def run(args) -> dict:
    import torch

    from bench.run_bench import load_prompts

    prompts = load_prompts(Path(args.prompts), args.limit)

    # Store A writes the text and scores it
    engine = load_engine(args.store, args)
    sequences, ref_logprobs = [], []
    for item in prompts:
        ids = engine.encode(item["prompt"])
        out = engine.generate_ids(ids, args.gen_tokens, stop_at_eos=False)
        full = torch.cat([ids, torch.tensor([out], device=ids.device)], dim=1)
        start = ids.shape[1] - 1
        sequences.append((full.cpu(), start))
        ref_logprobs.append(teacher_forced_logprobs(engine, full, start))
    unload(engine)

    # Store B scores the same text
    engine = load_engine(args.store_b, args)
    rows = []
    for (full, start), logprobs_a, item in zip(sequences, ref_logprobs, prompts):
        logprobs_b = teacher_forced_logprobs(engine, full.to(engine.device), start)
        stats = compare_logprobs(logprobs_a, logprobs_b, full[0, start + 1:])
        rows.append({"prompt": item["prompt"][:60], **stats})
        print(f"  KL {stats['kl']:.4f}  top-1 {stats['top1']:.1%}  | {item['prompt'][:50]}")
    unload(engine)

    # Averages over all positions
    num_positions = sum(row["positions"] for row in rows)
    mean = lambda name: sum(row[name] * row["positions"] for row in rows) / num_positions  # noqa: E731
    summary = {"kl": mean("kl"), "top1": mean("top1"), "ppl_a": math.exp(mean("nll_a")),
               "ppl_b": math.exp(mean("nll_b")), "positions": num_positions}
    print(f"\nKL(A||B) {summary['kl']:.4f} | top-1 agreement {summary['top1']:.1%} | "
          f"perplexity A {summary['ppl_a']:.3f} vs B {summary['ppl_b']:.3f} over {num_positions} tokens")
    return {"prompts": rows, "summary": summary}


def main(argv=None) -> dict:
    parser = argparse.ArgumentParser(prog="quality", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--store", required=True, help="reference store (A), e.g. the bf16 one")
    parser.add_argument("--store-b", required=True, help="store to compare (B), e.g. the nf4 one")
    parser.add_argument("--prompts", default=str(HERE / "prompts.jsonl"))
    parser.add_argument("--limit", type=int, default=4, help="use only the first N prompts")
    parser.add_argument("--gen-tokens", type=int, default=64, help="continuation length scored per prompt")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--gpu-gb", type=float, help="device memory for cached experts")
    parser.add_argument("--host-gb", type=float, help="system RAM for cached experts")
    parser.add_argument("--out", help="write the results as JSON here")
    args = parser.parse_args(argv)
    result = run(args)
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    main()
