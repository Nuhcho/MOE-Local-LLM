"""Where does the time of one decode step go? torch.profiler over a few decode steps.

  python main.py profile --store D:/store/qwen15moe-nf4
  python main.py profile --store D:/store/qwen15moe-nf4 --predictors none combined --steps 8

For each predictor: load an Engine (default budgets unless --gpu-expert-gb / --host-expert-gb),
prefill the prompt, decode --warmup tokens, time --steps decode steps without the profiler,
then profile the same number of steps with the hot-path labels on (moe_block.label).

Writes to bench/results/profile-<time>/: report.txt (printed too), summary.json, and one
Chrome trace per predictor (open in https://ui.perfetto.dev or chrome://tracing).

How to read the report (all numbers per decode step = per token):
  wall ms          time per step without the profiler (the real speed)
  profiled ms      time per step with the profiler (it adds overhead; compare shares, not ms)
  GPU busy ms      summed device time of all kernels and copies; wall - GPU = time the GPU waits
  moe.* rows       CPU time inside each labelled span, nested spans included:
                     moe.block > moe.route, moe.route_sync, moe.prefetch_urgent, moe.predictor,
                     moe.cache_get, moe.expert_matmul, moe.shared_expert
  outside MoE      step - moe.block: attention, norms, embeddings, lm_head, KV cache, sampling
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from moeprefetch.predictors import DEFAULT_PREDICTOR
from moeprefetch.qlinear import DEFAULT_RESIDENT_QUANT, resident_quant

HERE = Path(__file__).parent
LABELS = ["moe.block", "moe.route", "moe.route_sync", "moe.prefetch_urgent", "moe.predictor",
          "moe.cache_get", "moe.expert_matmul", "moe.shared_expert"]
DEFAULT_PROMPT = ("Explain how a CPU cache works, in simple terms. Cover what a cache line is, "
                  "why there are several levels, and what happens on a cache miss.")


# Function: _device_us
# Params:
#     evt: a torch.profiler key-average entry.
# Returns:
#     float: its own device time in µs: a kernel's or copy's duration, or for a CPU-side op,
#         the kernels and copies it launched directly.
# Description:
#     torch renamed cuda_* to device_* in 2.4; this reads whichever exists.
# Usage:
#     gpu_us = sum(_device_us(e) for e in prof.key_averages())
def _device_us(evt) -> float:
    return float(getattr(evt, "self_device_time_total", getattr(evt, "self_cuda_time_total", 0.0)))


# Function: profile_one
# Params:
#     args (argparse.Namespace): store, device, budgets, prompt, warmup, steps, workers, kv_gpu_gb.
#     predictor (str): predictor spec, e.g. "none" or "combined".
#     out_dir (Path): where the Chrome trace is written.
# Returns:
#     dict: per-step timings (wall, profiled, GPU busy, outside MoE), per-label CPU ms and
#         calls, the top ops by CPU and by device time, budgets and the trace file name.
# Description:
#     Runs greedy decoding by hand (same calls as Engine.generate_ids) so that only decode
#     steps are timed and profiled. Every step ends with a stream synchronize, so step times
#     include all queued GPU work.
# Usage:
#     row = profile_one(args, "combined", Path("bench/results/profile-x"))
def profile_one(args, predictor: str, out_dir: Path) -> dict:
    import torch
    from torch.autograd import DeviceType
    from torch.profiler import ProfilerActivity, profile, record_function

    from moeprefetch.generate import Engine

    engine = Engine(args.store, device=args.device, predictor=predictor,
                    gpu_expert_gb=args.gpu_expert_gb, host_expert_gb=args.host_expert_gb,
                    workers=args.workers, kv_gpu_gb=args.kv_gpu_gb,
                    resident_quant=resident_quant(getattr(args, "resident_quant", "none")))
    try:
        cache, runtime, model = engine.cache, engine.runtime, engine.model
        sync = cache.streams.synchronize
        ids = engine.encode(args.prompt, chat=False)
        kv = engine.new_kv()
        runtime.begin_request()
        with torch.no_grad():
            logits = model(input_ids=ids, past_key_values=kv, use_cache=True,
                           logits_to_keep=1).logits[:, -1]
            runtime.end_prefill()

            def step():
                nonlocal logits
                nxt = logits.argmax(-1)  # greedy, as in Engine.generate_ids
                logits = engine.decode_logits(nxt, kv)
                sync()

            for _ in range(args.warmup):
                step()

            t0 = time.perf_counter()
            for _ in range(args.steps):
                step()
            wall_ms = (time.perf_counter() - t0) / args.steps * 1e3

            activities = [ProfilerActivity.CPU]
            if engine.device.type == "cuda":
                activities.append(ProfilerActivity.CUDA)
            runtime.profile = True
            with profile(activities=activities) as prof:
                t0 = time.perf_counter()
                for _ in range(args.steps):
                    with record_function("decode_step"):
                        step()
                prof_ms = (time.perf_counter() - t0) / args.steps * 1e3
            runtime.profile = False

        name = predictor.split(":")[0]
        trace = out_dir / f"trace-{name}.json"
        prof.export_chrome_trace(str(trace))
        n = args.steps
        avgs = prof.key_averages()
        # Each label shows up twice: a CPU span and a GPU-side copy (gpu_user_annotation) with
        # no CPU time. CPU-side entries give span and op times; CUDA-side entries are the
        # kernels and copies themselves, and summing those gives the GPU's busy time.
        cpu = {e.key: e for e in avgs if e.device_type == DeviceType.CPU}
        labels = {k: {"cpu_ms": cpu[k].cpu_time_total / 1e3 / n, "calls": cpu[k].count / n}
                  for k in LABELS if k in cpu}
        step_ms = cpu["decode_step"].cpu_time_total / 1e3 / n
        mine = (*LABELS, "decode_step")
        ops = [e for k, e in cpu.items() if k not in mine and not k.startswith("ProfilerStep")]
        gpu_us = sum(_device_us(e) for e in avgs
                     if e.device_type != DeviceType.CPU and e.key not in mine)
        top = lambda f: [{"op": e.key, "ms": f(e) / 1e3 / n, "calls": e.count / n}
                         for e in sorted(ops, key=f, reverse=True)[: args.top]]
        return {
            "predictor": predictor,
            "device_slots": cache.device_slots, "host_slots": cache.host_slots,
            "wall_ms": wall_ms, "tok_s": 1e3 / wall_ms, "profiled_ms": prof_ms,
            "step_cpu_ms": step_ms,
            "gpu_busy_ms": gpu_us / 1e3 / n,
            "outside_moe_ms": step_ms - labels.get("moe.block", {}).get("cpu_ms", 0.0),
            "labels": labels,
            "top_cpu": top(lambda e: e.self_cpu_time_total),
            "top_device": top(_device_us) if len(activities) > 1 else [],
            "trace": trace.name,
        }
    finally:
        engine.close()


# Function: format_report
# Params:
#     rows (list[dict]): profile_one results.
#     header (str): first line (store, device, steps).
# Returns:
#     str: the human-readable report.
# Description:
#     One block per predictor: step timings, the labelled spans as ms and % of the profiled
#     step, and the top ops by CPU and device time.
# Usage:
#     print(format_report(rows, "store=... steps=8"))
def format_report(rows: list[dict], header: str) -> str:
    out = [header, ""]
    for r in rows:
        step = r["step_cpu_ms"] or 1.0
        out += [f"== predictor={r['predictor']}  ({r['device_slots']} device / {r['host_slots']} host slots)",
                f"wall          {r['wall_ms']:8.2f} ms/token  ({r['tok_s']:.1f} tok/s, no profiler)",
                f"profiled      {r['profiled_ms']:8.2f} ms/token",
                f"GPU busy      {r['gpu_busy_ms']:8.2f} ms/token  ({100 * r['gpu_busy_ms'] / step:.0f}% of the profiled step)",
                f"outside MoE   {r['outside_moe_ms']:8.2f} ms/token  ({100 * r['outside_moe_ms'] / step:.0f}%)",
                "",
                f"{'span (CPU, nested included)':30} {'ms/token':>9} {'%step':>6} {'calls/token':>12}"]
        for k, v in r["labels"].items():
            out.append(f"{k:30} {v['cpu_ms']:9.2f} {100 * v['cpu_ms'] / step:6.1f} {v['calls']:12.0f}")
        for title, key in (("top ops by self CPU time", "top_cpu"), ("top ops by device time", "top_device")):
            if r[key]:
                out += ["", f"{title:50} {'ms/token':>9} {'calls/token':>12}"]
                out += [f"{t['op'][:50]:50} {t['ms']:9.3f} {t['calls']:12.0f}" for t in r[key]]
        out += ["", f"trace: {r['trace']}", ""]
    return "\n".join(out)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--store", required=True)
    p.add_argument("--predictors", nargs="+", default=["none", DEFAULT_PREDICTOR])
    p.add_argument("--steps", type=int, default=8, help="decode steps timed and profiled")
    p.add_argument("--warmup", type=int, default=16, help="decode steps before measuring")
    p.add_argument("--prompt", default=DEFAULT_PROMPT)
    p.add_argument("--gpu-expert-gb", type=float, help="VRAM for experts (default: default_budgets)")
    p.add_argument("--host-expert-gb", type=float, help="RAM for experts (default: default_budgets)")
    p.add_argument("--kv-gpu-gb", type=float)
    p.add_argument("--resident-quant", choices=["int8", "nf4", "none"], default=DEFAULT_RESIDENT_QUANT,
                   help="non-expert weights: attention / shared experts int8 (default, no measurable quality loss) or nf4 (3x the KL), lm_head int8, embedding in RAM; none = bf16")
    p.add_argument("--device", default="auto")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--top", type=int, default=15, help="ops listed per table")
    p.add_argument("--out", help="results folder (default: bench/results/profile-<time>)")
    args = p.parse_args(argv)

    import torch

    out_dir = Path(args.out) if args.out else HERE / "results" / time.strftime("profile-%Y%m%d-%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    from bench.run_bench import _free_memory

    rows = []
    for pred in args.predictors:
        rows.append(profile_one(args, pred, out_dir))
        _free_memory()  # the next Engine's default budget reads free VRAM
    dev = torch.cuda.get_device_name() if torch.cuda.is_available() and args.device != "cpu" else args.device
    header = (f"profile {time.strftime('%Y-%m-%d %H:%M')}  store={args.store}  device={dev}  "
              f"steps={args.steps}  warmup={args.warmup}  torch={torch.__version__}")
    report = format_report(rows, header)
    (out_dir / "report.txt").write_text(report, encoding="utf-8")
    (out_dir / "summary.json").write_text(json.dumps({"header": header, "rows": rows}, indent=2))
    print(report)
    print(f"written to {out_dir}")
    return rows


if __name__ == "__main__":
    main()
