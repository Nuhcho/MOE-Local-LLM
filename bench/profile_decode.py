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
from moeprefetch.qlinear import DEFAULT_RESIDENT_QUANT, check_spec, resident_quant

HERE = Path(__file__).parent
LABELS = ["moe.block", "moe.route", "moe.route_sync", "moe.prefetch_urgent", "moe.predictor",
          "moe.cache_get", "moe.expert_matmul", "moe.shared_expert"]
DEFAULT_PROMPT = ("Explain how a CPU cache works, in simple terms. Cover what a cache line is, "
                  "why there are several levels, and what happens on a cache miss.")


# GPU time of one operation. Before torch 2.4 the field had another name.
def _device_us(event) -> float:
    return float(getattr(event, "self_device_time_total", getattr(event, "self_cuda_time_total", 0.0)))


# Time a few decode steps, then profile the same number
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

        # Prefill
        ids = engine.encode(args.prompt, chat=False)
        kv = engine.new_kv()
        runtime.begin_request()
        with torch.no_grad():
            logits = model(input_ids=ids, past_key_values=kv, use_cache=True,
                           logits_to_keep=1).logits[:, -1]
            runtime.end_prefill()

            # One token. Waits for the GPU, so the times include all queued work.
            def step():
                nonlocal logits
                next_token = logits.argmax(-1)
                logits = engine.decode_logits(next_token, kv)
                sync()

            for _ in range(args.warmup):
                step()

            # Speed without the profiler
            start_time = time.perf_counter()
            for _ in range(args.steps):
                step()
            wall_ms = (time.perf_counter() - start_time) / args.steps * 1e3

            # The same with the profiler
            activities = [ProfilerActivity.CPU]
            if engine.device.type == "cuda":
                activities.append(ProfilerActivity.CUDA)
            runtime.profile = True
            with profile(activities=activities) as profiler:
                start_time = time.perf_counter()
                for _ in range(args.steps):
                    with record_function("decode_step"):
                        step()
                profiled_ms = (time.perf_counter() - start_time) / args.steps * 1e3
            runtime.profile = False

        name = predictor.split(":")[0]
        trace = out_dir / f"trace-{name}.json"
        profiler.export_chrome_trace(str(trace))
        steps = args.steps
        events = profiler.key_averages()

        # Labels appear twice: once for the CPU, and as a copy for the GPU without any CPU time.
        # The other GPU entries are the kernels and copies, which add up to its busy time.
        cpu = {event.key: event for event in events if event.device_type == DeviceType.CPU}
        labels = {label: {"cpu_ms": cpu[label].cpu_time_total / 1e3 / steps, "calls": cpu[label].count / steps}
                  for label in LABELS if label in cpu}
        step_ms = cpu["decode_step"].cpu_time_total / 1e3 / steps
        our_labels = (*LABELS, "decode_step")
        ops = [event for label, event in cpu.items()
               if label not in our_labels and not label.startswith("ProfilerStep")]
        gpu_us = sum(_device_us(event) for event in events
                     if event.device_type != DeviceType.CPU and event.key not in our_labels)

        def top(get_time):
            slowest = sorted(ops, key=get_time, reverse=True)[: args.top]
            return [{"op": event.key, "ms": get_time(event) / 1e3 / steps, "calls": event.count / steps}
                    for event in slowest]

        return {
            "predictor": predictor,
            "device_slots": cache.device_slots, "host_slots": cache.host_slots,
            "wall_ms": wall_ms, "tok_s": 1e3 / wall_ms, "profiled_ms": profiled_ms,
            "step_cpu_ms": step_ms,
            "gpu_busy_ms": gpu_us / 1e3 / steps,
            "outside_moe_ms": step_ms - labels.get("moe.block", {}).get("cpu_ms", 0.0),
            "labels": labels,
            "top_cpu": top(lambda event: event.self_cpu_time_total),
            "top_device": top(_device_us) if len(activities) > 1 else [],
            "trace": trace.name,
        }
    finally:
        engine.close()


# The results as text
def format_report(rows: list[dict], header: str) -> str:
    out = [header, ""]
    for row in rows:
        step_ms = row["step_cpu_ms"] or 1.0
        out += [f"== predictor={row['predictor']}  ({row['device_slots']} device / {row['host_slots']} host slots)",
                f"wall          {row['wall_ms']:8.2f} ms/token  ({row['tok_s']:.1f} tok/s, no profiler)",
                f"profiled      {row['profiled_ms']:8.2f} ms/token",
                f"GPU busy      {row['gpu_busy_ms']:8.2f} ms/token  "
                f"({100 * row['gpu_busy_ms'] / step_ms:.0f}% of the profiled step)",
                f"outside MoE   {row['outside_moe_ms']:8.2f} ms/token  ({100 * row['outside_moe_ms'] / step_ms:.0f}%)",
                "",
                f"{'span (CPU, nested included)':30} {'ms/token':>9} {'%step':>6} {'calls/token':>12}"]
        for name, span in row["labels"].items():
            out.append(f"{name:30} {span['cpu_ms']:9.2f} {100 * span['cpu_ms'] / step_ms:6.1f} {span['calls']:12.0f}")
        for title, key in (("top ops by self CPU time", "top_cpu"), ("top ops by device time", "top_device")):
            if row[key]:
                out += ["", f"{title:50} {'ms/token':>9} {'calls/token':>12}"]
                out += [f"{operation['op'][:50]:50} {operation['ms']:9.3f} {operation['calls']:12.0f}"
                        for operation in row[key]]
        out += ["", f"trace: {row['trace']}", ""]
    return "\n".join(out)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--store", required=True)
    parser.add_argument("--predictors", nargs="+", default=["none", DEFAULT_PREDICTOR])
    parser.add_argument("--steps", type=int, default=8, help="decode steps timed and profiled")
    parser.add_argument("--warmup", type=int, default=16, help="decode steps before measuring")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--gpu-expert-gb", type=float, help="VRAM for experts (default: default_budgets)")
    parser.add_argument("--host-expert-gb", type=float, help="RAM for experts (default: default_budgets)")
    parser.add_argument("--kv-gpu-gb", type=float)
    parser.add_argument("--resident-quant", type=check_spec, default=DEFAULT_RESIDENT_QUANT,
                        help="non-expert weights: attention / shared experts int8 (default, no measurable "
                             "quality loss) or nf4 (3x the KL), lm_head int8, embedding in RAM; none = bf16")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--top", type=int, default=15, help="ops listed per table")
    parser.add_argument("--out", help="results folder (default: bench/results/profile-<time>)")
    args = parser.parse_args(argv)

    import torch

    out_dir = Path(args.out) if args.out else HERE / "results" / time.strftime("profile-%Y%m%d-%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    from bench.run_bench import _free_memory

    rows = []
    for predictor in args.predictors:
        rows.append(profile_one(args, predictor, out_dir))
        _free_memory()  # the next Engine's budget depends on free VRAM
    device_name = torch.cuda.get_device_name() if torch.cuda.is_available() and args.device != "cpu" else args.device
    header = (f"profile {time.strftime('%Y-%m-%d %H:%M')}  store={args.store}  device={device_name}  "
              f"steps={args.steps}  warmup={args.warmup}  torch={torch.__version__}")
    report = format_report(rows, header)
    (out_dir / "report.txt").write_text(report, encoding="utf-8")
    (out_dir / "summary.json").write_text(json.dumps({"header": header, "rows": rows}, indent=2))
    print(report)
    print(f"written to {out_dir}")
    return rows


if __name__ == "__main__":
    main()
