"""moeprefetch command line.

  python main.py convert ibm-granite/granite-3.1-1b-a400m-instruct --out store/granite
  python main.py convert D:/Qwen1.5-MoE-A2.7B --out D:/store/qwen15moe-nf4 --quant nf4
  python main.py verify --store store/granite   # look for damaged files
  python main.py generate --store store/granite -p "Write a quicksort in Python" --predictor combined
  python main.py bench --store store/granite
  python main.py quality --store D:/store/qwen15moe --store-b D:/store/qwen15moe-nf4
  python main.py suite --store D:/store/qwen15moe --store-nf4 D:/store/qwen15moe-nf4
  python main.py dashboard import      # suite results -> SQLite for Grafana (grafana/)
  python main.py profile --store D:/store/qwen15moe-nf4   # torch.profiler over decode steps
  python main.py convo --store D:/store/qwen15moe --host-expert-gb 12   # multi-turn chats per predictor
"""

from __future__ import annotations

import argparse
import json
import sys


# Function: cmd_convert
# Params:
#     args (argparse.Namespace): parsed `convert` options (source, out, dtype, quant, group_size).
# Returns:
#     None
# Description:
#     Packs a Hugging Face checkpoint into an expert store (see moeprefetch.convert.convert),
#     optionally with NF4-quantized experts.
# Usage:
#     python main.py convert <hf-repo-or-dir> --out store/<name> [--dtype bfloat16] [--quant nf4]
def cmd_convert(args) -> None:
    from moeprefetch.convert import convert

    print(f"converting {args.source} -> {args.out}" + (f" ({args.quant})" if args.quant else ""))
    convert(args.source, args.out, dtype=args.dtype, quant=args.quant, group_size=args.group_size,
            tables_from=args.tables_from)


# Check a store's files against the checksums saved by convert
def cmd_verify(args) -> None:
    from moeprefetch.store import StoreError, verify_store

    print(f"checking {args.store}")
    try:
        problems = verify_store(args.store)
    except StoreError as error:  # couldn't check
        print(f"  {error}")
        sys.exit(1)
    for problem in problems:
        print(f"  {problem}")
    if problems:
        print("Not OK. Convert the model again to repair it.")
        sys.exit(1)
    print("OK: every weight matches its checksum.")


# Function: cmd_generate
# Params:
#     args (argparse.Namespace): parsed `generate` options.
# Returns:
#     None
# Description:
#     Loads the store, prints the device and slot counts to stderr, streams the generated
#     text to stdout, and with --stats prints the metrics as JSON to stderr.
# Usage:
#     python main.py generate --store store/granite --predictor combined --gpu-expert-gb 3 \
#         --stats -p "Write a quicksort in Python"
#     python main.py generate --store D:/store/qwen15moe-nf4 --kv-gpu-gb 0.5 -p "..."   # stream KV
def cmd_generate(args) -> None:
    from moeprefetch.device import describe
    from moeprefetch.generate import Engine
    from moeprefetch.qlinear import resident_quant

    engine = Engine(args.store, device=args.device, predictor=args.predictor,
                    gpu_expert_gb=args.gpu_expert_gb, host_expert_gb=args.host_expert_gb,
                    workers=args.workers, kv_gpu_gb=args.kv_gpu_gb, resident_quant=resident_quant(args.resident_quant))
    cache = engine.cache
    kv = "all on device" if args.kv_gpu_gb is None else f"{args.kv_gpu_gb} GB"
    print(f"[{describe(engine.device)}] expert slots: device={cache.device_slots} "
          f"host={cache.host_slots} of {len(cache.layout.moe_layers) * cache.layout.num_experts}, "
          f"predictor={args.predictor}, kv={kv}", file=sys.stderr)
    engine.generate(args.prompt, args.max_new_tokens, args.temperature, chat=not args.no_chat, stream=True)
    if args.stats:
        print(json.dumps(engine.metrics.summary(), indent=2), file=sys.stderr)
    engine.close()


# Function: main
# Params:
#     argv (list[str] | None): command-line arguments (None = sys.argv[1:]).
# Returns:
#     None
# Description:
#     Dispatches to the `convert`, `generate`, `bench`, `chat`, `compare`, `quality`, `suite`
#     or `dashboard` subcommand. The last six are handed to bench.run_bench.main /
#     moeprefetch.chat.main / moeprefetch.compare.main / bench.quant_quality.main /
#     bench.suite.main / bench.db.main, which have their own parsers.
# Usage:
#     python main.py <convert|generate|bench|chat|compare|quality|suite|dashboard> --help
#     main(["generate", "--store", "store/granite", "-p", "hi"])   # from Python
def main(argv=None) -> None:
    from moeprefetch.predictors import DEFAULT_PREDICTOR, PREDICTORS
    from moeprefetch.qlinear import DEFAULT_RESIDENT_QUANT, check_spec

    p = argparse.ArgumentParser(prog="moeprefetch")
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("convert", help="pack a Hugging Face MoE checkpoint into an expert store")
    c.add_argument("source", help="Hugging Face repo id or local checkpoint directory")
    c.add_argument("--out", required=True)
    c.add_argument("--dtype", choices=["bfloat16", "float16", "float32"],
                   help="model/compute dtype (default: the checkpoint's)")
    c.add_argument("--quant", choices=["nf4"], help="store experts 4-bit (NormalFloat), ~3.5x smaller")
    c.add_argument("--group-size", type=int, default=64, help="weights per NF4 scale")
    c.add_argument("--tables-from", help="store converted from the same checkpoint: hard-link its disk "
                                         "tables (e.g. Qwen4's 38 GB n-gram table) instead of writing them")
    c.set_defaults(fn=cmd_convert)

    v = sub.add_parser("verify", help="check a store for damaged files (reads all of it)")
    v.add_argument("--store", required=True)
    v.set_defaults(fn=cmd_verify)

    g = sub.add_parser("generate", help="generate text with offloaded experts")
    g.add_argument("--store", required=True)
    g.add_argument("-p", "--prompt", required=True)
    g.add_argument("--predictor", default=DEFAULT_PREDICTOR,
                   help=f"one of {sorted(PREDICTORS)}, optionally with params: lookahead:extra=0,min_prob=0.05")
    g.add_argument("--gpu-expert-gb", type=float, help="device memory for cached experts")
    g.add_argument("--host-expert-gb", type=float, help="system RAM for cached experts")
    g.add_argument("--device", default="auto", help="auto | cuda | mps | cpu")
    g.add_argument("--workers", type=int, default=4, help="disk reader threads")
    g.add_argument("--kv-gpu-gb", type=float,
                   help="VRAM budget for the KV cache; layers beyond it are streamed from RAM (default: no limit)")
    g.add_argument("--resident-quant", type=check_spec, default=DEFAULT_RESIDENT_QUANT,
                   help="non-expert weights: int8 (default, no measurable quality loss), nf4 (3x the KL) or none (bf16), for attention / shared experts / dense MLPs; mixes like int8,shared=nf4 set one group; lm_head int8, embedding in RAM")
    g.add_argument("--max-new-tokens", type=int, default=256)
    g.add_argument("--temperature", type=float, default=0.0)
    g.add_argument("--no-chat", action="store_true", help="don't apply the chat template")
    g.add_argument("--stats", action="store_true", help="print cache statistics")
    g.set_defaults(fn=cmd_generate)

    sub.add_parser("bench", help="compare predictors and memory budgets (see bench --help)")
    sub.add_parser("chat", help="chat in the terminal; finds MoE models on your drives (see chat --help)")
    sub.add_parser("compare", help="chat with one variant, replay the prompts on the other, compare")
    sub.add_parser("quality", help="compare two stores' outputs (e.g. bf16 vs nf4): KL, top-1, perplexity")
    sub.add_parser("dashboard", help="dashboard import: load suite results into SQLite for the Grafana dashboard")
    sub.add_parser("convo", help="replay scripted multi-turn conversations per predictor (focused vs topic-switching users)")
    sub.add_parser("profile", help="torch.profiler over a few decode steps: where the time per token goes")
    sub.add_parser("suite", help="run a prompt set through every variant (bf16, nf4, KV streaming, plain transformers); speed + quality CSVs")

    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["bench"]:  # bench has its own parser; REMAINDER can't capture leading --flags
        from bench.run_bench import main as bench_main

        return bench_main(argv[1:])
    if argv[:1] == ["chat"]:  # chat has its own parser too
        from moeprefetch.chat import main as chat_main

        return chat_main(argv[1:])
    if argv[:1] == ["compare"]:  # and so does compare
        from moeprefetch.compare import main as compare_main

        return compare_main(argv[1:])
    if argv[:1] == ["quality"]:  # and quality
        from bench.quant_quality import main as quality_main

        return quality_main(argv[1:])
    if argv[:1] == ["suite"]:  # and suite
        from bench.suite import main as suite_main

        return suite_main(argv[1:])
    if argv[:1] == ["dashboard"]:  # and dashboard
        from bench.db import main as dashboard_main

        return dashboard_main(argv[1:])
    if argv[:1] == ["profile"]:  # and profile
        from bench.profile_decode import main as profile_main

        return profile_main(argv[1:])
    if argv[:1] == ["convo"]:  # and convo
        from bench.conversations import main as convo_main

        return convo_main(argv[1:])
    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    # a Windows console (cp1252) can't print every character a model writes (e.g. Qwen4's "λ"):
    # replace those instead of crashing mid-reply
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    main()
