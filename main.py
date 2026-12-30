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


def cmd_convert(args) -> None:
    from moeprefetch.convert import convert

    print(f"converting {args.source} -> {args.out}" + (f" ({args.quant})" if args.quant else ""))
    convert(args.source, args.out, dtype=args.dtype, quant=args.quant, group_size=args.group_size,
            tables_from=args.tables_from)


# The local server: "serve" runs it alone, "app" opens a chat window with it
def cmd_serve(args) -> None:
    from moeprefetch.server import open_window, serve

    if args.cmd == "app":
        open_window(_load_request(args))
    else:
        serve(_load_request(args), args.port)


def _load_request(args):
    from moeprefetch.server import LoadRequest

    if args.store is None:
        return None  # choose a model later
    return LoadRequest(store=args.store, predictor=args.predictor, gpu_expert_gb=args.gpu_expert_gb,
                       host_expert_gb=args.host_expert_gb, kv_gpu_gb=args.kv_gpu_gb,
                       resident_quant=args.resident_quant, device=args.device, mode=args.mode)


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


# Run a command. Most have their own parser and get the arguments as they are.
def main(argv=None) -> None:
    from moeprefetch.predictors import DEFAULT_PREDICTOR, PREDICTORS
    from moeprefetch.qlinear import DEFAULT_RESIDENT_QUANT, check_spec

    parser = argparse.ArgumentParser(prog="moeprefetch")
    commands = parser.add_subparsers(dest="cmd", required=True)

    convert_parser = commands.add_parser("convert", help="pack a Hugging Face MoE checkpoint into an expert store")
    convert_parser.add_argument("source", help="Hugging Face repo id or local checkpoint directory")
    convert_parser.add_argument("--out", required=True)
    convert_parser.add_argument("--dtype", choices=["bfloat16", "float16", "float32"],
                                help="model/compute dtype (default: the checkpoint's)")
    convert_parser.add_argument("--quant", choices=["nf4"], help="store experts 4-bit (NormalFloat), ~3.5x smaller")
    convert_parser.add_argument("--group-size", type=int, default=64, help="weights per NF4 scale")
    convert_parser.add_argument("--tables-from", help="store converted from the same checkpoint: hard-link its disk "
                                         "tables (e.g. Qwen4's 38 GB n-gram table) instead of writing them")
    convert_parser.set_defaults(fn=cmd_convert)

    verify_parser = commands.add_parser("verify", help="check a store for damaged files (reads all of it)")
    verify_parser.add_argument("--store", required=True)
    verify_parser.set_defaults(fn=cmd_verify)

    for name, text in (("serve", "local server with an OpenAI-style chat API"),
                       ("app", "the same server with a chat window")):
        server_parser = commands.add_parser(name, help=text)
        server_parser.add_argument("--store", help="model to load at the start")
        server_parser.add_argument("--predictor", default=DEFAULT_PREDICTOR)
        server_parser.add_argument("--gpu-expert-gb", type=float, help="VRAM for experts (default: from free VRAM)")
        server_parser.add_argument("--host-expert-gb", type=float, help="RAM for experts (default: from free RAM)")
        server_parser.add_argument("--kv-gpu-gb", type=float, help="VRAM for the KV cache (default: no limit)")
        server_parser.add_argument("--resident-quant", type=check_spec, default=DEFAULT_RESIDENT_QUANT)
        server_parser.add_argument("--device", default="auto")
        server_parser.add_argument("--mode", choices=["auto", "chat", "raw"], default="auto",
                                   help="use the model's chat template, or a plain transcript for base models")
        if name == "serve":
            server_parser.add_argument("--port", type=int, default=8765)
        server_parser.set_defaults(fn=cmd_serve)

    generate_parser = commands.add_parser("generate", help="generate text with offloaded experts")
    generate_parser.add_argument("--store", required=True)
    generate_parser.add_argument("-p", "--prompt", required=True)
    generate_parser.add_argument("--predictor", default=DEFAULT_PREDICTOR,
                                 help=f"one of {sorted(PREDICTORS)}, optionally with params: "
                                      "lookahead:extra=0,min_prob=0.05")
    generate_parser.add_argument("--gpu-expert-gb", type=float, help="device memory for cached experts")
    generate_parser.add_argument("--host-expert-gb", type=float, help="system RAM for cached experts")
    generate_parser.add_argument("--device", default="auto", help="auto | cuda | mps | cpu")
    generate_parser.add_argument("--workers", type=int, default=4, help="disk reader threads")
    generate_parser.add_argument("--kv-gpu-gb", type=float,
                                 help="VRAM budget for the KV cache; layers beyond it are streamed from RAM "
                                      "(default: no limit)")
    generate_parser.add_argument("--resident-quant", type=check_spec, default=DEFAULT_RESIDENT_QUANT,
                                 help="non-expert weights: int8 (default, no measurable quality loss), nf4 (3x the KL) "
                                      "or none (bf16), for attention / shared experts / dense MLPs; mixes like "
                                      "int8,shared=nf4 set one group; lm_head int8, embedding in RAM")
    generate_parser.add_argument("--max-new-tokens", type=int, default=256)
    generate_parser.add_argument("--temperature", type=float, default=0.0)
    generate_parser.add_argument("--no-chat", action="store_true", help="don't apply the chat template")
    generate_parser.add_argument("--stats", action="store_true", help="print cache statistics")
    generate_parser.set_defaults(fn=cmd_generate)

    commands.add_parser("bench", help="compare predictors and memory budgets (see bench --help)")
    commands.add_parser("chat", help="chat in the terminal; finds MoE models on your drives (see chat --help)")
    commands.add_parser("compare", help="chat with one variant, replay the prompts on the other, compare")
    commands.add_parser("quality", help="compare two stores' outputs (e.g. bf16 vs nf4): KL, top-1, perplexity")
    commands.add_parser("dashboard", help="dashboard import: load suite results into SQLite for the Grafana dashboard")
    commands.add_parser("convo", help="replay scripted multi-turn conversations per predictor "
                                      "(focused vs topic-switching users)")
    commands.add_parser("profile", help="torch.profiler over a few decode steps: where the time per token goes")
    commands.add_parser("suite", help="run a prompt set through every variant (bf16, nf4, KV streaming, "
                                      "plain transformers); speed + quality CSVs")

    argv = sys.argv[1:] if argv is None else argv

    # argparse can't pass on options that start with --, so these don't go through it
    if argv[:1] == ["bench"]:
        from bench.run_bench import main as bench_main

        return bench_main(argv[1:])
    if argv[:1] == ["chat"]:
        from moeprefetch.chat import main as chat_main

        return chat_main(argv[1:])
    if argv[:1] == ["compare"]:
        from moeprefetch.compare import main as compare_main

        return compare_main(argv[1:])
    if argv[:1] == ["quality"]:
        from bench.quant_quality import main as quality_main

        return quality_main(argv[1:])
    if argv[:1] == ["suite"]:
        from bench.suite import main as suite_main

        return suite_main(argv[1:])
    if argv[:1] == ["dashboard"]:
        from bench.db import main as dashboard_main

        return dashboard_main(argv[1:])
    if argv[:1] == ["profile"]:
        from bench.profile_decode import main as profile_main

        return profile_main(argv[1:])
    if argv[:1] == ["convo"]:
        from bench.conversations import main as convo_main

        return convo_main(argv[1:])

    args = parser.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    # A Windows console can't print every character a model writes: replace those instead of crashing
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    main()
