"""Interactive terminal chat with an offloaded MoE model.

  python chat.py                              # find MoE models on your drives, pick one, chat
  python chat.py --store D:/store/qwen15moe   # skip the search
  python chat.py --list                       # just show what was found

The model is loaded once; then type messages until /exit. Type /help in the chat for commands.
Base (non-chat) models get a plain "User: / Assistant:" transcript instead of a chat template,
because base models don't follow chat templates (they loop on the system prompt).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import string
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import torch

from .predictors import DEFAULT_PREDICTOR
from .qlinear import DEFAULT_RESIDENT_QUANT, check_spec, resident_quant

SKIP_DIRS = {"windows", "program files", "program files (x86)", "programdata", "$recycle.bin",
             "system volume information", "appdata", "node_modules", "site-packages", "__pycache__",
             "venv", "steamapps", "recovery", "perflogs"}
RAW_HEADER = "The following is a conversation between a helpful AI assistant and a user.\n\n"
# Raw mode stops when the model starts a new speaker line, in any of the common transcript styles
RAW_STOPS = ("\nUser:", "\nUSER:", "\nuser:", "\nHuman:", "\nHUMAN:", "\nhuman:",
             "\nAssistant:", "\nASSISTANT:", "\nassistant:")
CHAT_HINT = re.compile(r"chat|instruct|-it\b|_it\b|sft|dpo|rlhf", re.I)
# Models that end their text with one of these were trained to chat
TURN_ENDS = ("<|im_end|>", "<|eot_id|>", "<|end|>")
END_TOKENS = ("<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|end_of_text|>", "</s>", "<|end|>")


# One model folder found on disk
@dataclass
class Found:
    path: Path
    kind: str  # "store" (ready to chat) | "checkpoint" (needs `convert`) | "unsupported"
    model_type: str
    size_gb: float
    experts: str  # e.g. "60 experts, top 4"
    source: str | None = None  # stores: the checkpoint it was converted from, if known
    quant: str | None = None  # stores: "nf4" if the experts are quantized


# ANSI colors, switched off when the output isn't a terminal
class _Colors:
    def __init__(self, enabled: bool):
        self.enabled = enabled
        if enabled and os.name == "nt":
            os.system("")  # makes the Windows console understand ANSI codes

    def _wrap(self, code: str, text: str) -> str:
        return f"\033[{code}m{text}\033[0m" if self.enabled else text

    def dim(self, text: str) -> str:
        return self._wrap("2", text)

    def cyan(self, text: str) -> str:
        return self._wrap("36", text)

    def green(self, text: str) -> str:
        return self._wrap("32", text)

    def yellow(self, text: str) -> str:
        return self._wrap("33", text)

    def bold(self, text: str) -> str:
        return self._wrap("1", text)


# ---- finding models ---------------------------------------------------------------------------

# A JSON file's contents, or {} if it can't be read
def _read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


# Number of experts and how many each token uses, or (None, None) for a dense model
def _expert_info(config: dict) -> tuple[int | None, int | None]:
    for section in (config, config.get("text_config") or {}):
        num_experts = section.get("num_experts") or section.get("num_local_experts") or section.get("n_routed_experts")
        if num_experts:
            return num_experts, section.get("num_experts_per_tok")
    return None, None


# Size of the matching files in a folder, in GB
def _dir_size_gb(folder: Path, pattern: str) -> float:
    total = 0
    for file in folder.glob(pattern):
        try:
            total += file.stat().st_size
        except OSError:
            pass
    return total / 2**30


# Can this checkpoint be offloaded? Reads only config.json and never runs the checkpoint's code.
def _supported(folder: Path) -> bool:
    from transformers import AutoConfig

    from .adapters import get_adapter

    try:
        get_adapter(AutoConfig.from_pretrained(folder, trust_remote_code=False))
        return True
    except Exception:  # unknown architecture, broken config, ...
        return False


# What kind of model a folder holds, or None if it isn't a MoE model
def classify(folder: Path, names: set[str]) -> Found | None:
    if "config.json" not in names:
        return None
    # Store made by `convert`
    if "index.json" in names and "experts.bin" in names:
        config = _read_json(folder / "config.json")
        num_experts, top_k = _expert_info(config)
        size = _dir_size_gb(folder, "experts.bin") + _dir_size_gb(folder, "resident.safetensors")
        source = _read_json(folder / "source.json").get("path") if "source.json" in names else None
        quant = _read_json(folder / "index.json").get("quant")
        return Found(folder, "store", config.get("model_type", "?"), size,
                     f"{num_experts} experts, top {top_k}", source, quant)

    # Checkpoint
    if not any(name.endswith(".safetensors") for name in names):
        return None
    config = _read_json(folder / "config.json")
    num_experts, top_k = _expert_info(config)
    if not num_experts:
        return None
    model_type = config.get("model_type", "?")
    kind = "checkpoint" if _supported(folder) else "unsupported"
    return Found(folder, kind, model_type, _dir_size_gb(folder, "*.safetensors"), f"{num_experts} experts, top {top_k}")


# Look for models in a folder and below. Doesn't look inside models, hidden or system folders.
def _walk(root: Path, depth: int, out: list[Found]) -> None:
    try:
        entries = list(os.scandir(root))
    except OSError:
        return
    found = classify(root, {entry.name for entry in entries})
    if found:
        out.append(found)
        return
    if depth <= 0:
        return
    for entry in entries:
        try:
            is_dir = entry.is_dir(follow_symlinks=False)
        except OSError:
            continue
        if is_dir and not entry.name.startswith((".", "$")) and entry.name.lower() not in SKIP_DIRS:
            _walk(Path(entry.path), depth - 1, out)


# Where to look, and how deep: all drives (or the home folder), the Hugging Face cache and store/
def default_roots() -> list[tuple[Path, int]]:
    roots: list[tuple[Path, int]] = []
    if os.name == "nt":
        roots += [(Path(f"{drive}:/"), 3) for drive in string.ascii_uppercase if os.path.exists(f"{drive}:/")]
    else:
        roots.append((Path.home(), 4))
    hf_home = Path(os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface")
    hub_cache = Path(os.environ.get("HF_HUB_CACHE") or hf_home / "hub")
    roots.append((hub_cache, 4))
    roots.append((Path(__file__).resolve().parents[1] / "store", 1))
    return roots


# The same for every way to write a folder's path
def _key(path) -> str:
    return os.path.normcase(str(Path(path).resolve()))


# Hide checkpoints that already have a store, and remember them as the store's source.
# Stores without a source.json are matched by having the same config.json.
def link_stores(models: list[Found]) -> list[Found]:
    stores = [model for model in models if model.kind == "store"]
    configs = {id(store): (store.path / "config.json").read_bytes() for store in stores}
    keep = []
    for model in models:
        if model.kind == "checkpoint":
            # Stores made from this checkpoint
            config = (model.path / "config.json").read_bytes()
            owners = [store for store in stores if (_key(store.source) == _key(model.path) if store.source
                                                    else configs[id(store)] == config)]
            for owner in owners:
                owner.source = str(model.path)
            if owners:
                continue
        keep.append(model)
    return keep


# Every MoE model below the given folders, stores first
def find_models(roots: list[tuple[Path, int]]) -> list[Found]:
    out: list[Found] = []
    for root, depth in roots:
        if root.is_dir():
            _walk(root, depth, out)

    # The same folder can be reached in two ways
    seen, unique = set(), []
    for model in out:
        key = _key(model.path)
        if key not in seen:
            seen.add(key)
            unique.append(model)

    order = {"store": 0, "checkpoint": 1, "unsupported": 2}
    return sorted(link_stores(unique), key=lambda model: (order[model.kind], str(model.path).lower()))


# A short name for the model table
def display_name(path) -> str:
    parts = Path(path).parts
    for part in parts:
        if part.startswith("models--"):
            return part[len("models--"):].replace("--", "/") + " (HF cache)"
    return str(path)


# ---- picking and preparing a model ----------------------------------------------------------

# Print a numbered table. Unsupported models get no number.
def print_models(models: list[Found], C: _Colors) -> None:
    status = {"store": C.green("ready"), "checkpoint": C.yellow("needs convert"),
              "unsupported": C.dim("unsupported")}
    number = 0
    for model in models:
        if model.kind == "unsupported":
            label = "   "
        else:
            number += 1
            label = f"{number:>2})"
        source = C.dim(f"  from {display_name(model.source)}") if model.source else ""
        model_type = f"{model.model_type} {model.quant}" if model.quant else model.model_type
        print(f"  {label} {display_name(model.path):44s} {model_type:15s} {model.size_gb:5.1f} GB  "
              f"{model.experts:20s} {status[model.kind]}{source}")


# Ask which model to use
def choose_model(models: list[Found], C: _Colors) -> Found | None:
    usable = [model for model in models if model.kind != "unsupported"]
    if not usable:
        print(C.yellow("No supported MoE models found.") + " Most MoE models that transformers "
              "supports work.\nDownload one (e.g. allenai/OLMoE-1B-7B-0924) or pass --store.")
        return None
    print(C.bold("\nMoE models found:"))
    print_models(models, C)
    while True:
        try:
            answer = input(f"\nPick a model [1-{len(usable)}, Enter = 1, q = quit]: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return None
        if answer.lower() in ("q", "quit", "exit"):
            return None
        if not answer:
            return usable[0]
        if answer.isdigit() and 1 <= int(answer) <= len(usable):
            return usable[int(answer) - 1]
        print("Please enter a number from the list.")


# The model's store. A checkpoint is converted first, if there is enough space.
def ensure_store(found: Found, C: _Colors, store_root: Path | None = None,
                 assume_yes: bool = False) -> Path | None:
    if found.kind == "store":
        return found.path
    if store_root is None:
        big_drive = Path("D:/store")
        if os.name == "nt" and Path("D:/").exists():
            store_root = big_drive
        else:
            store_root = Path(__file__).resolve().parents[1] / "store"

    out = store_root / found.path.name.lower()
    if (out / "index.json").exists() and (out / "experts.bin").exists():
        print(f"Using existing store {out}")
        return out

    needed_gb = found.size_gb * 1.05
    store_root.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(store_root).free / 2**30
    if free_gb < needed_gb:
        print(C.yellow(f"Not enough space on {store_root.anchor}: "
                       f"need ~{needed_gb:.0f} GB, {free_gb:.0f} GB free."))
        return None
    if not assume_yes:
        answer = input(f"{found.path.name} must be converted once (~{needed_gb:.0f} GB) to {out}. "
                       "Convert now? [Y/n] ")
        if answer.strip().lower() not in ("", "y", "yes"):
            return None
    from .convert import convert

    print(f"converting {found.path} -> {out}")
    convert(str(found.path), out)
    return out


# RAM for this store's experts, from what is free (see model.auto_host_gb)
def auto_host_gb(store: Path) -> float | None:
    from .model import auto_host_gb as _auto_host_gb

    return _auto_host_gb((store / "experts.bin").stat().st_size / 2**30)


# Chat mode needs a chat template, and a name or an end token that shows it is a chat model. Base
# models often have a template too, but don't follow it.
def guess_mode(names: list[str], tokenizer) -> str:
    hinted = any(CHAT_HINT.search(display_name(name)) for name in names if name)
    hinted = hinted or getattr(tokenizer, "eos_token", None) in TURN_ENDS
    return "chat" if tokenizer.chat_template and hinted else "raw"


# ---- the chat itself --------------------------------------------------------------------------

# Prints a reply while it is generated, and stops at stop strings
class _Stream:
    def __init__(self, tokenizer, emit, stop_ids: set[int], stop_strings: tuple[str, ...]):
        self.tokenizer, self.emit = tokenizer, emit
        self.stop_ids, self.stop_strings = stop_ids, stop_strings
        self.ids: list[int] = []
        self.text = ""
        self.printed = 0
        self.stopped = False

    # Add a token. Returns True when the reply is finished.
    def push(self, token: int) -> bool:
        if token in self.stop_ids:
            self.stopped = True
            self.flush()
            return True

        # Decode everything again, so characters made of several tokens come out right
        self.ids.append(token)
        text = self.tokenizer.decode(self.ids, skip_special_tokens=True,
                                     clean_up_tokenization_spaces=False).lstrip()

        # Cut at the first stop string
        cuts = [text.find(stop) for stop in self.stop_strings if stop in text]
        if cuts:
            text = text[: min(cuts)]
            self.stopped = True
        self.text = text

        safe_end = len(text)
        if not self.stopped:
            # Hold back an end that could be the start of a stop string
            held_back = max((length for stop in self.stop_strings for length in range(1, len(stop))
                             if text.endswith(stop[:length])), default=0)
            safe_end -= held_back

            # Half of a character that is split over two tokens
            while safe_end > self.printed and text[safe_end - 1] == "\ufffd":
                safe_end -= 1
        self._emit_to(safe_end)
        return self.stopped

    # Print what is still held back
    def flush(self) -> None:
        self._emit_to(len(self.text))

    # Print up to `end`. Spaces at the end wait for more text, so replies never end with blank lines.
    def _emit_to(self, end: int) -> None:
        end = min(end, len(self.text.rstrip()))
        if end > self.printed:
            self.emit(self.text[self.printed:end])
            self.printed = end


# Every token that ends a reply
def stop_token_ids(engine) -> set[int]:
    tokenizer = engine.tokenizer
    ids: set[int] = set()
    sources = [getattr(engine.config, "eos_token_id", None), tokenizer.eos_token_id]
    generation_config = _read_json(Path(tokenizer.name_or_path) / "generation_config.json")
    sources.append(generation_config.get("eos_token_id"))
    for source in sources:
        ids.update(source if isinstance(source, list) else [source] if source is not None else [])
    vocab = tokenizer.get_vocab()
    ids.update(vocab[token] for token in END_TOKENS if token in vocab)
    return ids


# A conversation as token ids: with the chat template, or as a plain transcript for base models
def prompt_ids(tokenizer, messages: list[dict], mode: str) -> list[int]:
    if mode == "chat":
        return tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_dict=False)
    names = {"user": "User: ", "assistant": "Assistant: "}
    text = RAW_HEADER + "".join(names.get(message["role"], "") + message["content"].strip() + "\n"
                                for message in messages) + "Assistant:"
    return tokenizer(text).input_ids


# A reply as it comes in, with the thinking apart from the answer.
# emit(kind, text) gets each new piece, kind being "reasoning_content" or "content".
class ReplyParts:
    def __init__(self, tokenizer, prompt: list[int], emit, stop_ids: set[int], stop_strings: tuple[str, ...],
                 split: bool = True):
        vocab = tokenizer.get_vocab() if split else {}
        self.think_start, self.think_end = vocab.get("<think>"), vocab.get("</think>")
        self.first = True
        # The prompt can end inside the thinking already
        self.in_thinking = self.think_end is not None and prompt[-1] == self.think_start
        self._thinking = _Stream(tokenizer, lambda text: emit("reasoning_content", text), stop_ids, ())
        self._answer = _Stream(tokenizer, lambda text: emit("content", text), stop_ids, stop_strings)

    # Add a token. Returns True when the reply is finished.
    def push(self, token: int) -> bool:
        first, self.first = self.first, False
        if first and token == self.think_start:
            self.in_thinking = True
            return False
        if self.in_thinking and token == self.think_end:
            self._thinking.flush()
            self.in_thinking = False
            return False
        return (self._thinking if self.in_thinking else self._answer).push(token)

    def flush(self) -> None:
        self._thinking.flush()
        self._answer.flush()

    # Ended by itself, not by a limit
    @property
    def stopped(self) -> bool:
        return self._thinking.stopped or self._answer.stopped

    @property
    def thinking(self) -> str:
        return self._thinking.text.strip()

    @property
    def content(self) -> str:
        return self._answer.text.strip()


# A conversation with one loaded Engine
class ChatSession:
    def __init__(self, engine, mode: str = "raw", max_new_tokens: int = 512,
                 temperature: float = 0.7, system: str | None = None, reuse: bool = True):
        self.engine = engine
        self.tokenizer = engine.tokenizer
        self.mode = mode
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.system = system
        self.reuse = reuse  # keep the KV cache between messages, so only new text is read
        self.history: list[dict] = []
        self.interrupted = False
        self.last_stats: dict = {}
        self.stop_ids = stop_token_ids(engine)
        self.max_context = getattr(engine.config, "max_position_embeddings", None) or 4096

    # The conversation as token ids. Forgets the oldest turns when it gets too long.
    def build_ids(self) -> torch.Tensor:
        while True:
            system = [{"role": "system", "content": self.system}] if self.system and self.mode == "chat" else []
            ids = prompt_ids(self.tokenizer, system + self.history, self.mode)
            if len(ids) + self.max_new_tokens <= self.max_context or len(self.history) <= 1:
                return torch.tensor([ids], device=self.engine.device)
            self.history = self.history[2:]  # one question and its answer

    # Send a message and stream the reply. Ctrl+C stops it early and keeps what was written.
    def send(self, text: str, emit) -> str:
        self.history.append({"role": "user", "content": text})
        ids = self.build_ids()
        stream = _Stream(self.tokenizer, emit, self.stop_ids, RAW_STOPS if self.mode == "raw" else ())
        metrics = self.engine.metrics
        before = (metrics.tokens, metrics.decode_s, metrics.prefill_s, metrics.device_hits, metrics.lookups)
        self.interrupted = False

        def on_token(token):
            return stream.push(token) or self.interrupted

        def on_sigint(*_):
            self.interrupted = True

        try:
            old_handler = signal.signal(signal.SIGINT, on_sigint)
        except ValueError:  # not in the main thread
            old_handler = None
        try:
            self.engine.generate_ids(ids, self.max_new_tokens, self.temperature,
                                     stop_at_eos=False, on_token=on_token, user_text=text, reuse=self.reuse)
        finally:
            if old_handler is not None:
                signal.signal(signal.SIGINT, old_handler)
        stream.flush()
        reply = stream.text.strip()
        self.history.append(self._reply_message(ids[0].tolist(), stream.ids, reply))
        tokens, decode_s, prefill_s, hits, lookups = (after - start for after, start in zip(
            (metrics.tokens, metrics.decode_s, metrics.prefill_s, metrics.device_hits, metrics.lookups), before))
        self.last_stats = {"tokens": tokens, "tok_s": tokens / decode_s if decode_s else 0.0, "prefill_s": prefill_s,
                           "prompt_tokens": ids.shape[1],
                           "reused_tokens": self.engine.reused_tokens, "hit_rate": hits / lookups if lookups else 0.0}
        return reply

    # The reply as the chat template wants it: thinking and answer apart. Joined, the model would
    # read its old thinking as part of the answer.
    def _reply_message(self, prompt: list[int], tokens: list[int], reply: str) -> dict:
        message = {"role": "assistant", "content": reply}
        vocab = self.tokenizer.get_vocab()
        start, end = vocab.get("<think>"), vocab.get("</think>")
        if self.mode != "chat" or end is None:
            return message

        if tokens and tokens[0] == start:
            tokens = tokens[1:]
        elif prompt[-1] != start and end not in tokens:
            return message  # no thinking in this reply
        # Stopped while still thinking: there is no answer yet
        cut = tokens.index(end) if end in tokens else len(tokens)
        thinking, answer = (self.tokenizer.decode(part, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                            for part in (tokens[:cut], tokens[cut + 1 :]))
        return {"role": "assistant", "reasoning_content": thinking.strip(), "content": answer.strip()}

    # Start a new conversation. The model stays loaded.
    def clear(self) -> None:
        self.history.clear()
        self.engine.reset_session()


HELP = """commands:
  /help            show this
  /exit, /quit     leave (Ctrl+D / Ctrl+Z+Enter also works)
  /clear           start a new conversation
  /stats           cache and prefetch statistics so far
  /mode chat|raw   chat template, or plain User/Assistant transcript (for base models)
  /temp X          sampling temperature (0 = greedy)
  /max N           max tokens per reply
  /system TEXT     system prompt (chat mode); /system alone clears it
Ctrl+C stops a reply early. End a line with \\ to continue typing on the next line."""


# Read a message. A line ending in \ continues on the next one.
def read_message(prompt: str) -> str:
    lines = []
    line = input(prompt)
    while line.endswith("\\"):
        lines.append(line[:-1])
        line = input("... ")
    lines.append(line)
    return "\n".join(lines)


# Run a slash command. Returns False to quit.
def handle_command(command: str, session: ChatSession, C: _Colors) -> bool:
    name, _, arg = command.strip().partition(" ")
    name, arg = name.lower(), arg.strip()
    if name in ("/exit", "/quit", "/q"):
        return False
    if name == "/help":
        print(HELP)
    elif name == "/clear":
        session.clear()
        print(C.dim("(new conversation)"))
    elif name == "/stats":
        print(json.dumps(session.engine.metrics.summary(), indent=2))
    elif name == "/mode" and arg in ("chat", "raw"):
        if arg == "chat" and not session.tokenizer.chat_template:
            print(C.yellow("this tokenizer has no chat template"))
        else:
            session.mode = arg
            print(C.dim(f"(mode: {arg})"))
    elif name == "/temp":
        try:
            session.temperature = max(0.0, float(arg))
            print(C.dim(f"(temperature: {session.temperature})"))
        except ValueError:
            print("usage: /temp 0.7")
    elif name == "/max":
        if arg.isdigit() and int(arg) > 0:
            session.max_new_tokens = int(arg)
            print(C.dim(f"(max tokens per reply: {arg})"))
        else:
            print("usage: /max 512")
    elif name == "/system":
        session.system = arg or None
        print(C.dim("(system prompt " + ("set" if arg else "cleared") + ")"))
    else:
        print(f"unknown command {command!r}; /help lists commands")
    return True


# Read a message, stream the reply, repeat
def repl(session: ChatSession, C: _Colors) -> None:
    while True:
        try:
            text = read_message("\n" + C.cyan("you > "))
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not text.strip():
            continue
        if text.startswith("/"):
            if not handle_command(text, session, C):
                return
            continue
        print(C.green("moe > "), end="", flush=True)
        session.send(text, lambda piece: print(piece, end="", flush=True))
        stats = session.last_stats
        note = C.yellow("  [interrupted]") if session.interrupted else ""
        print(note + "\n" + C.dim(
            f"[{stats['tokens']} tok | {stats['tok_s']:.1f} tok/s | prompt {stats['prompt_tokens']} tok, "
            f"{stats['prompt_tokens'] - stats['reused_tokens']} new, "
            f"in {stats['prefill_s']:.1f}s | expert hit rate {stats['hit_rate']:.0%}]"))


# Find the model to use and its store, or None if there is nothing to do
def select_model(args, C: _Colors) -> tuple[Found, Path] | None:
    if args.store:
        path = Path(args.store)
        found = classify(path, {entry.name for entry in os.scandir(path)}) if path.is_dir() else None
        if found is None or found.kind == "unsupported":
            sys.exit(f"{path} is not a supported MoE store or checkpoint")
        if found.kind == "store" and not found.source:  # its original name helps to guess the mode
            match = [model for model in find_models(default_roots()) if _key(model.path) == _key(path)]
            found.source = match[0].source if match else None
    else:
        roots = [(Path(root), args.depth) for root in args.root] if args.root else default_roots()
        print(C.dim("searching " + ", ".join(str(root) for root, _ in roots if root.exists()) + " ..."))
        start_time = time.perf_counter()
        models = find_models(roots)
        print(C.dim(f"(searched in {time.perf_counter() - start_time:.1f}s)"))
        if args.list:
            print_models(models, C) if models else print("no MoE models found")
            return None
        found = choose_model(models, C)
        if found is None:
            return None
    store = ensure_store(found, C, assume_yes=args.yes)
    return (found, store) if store is not None else None


# Pick a model, load it, chat
def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="chat", description="Chat with an offloaded MoE model in the terminal.")
    parser.add_argument("--store", help="store or checkpoint directory (skips the drive search)")
    parser.add_argument("--root", action="append", help="search only here (repeatable); default: all drives")
    parser.add_argument("--depth", type=int, default=3, help="folder levels to search below each --root")
    parser.add_argument("--list", action="store_true", help="list MoE models found and exit")
    parser.add_argument("--predictor", default=DEFAULT_PREDICTOR)
    parser.add_argument("--gpu-gb", type=float, help="VRAM for experts (default: from free VRAM)")
    parser.add_argument("--host-gb", type=float, help="RAM for experts (default: from free RAM)")
    parser.add_argument("--kv-gpu-gb", type=float,
                        help="VRAM for the KV cache; layers beyond it are streamed from RAM (default: no limit)")
    parser.add_argument("--resident-quant", type=check_spec, default=DEFAULT_RESIDENT_QUANT,
                        help="non-expert weights: attention / shared experts int8 (default, no measurable "
                             "quality loss) or nf4 (3x the KL), lm_head int8, embedding in RAM; none = bf16")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--mode", choices=["auto", "chat", "raw"], default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--system", help="system prompt (chat mode)")
    parser.add_argument("-y", "--yes", action="store_true", help="convert without asking")
    args = parser.parse_args(argv)
    C = _Colors(sys.stdout.isatty())

    # Find the model
    picked = select_model(args, C)
    if picked is None:
        return
    found, store = picked

    from .device import describe
    from .generate import Engine

    # Load it
    host_gb = args.host_gb if args.host_gb is not None else auto_host_gb(store)
    print(C.dim(f"loading {store} ..."))
    start_time = time.perf_counter()
    engine = Engine(store, device=args.device, predictor=args.predictor,
                    gpu_expert_gb=args.gpu_gb, host_expert_gb=host_gb, kv_gpu_gb=args.kv_gpu_gb,
                    resident_quant=resident_quant(args.resident_quant))

    cache = engine.cache
    names = [store.name, found.source or "", str(found.path)]
    mode = guess_mode(names, engine.tokenizer) if args.mode == "auto" else args.mode
    expert_gb = cache.layout.payload_bytes / 2**30
    print(f"{C.bold(store.name)} on {describe(engine.device)} - loaded in {time.perf_counter() - start_time:.0f}s\n"
          + C.dim(f"experts: {cache.device_slots * expert_gb:.1f} GB in VRAM, "
                  f"{cache.host_slots * expert_gb:.1f} GB in RAM, "
                  f"rest streamed from disk | predictor {args.predictor} | mode {mode}"
                  + (" (base model: plain transcript; /mode chat to switch)" if mode == "raw" else "")))

    print(C.dim("type /help for commands, /exit to quit"))
    session = ChatSession(engine, mode, args.max_new_tokens, args.temperature, args.system)
    try:
        repl(session, C)
    finally:
        engine.close()


if __name__ == "__main__":
    main()
