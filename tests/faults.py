"""Helpers that make things go wrong on purpose: slow disks, slow copies, full VRAM, Ctrl+C."""

import gc
import random
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import torch

PACKAGE = str(Path(__file__).resolve().parents[1] / "moeprefetch")


# Every slot is either free or holds exactly one expert, and nothing is left in use
def check_cache(cache):
    cache.drain()
    assert not cache.inflight and not cache.pinned
    assert sorted(cache.dev_free + list(cache.dev_lru.values())) == list(range(cache.device_slots))
    assert sorted(cache.host_free + list(cache.host_lru.values())) == list(range(cache.host_slots))
    if cache.table is not None:
        check_table(cache)


# Every table entry points at the expert's VRAM slot, or at its RAM row
def check_table(cache):
    cache.streams.synchronize()
    want = torch.zeros(cache.table.shape, dtype=torch.int64)
    for key, slot in cache.host_lru.items():
        want[key] = cache.host_buf[slot].data_ptr()
    for key, slot in cache.dev_lru.items():
        want[key] = cache.dev_buf[slot].data_ptr()
    assert torch.equal(cache.table.cpu(), want)


# Reads take a random time, and some fail
def slow_reads(cache, seed, max_ms=3.0, fail=0.0):
    rng, lock, original = random.Random(seed), threading.Lock(), cache.store.read_into
    failed = []

    def read_into(layer, expert, out):
        with lock:
            delay, broken = rng.random() * max_ms / 1000, rng.random() < fail
        time.sleep(delay)
        if broken:
            out.fill_(255)  # a failed read may leave garbage behind
            failed.append((layer, expert))
            raise OSError(f"injected read error for expert ({layer}, {expert})")
        return original(layer, expert, out)

    cache.store.read_into = read_into
    return failed


# Copies to VRAM start late, so anything that doesn't wait for them reads old data
def slow_copies(cache, seed, chance=0.5):
    rng, streams = random.Random(seed), cache.streams
    original = streams.copy_context
    busy = torch.rand(1536, 1536, device=cache.device)

    @contextmanager
    def copy_context():
        with original():
            if rng.random() < chance:
                for _ in range(4):
                    busy @ busy
            yield

    streams.copy_context = copy_context


# PyTorch may not take any more VRAM than it already has
@contextmanager
def no_more_vram(extra_mb=0):
    limit_vram(extra_mb)
    try:
        yield
    finally:
        torch.cuda.set_per_process_memory_fraction(1.0)


def limit_vram(extra_mb=0):
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    total = torch.cuda.get_device_properties(0).total_memory
    allowed = torch.cuda.memory_reserved() + extra_mb * 2**20
    torch.cuda.set_per_process_memory_fraction(allowed / total)


# Raise KeyboardInterrupt at the n-th executed line of the given package files.
# Returns whether that line was reached.
@contextmanager
def interrupt_at(line_number, files=("cache.py", "moe_block.py", "decode_step.py", "kv.py")):
    names = {str(Path(PACKAGE) / f).lower() for f in files}
    state = {"lines": 0, "hit": False}

    def on_line(frame, event, arg):
        if event == "line" and not state["hit"]:
            state["lines"] += 1
            if state["lines"] == line_number:
                state["hit"] = True
                state["where"] = f"{Path(frame.f_code.co_filename).name}:{frame.f_lineno}"
                raise KeyboardInterrupt
        return on_line

    def on_call(frame, event, arg):
        if not state["hit"] and frame.f_code.co_filename.lower() in names:
            return on_line

    previous = sys.gettrace()
    sys.settrace(on_call)
    try:
        yield state
    finally:
        sys.settrace(previous)
