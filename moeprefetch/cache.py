"""Two-tier expert cache: disk -> host RAM -> device.

Threading model: all bookkeeping happens on the main (inference) thread.
Worker threads only do one thing: read an expert record from disk into a
host slot that the main thread has already reserved for it. Host->device
copies are queued from the main thread on a dedicated copy stream (CUDA),
so they overlap with compute; on MPS/CPU they're plain ordered copies.

Slot reuse is guarded by events:
  * a device slot isn't overwritten until compute has finished using it
  * a host slot isn't overwritten until its last host->device copy finished

Eviction is prefetch-aware. Every device-resident expert carries the layer
visit it is next expected at ("wanted"): the next visit after it was used,
or the visit it was predicted for. Once that visit has started and the
router didn't pick it, it's stale. Speculative prefetches may only take free
or stale slots, so a wrong guess can never push out an expert that was just
used or that is predicted for an upcoming layer. Demand loads take the
oldest stale expert, falling back to plain LRU.
"""

from __future__ import annotations

import time
from collections import OrderedDict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

import torch

from .device import Streams
from .metrics import Metrics
from .store import ExpertStore, aligned_empty, split_record

Key = tuple[int, int]  # (layer, expert)


def slots_for_budget(gb: float, store: ExpertStore) -> int:
    return int(gb * 2**30 // store.layout.payload_bytes)


class ExpertCache:
    def __init__(
        self,
        store: ExpertStore,
        device: torch.device,
        device_slots: int,
        host_slots: int = 0,
        workers: int = 4,
        max_inflight: int | None = None,
        metrics: Metrics | None = None,
    ):
        layout = store.layout
        if device_slots < 2:
            raise ValueError(f"device budget holds {device_slots} experts; need at least 2")
        self.store = store
        self.layout = layout
        self.device = device
        self.streams = Streams(device)
        self.metrics = metrics or Metrics()
        self.max_inflight = max_inflight or workers * 4

        # Host tier doubles as the staging area for disk reads, so it always
        # has room for the reads that can be in flight at once.
        host_slots = max(host_slots, self.max_inflight + workers)
        self.dev_buf = torch.empty((device_slots, layout.numel), dtype=layout.torch_dtype, device=device)
        # Record-sized, aligned rows: lets unbuffered reads land directly in the slot.
        self.host_buf = aligned_empty(host_slots, layout.record_bytes, pin=self.streams.pin())
        self.device_slots, self.host_slots = device_slots, host_slots

        self.dev_lru: OrderedDict[Key, int] = OrderedDict()
        self.dev_free = list(range(device_slots))
        self.dev_ready = [None] * device_slots  # copy-finished events
        self.dev_used = [None] * device_slots  # compute-finished events
        self.host_lru: OrderedDict[Key, int] = OrderedDict()
        self.host_free = list(range(host_slots))
        self.host_copied = [None] * host_slots  # last copy-out events

        self.inflight: dict[Key, tuple[int, object]] = {}
        self.want_device: set[Key] = set()
        self.pinned: set[Key] = set()  # in use by compute right now
        self.protected: set[Key] = set()  # needed by the current layer; prefetches won't evict
        self.prefetched: set[Key] = set()  # prefetched and not yet used
        self.urgent: set[Key] = set()  # reads in flight for the current layer
        # installed for the current layer before get(): key -> "host_hits" | "misses" (what get() counts)
        self.urgent_installed: dict[Key, str] = {}
        self.visits: dict[int, int] = {l: 0 for l in layout.moe_layers}  # times each layer has run
        self.wanted: dict[Key, int] = {}  # layer visit each resident expert is next expected at
        self.pool = ThreadPoolExecutor(workers, thread_name_prefix="expert-io")

    # ---- public API -------------------------------------------------------

    def on_device(self, key: Key) -> bool:
        return key in self.dev_lru

    def prefetch(self, keys, urgent: bool = False) -> None:
        """Start bringing keys onto the device, in priority order. Never blocks.

        urgent: keys the current layer needs right now. They may evict any
        unprotected expert and aren't counted as (speculative) prefetches."""
        self._poll()
        for key in keys:
            if not urgent:
                self.wanted[key] = max(self.wanted.get(key, 0), self.visits[key[0]] + 1)
            if key in self.dev_lru:
                self.dev_lru.move_to_end(key)
            elif key in self.inflight:
                self.want_device.add(key)
            elif key in self.host_lru:
                if self._install(key, demand=urgent):
                    if urgent:
                        self.urgent_installed[key] = "host_hits"
                    else:
                        self._note_prefetch(key)
            elif (urgent or len(self.inflight) < self.max_inflight) and self._start_read(key):
                self.want_device.add(key)
                if urgent:
                    self.urgent.add(key)
                else:
                    self._note_prefetch(key)

    def begin_layer(self, layer: int, keys) -> None:
        """The router has picked `keys` for this visit of `layer`: protect them from eviction."""
        self.visits[layer] += 1
        self.protected = set(keys)

    def get(self, key: Key) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (gate_up, down) device views for key, loading it if needed.

        The expert stays pinned until release(key)."""
        self._poll()
        m = self.metrics
        t0 = time.perf_counter()
        if key in self.urgent_installed and key in self.dev_lru:
            kind = self.urgent_installed.pop(key)
            setattr(m, kind, getattr(m, kind) + 1)
        elif key in self.dev_lru:
            m.device_hits += 1
        else:
            if key in self.inflight:
                if key in self.prefetched:
                    m.late_prefetch += 1
                else:
                    m.misses += 1  # read started by this layer's urgent prefetch
                self.inflight[key][1].result()
                self._finish_read(key, demand=True)
            elif key in self.host_lru:
                m.host_hits += 1
                self._install(key, demand=True)
            else:
                m.misses += 1
                while not self._start_read(key):
                    wait([f for _, f in self.inflight.values()], return_when=FIRST_COMPLETED)
                    self._poll()
                self.inflight[key][1].result()
                self._finish_read(key, demand=True)
            m.stall_s += time.perf_counter() - t0
        if key in self.prefetched:
            self.prefetched.discard(key)
            m.prefetch_used += 1
        slot = self.dev_lru[key]
        self.dev_lru.move_to_end(key)
        self.wanted[key] = self.visits[key[0]] + 1  # likely reused at this layer's next visit
        self.pinned.add(key)
        self.streams.compute_waits_for(self.dev_ready[slot])
        return split_record(self.dev_buf[slot], self.layout)

    def release(self, key: Key) -> None:
        slot = self.dev_lru.get(key)
        if slot is not None:
            self.dev_used[slot] = self.streams.record_on_compute()
        self.pinned.discard(key)

    def unprotect(self) -> None:
        self.protected = set()

    def drain(self) -> None:
        """Wait for every in-flight read (used between benchmark runs)."""
        for key in list(self.inflight):
            self.inflight[key][1].result()
        self._poll()

    def clear(self) -> None:
        """Forget all cached experts (keeps buffers allocated)."""
        self.drain()
        self.streams.synchronize()
        self.dev_lru.clear()
        self.dev_free = list(range(self.device_slots))
        self.dev_ready = [None] * self.device_slots
        self.dev_used = [None] * self.device_slots
        self.host_lru.clear()
        self.host_free = list(range(self.host_slots))
        self.host_copied = [None] * self.host_slots
        self.want_device.clear()
        self.pinned.clear()
        self.protected.clear()
        self.prefetched.clear()
        self.urgent.clear()
        self.urgent_installed.clear()
        self.visits = dict.fromkeys(self.visits, 0)
        self.wanted.clear()

    def close(self) -> None:
        self.pool.shutdown(wait=True)
        self.store.close()

    # ---- internals ----------------------------------------------------------

    def _note_prefetch(self, key: Key) -> None:
        self.prefetched.add(key)
        self.metrics.prefetch_issued += 1

    def _read_job(self, key: Key, slot: int, copied_event) -> int:
        if copied_event is not None:
            copied_event.synchronize()
        return self.store.read_into(key[0], key[1], self.host_buf[slot])

    def _start_read(self, key: Key) -> bool:
        slot = self._host_alloc()
        if slot is None:
            return False
        ev, self.host_copied[slot] = self.host_copied[slot], None
        self.inflight[key] = (slot, self.pool.submit(self._read_job, key, slot, ev))
        return True

    def _poll(self) -> None:
        for key in [k for k, (_, f) in self.inflight.items() if f.done()]:
            self._finish_read(key, demand=False)

    def _finish_read(self, key: Key, demand: bool) -> None:
        slot, fut = self.inflight.pop(key)
        self.metrics.bytes_read += fut.result()
        self.metrics.disk_reads += 1
        self.host_lru[key] = slot
        urgent = key in self.urgent
        self.urgent.discard(key)
        self.urgent_installed.pop(key, None)
        if demand or key in self.want_device:
            self.want_device.discard(key)
            if self._install(key, demand=demand or urgent) and urgent and not demand:
                self.urgent_installed[key] = "misses"

    def _host_alloc(self) -> int | None:
        if self.host_free:
            return self.host_free.pop()
        if not self.host_lru:
            return None
        _, slot = self.host_lru.popitem(last=False)
        return slot

    def _stale(self, key: Key) -> bool:
        return self.wanted.get(key, 0) <= self.visits[key[0]]

    def _dev_alloc(self, demand: bool) -> int | None:
        """Free a device slot. Prefetches only take stale experts; demand falls back to LRU."""
        if self.dev_free:
            return self.dev_free.pop()
        victim = fresh = last_resort = None
        for k in self.dev_lru:
            if k in self.pinned:
                continue
            if k in self.protected:
                if last_resort is None:
                    last_resort = k  # tiny budgets only
                continue
            if self._stale(k):
                victim = k
                break
            if fresh is None:
                fresh = k
        if victim is None and demand:
            victim = fresh or last_resort
        if victim is None:
            if demand:
                raise RuntimeError("device expert budget too small: every slot is in use")
            return None
        slot = self.dev_lru.pop(victim)
        self.wanted.pop(victim, None)
        self.urgent_installed.pop(victim, None)
        if victim in self.prefetched:
            self.prefetched.discard(victim)
            self.metrics.prefetch_wasted += 1
        return slot

    def _install(self, key: Key, demand: bool) -> bool:
        hslot = self.host_lru[key]
        self.host_lru.move_to_end(key)
        dslot = self._dev_alloc(demand)
        if dslot is None:
            return False
        src = self.host_buf[hslot, : self.layout.payload_bytes].view(self.layout.torch_dtype)
        with self.streams.copy_context():
            self.streams.copy_waits_for(self.dev_used[dslot])
            self.dev_buf[dslot].copy_(src, non_blocking=self.streams.cuda)
            ev = self.streams.record_on_copy()
        self.dev_ready[dslot] = ev
        self.dev_used[dslot] = None
        self.host_copied[hslot] = ev
        self.dev_lru[key] = dslot
        return True
