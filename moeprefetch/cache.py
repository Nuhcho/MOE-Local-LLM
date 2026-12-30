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

Finding the oldest stale expert doesn't scan: an expert can only turn stale when its layer's
visit counter moves (begin_layer), so it's pushed onto a heap of stale experts right then,
keyed by its last-use stamp (the order of dev_lru). Entries are checked when popped and
dropped if outdated (used again, moved in the LRU, or evicted).
"""

from __future__ import annotations

import heapq
import time
from collections import OrderedDict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

import torch

from .device import Streams
from .metrics import Metrics
from .quant import Dequantizer
from .store import ExpertStore, aligned_empty, split_record

Key = tuple[int, int]  # (layer, expert)

STAGING_BYTES = 128 * 2**20  # VRAM that experts pass through while reading a prompt (stream_layer)


# How many experts fit in a memory budget
def slots_for_budget(gb: float, store: ExpertStore) -> int:
    return int(gb * 2**30 // store.layout.payload_bytes)  # GB to bytes


# Experts in fixed VRAM slots and fixed RAM slots, on top of the store on disk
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

        # Tier sizes. The RAM tier is also where disk reads land, so keep room for all reads in flight
        host_slots = max(host_slots, self.max_inflight + workers)

        # Buffers
        self.dev_buf = torch.empty((device_slots, layout.slot_numel), dtype=layout.slot_dtype, device=device)
        # Quantized experts stay packed in VRAM and are unpacked into one scratch buffer by get()
        self.dequant = Dequantizer(layout.numel, layout.group_size, device) if layout.quant else None
        self.scratch = (torch.empty(layout.numel, dtype=layout.torch_dtype, device=device)
                        if layout.quant else None)
        # Aligned rows, so unbuffered reads can go straight into a slot
        self.host_buf = aligned_empty(host_slots, layout.record_bytes, pin=self.streams.pin())
        self.device_slots, self.host_slots = device_slots, host_slots
        self.workers = workers

        # VRAM slots
        self.dev_lru: OrderedDict[Key, int] = OrderedDict()
        self.dev_free = list(range(device_slots))
        self.dev_ready = [None] * device_slots  # copy-finished events
        self.dev_used = [None] * device_slots  # compute-finished events

        # RAM slots
        self.host_lru: OrderedDict[Key, int] = OrderedDict()
        self.host_free = list(range(host_slots))
        self.host_copied = [None] * host_slots  # events of the last copy to VRAM

        # Reads and prefetches
        self.inflight: dict[Key, tuple[int, object]] = {}  # reads running: RAM slot and future
        self.want_device: set[Key] = set()  # reads that go on to VRAM once they land
        self.pinned: set[Key] = set()  # in use by compute right now
        self.protected: set[Key] = set()  # needed by the current layer; prefetches won't evict
        self.prefetched: set[Key] = set()  # prefetched and not used yet
        self.host_prefetched: set[Key] = set()  # guesses read into RAM only, not in VRAM yet
        self.urgent: set[Key] = set()  # reads in flight for the current layer
        # Installed for the current layer before get(): what get() counts ("host_hits" or "misses")
        self.urgent_installed: dict[Key, str] = {}

        # Eviction: which experts are stale
        self.visits: dict[int, int] = {layer: 0 for layer in layout.moe_layers}  # times each layer has run
        self.wanted: dict[Key, int] = {}  # layer visit each resident expert is next expected at
        self._tick = 0  # last-use clock, rises in dev_lru order
        self._stamp: dict[Key, int] = {}  # clock value of each expert's last use
        self._stale_heap: list[tuple[int, Key]] = []  # (stamp, key) of stale experts, oldest first
        self._waiting: dict[tuple[int, int], set[Key]] = {}  # (layer, visit) -> keys wanted then

        # Sync-free decode (enable_table): GPU address of each expert's record, its VRAM slot or
        # else its pinned RAM row. None = off.
        self.table: torch.Tensor | None = None
        self.host_table: torch.Tensor | None = None  # same, but always the RAM row
        # Copy an expert the GPU read from RAM into VRAM, hoping it's reused (costs a second copy)
        self.promote_on_use = False

        # Staging area for prompts, made at first use: two halves, and when compute was done with each
        self.staging: torch.Tensor | None = None
        self.staging_used = [None, None]

        self.pool = ThreadPoolExecutor(workers, thread_name_prefix="expert-io")

    # ---- public API -------------------------------------------------------

    # Is the expert in VRAM? Changes nothing.
    def on_device(self, key: Key) -> bool:
        return key in self.dev_lru

    # Start bringing experts into VRAM, most important first. Never blocks.
    # Guesses only take free or stale slots and a limited number of reads. Urgent keys (the current
    # layer's own) may evict anything unprotected and don't count as prefetches.
    def prefetch(self, keys, urgent: bool = False, host_only: bool = False) -> None:
        self._poll()

        # Only from disk to RAM
        if host_only:
            for key in keys:
                if key in self.host_lru:
                    self.host_lru.move_to_end(key)
                elif (key not in self.dev_lru and key not in self.inflight
                      and len(self.inflight) < self.max_inflight and self._start_read(key)):
                    self.host_prefetched.add(key)
                    self.metrics.host_prefetch += 1
            return
        for key in keys:
            # Expected at the layer's next visit, so keep it until then
            if not urgent:
                self._want(key, max(self.wanted.get(key, 0), self.visits[key[0]] + 1))
            if key in self.dev_lru:
                self.dev_lru.move_to_end(key)
                self._touch(key)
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

    # The router picked `keys` for this layer: protect them, and move the layer's visit counter on
    def begin_layer(self, layer: int, keys) -> None:
        visit = self.visits[layer] = self.visits[layer] + 1
        # Experts kept for this visit turn stale. The router's picks among them are protected below
        # and get fresh again in get().
        for key in self._waiting.pop((layer, visit), ()):
            if key in self.dev_lru and self.wanted.get(key) == visit:
                self._push_stale(key)
        self.protected = set(keys)

    # An expert's weights in VRAM, loaded first if needed (blocking). Stays pinned until release().
    # Quantized experts are unpacked into the one scratch buffer on the compute stream, so the next
    # get() can't overwrite it before the previous expert's math has read it.
    def get(self, key: Key) -> tuple[torch.Tensor, torch.Tensor]:
        slot = self._acquire(key)
        if self.dequant is not None:
            return split_record(self.dequant.dequantize_into(self.dev_buf[slot], self.scratch), self.layout)
        return split_record(self.dev_buf[slot], self.layout)

    # Go through a layer's experts in batches, without touching the VRAM tier: those in VRAM first, then
    # the others, copied from RAM into a small staging area. Yields lists of (expert, address).
    # One half of the staging area fills while the other is being read.
    def stream_layer(self, layer: int, experts: list[int]):
        dev_base, dev_stride = self.dev_buf.data_ptr(), self.dev_buf.stride(0) * self.dev_buf.element_size()
        resident, missing = [], []
        for expert in experts:
            slot = self.dev_lru.get((layer, expert))
            if slot is None:
                missing.append(expert)
            else:
                self.streams.compute_waits_for(self.dev_ready[slot])
                resident.append((expert, dev_base + slot * dev_stride))
        self.metrics.device_hits += len(resident)
        self.metrics.host_hits += len(missing)

        payload = self.layout.payload_bytes
        if missing and self.staging is None:
            half = max(1, min(32, STAGING_BYTES // (2 * payload)))
            stride = (payload + 15) // 16 * 16
            self.staging = torch.empty((2, half, stride), dtype=torch.uint8, device=self.device)
            self.staging_used = [None, None]

        # Start the first copies before the resident experts are launched
        batches = []
        if missing:
            half = self.staging.shape[1]
            batches = [missing[start : start + half] for start in range(0, len(missing), half)]
        copied = self._stage(layer, batches[0], 0) if batches else None
        if resident:
            yield resident
        for index, batch in enumerate(batches):
            side = index % 2
            current = copied
            if index + 1 < len(batches):
                copied = self._stage(layer, batches[index + 1], 1 - side)
            self.streams.compute_waits_for(current)
            base, stride = self.staging[side].data_ptr(), self.staging.stride(1)
            yield [(expert, base + place * stride) for place, expert in enumerate(batch)]
            self.staging_used[side] = self.streams.record_on_compute()

    # Copy experts from RAM into one half of the staging area. Returns the copy's event.
    def _stage(self, layer: int, batch: list[int], side: int):
        payload = self.layout.payload_bytes
        with self.streams.copy_context():
            self.streams.copy_waits_for(self.staging_used[side])
            for place, expert in enumerate(batch):
                row = self.host_buf[self.host_lru[layer, expert]]
                self.staging[side, place, :payload].copy_(row[:payload], non_blocking=True)
            return self.streams.record_on_copy()

    # Like get(), but returns the slot and leaves the expert packed (LayerDecoder unpacks it itself)
    def get_slot(self, key: Key) -> int:
        return self._acquire(key)

    # Make sure an expert is in VRAM, count the lookup, pin it and return its slot
    def _acquire(self, key: Key) -> int:
        self._poll()
        metrics = self.metrics
        start_time = time.perf_counter()

        # Installed by this layer's urgent prefetch: count what it was before that
        if key in self.urgent_installed and key in self.dev_lru:
            kind = self.urgent_installed.pop(key)
            setattr(metrics, kind, getattr(metrics, kind) + 1)
        # Already in VRAM
        elif key in self.dev_lru:
            metrics.device_hits += 1
        else:
            # Being read from disk
            if key in self.inflight:
                if key in self.prefetched:
                    metrics.late_prefetch += 1
                else:
                    metrics.misses += 1  # read started by this layer's urgent prefetch
                self._finish_read(key, demand=True)
            # In RAM
            elif key in self.host_lru:
                metrics.host_hits += 1
                self._install(key, demand=True)
            # Only on disk
            else:
                metrics.misses += 1
                while not self._start_read(key):
                    wait([future for _, future in self.inflight.values()], return_when=FIRST_COMPLETED)
                    self._poll()
                self._finish_read(key, demand=True)
            metrics.stall_s += time.perf_counter() - start_time

        if key in self.prefetched:
            self.prefetched.discard(key)
            metrics.prefetch_used += 1

        # Likely reused at this layer's next visit
        slot = self.dev_lru[key]
        self.dev_lru.move_to_end(key)
        self._want(key, self.visits[key[0]] + 1)
        self._touch(key)
        self.pinned.add(key)

        # The slot's copy must finish before compute reads it
        self.streams.compute_waits_for(self.dev_ready[slot])
        return slot

    # Unpin an expert. Its slot isn't overwritten until the compute queued so far has read it.
    def release(self, key: Key) -> None:
        slot = self.dev_lru.get(key)
        if slot is not None:
            self.dev_used[slot] = self.streams.record_on_compute()
        self.pinned.discard(key)

    # The current layer is done with its experts
    def unprotect(self) -> None:
        self.protected = set()

    # Wait for all disk reads in flight
    def drain(self) -> None:
        wait([future for _, future in self.inflight.values()])
        self._poll()

    # Forget all experts so the next run starts cold. The buffers stay allocated.
    def clear(self) -> None:
        self.table = self.host_table = None  # the RAM tier gets emptied: enable_table() rebuilds them
        self.drain()
        self.streams.synchronize()

        # VRAM and RAM slots
        self.dev_lru.clear()
        self.dev_free = list(range(self.device_slots))
        self.dev_ready = [None] * self.device_slots
        self.dev_used = [None] * self.device_slots
        self.host_lru.clear()
        self.host_free = list(range(self.host_slots))
        self.host_copied = [None] * self.host_slots

        # Reads and prefetches
        self.want_device.clear()
        self.pinned.clear()
        self.protected.clear()
        self.prefetched.clear()
        self.host_prefetched.clear()
        self.urgent.clear()
        self.urgent_installed.clear()

        # Eviction
        self.visits = dict.fromkeys(self.visits, 0)
        self.wanted.clear()
        self._stamp.clear()
        self._stale_heap.clear()
        self._waiting.clear()

    # Make the bookkeeping right again after a request stopped halfway (Ctrl+C, out of VRAM).
    # Only the two LRU lists are trusted: they name an expert only once its data is in place.
    def repair(self) -> None:
        # A read may be running that isn't in `inflight` yet, so wait for all of them
        self.pool.shutdown(wait=True, cancel_futures=True)
        self.pool = ThreadPoolExecutor(self.workers, thread_name_prefix="expert-io")
        self.streams.synchronize()
        self.inflight.clear()
        for keys in (self.want_device, self.pinned, self.protected, self.prefetched,
                     self.host_prefetched, self.urgent, self.urgent_installed):
            keys.clear()

        # Slots: whatever no expert owns is free
        dev_taken, host_taken = set(self.dev_lru.values()), set(self.host_lru.values())
        self.dev_free = [slot for slot in range(self.device_slots) if slot not in dev_taken]
        self.host_free = [slot for slot in range(self.host_slots) if slot not in host_taken]
        self.dev_ready = [None] * self.device_slots
        self.dev_used = [None] * self.device_slots
        self.host_copied = [None] * self.host_slots

        # Eviction order
        wanted = self.wanted
        self.wanted = {}
        self._stamp.clear()
        self._stale_heap.clear()
        self._waiting.clear()
        for key in self.dev_lru:
            self._want(key, wanted.get(key, 0))
            self._touch(key)

        # Same tensor, so recorded addresses stay valid
        if self.table is not None:
            self.table.copy_(self._addresses())

    # Where each expert is: its VRAM slot, or else its RAM row
    def _addresses(self) -> torch.Tensor:
        rows = max(self.layout.moe_layers) + 1
        table = torch.zeros((rows, self.layout.num_experts), dtype=torch.int64)
        for key in self.host_lru:
            table[key] = self._host_addr(key)
        for key, slot in self.dev_lru.items():
            table[key] = self.dev_buf[slot].data_ptr()
        return table

    # Stop the reader threads and free both buffers. The cache can't be used afterwards.
    def close(self) -> None:
        self.pool.shutdown(wait=True, cancel_futures=True)
        self.inflight.clear()
        self.streams.synchronize()  # a copy may still be writing to the buffers freed below
        self.store.close()
        # Drop the big buffers now: the model, runtime and cache point at each other, so waiting for
        # the garbage collector would keep the pinned RAM
        self.dev_buf = self.host_buf = self.scratch = self.staging = None

    # ---- internals ----------------------------------------------------------

    # Count and update what _acquire would have, for experts the GPU has already used (sync-free)
    def use_async(self, keys, staged=()) -> None:
        self._poll()
        metrics = self.metrics
        for key in keys:
            if key in staged and key not in self.dev_lru:
                metrics.device_hits += 1  # read from a staging slot (Stager), not from RAM
                continue
            if key in self.dev_lru:
                metrics.device_hits += 1
                if key in self.prefetched:
                    self.prefetched.discard(key)
                    metrics.prefetch_used += 1
                self.dev_lru.move_to_end(key)
            else:
                metrics.host_hits += 1
                if not self.promote_on_use or not self._install(key, demand=False):
                    continue  # stays in RAM; the predictor's prefetches decide what moves
            self._want(key, self.visits[key[0]] + 1)  # likely reused at this layer's next visit
            self._touch(key)

    # Is every expert in VRAM?
    def all_on_device(self) -> bool:
        return len(self.dev_lru) == len(self.layout.moe_layers) * self.layout.num_experts

    # Swap the most used experts in RAM for the least used ones in VRAM, and return how many.
    # The GPU always finds valid bytes for both during the swap, so outputs don't change.
    def rebalance(self, counts: torch.Tensor, max_swaps: int, hysteresis: float, margin: float) -> int:
        if self.table is None or self.all_on_device() or max_swaps <= 0:
            return 0
        E = self.layout.num_experts

        # Which experts are in VRAM, and which rows are MoE layers
        resident = torch.zeros(counts.shape, dtype=torch.bool)
        keys = torch.tensor(list(self.dev_lru), dtype=torch.long).view(-1, 2)
        resident[keys[:, 0], keys[:, 1]] = True
        is_moe_layer = torch.zeros(counts.shape[0], dtype=torch.bool)
        is_moe_layer[list(self.layout.moe_layers)] = True
        valid = is_moe_layer[:, None].expand_as(counts)

        # Candidates: the most used in RAM and the least used in VRAM
        ram_counts = counts.masked_fill(resident | ~valid, -1.0).view(-1)
        vram_counts = counts.masked_fill(~resident, float("inf")).view(-1)
        num_candidates = min(max_swaps, int((ram_counts > 0).sum()), len(self.dev_lru))
        if num_candidates == 0:
            return 0
        hot_counts, hot_ids = ram_counts.topk(num_candidates)
        cold_counts, cold_ids = vram_counts.topk(num_candidates, largest=False)
        limits = (hysteresis * cold_counts + margin).tolist()  # in float32, as before
        hot_counts, hot_ids, cold_ids = hot_counts.tolist(), hot_ids.tolist(), cold_ids.tolist()
        swaps, cold = 0, 0

        for hot in range(num_candidates):
            if hot_counts[hot] <= 0:
                break
            # Skip experts in use
            while cold < num_candidates and divmod(cold_ids[cold], E) in self.pinned:
                cold += 1
            # Only swap when the RAM expert is clearly used more
            if cold >= num_candidates or hot_counts[hot] <= limits[cold]:
                break
            key_in, key_out = divmod(hot_ids[hot], E), divmod(cold_ids[cold], E)
            cold += 1
            # Not in RAM yet
            if key_in not in self.host_lru:
                continue
            self.dev_free.append(self._evict(key_out))
            self._install(key_in, demand=False)
            swaps += 1
        self.metrics.swaps += swaps
        return swaps

    # Build the address table for sync-free decode. Returns False if RAM can't hold every expert.
    # From then on each install and eviction updates it, so the GPU can always read any expert.
    def enable_table(self) -> bool:
        if self.table is not None:
            return True
        layout = self.layout
        keys = [(layer, expert) for layer in layout.moe_layers for expert in range(layout.num_experts)]
        if not self.streams.cuda or self.host_slots < len(keys):
            return False
        self._poll()

        # Read every expert that isn't in RAM yet
        for key in keys:
            if key in self.host_lru or key in self.inflight:
                continue
            while not self._start_read(key):  # no free slot: finish a read and try again
                wait([future for _, future in self.inflight.values()], return_when=FIRST_COMPLETED)
                self._poll()
        self.drain()

        # Reads that failed: try once more, and report it if that fails too
        for key in keys:
            if key not in self.host_lru:
                self._start_read(key)
                self.inflight[key][1].result()
                self._finish_read(key, demand=False)

        # Fill the free VRAM slots, they cost nothing
        for key in keys:
            if not self.dev_free:
                break
            if key not in self.dev_lru:
                self._install(key, demand=False)

        # Addresses in RAM. The rows never move while the RAM tier holds everything.
        rows = max(layout.moe_layers) + 1
        addresses = torch.zeros((rows, layout.num_experts), dtype=torch.int64)
        for (layer, expert) in keys:
            addresses[layer, expert] = self._host_addr((layer, expert))
        self.host_table = addresses.to(self.device)

        # Address in VRAM for those that are there
        for key, slot in self.dev_lru.items():
            addresses[key] = self.dev_buf[slot].data_ptr()
        self.streams.synchronize()
        self.table = addresses.to(self.device)
        return True

    # Address of an expert's pinned RAM row
    def _host_addr(self, key: Key) -> int:
        return self.host_buf[self.host_lru[key]].data_ptr()

    # Change a table entry on the compute stream, after all work queued so far
    def _table_set(self, key: Key, address: int) -> None:
        self.table[key].fill_(address)

    # Count a prefetch that caused new work
    def _note_prefetch(self, key: Key) -> None:
        self.prefetched.add(key)
        self.metrics.prefetch_issued += 1

    # Runs on a worker thread: read an expert into its RAM slot, once the slot's old contents have
    # been copied to VRAM
    def _read_job(self, key: Key, slot: int, copied_event) -> int:
        if copied_event is not None:
            copied_event.synchronize()
        return self.store.read_into(key[0], key[1], self.host_buf[slot])

    # Reserve a RAM slot and queue the disk read. False if there is no slot.
    def _start_read(self, key: Key) -> bool:
        slot = self._host_alloc()
        if slot is None:
            return False
        copied_event, self.host_copied[slot] = self.host_copied[slot], None
        self.inflight[key] = (slot, self.pool.submit(self._read_job, key, slot, copied_event))
        return True

    # Finish the reads that are done, without blocking
    def _poll(self) -> None:
        for key in [key for key, (_, future) in self.inflight.items() if future.done()]:
            self._finish_read(key, demand=False)

    # Put a finished read in the RAM tier, and copy it to VRAM if it was wanted there
    def _finish_read(self, key: Key, demand: bool) -> None:
        slot, future = self.inflight[key]
        error = future.exception()  # waits for the read
        del self.inflight[key]

        # Failed: free the slot. A wrong guess doesn't matter, and an expert that's
        # really needed is read again by _acquire, which reports the error.
        if error is not None:
            self.host_free.append(slot)
            for keys in (self.want_device, self.urgent, self.host_prefetched):
                keys.discard(key)
            if key in self.prefetched:
                self.prefetched.discard(key)
                self.metrics.prefetch_wasted += 1
            if demand:
                raise error
            return

        self.metrics.bytes_read += future.result()
        self.metrics.disk_reads += 1
        self.host_lru[key] = slot
        urgent = key in self.urgent
        self.urgent.discard(key)
        self.urgent_installed.pop(key, None)

        if demand or key in self.want_device:
            self.want_device.discard(key)
            if self._install(key, demand=demand or urgent) and urgent and not demand:
                # Tells get() to count it as a miss
                self.urgent_installed[key] = "misses"

    # A RAM slot: a free one, or that of the least recently used expert
    def _host_alloc(self) -> int | None:
        if self.host_free:
            return self.host_free.pop()
        if not self.host_lru:
            return None
        evicted, slot = self.host_lru.popitem(last=False)
        self.host_prefetched.discard(evicted)
        return slot

    # The visit it was kept for has started without the router picking it: any prefetch may evict it
    def _stale(self, key: Key) -> bool:
        return self.wanted.get(key, 0) <= self.visits[key[0]]

    # A free VRAM slot, evicting an expert if needed. Prefetches (demand=False) can get None.
    def _dev_alloc(self, demand: bool) -> int | None:
        if self.dev_free:
            return self.dev_free.pop()
        victim = self._pick_victim(demand)
        if victim is None:
            if demand:
                raise RuntimeError("device expert budget too small: every slot is in use")
            return None
        return self._evict(victim)

    # Remove an expert from VRAM and return its slot
    def _evict(self, victim: Key) -> int:
        slot = self.dev_lru.pop(victim)
        self.metrics.evictions += 1
        if self.table is not None:
            # Kernels already launched may still read this slot, so the next copy into it waits for
            # them (dev_used). First wait for _install's table write on the copy stream: if it landed
            # after ours, the entry would point at a slot that holds another expert.
            self.streams.compute_waits_for(self.dev_ready[slot])
            self._table_set(victim, self._host_addr(victim))
            self.dev_used[slot] = self.streams.record_on_compute()
        self._stamp.pop(victim, None)
        self.wanted.pop(victim, None)
        self.urgent_installed.pop(victim, None)
        if victim in self.prefetched:
            self.prefetched.discard(victim)
            self.metrics.prefetch_wasted += 1
        return slot

    # The expert to evict: the oldest stale one. If there is none, a prefetch gets None and a demand
    # load the least recently used one.
    def _pick_victim(self, demand: bool) -> Key | None:
        heap, skipped, victim = self._stale_heap, [], None
        while heap:
            stamp, key = heap[0]
            if self._stamp.get(key) != stamp or not self._stale(key):
                heapq.heappop(heap)  # outdated: evicted, moved since, or fresh again
            elif key in self.pinned or key in self.protected:
                skipped.append(heapq.heappop(heap))  # stale but in use: keep for later
            else:
                victim = heapq.heappop(heap)[1]
                break
        for entry in skipped:
            heapq.heappush(heap, entry)

        if victim is not None or not demand:
            return victim

        # Nothing stale: oldest unprotected expert, or a protected one if the budget is tiny
        last_resort = None
        for key in self.dev_lru:
            if key in self.pinned:
                continue
            if key in self.protected:
                if last_resort is None:
                    last_resort = key
                continue
            return key
        return last_resort

    # Keep an expert until this visit of its layer, and file it so begin_layer finds it then
    def _want(self, key: Key, visit: int) -> None:
        self.wanted[key] = visit
        self._waiting.setdefault((key[0], visit), set()).add(key)

    # Give an expert a new last-use stamp. Must follow every change to the dev_lru order.
    def _touch(self, key: Key) -> None:
        self._tick += 1
        self._stamp[key] = self._tick
        if self._stale(key):
            self._push_stale(key)

    # Add an expert to the stale heap
    def _push_stale(self, key: Key) -> None:
        heap = self._stale_heap
        heapq.heappush(heap, (self._stamp[key], key))

        # Too many outdated entries: rebuild it
        if len(heap) > 2 * self.device_slots + 64:
            heap[:] = [(self._stamp[resident], resident) for resident in self.dev_lru if self._stale(resident)]
            heapq.heapify(heap)

    # Copy an expert from RAM into a VRAM slot. False if a prefetch found no slot.
    def _install(self, key: Key, demand: bool) -> bool:
        host_slot = self.host_lru[key]
        self.host_lru.move_to_end(key)
        device_slot = self._dev_alloc(demand)
        if device_slot is None:
            return False
        record = self.host_buf[host_slot, : self.layout.payload_bytes].view(self.layout.slot_dtype)

        # After compute is done with the slot's old contents. get() and the RAM slot's next read
        # wait for the event.
        with self.streams.copy_context():
            self.streams.copy_waits_for(self.dev_used[device_slot])
            self.dev_buf[device_slot].copy_(record, non_blocking=self.streams.cuda)
            if self.table is not None:  # after the copy, on the copy stream
                self.table[key].fill_(self.dev_buf[device_slot].data_ptr())
            copied_event = self.streams.record_on_copy()

        self.dev_ready[device_slot] = copied_event
        self.dev_used[device_slot] = None
        self.host_copied[host_slot] = copied_event
        self.dev_lru[key] = device_slot
        self._touch(key)

        # A guess that was only in RAM
        if key in self.host_prefetched:
            self.host_prefetched.discard(key)
            self.metrics.host_prefetch_used += 1
        return True
