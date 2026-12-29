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


# Function: slots_for_budget
# Params:
#     gb (float): memory budget in GiB.
#     store (ExpertStore): the store (gives the size of one expert).
# Returns:
#     int: how many experts fit = floor(gb * 2^30 / payload_bytes).
# Description:
#     Converts a memory budget into a number of cache slots.
# Usage:
#     device_slots = slots_for_budget(3.0, store)
def slots_for_budget(gb: float, store: ExpertStore) -> int:
    return int(gb * 2**30 // store.layout.payload_bytes)  # floor(gb * 2^30 / payload_bytes)


class ExpertCache:
    """Device tier (fixed slots in VRAM) + host tier (fixed slots in RAM) over the disk store."""

    # Function: __init__
    # Params:
    #     store (ExpertStore): where experts are read from.
    #     device (torch.device): compute device; the device tier lives here.
    #     device_slots (int): experts kept on the device (at least 2).
    #     host_slots (int): experts kept in host RAM. Always raised to at least
    #         max_inflight + workers, because the host tier is also the disk-read staging area.
    #     workers (int): disk reader threads.
    #     max_inflight (int | None): cap on speculative reads in flight (default 4 * workers).
    #     metrics (Metrics | None): counters to update (a new one if None).
    # Returns:
    #     None
    # Description:
    #     Allocates both tiers up front:
    #         device: [device_slots, 3*I*H] in the model dtype
    #                 (NF4 stores: [device_slots, payload_bytes] uint8, still packed)
    #         host:   [host_slots, record_bytes] uint8, 4 KiB-aligned rows, pinned on CUDA
    #     and starts the reader thread pool. NF4 stores also get one [3*I*H] scratch buffer
    #     in the model dtype that get() dequantizes into.
    # Usage:
    #     cache = ExpertCache(store, torch.device("cuda"), device_slots=200, host_slots=400)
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
        self.dev_buf = torch.empty((device_slots, layout.slot_numel), dtype=layout.slot_dtype, device=device)
        # Quantized stores: experts stay packed on the device and are expanded into one
        # scratch buffer right before compute (see get()).
        self.dequant = Dequantizer(layout.numel, layout.group_size, device) if layout.quant else None
        self.scratch = (torch.empty(layout.numel, dtype=layout.torch_dtype, device=device)
                        if layout.quant else None)
        # Record-sized, aligned rows: lets unbuffered reads land directly in the slot.
        self.host_buf = aligned_empty(host_slots, layout.record_bytes, pin=self.streams.pin())
        self.device_slots, self.host_slots = device_slots, host_slots
        self.workers = workers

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
        self.host_prefetched: set[Key] = set()  # read into RAM only (host_only), not yet promoted
        self.urgent: set[Key] = set()  # reads in flight for the current layer
        # installed for the current layer before get(): key -> "host_hits" | "misses" (what get() counts)
        self.urgent_installed: dict[Key, str] = {}
        self.visits: dict[int, int] = {l: 0 for l in layout.moe_layers}  # times each layer has run
        self.wanted: dict[Key, int] = {}  # layer visit each resident expert is next expected at
        # Stale-expert index (replaces scanning dev_lru for a victim):
        self._tick = 0  # last-use clock; stamps increase in dev_lru order
        self._stamp: dict[Key, int] = {}  # resident key -> stamp of its last insert/move_to_end
        self._stale_heap: list[tuple[int, Key]] = []  # (stamp, key) of stale experts, oldest first
        self._waiting: dict[tuple[int, int], set[Key]] = {}  # (layer, visit) -> keys wanted then
        # Sync-free decode (enable_table): byte address of each expert's record on the GPU,
        # VRAM slot if resident, else its pinned RAM row. None = not maintained.
        self.table: torch.Tensor | None = None
        self.host_table: torch.Tensor | None = None  # same shape: always the pinned RAM row
        # use_async: copy an expert the GPU just read from RAM into VRAM (if a stale slot is
        # free), betting it's reused soon. Each such miss then crosses PCIe twice.
        self.promote_on_use = False
        self.pool = ThreadPoolExecutor(workers, thread_name_prefix="expert-io")

    # ---- public API -------------------------------------------------------

    # Function: on_device
    # Params:
    #     key ((layer, expert)): the expert.
    # Returns:
    #     bool: True if the expert is in a device slot (its copy may still be in flight).
    # Description:
    #     Cheap membership check, no side effects.
    # Usage:
    #     sorted(keys, key=lambda k: not cache.on_device(k))   # resident experts first
    def on_device(self, key: Key) -> bool:
        return key in self.dev_lru

    # Function: prefetch
    # Params:
    #     keys (iterable[(layer, expert)]): experts to bring onto the device, highest priority first.
    #     urgent (bool): True for the experts the current layer needs right now.
    #     host_only (bool): bring them into host RAM only (disk -> RAM, no device slot, no
    #         eviction): for guesses >= 2 layers ahead (#7). A later prefetch or get() of the
    #         key promotes it from RAM. Keys already on the device, in RAM or in flight are left
    #         as they are (a RAM hit is refreshed in the host LRU).
    # Returns:
    #     None
    # Description:
    #     Start bringing keys onto the device, in priority order. Never blocks.
    #     For each key: already on device -> mark recently used; read in flight -> copy it to
    #     the device when it lands; in host RAM -> copy now; otherwise start a disk read.
    #     Speculative (urgent=False) keys:
    #       * set wanted[key] = max(wanted[key], visits[layer] + 1), i.e. expected at the
    #         layer's next visit, which protects it from eviction until then;
    #       * only take free or stale device slots, and at most max_inflight reads;
    #       * are counted as prefetches.
    #     urgent keys may evict any unprotected expert and aren't counted as prefetches.
    # Usage:
    #     cache.prefetch(predicted)                # speculative
    #     cache.prefetch(keys, urgent=True)        # this layer's experts
    def prefetch(self, keys, urgent: bool = False, host_only: bool = False) -> None:
        self._poll()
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
            if not urgent:
                # wanted = max(wanted, visits[layer] + 1): expected at this layer's next visit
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

    # Function: begin_layer
    # Params:
    #     layer (int): the MoE layer about to run.
    #     keys (iterable[(layer, expert)]): the experts its router picked.
    # Returns:
    #     None
    # Description:
    #     The router has picked `keys` for this visit of `layer`: protect them from eviction.
    #     Also advances visits[layer] += 1, which turns experts predicted for this visit but
    #     not picked into stale ones (wanted <= visits).
    # Usage:
    #     cache.begin_layer(layer, keys)   # once per layer, before prefetch/get
    def begin_layer(self, layer: int, keys) -> None:
        v = self.visits[layer] = self.visits[layer] + 1
        # experts kept for exactly this visit turn stale now (wanted = v <= visits); the router's
        # picks among them are protected below and get fresh again in get()
        for key in self._waiting.pop((layer, v), ()):
            if key in self.dev_lru and self.wanted.get(key) == v:
                self._push_stale(key)
        self.protected = set(keys)

    # Function: get
    # Params:
    #     key ((layer, expert)): the expert compute needs now.
    # Returns:
    #     (gate_up [2I, H], down [H, I]): views into the device slot (NF4 stores: into the
    #         scratch buffer, valid until the next get()).
    # Description:
    #     Return device views for key, loading it if needed (blocking).
    #     Counts the lookup as exactly one of device_hits / late_prefetch / host_hits / misses,
    #     adds any waiting time to stall_s, and sets wanted = visits[layer] + 1 (likely reused
    #     at the layer's next visit). The expert stays pinned until release(key).
    #     On CUDA, compute is made to wait for the slot's copy to finish.
    #     NF4 stores: the record is then dequantized, w' = a_g * NF4[code], into the scratch
    #     buffer on the compute stream, so the next get() can't overwrite it before the
    #     previous expert's matmuls have read it (same stream = in order).
    # Usage:
    #     gate_up, down = cache.get(key); ...compute...; cache.release(key)
    def get(self, key: Key) -> tuple[torch.Tensor, torch.Tensor]:
        slot = self._acquire(key)
        if self.dequant is not None:
            return split_record(self.dequant.dequantize_into(self.dev_buf[slot], self.scratch), self.layout)
        return split_record(self.dev_buf[slot], self.layout)

    # Function: get_slot
    # Params:
    #     key ((layer, expert)): the expert compute needs now.
    # Returns:
    #     int: its row in dev_buf, holding the packed record (NF4: codes | absmax).
    # Description:
    #     Like get() (same loading, metrics and pinning; release(key) once the kernels that
    #     read it are launched), but without unpacking: for nf4_kernel.LayerDecoder, which
    #     unpacks in registers.
    # Usage:
    #     slot = cache.get_slot(key); ...launch...; cache.release(key)
    def get_slot(self, key: Key) -> int:
        return self._acquire(key)

    # Function: _acquire
    # Params:
    #     key ((layer, expert)): the expert compute needs now.
    # Returns:
    #     int: its device slot, loaded, pinned and ready for the compute stream.
    # Description:
    #     The shared part of get() / get_packed() (see get()).
    # Usage:
    #     slot = self._acquire(key)
    def _acquire(self, key: Key) -> int:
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
                self._finish_read(key, demand=True)
            elif key in self.host_lru:
                m.host_hits += 1
                self._install(key, demand=True)
            else:
                m.misses += 1
                while not self._start_read(key):
                    wait([f for _, f in self.inflight.values()], return_when=FIRST_COMPLETED)
                    self._poll()
                self._finish_read(key, demand=True)
            m.stall_s += time.perf_counter() - t0
        if key in self.prefetched:
            self.prefetched.discard(key)
            m.prefetch_used += 1
        slot = self.dev_lru[key]
        self.dev_lru.move_to_end(key)
        self._want(key, self.visits[key[0]] + 1)  # likely reused at this layer's next visit
        self._touch(key)
        self.pinned.add(key)
        self.streams.compute_waits_for(self.dev_ready[slot])
        return slot

    # Function: release
    # Params:
    #     key ((layer, expert)): an expert returned by get().
    # Returns:
    #     None
    # Description:
    #     Unpins the expert and records a compute event, so its slot isn't overwritten until
    #     the queued compute that reads it has finished.
    # Usage:
    #     cache.release(key)   # right after queuing the expert's matmuls
    def release(self, key: Key) -> None:
        slot = self.dev_lru.get(key)
        if slot is not None:
            self.dev_used[slot] = self.streams.record_on_compute()
        self.pinned.discard(key)

    # Function: unprotect
    # Params:
    #     none
    # Returns:
    #     None
    # Description:
    #     Ends the current layer's protection (set by begin_layer).
    # Usage:
    #     cache.unprotect()   # after the layer's experts are computed
    def unprotect(self) -> None:
        self.protected = set()

    # Function: drain
    # Params:
    #     none
    # Returns:
    #     None
    # Description:
    #     Wait for every in-flight read (used between benchmark runs).
    # Usage:
    #     cache.drain()
    def drain(self) -> None:
        wait([future for _, future in self.inflight.values()])
        self._poll()

    # Function: clear
    # Params:
    #     none
    # Returns:
    #     None
    # Description:
    #     Forget all cached experts and reset all bookkeeping (keeps buffers allocated),
    #     so the next run starts cold.
    # Usage:
    #     cache.clear()
    def clear(self) -> None:
        self.table = self.host_table = None  # the RAM tier is emptied below: enable_table() rebuilds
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
        self.host_prefetched.clear()
        self.urgent.clear()
        self.urgent_installed.clear()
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

    # Function: close
    # Params:
    #     none
    # Returns:
    #     None
    # Description:
    #     Stops the reader threads (after their current reads), closes the store's files and
    #     drops both buffers so their memory (including pinned host RAM) can be freed.
    #     The cache can't be used afterwards.
    # Usage:
    #     cache.close()   # or engine.close()
    def close(self) -> None:
        self.pool.shutdown(wait=True, cancel_futures=True)
        self.inflight.clear()
        self.streams.synchronize()  # a copy may still be writing to the buffers freed below
        self.store.close()
        # Drop the big buffers now instead of waiting for the GC to break reference cycles
        # (model <-> runtime <-> cache); pinned host memory is scarce.
        self.dev_buf = self.host_buf = self.scratch = None

    # ---- internals ----------------------------------------------------------

    # Function: _note_prefetch
    # Params:
    #     key ((layer, expert)): an expert a speculative prefetch just started loading.
    # Returns:
    #     None
    # Description:
    #     Marks it as prefetched-but-unused and counts prefetch_issued.
    # Usage:
    #     internal
    # Function: use_async
    # Params:
    #     keys (list[(layer, expert)]): experts the GPU already ran for one token (sync-free
    #         decode reads them through the table, from VRAM or straight from pinned RAM).
    #     staged (set[(layer, expert)]): experts it read from GPU staging slots instead.
    # Returns:
    #     None
    # Description:
    #     The bookkeeping _acquire does in the synchronous path, done after the fact: count a
    #     device hit or a host hit (the expert was read from RAM over PCIe), keep LRU order,
    #     mark it wanted at the layer's next visit, and promote experts read from RAM into VRAM
    #     for next time (a demand install, as a miss would be in the synchronous path).
    # Usage:
    #     cache.begin_layer(layer, keys); cache.use_async(keys)
    def use_async(self, keys, staged=()) -> None:
        self._poll()
        m = self.metrics
        for key in keys:
            if key in staged and key not in self.dev_lru:
                m.device_hits += 1  # read from a GPU staging slot (Stager), not over PCIe
                continue
            if key in self.dev_lru:
                m.device_hits += 1
                if key in self.prefetched:
                    self.prefetched.discard(key)
                    m.prefetch_used += 1
                self.dev_lru.move_to_end(key)
            else:
                m.host_hits += 1
                if not self.promote_on_use or not self._install(key, demand=False):
                    continue  # stays in RAM; the predictor's prefetches decide what moves
            self._want(key, self.visits[key[0]] + 1)  # likely reused at this layer's next visit
            self._touch(key)

    # Function: all_on_device
    # Params:
    #     none
    # Returns:
    #     bool: True if every expert is in a device slot (then nothing ever needs prefetching).
    def all_on_device(self) -> bool:
        return len(self.dev_lru) == len(self.layout.moe_layers) * self.layout.num_experts

    # Function: rebalance
    # Params:
    #     counts (Tensor float32 [rows, E], CPU): recent use counts per expert (Runtime keeps
    #         them on the GPU with decay and copies a snapshot here every few tokens).
    #     max_swaps (int): most experts moved into VRAM per call.
    #     hyst (float), margin (float): swap only if count_in > hyst · count_out + margin.
    # Returns:
    #     int: swaps started.
    # Description:
    #     Sync-free mode never promotes on use, so without this the VRAM set is whatever was
    #     loaded first. Here the most used experts in RAM replace the least used ones in VRAM:
    #     each swap evicts one (table back to its RAM row, slot guarded by dev_used) and copies
    #     the other in on the copy stream (table switched to VRAM after the copy). Kernels keep
    #     reading valid bytes throughout, so outputs don't change. On Qwen with 20% of experts
    #     in RAM a recorded trace went from hit rate 0.805 to 0.900 (91 -> 56 MB of PCIe per token).
    def rebalance(self, counts: torch.Tensor, max_swaps: int, hyst: float, margin: float) -> int:
        if self.table is None or self.all_on_device() or max_swaps <= 0:
            return 0
        E = self.layout.num_experts
        resident = torch.zeros(counts.shape, dtype=torch.bool)
        for (l, e) in self.dev_lru:
            resident[l, e] = True
        moe = torch.zeros(counts.shape[0], dtype=torch.bool)
        moe[list(self.layout.moe_layers)] = True
        valid = moe[:, None].expand_as(counts)
        cin = counts.masked_fill(resident | ~valid, -1.0).view(-1)
        cout = counts.masked_fill(~resident, float("inf")).view(-1)
        n = min(max_swaps, int((cin > 0).sum()), len(self.dev_lru))
        if n == 0:
            return 0
        vin, iin = cin.topk(n)
        vout, iout = cout.topk(n, largest=False)
        done, j = 0, 0
        for a in range(n):
            if vin[a] <= 0:
                break
            while j < n and divmod(int(iout[j]), E) in self.pinned:
                j += 1
            if j >= n or vin[a] <= hyst * vout[j] + margin:
                break
            key_in, key_out = divmod(int(iin[a]), E), divmod(int(iout[j]), E)
            j += 1
            if key_in not in self.host_lru:
                continue
            self.dev_free.append(self._evict(key_out))
            self._install(key_in, demand=False)
            done += 1
        self.metrics.swaps += done
        return done

    # Function: enable_table
    # Params:
    #     none
    # Returns:
    #     bool: True if the table is now maintained (CUDA, and the RAM tier holds every expert).
    # Description:
    #     For sync-free decode (TableDecoder). Reads every expert not yet in RAM into the host
    #     tier (once), copies experts into any free device slots, then builds table[layer, expert] = byte address of
    #     its record: the VRAM slot if resident, else its pinned RAM row. From then on every
    #     install / eviction updates it (stream-ordered, see _install and _dev_alloc), so any
    #     expert is always readable from the GPU. Needs host_slots >= all experts (host rows are
    #     then never reused). clear() turns it off.
    # Usage:
    #     if cache.enable_table(): dec = TableDecoder(cache.layout, cache.table, levels)
    def enable_table(self) -> bool:
        if self.table is not None:
            return True
        L = self.layout
        keys = [(l, e) for l in L.moe_layers for e in range(L.num_experts)]
        if not self.streams.cuda or self.host_slots < len(keys):
            return False
        self._poll()
        for key in keys:
            if key in self.host_lru or key in self.inflight:
                continue
            while not self._start_read(key):  # pool full: finish one and retry
                wait([f for _, f in self.inflight.values()], return_when=FIRST_COMPLETED)
                self._poll()
        self.drain()
        for key in keys:  # reads that failed: try once more, and report it if that fails too
            if key not in self.host_lru:
                self._start_read(key)
                self.inflight[key][1].result()
                self._finish_read(key, demand=False)
        for key in keys:  # free VRAM slots cost nothing: fill them (all experts, if they fit)
            if not self.dev_free:
                break
            if key not in self.dev_lru:
                self._install(key, demand=False)
        rows = max(L.moe_layers) + 1
        host = torch.zeros((rows, L.num_experts), dtype=torch.int64)
        for (l, e) in keys:
            host[l, e] = self._host_addr((l, e))
        self.host_table = host.to(self.device)  # RAM rows never move while the tier holds everything
        for key, slot in self.dev_lru.items():
            host[key] = self.dev_buf[slot].data_ptr()
        self.streams.synchronize()
        self.table = host.to(self.device)
        return True

    # Function: _host_addr
    # Params:
    #     key ((layer, expert)): an expert in the RAM tier.
    # Returns:
    #     int: the byte address of its record in pinned RAM (readable from the GPU via UVA).
    def _host_addr(self, key: Key) -> int:
        return self.host_buf[self.host_lru[key]].data_ptr()

    # Function: _table_set
    # Params:
    #     key ((layer, expert)), addr (int): new table entry.
    # Returns:
    #     None
    # Description:
    #     Writes table[key] on the compute stream, after all work queued so far.
    def _table_set(self, key: Key, addr: int) -> None:
        self.table[key].fill_(addr)

    def _note_prefetch(self, key: Key) -> None:
        self.prefetched.add(key)
        self.metrics.prefetch_issued += 1

    # Function: _read_job
    # Params:
    #     key ((layer, expert)): expert to read.
    #     slot (int): reserved host slot to read into.
    #     copied_event (torch.cuda.Event | None): the slot's last host->device copy.
    # Returns:
    #     int: bytes read.
    # Description:
    #     Runs on a worker thread. Waits until the slot's previous contents have been copied
    #     to the device, then reads the record from disk into the slot.
    # Usage:
    #     internal; self.pool.submit(self._read_job, key, slot, ev)
    def _read_job(self, key: Key, slot: int, copied_event) -> int:
        if copied_event is not None:
            copied_event.synchronize()
        return self.store.read_into(key[0], key[1], self.host_buf[slot])

    # Function: _start_read
    # Params:
    #     key ((layer, expert)): expert to read.
    # Returns:
    #     bool: False if no host slot could be freed (every slot has a read in flight).
    # Description:
    #     Reserves a host slot (evicting the least recently used host expert if needed) and
    #     submits the disk read to the thread pool.
    # Usage:
    #     internal
    def _start_read(self, key: Key) -> bool:
        slot = self._host_alloc()
        if slot is None:
            return False
        ev, self.host_copied[slot] = self.host_copied[slot], None
        self.inflight[key] = (slot, self.pool.submit(self._read_job, key, slot, ev))
        return True

    # Function: _poll
    # Params:
    #     none
    # Returns:
    #     None
    # Description:
    #     Finishes every read that has completed (without blocking), installing those that
    #     were requested for the device.
    # Usage:
    #     internal; called at the start of prefetch() and get()
    def _poll(self) -> None:
        for key in [k for k, (_, f) in self.inflight.items() if f.done()]:
            self._finish_read(key, demand=False)

    # Function: _finish_read
    # Params:
    #     key ((layer, expert)): a key whose read has completed (or will be waited on).
    #     demand (bool): True when get() is waiting for it.
    # Returns:
    #     None
    # Description:
    #     Moves the expert into the host tier, counts bytes_read/disk_reads, and copies it to
    #     the device if it was wanted there. A read started urgently for the current layer and
    #     installed before get() is remembered as a "miss" for get() to count.
    # Usage:
    #     internal
    def _finish_read(self, key: Key, demand: bool) -> None:
        slot, fut = self.inflight[key]
        error = fut.exception()  # waits for the read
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

    # Function: _host_alloc
    # Params:
    #     none
    # Returns:
    #     int | None: a free host slot, or None if every slot has a read in flight.
    # Description:
    #     Takes a free slot if there is one, otherwise evicts the least recently used expert
    #     from the host tier.
    # Usage:
    #     internal
    def _host_alloc(self) -> int | None:
        if self.host_free:
            return self.host_free.pop()
        if not self.host_lru:
            return None
        old, slot = self.host_lru.popitem(last=False)
        self.host_prefetched.discard(old)
        return slot

    # Function: _stale
    # Params:
    #     key ((layer, expert)): a device-resident expert.
    # Returns:
    #     bool: stale  <=>  wanted[key] <= visits[layer]
    # Description:
    #     The visit the expert was expected at has already started (and the router didn't
    #     pick it), so it can be evicted even by a speculative prefetch.
    # Usage:
    #     internal
    def _stale(self, key: Key) -> bool:
        return self.wanted.get(key, 0) <= self.visits[key[0]]  # wanted <= visits

    # Function: _dev_alloc
    # Params:
    #     demand (bool): True when the current layer needs the slot (may evict non-stale).
    # Returns:
    #     int | None: a free device slot, or None if a prefetch found nothing stale to evict.
    # Description:
    #     Free a device slot. Prefetches only take stale experts; demand falls back to LRU.
    #     The victim comes from _pick_victim (the oldest stale expert, from the stale heap).
    #     Raises RuntimeError if a demand load finds every slot pinned. Evicting an unused
    #     prefetch counts as prefetch_wasted.
    # Usage:
    #     internal; called by _install
    def _dev_alloc(self, demand: bool) -> int | None:
        if self.dev_free:
            return self.dev_free.pop()
        victim = self._pick_victim(demand)
        if victim is None:
            if demand:
                raise RuntimeError("device expert budget too small: every slot is in use")
            return None
        return self._evict(victim)

    # Function: _evict
    # Params:
    #     victim (Key): a device-resident expert.
    # Returns:
    #     int: its device slot, now free (not put back in dev_free).
    # Description:
    #     Forgets the expert's device copy. With the sync-free table, points it back at its RAM
    #     row first (after waiting, on the GPU, for the install's own table write on the copy
    #     stream) and records dev_used, so the slot's next copy waits for kernels queued so
    #     far (the CPU runs ahead of the GPU).
    def _evict(self, victim: Key) -> int:
        slot = self.dev_lru.pop(victim)
        self.metrics.evictions += 1
        if self.table is not None:
            # Point the victim back at its RAM row, then let the next copy into this slot wait
            # for everything queued so far: kernels the CPU launched ahead may still read it.
            # _install wrote this entry on the copy stream: wait for that write first, or it
            # could land after ours and leave the entry on a slot that holds another expert.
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

    # Function: _pick_victim
    # Params:
    #     demand (bool): True when the current layer needs the slot (may take a fresh expert).
    # Returns:
    #     Key | None: the expert to evict (not yet evicted), or None.
    # Description:
    #     Same choice as scanning dev_lru from least to most recently used, skipping pinned:
    #       1. the first stale, unprotected expert: the front of the stale heap, after dropping
    #          outdated entries (evicted, moved in the LRU since, or fresh again) and setting
    #          aside pinned/protected ones (pushed back afterwards);
    #       2. (demand only) else the least recently used unprotected expert (none of them is
    #          stale now, so this short scan stops at the first unpinned, unprotected key);
    #       3. (demand only) else the least recently used protected one (tiny budgets).
    #     A prefetch with nothing stale returns None without touching dev_lru.
    # Usage:
    #     victim = self._pick_victim(demand)
    def _pick_victim(self, demand: bool) -> Key | None:
        heap, skipped, victim = self._stale_heap, [], None
        while heap:
            stamp, k = heap[0]
            if self._stamp.get(k) != stamp or not self._stale(k):
                heapq.heappop(heap)  # outdated: evicted, moved since, or fresh again
            elif k in self.pinned or k in self.protected:
                skipped.append(heapq.heappop(heap))  # stale but in use: keep for later
            else:
                victim = heapq.heappop(heap)[1]
                break
        for e in skipped:
            heapq.heappush(heap, e)
        if victim is not None or not demand:
            return victim
        last_resort = None
        for k in self.dev_lru:
            if k in self.pinned:
                continue
            if k in self.protected:
                if last_resort is None:
                    last_resort = k  # tiny budgets only
                continue
            return k  # oldest fresh, unprotected expert
        return last_resort

    # Function: _want
    # Params:
    #     key ((layer, expert)): an expert.
    #     visit (int): the visit of key's layer it is kept for.
    # Returns:
    #     None
    # Description:
    #     wanted[key] = visit, and files key under (layer, visit) so begin_layer can find it
    #     when that visit starts (the moment it turns stale if the router doesn't pick it).
    #     Outdated entries in _waiting are filtered when the visit starts.
    # Usage:
    #     self._want(key, self.visits[key[0]] + 1)
    def _want(self, key: Key, visit: int) -> None:
        self.wanted[key] = visit
        self._waiting.setdefault((key[0], visit), set()).add(key)

    # Function: _touch
    # Params:
    #     key ((layer, expert)): a resident expert that was just inserted into or moved to the
    #         end of dev_lru.
    # Returns:
    #     None
    # Description:
    #     Gives it a new last-use stamp (stamps follow dev_lru order) and, if it's stale now,
    #     a heap entry with that stamp (older entries for it become outdated).
    # Usage:
    #     self.dev_lru.move_to_end(key); self._touch(key)
    def _touch(self, key: Key) -> None:
        self._tick += 1
        self._stamp[key] = self._tick
        if self._stale(key):
            self._push_stale(key)

    # Function: _push_stale
    # Params:
    #     key ((layer, expert)): a resident expert that is stale.
    # Returns:
    #     None
    # Description:
    #     Adds (stamp, key) to the stale heap. When outdated entries pile up (nothing gets
    #     evicted while everything fits), rebuilds the heap from the stale residents.
    # Usage:
    #     self._push_stale(key)
    def _push_stale(self, key: Key) -> None:
        heap = self._stale_heap
        heapq.heappush(heap, (self._stamp[key], key))
        if len(heap) > 2 * self.device_slots + 64:
            heap[:] = [(self._stamp[k], k) for k in self.dev_lru if self._stale(k)]
            heapq.heapify(heap)

    # Function: _install
    # Params:
    #     key ((layer, expert)): an expert that is in the host tier.
    #     demand (bool): passed to _dev_alloc (may evict non-stale experts).
    # Returns:
    #     bool: False if no device slot was available (speculative only).
    # Description:
    #     Copies the expert host -> device into a fresh slot. On CUDA the copy runs on the
    #     copy stream after compute has finished with the slot's old contents, and records
    #     an event that compute (get) and the host slot's next reader wait on.
    # Usage:
    #     internal
    def _install(self, key: Key, demand: bool) -> bool:
        hslot = self.host_lru[key]
        self.host_lru.move_to_end(key)
        dslot = self._dev_alloc(demand)
        if dslot is None:
            return False
        src = self.host_buf[hslot, : self.layout.payload_bytes].view(self.layout.slot_dtype)
        with self.streams.copy_context():
            self.streams.copy_waits_for(self.dev_used[dslot])
            self.dev_buf[dslot].copy_(src, non_blocking=self.streams.cuda)
            if self.table is not None:  # after the copy, on the copy stream: VRAM from now on
                self.table[key].fill_(self.dev_buf[dslot].data_ptr())
            ev = self.streams.record_on_copy()
        self.dev_ready[dslot] = ev
        self.dev_used[dslot] = None
        self.host_copied[hslot] = ev
        self.dev_lru[key] = dslot
        self._touch(key)
        if key in self.host_prefetched:  # a RAM-only guess (#7) promoted to VRAM
            self.host_prefetched.discard(key)
            self.metrics.host_prefetch_used += 1
        return True
