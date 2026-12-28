from __future__ import annotations
import itertools
import math
import torch
from transformers.cache_utils import Cache, DynamicLayer
from .device import Streams
from .metrics import Metrics

_buffer_gen = itertools.count(1)  # Count each block of memory for the cache

# Cache state of one layer in the model
class KVLayer(DynamicLayer):
    def __init__(self, owner: StreamingKVCache, index: int):
        super().__init__()
        self.owner, self.index = owner, index
        self.length = 0 # Number of tokens in the cache so far


    def lazy_initialization(self, key_states: torch.Tensor, value_states: torch.Tensor) -> None:
        self.dtype = key_states.dtype
        self.device = key_states.device
        self.is_initialized = True

    # Update keys and values
    def update(self, key_states: torch.Tensor, value_states: torch.Tensor, *args, **kwargs):
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
        return self.owner.update_layer(self.index, key_states, value_states)

    # Getter for how many tokens cached
    def get_seq_length(self) -> int:
        return self.length


    def reset(self) -> None:
        self.length = 0
        self.is_initialized = False

    # Only needed to match DynamicLayer
    def crop(self, tokens_to_remove: int) -> None:
        raise NotImplementedError("StreamingKVCache does not support crop")

# Amount of layers able to keep on VRAM
def plan_gpu_layers(num_layers: int, per_layer_bytes: int, budget: float) -> int:
    mem_required = num_layers * per_layer_bytes

    # All layers fits in VRAM
    if per_layer_bytes == 0 or mem_required <= budget:
        return num_layers

    mem_left = int(budget) - 2 * per_layer_bytes

    fit_layers = mem_left // per_layer_bytes

    return max(0, min(num_layers, fit_layers))


class StreamingKVCache(Cache):
    def __init__(self, num_layers: int, device: torch.device, budget_gb: float | None = None,
                 chunk: int = 256, metrics: Metrics | None = None):
        # Create KVlayer for every layer in the transformer model
        layers = []
        for i in range(num_layers):
            layer = KVLayer(self, i)
            layers.append(layer)
        super().__init__(layers=layers)

        # Configs
        self.num_layers = num_layers
        self.device = torch.device(device)
        if budget_gb is None:
            self.budget = math.inf
        else:
            self.budget = budget_gb * 2 ** 30 # GB to bytes
        self.chunk = chunk

        # Metrics and Streams
        self.metrics = metrics or Metrics()
        self.streams = Streams(self.device)  # own copy stream, separate from the expert cache's

        # State
        self.cap = 0
        self.version = 0  # buffer generation, unique across caches: DecodeStep's token graph key
        self.n_gpu = num_layers
        self.shape = None  # (B, Hkv, D, dtype) from the first update

        # Mem Storage (Each KV tensors)
        self.dev: list = [None] * num_layers  # VRAM
        self.host: list = [None] * num_layers  # RAM

        # Staging
        self.staging: list = [None, None]  # (K, V) device buffers for streamed layers
        self.stage_ready = [None, None]  # copy-finished events
        self.staged = [None, None]  # which layer each staging buffer currently holds in full

    # Function: _alloc
    # Params:
    #     host (bool): pinned host memory (True) or device memory (False).
    # Returns:
    #     (K, V) Tensors [B, Hkv, cap, D].
    # Description:
    #     Allocates one layer's K/V buffers at the current capacity.
    # Usage:
    #     self.dev[l] = self._alloc(host=False)
    def _alloc(self, host: bool):
        B, H, D, dtype = self.shape
        if host:
            mk = lambda: torch.empty((B, H, self.cap, D), dtype=dtype, pin_memory=self.streams.pin())  # noqa: E731
        else:
            mk = lambda: torch.empty((B, H, self.cap, D), dtype=dtype, device=self.device)  # noqa: E731
        return mk(), mk()

    # Function: per_layer_bytes
    # Params:
    #     none
    # Returns:
    #     int: bytes of one layer's K+V buffers = 2 · B · Hkv · cap · D · s.
    # Description:
    #     The unit the budget is measured in.
    # Usage:
    #     kv.per_layer_bytes()
    def per_layer_bytes(self) -> int:
        if self.shape is None:
            return 0
        B, H, D, dtype = self.shape
        return 2 * B * H * self.cap * D * torch.empty((), dtype=dtype).element_size()

    # Function: _grow
    # Params:
    #     need (int): tokens the buffers must hold after this step.
    # Returns:
    #     None
    # Description:
    #     cap = ceil(need / chunk) · chunk. Recomputes n_gpu = min(old n_gpu, plan_gpu_layers(...))
    #     for the new cap, moves newly spilled layers device -> host, and reallocates every
    #     buffer at the new cap, keeping the first `length` tokens. Waits for all pending
    #     copies first; growth happens once per `chunk` tokens.
    # Usage:
    #     internal; from begin_step
    def _grow(self, need: int) -> None:
        self.streams.synchronize()
        self.version = next(_buffer_gen)  # new buffers: recorded graphs must not reuse old addresses
        old_cap = self.cap
        self.cap = -(-need // self.chunk) * self.chunk  # ceil(need / chunk) * chunk
        n_gpu = min(self.n_gpu, plan_gpu_layers(self.num_layers, self.per_layer_bytes(), self.budget))

        def moved(old, host):
            new = self._alloc(host)
            if old is not None:
                for o, n in zip(old, new):
                    n[..., :old_cap, :].copy_(o)
            return new

        for l in range(self.num_layers):
            if l < n_gpu:
                self.dev[l] = moved(self.dev[l], host=False)
            else:  # spilled: from the device (newly spilled) or from its old host buffer
                old = self.dev[l] if self.dev[l] is not None else self.host[l]
                self.dev[l] = None
                self.host[l] = moved(old, host=True)
        self.n_gpu = n_gpu
        spilled = n_gpu < self.num_layers
        self.staging = [self._alloc(False), self._alloc(False)] if spilled else [None, None]
        self.staged = [None, None]
        self.stage_ready = [None, None]
        if spilled:
            self.streams.synchronize()  # host copies above were plain; make them visible

    # Function: begin_step
    # Params:
    #     t (int): tokens in this forward step.
    #     k (Tensor [B, Hkv, t, D]): layer 0's new keys (gives shapes on the first step).
    # Returns:
    #     None
    # Description:
    #     Called when layer 0 updates. Grows the buffers if n + t > cap, counts the step in
    #     the metrics, and starts streaming the first spilled layer so it is ready by the time
    #     its attention runs.
    # Usage:
    #     internal; from update_layer(0, ...)
    def begin_step(self, t: int, k: torch.Tensor) -> None:
        if self.shape is None:
            B, H, _, D = k.shape
            self.shape = (B, H, D, k.dtype)
        need = self.layers[0].length + t
        if need > self.cap:
            self._grow(need)
        m = self.metrics
        m.kv_steps += 1
        m.kv_spilled_layer_steps += self.num_layers - self.n_gpu
        if self.n_gpu < self.num_layers:
            self._prefetch(self.n_gpu)

    # Function: _slot
    # Params:
    #     layer (int): a spilled layer.
    # Returns:
    #     int: its staging buffer, (layer - n_gpu) mod 2.
    # Description:
    #     Consecutive spilled layers alternate between the two staging buffers.
    # Usage:
    #     internal
    def _slot(self, layer: int) -> int:
        return (layer - self.n_gpu) % 2

    # Function: _prefetch
    # Params:
    #     layer (int): a spilled layer.
    # Returns:
    #     None
    # Description:
    #     Copies host[layer][..., :n, :] into its staging buffer on the copy stream, after
    #     everything already queued on the compute stream (the buffer's previous user, two
    #     spilled layers back, must be done reading it). Skipped if the buffer already holds
    #     that layer in full. Counts 2 · B · Hkv · n · D · s bytes.
    # Usage:
    #     internal
    def _prefetch(self, layer: int) -> None:
        slot = self._slot(layer)
        if self.staged[slot] == layer:
            return
        n = self.layers[layer].length
        st = self.streams
        ev = st.record_on_compute()
        with st.copy_context():
            st.copy_waits_for(ev)
            for src, dst in zip(self.host[layer], self.staging[slot]):
                dst[..., :n, :].copy_(src[..., :n, :], non_blocking=st.cuda)
            self.stage_ready[slot] = st.record_on_copy()
        self.staged[slot] = layer
        self.metrics.kv_bytes_h2d += 2 * self.host[layer][0][..., :n, :].numel() * self.host[layer][0].element_size()

    # Function: update_layer
    # Params:
    #     layer (int): decoder layer index.
    #     k, v (Tensor [B, Hkv, t, D]): new keys and values.
    # Returns:
    #     (keys, values) (Tensor [B, Hkv, n + t, D]): views of the layer's (or staging) buffers.
    # Description:
    #     Resident layer: write [n, n+t) into its device buffers.
    #     Spilled layer: wait for its staging copy, write [n, n+t) into the staging buffers,
    #     queue the same tokens staging -> host on the copy stream (so the host copy stays
    #     complete), and start streaming the next spilled layer into the other buffer.
    # Usage:
    #     called by KVLayer.update
    def update_layer(self, layer: int, k: torch.Tensor, v: torch.Tensor):
        t = k.shape[-2]
        if layer == 0:
            self.begin_step(t, k)
        lay = self.layers[layer]
        n = lay.length
        if layer < self.n_gpu:
            K, V = self.dev[layer]
        else:
            st = self.streams
            slot = self._slot(layer)
            self._prefetch(layer)  # no-op if already streamed
            st.compute_waits_for(self.stage_ready[slot])
            K, V = self.staging[slot]
        K[..., n : n + t, :].copy_(k)
        V[..., n : n + t, :].copy_(v)
        if layer >= self.n_gpu:
            ev = st.record_on_compute()
            with st.copy_context():
                st.copy_waits_for(ev)
                for src, dst in zip((K, V), self.host[layer]):
                    dst[..., n : n + t, :].copy_(src[..., n : n + t, :], non_blocking=st.cuda)
            self.metrics.kv_bytes_d2h += 2 * k.numel() * k.element_size()
            if layer + 1 < self.num_layers:
                self._prefetch(layer + 1)
        lay.length = n + t
        return K[..., : n + t, :], V[..., : n + t, :]

    # Function: close
    # Params:
    #     none
    # Returns:
    #     None
    # Description:
    #     Waits for pending copies and drops every buffer (frees VRAM and pinned RAM).
    # Usage:
    #     kv.close()
    def close(self) -> None:
        self.streams.synchronize()
        self.version = next(_buffer_gen)
        self.dev = [None] * self.num_layers
        self.host = [None] * self.num_layers
        self.staging = [None, None]
        self.staged = [None, None]
