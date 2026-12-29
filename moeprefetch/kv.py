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

    # Drop the last tokens (a negative number, as in transformers). New ones overwrite them.
    def crop(self, tokens_to_remove: int) -> None:
        if tokens_to_remove > 0:
            raise ValueError("crop takes a negative number of tokens")
        self.length = max(0, self.length + tokens_to_remove)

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

    # Allocate one layer's key and value buffers, in pinned RAM or in VRAM
    def _alloc(self, host: bool):
        B, H, D, dtype = self.shape
        size = (B, H, self.cap, D)

        if host:
            pin = self.streams.pin()
            K = torch.empty(size, dtype=dtype, pin_memory=pin)
            V = torch.empty(size, dtype=dtype, pin_memory=pin)
        else:
            K = torch.empty(size, dtype=dtype, device=self.device)
            V = torch.empty(size, dtype=dtype, device=self.device)
        return K, V

    # Size of one layer's keys and values together
    def per_layer_bytes(self) -> int:
        if self.shape is None:
            return 0
        B, H, D, dtype = self.shape
        return 2 * B * H * self.cap * D * torch.empty((), dtype=dtype).element_size()

    # Make every buffer big enough for `need` tokens.
    # Layers that no longer fit in VRAM move to RAM and stay there.
    def _grow(self, need: int) -> None:
        self.streams.synchronize()  # no copy may still be using the old buffers
        self.version = next(_buffer_gen)  # new buffers: recorded graphs must not reuse old addresses

        # New size
        old_cap = self.cap
        self.cap = -(-need // self.chunk) * self.chunk  # round up to a whole chunk
        n_gpu = min(self.n_gpu, plan_gpu_layers(self.num_layers, self.per_layer_bytes(), self.budget))

        # New buffers with the old tokens copied in
        def moved(old_buffers, host):
            new_buffers = self._alloc(host)
            if old_buffers is not None:
                for old_tensor, new_tensor in zip(old_buffers, new_buffers):
                    new_tensor[..., :old_cap, :].copy_(old_tensor)
            return new_buffers

        for layer in range(self.num_layers):
            if layer < n_gpu:
                self.dev[layer] = moved(self.dev[layer], host=False)
            else:
                # In VRAM until now, or already in RAM
                current = self.dev[layer] if self.dev[layer] is not None else self.host[layer]
                self.dev[layer] = None
                self.host[layer] = moved(current, host=True)
        self.n_gpu = n_gpu

        # Staging, only needed when some layers live in RAM
        spilled = n_gpu < self.num_layers
        self.staging = [self._alloc(False), self._alloc(False)] if spilled else [None, None]
        self.staged = [None, None]
        self.stage_ready = [None, None]
        if spilled:
            self.streams.synchronize()  # the copies to RAM must finish before anyone reads them

    # Start of a forward step (called by layer 0)
    def begin_step(self, new_tokens: int, key_states: torch.Tensor) -> None:
        # The first step tells us the shapes
        if self.shape is None:
            B, H, _, D = key_states.shape
            self.shape = (B, H, D, key_states.dtype)

        need = self.layers[0].length + new_tokens
        if need > self.cap:
            self._grow(need)

        # Metrics
        metrics = self.metrics
        metrics.kv_steps += 1
        metrics.kv_spilled_layer_steps += self.num_layers - self.n_gpu

        # Start on the first layer in RAM now, so it's ready when its turn comes
        if self.n_gpu < self.num_layers:
            self._prefetch(self.n_gpu)

    # Which staging buffer a layer uses (layers in RAM take turns)
    def _slot(self, layer: int) -> int:
        return (layer - self.n_gpu) % 2

    # Copy a layer's tokens from RAM into its staging buffer, in the background
    def _prefetch(self, layer: int) -> None:
        slot = self._slot(layer)
        if self.staged[slot] == layer:  # already there
            return

        length = self.layers[layer].length
        streams = self.streams

        # The layer that used this buffer before must be done reading it
        buffer_free = streams.record_on_compute()
        with streams.copy_context():
            streams.copy_waits_for(buffer_free)
            for src, dst in zip(self.host[layer], self.staging[slot]):
                dst[..., :length, :].copy_(src[..., :length, :], non_blocking=streams.cuda)
            self.stage_ready[slot] = streams.record_on_copy()

        self.staged[slot] = layer

        # Metrics
        self.metrics.kv_bytes_h2d += (2 * self.host[layer][0][..., :length, :].numel()
                                      * self.host[layer][0].element_size())

    # Add a layer's new keys and values, and return everything cached for it so far
    def update_layer(self, layer: int, key_states: torch.Tensor, value_states: torch.Tensor):
        new_tokens = key_states.shape[-2]
        if layer == 0:
            self.begin_step(new_tokens, key_states)
        layer_state = self.layers[layer]
        length = layer_state.length  # tokens cached before this step

        # Find the layer's buffers
        if layer < self.n_gpu:
            K, V = self.dev[layer]
        else:
            streams = self.streams
            slot = self._slot(layer)
            self._prefetch(layer)  # does nothing if already streamed
            streams.compute_waits_for(self.stage_ready[slot])
            K, V = self.staging[slot]

        # Write the new tokens after the old ones
        K[..., length : length + new_tokens, :].copy_(key_states)
        V[..., length : length + new_tokens, :].copy_(value_states)

        # Layer in RAM: save the new tokens there too, once they are written above
        if layer >= self.n_gpu:
            tokens_written = streams.record_on_compute()
            with streams.copy_context():
                streams.copy_waits_for(tokens_written)
                for src, dst in zip((K, V), self.host[layer]):
                    dst[..., length : length + new_tokens, :].copy_(src[..., length : length + new_tokens, :],
                                                                   non_blocking=streams.cuda)
            self.metrics.kv_bytes_d2h += 2 * key_states.numel() * key_states.element_size()

            # Start on the next layer, using the other buffer
            if layer + 1 < self.num_layers:
                self._prefetch(layer + 1)

        layer_state.length = length + new_tokens
        return K[..., : length + new_tokens, :], V[..., : length + new_tokens, :]

    # Free all buffers, in VRAM and RAM
    def close(self) -> None:
        self.streams.synchronize()  # wait for copies that still use them
        self.version = next(_buffer_gen)
        self.dev = [None] * self.num_layers
        self.host = [None] * self.num_layers
        self.staging = [None, None]
        self.staged = [None, None]
