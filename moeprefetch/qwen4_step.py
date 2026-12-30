"""Qwen4 decode, one token at a time, as CUDA graphs.

Most of a Qwen4 token's time was Python starting ~6,000 small GPU operations. Here they are
recorded once and then replayed with a single call. The recorded code is transformers' own
layers, so the logits stay bitwise equal to `model(...)`.

A recording needs memory that never moves and shapes that never change. transformers has a
cache like that (StaticCache): each request's state is copied into one that lives as long as
the engine.
"""

from __future__ import annotations

import os
from contextlib import contextmanager

import torch
from transformers import StaticCache
from transformers.cache_utils import LinearAttentionLayer

from .decode_step import DecodeStep, _join, _recording
from .moe_block import OffloadedMoEBlock, label
from .tables import DiskEmbedding

CHUNK = 1024  # the state grows in steps of this many tokens, and each step means a new recording
CONTEXT = 2  # which of a layer's conv states holds the last token ids (for the n-gram lookup)
INDEXER = "indexer"  # transformers' name for the compressed keys


# Why this model can't use Qwen4Step, or None if it can
def supported(model, config) -> str | None:
    if config.model_type != "qwen4_moe_text":
        return f"model type {config.model_type}"
    for layer in model.model.layers:
        if not isinstance(layer.mlp, OffloadedMoEBlock):
            return "the model's own MoE block"
        if layer.ple is not None and not isinstance(layer.ple.ple_embedding.ngram_embedding, DiskEmbedding):
            return "an n-gram table that isn't on disk"
    if config._attn_implementation != "sdpa":
        return f"attention {config._attn_implementation}"
    return None


# ---- the model's state in fixed memory ----

# Qwen4's per-layer state (KV, linear attention, indexer) at addresses that stay the same
class FixedState:
    def __init__(self, config):
        self.config = config
        self.capacity = 0  # tokens
        self.cache = None
        self.source = None  # the request's cache this state was copied from
        self.version = 0  # changes when the memory moves

    # Take over a request's cache after its prompt has run
    def adopt(self, kv) -> None:
        length = int(kv.get_seq_length())
        self._reserve(length + 1, keep=False)
        for old, new in zip(kv.layers, self.cache.layers):
            _copy_layer(old, new, length)
        kv.layers = self.cache.layers  # so the request's cache keeps working, and its memory is freed
        self.source = kv

    # Room for `need` tokens
    def grow(self, need: int) -> None:
        if need > self.capacity:
            self._reserve(need, keep=True)
            self.source.layers = self.cache.layers

    def _reserve(self, need: int, keep: bool) -> None:
        if need <= self.capacity:
            return
        old, length = self.cache, need - 1
        self.capacity = -(-need // CHUNK) * CHUNK
        self.cache = StaticCache(config=self.config, max_cache_len=self.capacity)
        self.version += 1
        if keep:
            for a, b in zip(old.layers, self.cache.layers):
                _copy_layer(a, b, length)


# Copy one layer's state. Memory that already exists is written in place.
def _copy_layer(old, new, length: int) -> None:
    if isinstance(old, LinearAttentionLayer):
        for i in range(old.number_of_states):
            for name in ("conv_states", "recurrent_states"):
                source, target = getattr(old, name), getattr(new, name)
                if source[i] is None:
                    continue
                if target[i] is None:
                    target[i] = source[i].clone()
                else:
                    target[i].copy_(source[i])
            new.has_previous_state[i] = old.has_previous_state[i]
        new.conv_kernel_size = dict(old.conv_kernel_size)
        new.is_conv_states_initialized = dict(old.is_conv_states_initialized)
        new.is_recurrent_states_initialized = dict(old.is_recurrent_states_initialized)
        new.device, new.dtype = old.device, old.dtype
        new.cumulative_length_linear = _write(new.cumulative_length_linear, length, old.device)
        return

    if not new.is_initialized:
        new.lazy_initialization(old.keys, old.values)
    new.keys[:, :, :length].copy_(old.keys[:, :, :length])
    new.values[:, :, :length].copy_(old.values[:, :, :length])
    new.cumulative_length = _write(new.cumulative_length, length, old.keys.device)

    # One compressed key per 4 tokens, and the tokens of the unfinished group
    states, tail = old.compressed_states[INDEXER], old.compression_tails[INDEXER]
    group_size = tail.shape[1]
    if INDEXER not in new.compressed_states:
        groups = (new.max_cache_len + group_size - 1) // group_size
        new.compressed_states[INDEXER] = states.new_zeros(states.shape[0], groups, states.shape[-1])
        new.compression_tails[INDEXER] = torch.empty_like(tail)
    groups = -(-length // group_size)
    new.compressed_states[INDEXER][:, :groups].copy_(states[:, :groups])
    new.compression_tails[INDEXER].copy_(tail)


# Set a counter in place if it's on the right device already
def _write(counter: torch.Tensor, value: int, device) -> torch.Tensor:
    if counter.device != device:
        return torch.tensor(value, device=device)
    return counter.fill_(value)


# ---- the n-gram table ----

# Looks up the n-gram rows of one token on the CPU (the same math as Qwen4MoeTextNGramEmbedding)
class NGramLookup:
    def __init__(self, embedding, device):
        self.table = embedding.ngram_embedding
        self.eos = embedding.eos_token_id
        self.multipliers = embedding.layer_multipliers.tolist()
        self.sizes = embedding.head_vocab_sizes
        self.offsets = embedding.head_offsets
        self.heads = embedding.heads_per_ngram
        width = len(self.sizes) * self.table.embedding_dim
        self.host = torch.empty(1, 1, width, dtype=self.table.dtype, pin_memory=device.type == "cuda")
        self.host_rows = self.host.view(torch.uint8).numpy().reshape(len(self.sizes), -1)  # same memory
        self.rows = torch.empty(1, 1, width, dtype=self.table.dtype, device=device)  # what the graph reads
        self.copied = torch.cuda.Event() if device.type == "cuda" else None

    # Table rows for `token`, given the tokens before it (oldest first)
    def row_ids(self, context: list[int], token: int) -> list[int]:
        # Tokens before the last end-of-text don't count
        tokens = [token]
        for previous in reversed(context):
            ended = self.eos in tokens[1:] or previous == self.eos
            tokens.append(self.eos if ended else previous)

        ids = []
        mixed = _int64(tokens[0] * self.multipliers[0])
        for position in range(1, len(tokens)):
            mixed ^= _int64(tokens[position] * self.multipliers[position])
            start = (position - 1) * self.heads
            for head in range(start, start + self.heads):
                ids.append(mixed % self.sizes[head] + self.offsets[head])
        return ids

    def load(self, context: list[int], token: int) -> None:
        if self.copied is not None:
            self.copied.synchronize()  # the last copy may still be reading `host`
        self.table.read_rows(self.row_ids(context, token), self.host_rows)
        self.rows.copy_(self.host, non_blocking=True)
        if self.copied is not None:
            self.copied.record()


# Wrap around like a 64-bit integer
def _int64(value: int) -> int:
    return (value + 2**63) % 2**64 - 2**63


# ---- the decode step ----

class Qwen4Step:
    def __init__(self, model, runtime, config, graphs: bool):
        why = supported(model, config)
        if why:
            raise ValueError(f"Qwen4Step doesn't support {why}")
        self.model, self.runtime, self.config = model, runtime, config
        self.layers = list(model.model.layers[: config.num_hidden_layers])
        self.device = runtime.cache.device
        self.graphs = graphs and self.device.type == "cuda"

        # Inputs of the graph
        self.token = torch.zeros(1, 1, dtype=torch.long, device=self.device)
        self.position = torch.zeros(1, dtype=torch.long, device=self.device)
        self.state = FixedState(config)
        self.length = 0
        self.context: list[int] = []
        self.ngrams = {l: NGramLookup(layer.ple.ple_embedding, self.device)
                       for l, layer in enumerate(self.layers) if layer.ple is not None}
        # The layers before the first n-gram layer run while the CPU looks its rows up
        self.split = min(self.ngrams, default=0)

        # The recorded token: the layers before `split`, then the rest
        self.front_graph = self.front_out = None
        self.graph = self.key = self.logits = None
        self.routing: dict = {}  # layer -> (expert ids, guess, residual) inside the graph
        self.captures = 0

    # Free the graph now, while nothing is being recorded
    def close(self) -> None:
        if self.graphs:
            torch.cuda.synchronize()
        self.front_graph = self.front_out = None
        self.graph = self.key = self.logits = None
        self.routing = {}
        self.state = FixedState(self.config)

    def __call__(self, token, kv):
        self._prepare(token, kv)
        if self.graphs and self._can_replay():
            logits = self._replay()
        else:
            self._load_rows()
            logits = self._run(self._experts)
        self.length += 1
        return logits

    # Everything that needs the CPU, before the GPU work starts
    def _prepare(self, token, kv) -> None:
        if kv is not self.state.source:
            self.length = int(kv.get_seq_length())
            for l in self.ngrams:
                self.context = kv.layers[l].conv_states[CONTEXT][0].tolist()
            self.state.adopt(kv)
        self.state.grow(self.length + 1)

        self.token.copy_(token.view(1, 1))
        self.position.fill_(self.length)

    # The n-gram rows of the new token, copied to where the graph reads them
    def _load_rows(self) -> None:
        if not self.ngrams:
            return
        new = int(self.token)
        for lookup in self.ngrams.values():
            lookup.load(self.context, new)
        self.context = self.context[1:] + [new]

    # One token through the model, the same operations as transformers' forward.
    # `experts(layer, hidden, ids, weights, residual)` runs the routed experts.
    def _run(self, experts):
        return self._back(experts, self._front(experts))

    # Embedding and the layers before `split`. Returns what the rest needs.
    def _front(self, experts):
        model, position = self.model.model, self.position
        embedded = model.embed_tokens(self.token)
        rope = model.rotary_emb(embedded, position.view(1, 1, 1).expand(3, 1, 1))
        counts = torch.arange(-self.state.capacity, 1, device=self.device) + position + 1
        counts = counts.expand(1, -1).contiguous()

        x = embedded.repeat(1, 1, self.config.hc_count)
        for l in range(self.split):
            x = self._layer(l, x, rope, counts, experts)
        return x, rope, counts

    # The other layers and the logits
    def _back(self, experts, front):
        x, rope, counts = front
        for l in range(self.split, len(self.layers)):
            x = self._layer(l, x, rope, counts, experts)
        return self.model.lm_head(self.model.model.hyper_connection_mixer(x))[:, -1]

    def _layer(self, l, x, rope, counts, experts):
        layer, cache = self.layers[l], self.state.cache
        if layer.ple is not None:
            with self._loaded_rows(l):
                x = x + layer.ple(x, self.token, cache)

        h, stream, inject = layer.attn_hyper_connection(x)
        if layer.layer_type == "linear_attention":
            h = layer.linear_attn(h, cache=cache, attention_mask=None)
        else:
            h, _ = layer.self_attn(h, rope, attention_mask=counts, cache=cache)
        x = _inject(h, stream, inject)

        h, stream, inject = layer.mlp_hyper_connection(x)
        h = self._moe(l, layer.mlp, h, experts)
        return _inject(h, stream, inject)

    def _moe(self, l, block, h, experts):
        flat = h.reshape(-1, h.shape[-1])
        with label(self.runtime, "moe.block"):
            ids, weights = block.route(flat)
            out = experts(l, block, flat, ids, weights)
            if block.has_shared:
                out = out + block.shared_out(flat)
        return out.reshape(h.shape)

    # The PLE layer reads the rows that _prepare loaded, instead of looking them up itself
    @contextmanager
    def _loaded_rows(self, l):
        embedding, state = self.layers[l].ple.ple_embedding, self.state.cache.layers[l].conv_states[CONTEXT]

        def forward(token_ids, cache, **kwargs):
            state.copy_(torch.cat([state[:, 1:], token_ids], dim=1))
            return self.ngrams[l].rows

        embedding.forward = forward
        try:
            yield
        finally:
            del embedding.forward

    # ---- experts, outside a graph ----

    def _experts(self, l, block, h, ids, weights):
        self.runtime.residuals[l] = h
        return self.runtime.run_experts(l, h, ids, weights, block.act)

    # ---- the whole token as one graph ----

    # Only when nothing in a token needs the CPU
    def _can_replay(self) -> bool:
        rt = self.runtime
        decoder = rt._syncfree_decoder
        return bool(rt.decoding and rt.syncfree and rt.nf4_fused and decoder and not rt._pending
                    and decoder.table is rt.cache.table and rt._gpu_routing() and not rt.profile)

    def _replay(self):
        rt = self.runtime
        stager, all_in_vram = rt.get_stager(), rt.cache.all_on_device()
        rt._set_stats_flag()
        key = (id(rt._syncfree_decoder), id(stager), all_in_vram, rt._stats_flag, self.state.version)
        if key != self.key:
            self._record(stager, all_in_vram)
            self.key = key
        if self.front_graph is not None:
            self.front_graph.replay()
        self._load_rows()  # the CPU reads the rows while the GPU runs the first layers
        self.graph.replay()
        for l, (ids, guess, residual) in self.routing.items():
            rt.residuals[l] = residual
            rt.syncfree_finish(l, ids, guess, residual)  # only counts hits, no GPU work
        return self.logits

    def _record(self, stager, all_in_vram) -> None:
        rt = self.runtime
        self.front_graph = self.front_out = None  # free the old graphs first
        self.graph = self.key = self.logits = None
        self.routing = {}

        def experts(l, block, h, ids, weights):
            rt.residuals[l] = h
            staging = stager and not all_in_vram and rt.ctx.next_layers(l, 1)
            if staging:
                guess = rt.queue_guess(l, h)
            else:
                guess = rt.syncfree_queue(l, h)
                rt.stage_after(l, guess)
            rt.stage_wait(l)
            self.routing[l] = (ids, guess, h)
            out = rt.syncfree_experts(rt._syncfree_decoder, l, h, ids, weights)
            # Copy the next layer's guesses only now: started earlier, the copy competes with this
            # layer's experts for PCIe (Qwen4 at 1.5 GB of VRAM: 30.5 tok/s before, 33.0 after)
            if staging:
                DecodeStep._stage_raw(self, l, stager, guess)
            return out

        pool, side_stream = torch.cuda.graph_pool_handle(), stager.stream if stager else None
        front_graph = front = None
        if self.split:
            front_graph = torch.cuda.CUDAGraph()
            with _recording(front_graph, pool, side_stream):
                front = self._front(experts)
                _join(side_stream)  # one graph can't wait for another one's copies, so finish them here
            if stager:
                stager.ready.clear()

        graph = torch.cuda.CUDAGraph()
        with _recording(graph, pool, side_stream):
            self.logits = self._back(experts, front or self._front(experts))
        self.front_graph, self.front_out, self.graph = front_graph, front, graph  # front_out: inputs of `graph`
        self.captures += 1


# Add a block's output to every hyper-connection stream
def _inject(h, stream, weights):
    return stream + (h.unsqueeze(-2) * weights.unsqueeze(-1)).flatten(-2)


# The decode step for a model: Qwen4's or the general one. None if it has to run without.
def make_step(model, runtime, config):
    from . import decode_step

    if not decode_step.graphs_enabled(runtime.cache.device):
        return None
    if supported(model, config) is None and os.environ.get("MOE_NO_QWEN4_STEP", "") in ("", "0"):
        return Qwen4Step(model, runtime, config, graphs=True)
    if decode_step.supported(model, config) is None:
        return DecodeStep(model, runtime, config, graphs=True)
    return None
