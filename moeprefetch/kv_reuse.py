"""Going back to an earlier point of a conversation, so the next message only reads what's new.

Keys and values are one row per token, so going back just means dropping the last rows. Linear
attention (Qwen4) keeps a running state instead, which can't be undone: for those layers a copy
of the state is saved at the end of every prompt.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from transformers import DynamicCache
from transformers.cache_utils import (DynamicCompressedLayer, DynamicLayer, LinearAttentionLayer,
                                      StaticCompressedLayer)

from .kv import KVLayer

INDEXER = "indexer"  # transformers' name for the compressed keys

LINEAR_FIELDS = ("conv_kernel_size", "is_conv_states_initialized", "is_recurrent_states_initialized",
                 "has_previous_state")


# What can't be cut out of the cache later: everything except the keys and values
@dataclass
class SavedState:
    tokens: list[int]  # the text up to this point
    layers: list[dict]
    logits: torch.Tensor | None = None  # what the model said here, to answer the same prompt again


# Can this cache go back to any token?
def can_crop(kv) -> bool:
    return all(type(layer) in (KVLayer, DynamicLayer) for layer in kv.layers)


# Can its state be saved?
def can_save(kv) -> bool:
    for layer in kv.layers:
        if type(layer) in (DynamicCompressedLayer, StaticCompressedLayer):
            if set(layer.compressed_states) != {INDEXER}:
                return False
        elif type(layer) not in (DynamicLayer, LinearAttentionLayer):
            return False
    return True


# How many tokens at the start are the same
def common_prefix(a: list[int], b: list[int]) -> int:
    length = min(len(a), len(b))
    if a[:length] == b[:length]:
        return length
    return next(i for i in range(length) if a[i] != b[i])


# Copy the state after `tokens` to `device`
def save(kv, tokens: list[int], device) -> SavedState:
    copy = lambda tensor: None if tensor is None else tensor.to(device, copy=True)
    layers = []
    for layer in kv.layers:
        state = {}
        if isinstance(layer, LinearAttentionLayer):
            state["conv_states"] = {i: copy(tensor) for i, tensor in layer.conv_states.items()}
            state["recurrent_states"] = {i: copy(tensor) for i, tensor in layer.recurrent_states.items()}
            state.update({name: dict(getattr(layer, name)) for name in LINEAR_FIELDS})
        elif type(layer) is not DynamicLayer:
            # The last group may be unfinished, so later tokens change it
            tail = layer.compression_tails[INDEXER]
            groups = -(-len(tokens) // tail.shape[1])
            state["compressed"] = copy(layer.compressed_states[INDEXER][:, :groups])
            state["tail"] = copy(tail)
        layers.append(state)
    return SavedState(list(tokens), layers)


# A cache as it was at `saved`. `kv` is the conversation's current cache, for the keys and values.
def restore(config, kv, saved: SavedState) -> DynamicCache:
    length = len(saved.tokens)
    cache = DynamicCache(config=config)
    for old, new, state in zip(kv.layers, cache.layers, saved.layers):
        device = old.device
        copy = lambda tensor: None if tensor is None else tensor.to(device, copy=True)

        if isinstance(old, LinearAttentionLayer):
            new.conv_states = {i: copy(tensor) for i, tensor in state["conv_states"].items()}
            new.recurrent_states = {i: copy(tensor) for i, tensor in state["recurrent_states"].items()}
            for name in LINEAR_FIELDS:
                setattr(new, name, dict(state[name]))
            new.device, new.dtype = old.device, old.dtype
            new.cumulative_length_linear = torch.tensor(length, device=device)
            continue

        new.lazy_initialization(old.keys, old.values)
        new.keys = old.keys[:, :, :length].clone()
        new.values = old.values[:, :, :length].clone()
        if type(old) is not DynamicLayer:
            new.compressed_states[INDEXER] = copy(state["compressed"])
            new.compression_tails[INDEXER] = copy(state["tail"])
    return cache
