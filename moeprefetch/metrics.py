"""Counters for cache behaviour and prefetch quality."""

from __future__ import annotations

from dataclasses import dataclass, fields


@dataclass
class Metrics:
    """All counters for one model. Every demand lookup lands in exactly one of
    device_hits / late_prefetch / host_hits / misses."""

    # demand lookups (an expert the router actually picked)
    device_hits: int = 0  # already on the device: no wait
    late_prefetch: int = 0  # prefetch in flight but not finished: partial wait
    host_hits: int = 0  # in host RAM, needed a host->device copy
    misses: int = 0  # read from disk on demand
    stall_s: float = 0.0  # wall time spent blocked waiting for weights

    # prefetch accounting
    prefetch_issued: int = 0  # prefetches that caused new work (disk read or copy)
    prefetch_used: int = 0  # ...that were used by a later demand lookup
    prefetch_wasted: int = 0  # ...evicted before being used
    host_prefetch: int = 0  # disk -> RAM only reads for guesses >= 2 layers ahead (#7)
    host_prefetch_used: int = 0  # ...later needed in VRAM (promoted by a prefetch or a demand lookup)
    evictions: int = 0  # experts removed from VRAM (prefetch, demand or rebalancing)

    # predictor accuracy (decode only): of the experts each layer needed, how many were predicted
    pred_demand: int = 0
    pred_hits: int = 0
    swaps: int = 0  # sync-free rebalancing: experts moved RAM -> VRAM (cache.rebalance)

    # KV cache streaming (StreamingKVCache; all zero with the plain DynamicCache)
    kv_steps: int = 0  # forward steps (1 prefill + 1 per decoded token)
    kv_spilled_layer_steps: int = 0  # sum over steps of layers kept in RAM instead of VRAM
    kv_bytes_h2d: int = 0  # KV streamed RAM -> VRAM
    kv_bytes_d2h: int = 0  # new KV tokens written back VRAM -> RAM

    bytes_read: int = 0
    disk_reads: int = 0
    tokens: int = 0
    prefill_s: float = 0.0
    decode_s: float = 0.0

    # Function: reset
    # Params:
    #     none
    # Returns:
    #     None
    # Description:
    #     Sets every counter back to its default (0).
    # Usage:
    #     engine.metrics.reset()   # between benchmark runs on the same engine
    def reset(self) -> None:
        for f in fields(self):
            setattr(self, f.name, f.default)

    # Function: lookups
    # Params:
    #     none
    # Returns:
    #     int: total demand lookups = device_hits + late_prefetch + host_hits + misses.
    # Description:
    #     Number of times compute asked for an expert.
    # Usage:
    #     metrics.lookups
    @property
    def lookups(self) -> int:
        return self.device_hits + self.late_prefetch + self.host_hits + self.misses

    # Function: hit_rate
    # Params:
    #     none
    # Returns:
    #     float: device_hits / lookups (0 if there were no lookups).
    # Description:
    #     Fraction of lookups that found the expert already on the device. Depends on the
    #     cache budget as well as on the predictor.
    # Usage:
    #     metrics.hit_rate
    @property
    def hit_rate(self) -> float:
        return self.device_hits / self.lookups if self.lookups else 0.0

    # Function: prefetch_precision
    # Params:
    #     none
    # Returns:
    #     float: prefetch_used / (prefetch_used + prefetch_wasted).
    # Description:
    #     Of the prefetches whose fate is known, the fraction that were used.
    #     Prefetches still waiting on the device aren't counted.
    # Usage:
    #     metrics.prefetch_precision
    @property
    def prefetch_precision(self) -> float:
        done = self.prefetch_used + self.prefetch_wasted
        return self.prefetch_used / done if done else 0.0

    # Function: pred_recall
    # Params:
    #     none
    # Returns:
    #     float: pred_hits / pred_demand.
    # Description:
    #     Of the experts each layer needed while decoding, the fraction the predictor had
    #     named in advance. Independent of cache size: measures the predictor alone.
    # Usage:
    #     metrics.pred_recall
    @property
    def pred_recall(self) -> float:
        return self.pred_hits / self.pred_demand if self.pred_demand else 0.0

    # Function: decode_tps
    # Params:
    #     none
    # Returns:
    #     float: generated tokens / decode seconds (prefill excluded).
    # Description:
    #     Decode throughput in tokens per second.
    # Usage:
    #     metrics.decode_tps
    @property
    def decode_tps(self) -> float:
        return self.tokens / self.decode_s if self.decode_s else 0.0

    # Function: summary
    # Params:
    #     none
    # Returns:
    #     dict: the main counters and derived rates, rounded, ready to print as JSON.
    #     gb_read = bytes_read / 1e9.
    # Description:
    #     What `generate --stats` prints and what `bench` puts in each row.
    # Usage:
    #     print(json.dumps(engine.metrics.summary(), indent=2))
    def summary(self) -> dict:
        return {
            "lookups": self.lookups,
            "hit_rate": round(self.hit_rate, 4),
            "device_hits": self.device_hits,
            "late_prefetch": self.late_prefetch,
            "host_hits": self.host_hits,
            "misses": self.misses,
            "stall_s": round(self.stall_s, 3),
            "prefetch_issued": self.prefetch_issued,
            "prefetch_precision": round(self.prefetch_precision, 4),
            "prefetch_wasted": self.prefetch_wasted,
            "host_prefetch": self.host_prefetch,
            "host_prefetch_used": self.host_prefetch_used,
            "evictions": self.evictions,
            "pred_recall": round(self.pred_recall, 4),
            "swaps": self.swaps,
            "gb_read": round(self.bytes_read / 1e9, 3),
            "tokens": self.tokens,
            "prefill_s": round(self.prefill_s, 3),
            "decode_tok_s": round(self.decode_tps, 2),
            "kv_spilled_layers": round(self.kv_spilled_layers, 2),
            "kv_gb_h2d": round(self.kv_bytes_h2d / 1e9, 3),
        }

    # Function: kv_spilled_layers
    # Params:
    #     none
    # Returns:
    #     float: average layers whose KV lived in RAM per forward step
    #         = kv_spilled_layer_steps / kv_steps   (0 if there were no steps).
    # Description:
    #     0 means the whole KV cache fit in its VRAM budget.
    # Usage:
    #     engine.metrics.kv_spilled_layers
    @property
    def kv_spilled_layers(self) -> float:
        return self.kv_spilled_layer_steps / self.kv_steps if self.kv_steps else 0.0
