"""Counters for cache behaviour and prefetch quality."""

from __future__ import annotations

from dataclasses import dataclass, fields


@dataclass
class Metrics:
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

    # predictor accuracy (decode only): of the experts each layer needed, how many were predicted
    pred_demand: int = 0
    pred_hits: int = 0

    bytes_read: int = 0
    disk_reads: int = 0
    tokens: int = 0
    prefill_s: float = 0.0
    decode_s: float = 0.0

    def reset(self) -> None:
        for f in fields(self):
            setattr(self, f.name, f.default)

    @property
    def lookups(self) -> int:
        return self.device_hits + self.late_prefetch + self.host_hits + self.misses

    @property
    def hit_rate(self) -> float:
        return self.device_hits / self.lookups if self.lookups else 0.0

    @property
    def prefetch_precision(self) -> float:
        done = self.prefetch_used + self.prefetch_wasted
        return self.prefetch_used / done if done else 0.0

    @property
    def pred_recall(self) -> float:
        return self.pred_hits / self.pred_demand if self.pred_demand else 0.0

    @property
    def decode_tps(self) -> float:
        return self.tokens / self.decode_s if self.decode_s else 0.0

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
            "pred_recall": round(self.pred_recall, 4),
            "gb_read": round(self.bytes_read / 1e9, 3),
            "tokens": self.tokens,
            "prefill_s": round(self.prefill_s, 3),
            "decode_tok_s": round(self.decode_tps, 2),
        }
