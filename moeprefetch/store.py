"""Packed on-disk expert store.

Layout of a store directory:
  experts.bin            every expert's weights, one fixed-size record each
  index.json             record layout (see StoreLayout)
  resident.safetensors   all non-expert weights (attention, embeddings, routers, ...)
  config.json, tokenizer files

Each record is [gate_up (2I x H) | down (H x I)] in the model dtype, padded to
a 4 KiB boundary, so loading an expert is a single contiguous read.
"""

from __future__ import annotations

import json
import os
import sys
import threading
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

ALIGN = 4096

DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


@dataclass
class StoreLayout:
    model_type: str
    dtype: str
    hidden: int
    intermediate: int
    num_experts: int
    moe_layers: list[int]
    record_bytes: int  # padded size of one expert record

    @property
    def torch_dtype(self) -> torch.dtype:
        return DTYPES[self.dtype]

    @property
    def elem_size(self) -> int:
        return torch.empty((), dtype=self.torch_dtype).element_size()

    @property
    def gate_up_numel(self) -> int:
        return 2 * self.intermediate * self.hidden

    @property
    def numel(self) -> int:
        return 3 * self.intermediate * self.hidden

    @property
    def payload_bytes(self) -> int:
        return self.numel * self.elem_size

    def offset(self, layer: int, expert: int) -> int:
        slot = self.moe_layers.index(layer) * self.num_experts + expert
        return slot * self.record_bytes

    @property
    def total_bytes(self) -> int:
        return len(self.moe_layers) * self.num_experts * self.record_bytes

    @staticmethod
    def padded(nbytes: int) -> int:
        return (nbytes + ALIGN - 1) // ALIGN * ALIGN

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, path: Path) -> "StoreLayout":
        return cls(**json.loads(path.read_text()))


def split_record(flat: torch.Tensor, layout: StoreLayout) -> tuple[torch.Tensor, torch.Tensor]:
    """View a flat expert record as (gate_up [2I, H], down [H, I])."""
    gu = flat[: layout.gate_up_numel].view(2 * layout.intermediate, layout.hidden)
    down = flat[layout.gate_up_numel : layout.numel].view(layout.hidden, layout.intermediate)
    return gu, down


class ExpertStore:
    """Reads expert records from experts.bin. Thread-safe: one file handle per thread.

    With bypass_page_cache=True the OS file cache is skipped (F_NOCACHE on macOS,
    POSIX_FADV_DONTNEED on Linux) so every miss is a real disk read. Leave it off
    in normal use: the page cache is a free extra tier.
    """

    def __init__(self, root: str | Path, bypass_page_cache: bool = False):
        self.root = Path(root)
        self.layout = StoreLayout.load(self.root / "index.json")
        self.path = self.root / "experts.bin"
        self.bypass_page_cache = bypass_page_cache
        self._local = threading.local()
        self._handles: list = []
        self._lock = threading.Lock()

    def _handle(self):
        f = getattr(self._local, "f", None)
        if f is None:
            f = open(self.path, "rb", buffering=0)
            if self.bypass_page_cache and sys.platform == "darwin":
                import fcntl

                fcntl.fcntl(f.fileno(), 48, 1)  # F_NOCACHE
            self._local.f = f
            with self._lock:
                self._handles.append(f)
        return f

    def read_into(self, layer: int, expert: int, out: torch.Tensor) -> int:
        """Read one record into a uint8 CPU tensor of at least payload_bytes. Returns bytes read."""
        n = self.layout.payload_bytes
        off = self.layout.offset(layer, expert)
        view = memoryview(out.numpy()).cast("B")[:n]
        f = self._handle()
        if hasattr(os, "preadv"):
            got = os.preadv(f.fileno(), [view], off)
        else:  # Windows: per-thread handle, so seek+read is safe
            f.seek(off)
            got = f.readinto(view)
        if got != n:
            raise IOError(f"short read for expert ({layer}, {expert}): {got} of {n} bytes")
        if self.bypass_page_cache and hasattr(os, "posix_fadvise"):
            os.posix_fadvise(f.fileno(), off, n, os.POSIX_FADV_DONTNEED)
        return n

    def read(self, layer: int, expert: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Convenience (slow path, allocates): returns (gate_up, down) on CPU."""
        buf = torch.empty(self.layout.payload_bytes, dtype=torch.uint8)
        self.read_into(layer, expert, buf)
        return split_record(buf.view(self.layout.torch_dtype), self.layout)

    def close(self) -> None:
        with self._lock:
            for f in self._handles:
                f.close()
            self._handles.clear()
        self._local = threading.local()
