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


def aligned_empty(rows: int, row_bytes: int, pin: bool = False) -> torch.Tensor:
    """uint8 [rows, row_bytes] whose rows all start on an ALIGN boundary.

    Unbuffered reads on Windows need sector-aligned destination addresses."""
    stride = StoreLayout.padded(row_bytes)
    flat = torch.empty(rows * stride + ALIGN, dtype=torch.uint8, pin_memory=pin)
    skip = -flat.data_ptr() % ALIGN
    return flat[skip : skip + rows * stride].view(rows, stride)


class _WinUnbufferedFile:
    """Positional reads with FILE_FLAG_NO_BUFFERING (skips the Windows file cache).

    Offset, length and buffer address must all be sector-aligned. Use one per
    thread: Windows serializes I/O on a synchronous handle."""

    def __init__(self, path: Path):
        import ctypes
        from ctypes import wintypes

        class OVERLAPPED(ctypes.Structure):
            _fields_ = [("Internal", ctypes.c_size_t), ("InternalHigh", ctypes.c_size_t),
                        ("Offset", wintypes.DWORD), ("OffsetHigh", wintypes.DWORD),
                        ("hEvent", wintypes.HANDLE)]

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateFileW.restype = wintypes.HANDLE
        k32.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                                    wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
        k32.ReadFile.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD,
                                 ctypes.POINTER(wintypes.DWORD), ctypes.POINTER(OVERLAPPED)]
        k32.CloseHandle.argtypes = [wintypes.HANDLE]
        GENERIC_READ, FILE_SHARE_READ, OPEN_EXISTING = 0x80000000, 0x1, 3
        FILE_FLAG_NO_BUFFERING, FILE_FLAG_RANDOM_ACCESS = 0x20000000, 0x10000000
        h = k32.CreateFileW(str(path), GENERIC_READ, FILE_SHARE_READ, None, OPEN_EXISTING,
                            FILE_FLAG_NO_BUFFERING | FILE_FLAG_RANDOM_ACCESS, None)
        if h is None or h == ctypes.c_void_p(-1).value:
            raise ctypes.WinError(ctypes.get_last_error())
        self._ctypes, self._k32, self._ov_type, self._h = ctypes, k32, OVERLAPPED, h

    def pread(self, addr: int, n: int, off: int) -> int:
        ct = self._ctypes
        ov = self._ov_type(Offset=off & 0xFFFFFFFF, OffsetHigh=off >> 32)
        got = ct.c_ulong(0)
        if not self._k32.ReadFile(self._h, addr, n, ct.byref(got), ct.byref(ov)):
            raise ct.WinError(ct.get_last_error())
        return got.value

    def close(self) -> None:
        if self._h is not None:
            self._k32.CloseHandle(self._h)
            self._h = None


def split_record(flat: torch.Tensor, layout: StoreLayout) -> tuple[torch.Tensor, torch.Tensor]:
    """View a flat expert record as (gate_up [2I, H], down [H, I])."""
    gu = flat[: layout.gate_up_numel].view(2 * layout.intermediate, layout.hidden)
    down = flat[layout.gate_up_numel : layout.numel].view(layout.hidden, layout.intermediate)
    return gu, down


class ExpertStore:
    """Reads expert records from experts.bin. Thread-safe: one file handle per thread.

    With bypass_page_cache=True the OS file cache is skipped (F_NOCACHE on macOS,
    POSIX_FADV_DONTNEED on Linux, FILE_FLAG_NO_BUFFERING on Windows) so every miss
    is a real disk read. Leave it off in normal use: the page cache is a free extra tier.

    Windows unbuffered reads fetch the whole padded record and need an aligned
    destination; buffers from aligned_empty(..., record_bytes) take the direct
    path, anything else goes through a per-thread bounce buffer.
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
        if f is None and self.bypass_page_cache and sys.platform == "win32":
            f = self._local.f = _WinUnbufferedFile(self.path)
            with self._lock:
                self._handles.append(f)
        elif f is None:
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
        f = self._handle()
        if isinstance(f, _WinUnbufferedFile):
            rb = self.layout.record_bytes
            direct = out.numel() >= rb and out.data_ptr() % ALIGN == 0
            dst = out if direct else self._bounce()
            got = f.pread(dst.data_ptr(), rb, off)
            if got != rb:
                raise IOError(f"short read for expert ({layer}, {expert}): {got} of {rb} bytes")
            if not direct:
                out[:n].copy_(dst[:n])
            return n
        view = memoryview(out.numpy()).cast("B")[:n]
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

    def _bounce(self) -> torch.Tensor:
        b = getattr(self._local, "bounce", None)
        if b is None:
            b = self._local.bounce = aligned_empty(1, self.layout.record_bytes)[0]
        return b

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
