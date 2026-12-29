"""Packed on-disk expert store.

Layout of a store directory:
  experts.bin            every expert's weights, one fixed-size record each
  index.json             record layout (see StoreLayout)
  resident.safetensors   all non-expert weights (attention, embeddings, routers, ...)
  checksums.json         CRC32 of the weights (see verify_store)
  config.json, tokenizer files

Each record is [gate_up (2I x H) | down (H x I)] in the model dtype, padded to
a 4 KiB boundary, so loading an expert is a single contiguous read.
Quantized stores (quant="nf4") keep the same element order but store each record as
[4-bit codes | float32 group scales] (see moeprefetch/quant.py); experts stay packed in
every cache tier and are dequantized on the device just before compute.
"""

from __future__ import annotations

import ctypes
import glob
import json
import os
import sys
import threading
import weakref
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

ALIGN = 4096

DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


# A store that is damaged, unfinished or doesn't fit its model
class StoreError(ValueError):
    pass


@dataclass
class StoreLayout:
    """Shape and placement of expert records in experts.bin (saved as index.json)."""

    model_type: str
    dtype: str
    hidden: int
    intermediate: int
    num_experts: int
    moe_layers: list[int]
    record_bytes: int  # padded size of one expert record
    quant: str | None = None  # None = plain `dtype` weights; "nf4" = 4-bit NormalFloat records
    group_size: int = 64  # weights per scale (quantized stores only)

    # Function: torch_dtype
    # Params:
    #     none
    # Returns:
    #     torch.dtype: the store's dtype as a torch dtype (e.g. torch.bfloat16).
    # Description:
    #     Converts the `dtype` string saved in index.json.
    # Usage:
    #     layout.torch_dtype
    @property
    def torch_dtype(self) -> torch.dtype:
        return DTYPES[self.dtype]

    # Function: elem_size
    # Params:
    #     none
    # Returns:
    #     int: bytes per element s (2 for bf16/fp16, 4 for fp32).
    # Description:
    #     Size of one weight value.
    # Usage:
    #     layout.elem_size
    @property
    def elem_size(self) -> int:
        return torch.empty((), dtype=self.torch_dtype).element_size()

    # Function: gate_up_numel
    # Params:
    #     none
    # Returns:
    #     int: elements in the fused gate/up matrix = 2 * I * H.
    # Description:
    #     Where the down projection starts inside a record (in elements).
    # Usage:
    #     flat[: layout.gate_up_numel]
    @property
    def gate_up_numel(self) -> int:
        return 2 * self.intermediate * self.hidden

    # Function: numel
    # Params:
    #     none
    # Returns:
    #     int: elements in one expert = 3 * I * H (gate I*H + up I*H + down H*I).
    # Description:
    #     Size of one expert's weights in elements, without padding.
    # Usage:
    #     torch.empty((slots, layout.numel), dtype=layout.torch_dtype)
    @property
    def numel(self) -> int:
        return 3 * self.intermediate * self.hidden

    # Function: payload_bytes
    # Params:
    #     none
    # Returns:
    #     int: bytes of real data per expert (no padding):
    #         plain store: 3 * I * H * s
    #         NF4 store:   numel / 2 (codes) + 4 * numel / G (float32 scales)
    # Description:
    #     Used for memory budgets: slots = budget_bytes // payload_bytes. Every cache tier
    #     holds records in this form, so a quantized store fits ~3.5x more experts per GB.
    # Usage:
    #     n_slots = int(gb * 2**30 // layout.payload_bytes)
    @property
    def payload_bytes(self) -> int:
        if self.quant:
            return self.numel // 2 + 4 * (self.numel // self.group_size)  # codes + scales
        return self.numel * self.elem_size

    # Function: slot_dtype
    # Params:
    #     none
    # Returns:
    #     torch.dtype: element type of a device cache slot (the model dtype, or uint8 for
    #         quantized records).
    # Description:
    #     Device slots hold records exactly as stored.
    # Usage:
    #     torch.empty((slots, layout.slot_numel), dtype=layout.slot_dtype)
    @property
    def slot_dtype(self) -> torch.dtype:
        return torch.uint8 if self.quant else self.torch_dtype

    # Function: slot_numel
    # Params:
    #     none
    # Returns:
    #     int: elements of slot_dtype per device slot (numel, or payload_bytes if quantized).
    # Description:
    #     slot_numel * size(slot_dtype) == payload_bytes.
    # Usage:
    #     torch.empty((slots, layout.slot_numel), dtype=layout.slot_dtype)
    @property
    def slot_numel(self) -> int:
        return self.payload_bytes if self.quant else self.numel

    # Function: quant_part_offsets
    # Params:
    #     elem_offset (int): where a part starts inside the record, in weights
    #         (gate 0, up I*H, gate_up 0, down 2*I*H).
    # Returns:
    #     (int, int): byte offsets of the part's codes and of its scales inside the record:
    #         codes  = elem_offset / 2
    #         scales = numel / 2 + 4 * elem_offset / G
    # Description:
    #     Parts start on group boundaries, so each can be quantized on its own.
    # Usage:
    #     c_off, s_off = layout.quant_part_offsets(I * H)   # the `up` part
    def quant_part_offsets(self, elem_offset: int) -> tuple[int, int]:
        if elem_offset % self.group_size:
            raise ValueError(f"part offset {elem_offset} is not on a group boundary")
        return elem_offset // 2, self.numel // 2 + 4 * (elem_offset // self.group_size)

    # Function: offset
    # Params:
    #     layer (int): MoE layer index.
    #     expert (int): expert index within the layer.
    # Returns:
    #     int: byte offset of that expert's record in experts.bin.
    # Description:
    #     Records are stored layer by layer, expert by expert:
    #         offset = (position_of(layer in moe_layers) * E + expert) * record_bytes
    # Usage:
    #     f.seek(layout.offset(layer, expert))
    def offset(self, layer: int, expert: int) -> int:
        slot = self.moe_layers.index(layer) * self.num_experts + expert
        return slot * self.record_bytes  # (layer_pos * E + expert) * record_bytes

    # Function: total_bytes
    # Params:
    #     none
    # Returns:
    #     int: size of experts.bin = num_moe_layers * E * record_bytes.
    # Description:
    #     Used to pre-size the file and for default budgets.
    # Usage:
    #     layout.total_bytes / 2**30   # GiB
    @property
    def total_bytes(self) -> int:
        return len(self.moe_layers) * self.num_experts * self.record_bytes

    # Function: padded
    # Params:
    #     nbytes (int): a size in bytes.
    # Returns:
    #     int: nbytes rounded up to a multiple of ALIGN (4096):
    #         padded = ceil(nbytes / 4096) * 4096 = (nbytes + 4095) // 4096 * 4096
    # Description:
    #     Keeps every record 4 KiB-aligned, which unbuffered (page-cache-bypassing) reads need.
    # Usage:
    #     StoreLayout.padded(3 * I * H * s)
    @staticmethod
    def padded(nbytes: int) -> int:
        return (nbytes + ALIGN - 1) // ALIGN * ALIGN  # ceil(nbytes / ALIGN) * ALIGN

    # Function: save
    # Params:
    #     path (Path): where to write index.json.
    # Returns:
    #     None
    # Description:
    #     Writes the layout as pretty-printed JSON.
    # Usage:
    #     layout.save(out / "index.json")
    def save(self, path: Path) -> None:
        # Written under another name first, so index.json is never half finished
        part = path.with_name(path.name + ".part")
        part.write_text(json.dumps(asdict(self), indent=2))
        os.replace(part, path)

    # Function: load
    # Params:
    #     path (Path): an index.json written by save().
    # Returns:
    #     StoreLayout: the layout.
    # Description:
    #     Reads the JSON back into a StoreLayout.
    # Usage:
    #     layout = StoreLayout.load(Path(store) / "index.json")
    @classmethod
    def load(cls, path: Path) -> "StoreLayout":
        if not path.exists():
            raise StoreError(f"{path} is missing: not a store, or its conversion didn't finish. Run convert again.")
        try:
            layout = cls(**json.loads(path.read_text()))
            problem = layout.problem()
        except (ValueError, TypeError, KeyError) as error:
            raise StoreError(f"{path} is damaged: {error}") from error
        if problem:
            raise StoreError(f"{path} is damaged: {problem}")
        return layout

    # What makes this layout impossible, or None
    def problem(self) -> str | None:
        sizes = {"hidden": self.hidden, "intermediate": self.intermediate,
                 "num_experts": self.num_experts, "group_size": self.group_size}
        for name, value in sizes.items():
            if type(value) is not int or value < 1:
                return f"{name} is {value!r}"
        if self.dtype not in DTYPES:
            return f"unknown dtype {self.dtype!r}"
        if self.quant not in (None, "nf4"):
            return f"unknown quant format {self.quant!r}"
        if self.quant and self.intermediate * self.hidden % self.group_size:
            return f"group_size {self.group_size} doesn't divide the expert's weights"
        if not self.moe_layers or len(set(self.moe_layers)) != len(self.moe_layers):
            return f"moe_layers is {self.moe_layers}"
        if self.record_bytes != self.padded(self.payload_bytes):
            return f"record_bytes is {self.record_bytes!r}, expected {self.padded(self.payload_bytes)}"
        return None


# Function: aligned_empty
# Params:
#     rows (int): number of rows (expert slots).
#     row_bytes (int): bytes needed per row; each row is padded to a multiple of ALIGN.
#     pin (bool): allocate page-locked memory (needed for async copies to a CUDA GPU).
# Returns:
#     Tensor uint8 [rows, padded(row_bytes)] whose rows all start on an ALIGN boundary.
# Description:
#     Unbuffered reads on Windows need sector-aligned destination addresses.
#     Over-allocates by ALIGN bytes and skips ahead to the first aligned address:
#         skip = (-address) mod ALIGN
# Usage:
#     host_buf = aligned_empty(host_slots, layout.record_bytes, pin=streams.pin())
def aligned_empty(rows: int, row_bytes: int, pin: bool = False) -> torch.Tensor:
    stride = StoreLayout.padded(row_bytes)
    n = rows * stride + ALIGN
    flat = exact_pinned(n) if pin and n >= EXACT_PIN_MIN else None
    if flat is None:
        flat = torch.empty(n, dtype=torch.uint8, pin_memory=pin)
    skip = -flat.data_ptr() % ALIGN  # bytes to the next multiple of ALIGN
    return flat[skip : skip + rows * stride].view(rows, stride)


# Pinned buffers at least this big skip PyTorch's caching host allocator, which rounds every
# block up to a power of two: a 17 GiB RAM tier committed 32 GiB, and on Windows (commit limit
# = RAM + page file) Qwen4's bf16 store then failed to load ("resource already mapped", access
# violations) with a 24 GB tier.
EXACT_PIN_MIN = 64 << 20
_cudart = None


# Function: exact_pinned
# Params:
#     nbytes (int): buffer size.
# Returns:
#     Tensor uint8 [nbytes], page-locked, from cudaHostAlloc at exactly nbytes (freed with
#     cudaFreeHost once the last view is gone), or None (no CUDA runtime library found, ROCm, or
#     the allocation failed: the caller falls back to torch's pinned allocator).
# Description:
#     cudaHostAlloc with default flags is what torch's allocator uses too: on UVA systems the
#     GPU can read the memory through the host pointer (the sync-free table relies on that).
#     The tensor wraps a NumPy view of the memory; the free is tied to that array, which
#     torch keeps alive as long as any view of the storage exists.
def exact_pinned(nbytes: int):
    global _cudart
    if not torch.cuda.is_available() or torch.version.hip:
        return None
    if _cudart is None:
        _cudart = False
        lib_dir = os.path.join(os.path.dirname(torch.__file__), "lib")
        names = glob.glob(os.path.join(lib_dir, "cudart64_*.dll")) + ["libcudart.so.12", "libcudart.so"]
        for name in names:
            try:
                lib = ctypes.CDLL(name)
                lib.cudaHostAlloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_uint]
                lib.cudaFreeHost.argtypes = [ctypes.c_void_p]
                _cudart = lib
                break
            except (OSError, AttributeError):
                continue
    if not _cudart:
        return None
    import numpy as np

    torch.cuda.init()
    p = ctypes.c_void_p()
    if _cudart.cudaHostAlloc(ctypes.byref(p), nbytes, 0) != 0 or not p.value:
        return None
    arr = np.ctypeslib.as_array((ctypes.c_uint8 * nbytes).from_address(p.value))
    weakref.finalize(arr, _free_pinned, _cudart, p.value)
    return torch.from_numpy(arr)


def _free_pinned(lib, ptr):
    try:
        torch.cuda.synchronize()  # no copy may still be reading it
    except Exception:  # interpreter shutdown: CUDA may already be gone
        pass
    lib.cudaFreeHost(ptr)


class _WinUnbufferedFile:
    """Positional reads with FILE_FLAG_NO_BUFFERING (skips the Windows file cache).

    Offset, length and buffer address must all be sector-aligned. Use one per
    thread: Windows serializes I/O on a synchronous handle."""

    # Function: __init__
    # Params:
    #     path (Path): file to open read-only.
    # Returns:
    #     None
    # Description:
    #     Opens the file through the Win32 API (ctypes) with FILE_FLAG_NO_BUFFERING so reads
    #     bypass the Windows file cache. Raises OSError if the file can't be opened.
    # Usage:
    #     f = _WinUnbufferedFile(store_dir / "experts.bin")   # one per thread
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

    # Function: pread
    # Params:
    #     addr (int): destination memory address (must be ALIGN-aligned).
    #     n (int): bytes to read (must be a multiple of the sector size).
    #     off (int): file offset (must be sector-aligned).
    # Returns:
    #     int: bytes actually read.
    # Description:
    #     Positional read via ReadFile + OVERLAPPED. The 64-bit offset is split into two
    #     32-bit halves: Offset = off & 0xFFFFFFFF, OffsetHigh = off >> 32.
    # Usage:
    #     got = f.pread(buf.data_ptr(), layout.record_bytes, layout.offset(l, e))
    def pread(self, addr: int, n: int, off: int) -> int:
        ct = self._ctypes
        ov = self._ov_type(Offset=off & 0xFFFFFFFF, OffsetHigh=off >> 32)  # low / high 32 bits
        got = ct.c_ulong(0)
        if not self._k32.ReadFile(self._h, addr, n, ct.byref(got), ct.byref(ov)):
            raise ct.WinError(ct.get_last_error())
        return got.value

    # Function: close
    # Params:
    #     none
    # Returns:
    #     None
    # Description:
    #     Closes the Win32 handle; safe to call twice.
    # Usage:
    #     f.close()
    def close(self) -> None:
        if self._h is not None:
            self._k32.CloseHandle(self._h)
            self._h = None


# Function: split_record
# Params:
#     flat (Tensor [>= numel]): one expert record, already viewed in the model dtype.
#     layout (StoreLayout): the store layout (gives I and H).
# Returns:
#     (gate_up [2I, H], down [H, I]): views into `flat`, no copy.
# Description:
#     View a flat expert record as (gate_up [2I, H], down [H, I]).
#     Elements [0, 2IH) are gate_up (gate rows first), [2IH, 3IH) are down.
# Usage:
#     gate_up, down = split_record(dev_buf[slot], layout)
def split_record(flat: torch.Tensor, layout: StoreLayout) -> tuple[torch.Tensor, torch.Tensor]:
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

    # Function: __init__
    # Params:
    #     root (str | Path): store directory (contains index.json and experts.bin).
    #     bypass_page_cache (bool): skip the OS file cache so misses are real disk reads
    #         (benchmarks); leave False for normal use.
    # Returns:
    #     None
    # Description:
    #     Loads the layout. File handles are opened lazily, one per reading thread.
    # Usage:
    #     store = ExpertStore("D:/store/qwen15moe", bypass_page_cache=True)
    def __init__(self, root: str | Path, bypass_page_cache: bool = False):
        self.root = Path(root)
        self.layout = StoreLayout.load(self.root / "index.json")
        self.path = self.root / "experts.bin"
        check_size(self.path, self.layout.total_bytes)
        self.bypass_page_cache = bypass_page_cache
        self._local = threading.local()
        self._handles: list = []
        self._lock = threading.Lock()

    # Function: _handle
    # Params:
    #     none
    # Returns:
    #     file object | _WinUnbufferedFile: this thread's handle to experts.bin.
    # Description:
    #     Opens it on first use: unbuffered Win32 handle on Windows with bypass, F_NOCACHE on
    #     macOS with bypass, a plain unbuffered Python file otherwise. Tracks all handles so
    #     close() can close them.
    # Usage:
    #     internal; f = self._handle()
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

    # Function: read_into
    # Params:
    #     layer (int): MoE layer.
    #     expert (int): expert index.
    #     out (Tensor uint8, CPU): destination with at least payload_bytes bytes
    #         (record_bytes and ALIGN-aligned for the fast path on Windows).
    # Returns:
    #     int: bytes of payload read (payload_bytes).
    # Description:
    #     Read one record into a uint8 CPU tensor. Raises IOError on a short read.
    #     Windows + bypass: reads the whole padded record, directly if `out` is aligned,
    #     otherwise via a bounce buffer. Linux + bypass: drops the pages from the cache
    #     afterwards (POSIX_FADV_DONTNEED).
    # Usage:
    #     store.read_into(layer, expert, host_buf[slot])
    def read_into(self, layer: int, expert: int, out: torch.Tensor) -> int:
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

    # Function: _bounce
    # Params:
    #     none
    # Returns:
    #     Tensor uint8 [record_bytes]: this thread's aligned scratch buffer.
    # Description:
    #     Allocated on first use; used when the caller's buffer isn't aligned for an
    #     unbuffered read.
    # Usage:
    #     internal; dst = self._bounce()
    def _bounce(self) -> torch.Tensor:
        b = getattr(self._local, "bounce", None)
        if b is None:
            b = self._local.bounce = aligned_empty(1, self.layout.record_bytes)[0]
        return b

    # Function: read
    # Params:
    #     layer (int): MoE layer.
    #     expert (int): expert index.
    # Returns:
    #     (gate_up [2I, H], down [H, I]) on CPU in the store dtype (dequantized for NF4 stores).
    # Description:
    #     Convenience (slow path, allocates a new buffer each call).
    # Usage:
    #     gate_up, down = store.read(0, 3)   # tests, debugging
    def read(self, layer: int, expert: int) -> tuple[torch.Tensor, torch.Tensor]:
        layout = self.layout
        buf = torch.empty(layout.payload_bytes, dtype=torch.uint8)
        self.read_into(layer, expert, buf)
        if layout.quant:
            from .quant import dequantize

            return split_record(dequantize(buf, layout.numel, layout.group_size, layout.torch_dtype), layout)
        return split_record(buf.view(layout.torch_dtype), layout)

    # Function: close
    # Params:
    #     none
    # Returns:
    #     None
    # Description:
    #     Closes every thread's file handle. Reads after close() reopen handles lazily.
    # Usage:
    #     store.close()
    def close(self) -> None:
        with self._lock:
            for f in self._handles:
                f.close()
            self._handles.clear()
        self._local = threading.local()


# Catches files that were cut off, or copied only partly
def check_size(path: Path, size: int) -> None:
    if not path.exists():
        raise StoreError(f"{path} is missing")
    found = path.stat().st_size
    if found != size:
        raise StoreError(f"{path} has {found} bytes, expected {size}: it's cut off or belongs to another store")


CHECKSUMS = "checksums.json"
CHUNK_BYTES = 64 << 20  # checksum piece of the other files; experts.bin has one per expert


# CRC32 of every piece of a file
def chunk_checksums(path: Path, chunk_bytes: int) -> list[int]:
    def checksum(start):
        with open(path, "rb", buffering=0) as f:
            f.seek(start)
            return zlib.crc32(f.read(chunk_bytes))

    with ThreadPoolExecutor(8) as pool:
        return list(pool.map(checksum, range(0, path.stat().st_size, chunk_bytes)))


# Checksums of every file that holds weights: {file name: one CRC32 per piece}.
# `known` are checksums that don't have to be computed again.
def store_checksums(root: Path, layout: StoreLayout, known: dict | None = None) -> dict[str, list[int]]:
    sums = {"experts.bin": chunk_checksums(root / "experts.bin", layout.record_bytes)}
    for path in [root / "resident.safetensors", *sorted((root / "tables").glob("*.bin"))]:
        name = path.relative_to(root).as_posix()
        sums[name] = (known or {}).get(name) or chunk_checksums(path, CHUNK_BYTES)
    return sums


# The checksums saved by convert
def load_checksums(root: Path) -> dict[str, list[int]]:
    path = root / CHECKSUMS
    if not path.exists():
        raise StoreError(f"{path} is missing: this store was made before checksums existed. "
                         "Run convert again to get them.")
    try:
        sums = json.loads(path.read_text())
    except ValueError as error:
        raise StoreError(f"{path} is damaged: {error}") from error
    if not isinstance(sums, dict) or "experts.bin" not in sums:
        raise StoreError(f"{path} is damaged")
    return sums


# Read the whole store and compare it with its checksums. Returns one line per problem.
def verify_store(root: str | Path) -> list[str]:
    root = Path(root)
    layout = ExpertStore(root).layout  # checks index.json and the size of experts.bin
    want = load_checksums(root)
    for name in want:
        if not (root / name).exists():
            raise StoreError(f"{root / name} is missing")

    problems = []
    for name, got in store_checksums(root, layout).items():
        saved = want.get(name, [])
        if len(saved) != len(got):
            problems.append(f"{name}: has {len(got)} pieces, expected {len(saved)}")
        for i, (a, b) in enumerate(zip(got, saved)):
            if a == b:
                continue
            if name == "experts.bin":
                position, expert = divmod(i, layout.num_experts)
                problems.append(f"{name}: layer {layout.moe_layers[position]}, expert {expert} is damaged")
            else:
                problems.append(f"{name}: damaged between {i * CHUNK_BYTES} and {(i + 1) * CHUNK_BYTES} bytes")
    return problems
