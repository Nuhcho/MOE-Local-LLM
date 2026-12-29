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


# Shape and placement of the expert records in experts.bin (saved as index.json)
@dataclass
class StoreLayout:
    model_type: str
    dtype: str
    hidden: int
    intermediate: int
    num_experts: int
    moe_layers: list[int]
    record_bytes: int  # padded size of one expert record
    quant: str | None = None  # None = plain `dtype` weights; "nf4" = 4-bit NormalFloat records
    group_size: int = 64  # weights per scale (quantized stores only)

    @property
    def torch_dtype(self) -> torch.dtype:
        return DTYPES[self.dtype]

    # Bytes of one weight
    @property
    def elem_size(self) -> int:
        return torch.empty((), dtype=self.torch_dtype).element_size()

    # Weights in gate and up together: where the down part starts in a record
    @property
    def gate_up_numel(self) -> int:
        return 2 * self.intermediate * self.hidden

    # Weights in one expert, without padding
    @property
    def numel(self) -> int:
        return 3 * self.intermediate * self.hidden

    # Bytes of one expert as stored, without padding. Every cache tier keeps this form.
    @property
    def payload_bytes(self) -> int:
        if self.quant:
            return self.numel // 2 + 4 * (self.numel // self.group_size)  # codes + scales
        return self.numel * self.elem_size

    # VRAM slots hold records exactly as stored
    @property
    def slot_dtype(self) -> torch.dtype:
        return torch.uint8 if self.quant else self.torch_dtype

    # Elements of slot_dtype in one record
    @property
    def slot_numel(self) -> int:
        return self.payload_bytes if self.quant else self.numel

    # Where a part's codes and scales start in a quantized record.
    # Parts start on a group boundary, so each can be quantized on its own.
    def quant_part_offsets(self, elem_offset: int) -> tuple[int, int]:
        if elem_offset % self.group_size:
            raise ValueError(f"part offset {elem_offset} is not on a group boundary")
        return elem_offset // 2, self.numel // 2 + 4 * (elem_offset // self.group_size)

    # Where an expert starts in experts.bin (stored layer by layer, expert by expert)
    def offset(self, layer: int, expert: int) -> int:
        slot = self.moe_layers.index(layer) * self.num_experts + expert
        return slot * self.record_bytes

    # Size of experts.bin
    @property
    def total_bytes(self) -> int:
        return len(self.moe_layers) * self.num_experts * self.record_bytes

    # Round up to 4 KiB: unbuffered reads need aligned records
    @staticmethod
    def padded(nbytes: int) -> int:
        return (nbytes + ALIGN - 1) // ALIGN * ALIGN

    def save(self, path: Path) -> None:
        # Written under another name first, so index.json is never half finished
        part = path.with_name(path.name + ".part")
        part.write_text(json.dumps(asdict(self), indent=2))
        os.replace(part, path)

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


# A [rows, row_bytes] buffer whose rows start on 4 KiB addresses (unbuffered reads need that)
def aligned_empty(rows: int, row_bytes: int, pin: bool = False) -> torch.Tensor:
    stride = StoreLayout.padded(row_bytes)
    total_bytes = rows * stride + ALIGN  # room to skip ahead to an aligned address
    buffer = exact_pinned(total_bytes) if pin and total_bytes >= EXACT_PIN_MIN else None
    if buffer is None:
        buffer = torch.empty(total_bytes, dtype=torch.uint8, pin_memory=pin)
    skip = -buffer.data_ptr() % ALIGN  # bytes to the next aligned address
    return buffer[skip : skip + rows * stride].view(rows, stride)


# Pinned buffers this big skip torch's allocator: it rounds up to a power of two (17 GiB took
# 32 GiB), and on Windows that ran out of commit limit (RAM + page file) and loading failed.
EXACT_PIN_MIN = 64 << 20  # 64 MiB
_cudart = None  # CUDA runtime library: None = not looked for yet, False = not found


# Pinned RAM of exactly this size, or None if CUDA's allocator can't be used.
# Must stay cudaHostAlloc: the GPU reads this memory through its CPU address (sync-free table).
def exact_pinned(nbytes: int):
    global _cudart
    if not torch.cuda.is_available() or torch.version.hip:
        return None
    if _cudart is None:
        # Find the CUDA runtime that ships with torch
        _cudart = False
        lib_dir = os.path.join(os.path.dirname(torch.__file__), "lib")
        lib_names = (glob.glob(os.path.join(lib_dir, "cudart64_*.dll"))
                     + ["libcudart.so.12", "libcudart.so"])
        for name in lib_names:
            try:
                library = ctypes.CDLL(name)
                library.cudaHostAlloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t,
                                                  ctypes.c_uint]
                library.cudaFreeHost.argtypes = [ctypes.c_void_p]
                _cudart = library
                break
            except (OSError, AttributeError):
                continue
    if not _cudart:
        return None
    import numpy as np

    torch.cuda.init()
    pointer = ctypes.c_void_p()
    if _cudart.cudaHostAlloc(ctypes.byref(pointer), nbytes, 0) != 0 or not pointer.value:
        return None
    # Freed when the array goes away; torch keeps the array alive as long as any view exists
    array = np.ctypeslib.as_array((ctypes.c_uint8 * nbytes).from_address(pointer.value))
    weakref.finalize(array, _free_pinned, _cudart, pointer.value)
    return torch.from_numpy(array)


# Give the pinned memory back to CUDA
def _free_pinned(library, address):
    try:
        torch.cuda.synchronize()  # no copy may still be reading it
    except Exception:  # interpreter shutdown: CUDA may already be gone
        pass
    library.cudaFreeHost(address)


# Reads that skip the Windows file cache (FILE_FLAG_NO_BUFFERING).
# Offset, length and address must be 4 KiB-aligned. One per thread: Windows runs reads on
# the same handle one after another.
class _WinUnbufferedFile:
    def __init__(self, path: Path):
        import ctypes
        from ctypes import wintypes

        class OVERLAPPED(ctypes.Structure):
            _fields_ = [("Internal", ctypes.c_size_t), ("InternalHigh", ctypes.c_size_t),
                        ("Offset", wintypes.DWORD), ("OffsetHigh", wintypes.DWORD),
                        ("hEvent", wintypes.HANDLE)]

        # Declare the Win32 functions
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateFileW.restype = wintypes.HANDLE
        kernel32.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                                         wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
        kernel32.ReadFile.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD,
                                      ctypes.POINTER(wintypes.DWORD), ctypes.POINTER(OVERLAPPED)]
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]

        # Open the file
        GENERIC_READ, FILE_SHARE_READ, OPEN_EXISTING = 0x80000000, 0x1, 3
        FILE_FLAG_NO_BUFFERING, FILE_FLAG_RANDOM_ACCESS = 0x20000000, 0x10000000
        handle = kernel32.CreateFileW(str(path), GENERIC_READ, FILE_SHARE_READ, None, OPEN_EXISTING,
                                      FILE_FLAG_NO_BUFFERING | FILE_FLAG_RANDOM_ACCESS, None)
        if handle is None or handle == ctypes.c_void_p(-1).value:
            raise ctypes.WinError(ctypes.get_last_error())
        self._ctypes, self._kernel32, self._overlapped_type, self._file_handle = ctypes, kernel32, OVERLAPPED, handle

    # Read nbytes at offset into the memory at address, and return how many bytes were read
    def pread(self, address: int, nbytes: int, offset: int) -> int:
        ctypes = self._ctypes
        overlapped = self._overlapped_type(Offset=offset & 0xFFFFFFFF, OffsetHigh=offset >> 32)  # low / high 32 bits
        bytes_read = ctypes.c_ulong(0)
        if not self._kernel32.ReadFile(self._file_handle, address, nbytes, ctypes.byref(bytes_read),
                                        ctypes.byref(overlapped)):
            raise ctypes.WinError(ctypes.get_last_error())
        return bytes_read.value

    # Safe to call twice
    def close(self) -> None:
        if self._file_handle is not None:
            self._kernel32.CloseHandle(self._file_handle)
            self._file_handle = None


# Split an expert record into gate_up (2I, H), gate rows first, and down (H, I)
def split_record(record: torch.Tensor, layout: StoreLayout) -> tuple[torch.Tensor, torch.Tensor]:
    gate_up = record[: layout.gate_up_numel].view(2 * layout.intermediate, layout.hidden)
    down = record[layout.gate_up_numel : layout.numel].view(layout.hidden, layout.intermediate)
    return gate_up, down


# Reads expert records from experts.bin. Thread-safe: one file handle per thread.
# With bypass_page_cache every read really goes to disk (for benchmarks). Leave it off in
# normal use: the OS file cache is a free extra tier.
class ExpertStore:
    def __init__(self, root: str | Path, bypass_page_cache: bool = False):
        self.root = Path(root)
        self.layout = StoreLayout.load(self.root / "index.json")

        self.path = self.root / "experts.bin"
        check_size(self.path, self.layout.total_bytes)
        self.bypass_page_cache = bypass_page_cache

        # File handles, opened on first use
        self._local = threading.local()
        self._handles: list = []
        self._lock = threading.Lock()

    # This thread's file handle, kept in a list so close() can close them all
    def _handle(self):
        file = getattr(self._local, "file", None)
        if file is None and self.bypass_page_cache and sys.platform == "win32":
            file = self._local.file = _WinUnbufferedFile(self.path)
            with self._lock:
                self._handles.append(file)
        elif file is None:
            file = open(self.path, "rb", buffering=0)
            if self.bypass_page_cache and sys.platform == "darwin":
                import fcntl

                fcntl.fcntl(file.fileno(), 48, 1)  # F_NOCACHE
            self._local.file = file
            with self._lock:
                self._handles.append(file)
        return file

    # Read one expert into a uint8 CPU tensor. Raises IOError if the file is too short.
    def read_into(self, layer: int, expert: int, out: torch.Tensor) -> int:
        nbytes = self.layout.payload_bytes
        offset = self.layout.offset(layer, expert)
        file = self._handle()

        # Windows without the file cache: read the whole padded record, through a second buffer
        # if `out` isn't aligned
        if isinstance(file, _WinUnbufferedFile):
            record_bytes = self.layout.record_bytes
            direct = out.numel() >= record_bytes and out.data_ptr() % ALIGN == 0
            target = out if direct else self._bounce()
            bytes_read = file.pread(target.data_ptr(), record_bytes, offset)
            if bytes_read != record_bytes:
                raise IOError(f"short read for expert ({layer}, {expert}): {bytes_read} of {record_bytes} bytes")
            if not direct:
                out[:nbytes].copy_(target[:nbytes])
            return nbytes

        view = memoryview(out.numpy()).cast("B")[:nbytes]
        if hasattr(os, "preadv"):
            bytes_read = os.preadv(file.fileno(), [view], offset)
        else:  # Windows: per-thread handle, so seek+read is safe
            file.seek(offset)
            bytes_read = file.readinto(view)
        if bytes_read != nbytes:
            raise IOError(f"short read for expert ({layer}, {expert}): {bytes_read} of {nbytes} bytes")

        # Linux: drop the pages from the file cache again
        if self.bypass_page_cache and hasattr(os, "posix_fadvise"):
            os.posix_fadvise(file.fileno(), offset, nbytes, os.POSIX_FADV_DONTNEED)
        return nbytes

    # This thread's aligned buffer, for reads into an unaligned one
    def _bounce(self) -> torch.Tensor:
        buffer = getattr(self._local, "bounce", None)
        if buffer is None:
            buffer = self._local.bounce = aligned_empty(1, self.layout.record_bytes)[0]
        return buffer

    # Read one expert into new tensors (slow, only for tests and tools)
    def read(self, layer: int, expert: int) -> tuple[torch.Tensor, torch.Tensor]:
        layout = self.layout
        record = torch.empty(layout.payload_bytes, dtype=torch.uint8)
        self.read_into(layer, expert, record)
        if layout.quant:
            from .quant import dequantize

            return split_record(dequantize(record, layout.numel, layout.group_size, layout.torch_dtype), layout)
        return split_record(record.view(layout.torch_dtype), layout)

    # Close every thread's file. Reading again opens new ones.
    def close(self) -> None:
        with self._lock:
            for file in self._handles:
                file.close()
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
