"""Embedding tables too big for memory, read from disk a few rows at a time.

Qwen4-MoE's hashed n-gram embedding (one PLE layer) has 160M rows x 128 (38 GB bf16) but each
token looks up only 16 rows (4 KB). The converter writes it as raw rows (tables/<module>.bin,
described in tables/tables.json); DiskEmbedding memory-maps the file and gathers the rows on the
CPU, so only the pages that are touched get read (the OS page cache keeps hot ones).
"""

from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .store import DTYPES, StoreError, check_size

READERS = 8  # rows read at the same time: rows not in the OS cache each wait for the SSD, which answers many at once


# Works like nn.Embedding, but reads its rows from a file on disk (no parameters)
class DiskEmbedding(nn.Module):
    def __init__(self, path: Path, rows: int, dim: int, dtype: str):
        super().__init__()
        self.path, self.num_embeddings, self.embedding_dim = Path(path), rows, dim
        self.dtype = DTYPES[dtype]
        # numpy has no bfloat16: read 2-byte types as int16 and reinterpret the rows later
        numpy_dtype = {2: np.int16, 4: np.float32}[torch.empty((), dtype=self.dtype).element_size()]
        self.table = np.memmap(self.path, dtype=numpy_dtype, mode="r", shape=(rows, dim))
        self.row_bytes = dim * torch.empty((), dtype=self.dtype).element_size()
        self._readers = None
        self._handles = threading.local()
        self._open: list = []  # every reader's file, to close them

    @property
    def weight(self) -> torch.Tensor:
        # HF looks the ids up on `weight.device`: an empty CPU tensor makes it send them here
        return torch.empty(0, self.embedding_dim, dtype=self.dtype)

    # Look the rows up on the CPU (ids on the GPU cost a sync)
    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        flat_ids = ids.reshape(-1).cpu().numpy()
        rows = torch.from_numpy(np.ascontiguousarray(self.table[flat_ids])).view(self.dtype)
        return rows.view(*ids.shape, self.embedding_dim).to(ids.device)


    # A few rows into `out` (one row of bytes per id), read in parallel
    def read_rows(self, ids: list[int], out: np.ndarray) -> None:
        if self._readers is None:
            self._readers = ThreadPoolExecutor(READERS, thread_name_prefix="table")
        groups = [range(start, len(ids), READERS) for start in range(min(READERS, len(ids)))]
        for _ in self._readers.map(lambda rows: self._read(ids, out, rows), groups):
            pass

    def _read(self, ids, out, rows) -> None:
        handle = getattr(self._handles, "file", None)
        if handle is None:
            handle = self._handles.file = open(self.path, "rb", buffering=0)
            self._open.append(handle)
        for row in rows:
            if not 0 <= ids[row] < self.num_embeddings:
                raise IndexError(f"row {ids[row]} of a table with {self.num_embeddings} rows")
            handle.seek(ids[row] * self.row_bytes)
            if handle.readinto(memoryview(out[row])) != self.row_bytes:
                raise StoreError(f"{self.path} ends early")

    def close(self) -> None:
        if self._readers is not None:
            self._readers.shutdown()
            self._readers = None
        for handle in self._open:
            handle.close()
        self._open.clear()
        self._handles = threading.local()


# All disk tables of a store, by module name
def load_tables(store_dir: Path) -> dict[str, DiskEmbedding]:
    meta_path = Path(store_dir) / "tables" / "tables.json"
    if not meta_path.exists():
        return {}
    try:
        meta = json.loads(meta_path.read_text())
        for table in meta.values():
            row_bytes = table["dim"] * torch.empty((), dtype=DTYPES[table["dtype"]]).element_size()
            check_size(meta_path.parent / table["file"], table["rows"] * row_bytes)
    except StoreError:
        raise
    except (ValueError, TypeError, KeyError, AttributeError) as error:
        raise StoreError(f"{meta_path} is damaged: {error!r}") from error
    return {name: DiskEmbedding(meta_path.parent / table["file"], table["rows"], table["dim"], table["dtype"])
            for name, table in meta.items()}
