"""Embedding tables too big for memory, read from disk a few rows at a time.

Qwen4-MoE's hashed n-gram embedding (one PLE layer) has 160M rows x 128 (38 GB bf16) but each
token looks up only 16 rows (4 KB). The converter writes it as raw rows (tables/<module>.bin,
described in tables/tables.json); DiskEmbedding memory-maps the file and gathers the rows on the
CPU, so only the pages that are touched get read (the OS page cache keeps hot ones).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .store import DTYPES, StoreError, check_size


class DiskEmbedding(nn.Module):
    """nn.Embedding look-alike over a memory-mapped [rows, dim] file (no parameters)."""

    # Function: __init__
    # Params:
    #     path (Path): the raw table file.  rows, dim (int): its shape.  dtype (str): store dtype name.
    def __init__(self, path: Path, rows: int, dim: int, dtype: str):
        super().__init__()
        self.path, self.num_embeddings, self.embedding_dim = Path(path), rows, dim
        self.dtype = DTYPES[dtype]
        # numpy has no bfloat16: map 2-byte types as int16 and reinterpret the gathered rows
        np_dt = {2: np.int16, 4: np.float32}[torch.empty((), dtype=self.dtype).element_size()]
        self.table = np.memmap(self.path, dtype=np_dt, mode="r", shape=(rows, dim))

    @property
    def weight(self) -> torch.Tensor:
        # HF's n-gram embedding looks up on `ngram_embedding.weight.device` and moves the rows to
        # the activations' device itself: an empty CPU tensor sends the ids here on the CPU
        return torch.empty(0, self.embedding_dim, dtype=self.dtype)

    # Function: forward
    # Params:
    #     ids (LongTensor [...]): row indices (any device).
    # Returns:
    #     Tensor [..., dim] on ids' device, dtype of the table.
    # Description:
    #     Gathers the rows from the memory map on the host (ids on the GPU cost a sync). Same
    #     values as nn.Embedding over the full table.
    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        flat = ids.reshape(-1).cpu().numpy()
        rows = torch.from_numpy(np.ascontiguousarray(self.table[flat])).view(self.dtype)
        return rows.view(*ids.shape, self.embedding_dim).to(ids.device)


# Function: load_tables
# Params:
#     store_dir (Path): an expert store.
# Returns:
#     dict[str, DiskEmbedding]: module path -> table, empty if the store has none.
def load_tables(store_dir: Path) -> dict[str, DiskEmbedding]:
    meta_path = Path(store_dir) / "tables" / "tables.json"
    if not meta_path.exists():
        return {}
    try:
        meta = json.loads(meta_path.read_text())
        for m in meta.values():
            row_bytes = m["dim"] * torch.empty((), dtype=DTYPES[m["dtype"]]).element_size()
            check_size(meta_path.parent / m["file"], m["rows"] * row_bytes)
    except StoreError:
        raise
    except (ValueError, TypeError, KeyError, AttributeError) as error:
        raise StoreError(f"{meta_path} is damaged: {error!r}") from error
    return {name: DiskEmbedding(meta_path.parent / m["file"], m["rows"], m["dim"], m["dtype"])
            for name, m in meta.items()}
