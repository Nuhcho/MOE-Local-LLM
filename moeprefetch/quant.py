"""NF4 (4-bit NormalFloat) expert quantization.

NF4 comes from QLoRA (Dettmers et al., 2023). Each group of G consecutive weights is
scaled by its largest magnitude, and every scaled weight is replaced by the nearest of
16 fixed levels. The levels are quantiles of a normal distribution, so they sit close
together near 0, where most weights are:
    a_g    = max_{i in g} |w_i|                       one float32 scale per group
    code_i = argmin_k | w_i / a_g - NF4[k] |          4 bits per weight
    w'_i   = a_g * NF4[code_i]                        dequantized value

A quantized expert record (see StoreLayout) is
    [ codes: numel/2 bytes | absmax: numel/G float32 ]
with two codes per byte: element 2k in the low nibble and element 2k+1 in the high nibble.
That is 4 + 32/G bits per weight (4.5 for G = 64), against 16 for bf16.
"""

from __future__ import annotations

import torch

from . import nf4_kernel

# The 16 NF4 levels, exactly as in bitsandbytes and the QLoRA paper
NF4 = torch.tensor([
    -1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
    -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
    0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224,
    0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0,
], dtype=torch.float32)

# Halfway between neighbouring levels
_MIDPOINTS = (NF4[:-1] + NF4[1:]) / 2

QUANT_FORMATS = ("nf4",)


# Two 4-bit codes per byte, the first in the low half
def pack_nibbles(codes: torch.Tensor) -> torch.Tensor:
    if codes.numel() % 2:
        raise ValueError("need an even number of codes to pack")
    pairs = codes.reshape(-1, 2).to(torch.uint8)
    return pairs[:, 0] | (pairs[:, 1] << 4)


def unpack_nibbles(packed: torch.Tensor) -> torch.Tensor:
    return torch.stack([packed & 0xF, packed >> 4], dim=-1).reshape(-1)


# Quantize to packed NF4 codes and one float32 scale per group.
# The largest weight of each group comes back exactly.
def nf4_quantize(weights: torch.Tensor, group_size: int = 64) -> tuple[torch.Tensor, torch.Tensor]:
    flat = weights.reshape(-1).float()
    if flat.numel() % group_size:
        raise ValueError(f"{flat.numel()} weights are not a multiple of the group size {group_size}")
    groups = flat.view(-1, group_size)
    absmax = groups.abs().amax(dim=1)
    scales = torch.where(absmax == 0, torch.ones_like(absmax), absmax)  # all-zero groups
    scaled = groups / scales[:, None]  # -1 to 1
    codes = torch.bucketize(scaled, _MIDPOINTS.to(scaled.device))  # nearest level
    return pack_nibbles(codes.reshape(-1)), absmax


# The two levels for each possible byte, so unpacking is a single lookup
def _pair_table(device) -> torch.Tensor:
    byte = torch.arange(256)
    return torch.stack([NF4[byte & 0xF], NF4[byte >> 4]], dim=1).to(device)


# A quantized record's packed codes and float32 scales
def split_quant_record(record: torch.Tensor, numel: int, group_size: int):
    code_bytes = numel // 2
    return record[:code_bytes], record[code_bytes : code_bytes + 4 * (numel // group_size)].view(torch.float32)


# Unpacks quantized expert records on one device
class Dequantizer:
    def __init__(self, numel: int, group_size: int, device, fused: bool | None = None):
        self.numel, self.group_size = numel, group_size
        self.table = _pair_table(device)
        self.levels = NF4.to(device)
        self.fused = fused is not False

    # Unpack a record into `out`. The kernel and the torch ops below round the same way, so the result
    # is bitwise equal on every device.
    def dequantize_into(self, record: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        codes, absmax = split_quant_record(record, self.numel, self.group_size)
        if self.fused and nf4_kernel.usable(out):
            return nf4_kernel.dequantize_into(codes, absmax, self.levels, out, self.group_size)
        levels = self.table.index_select(0, codes.int())  # (numel/2, 2)
        weights = levels.view(-1, self.group_size) * absmax[:, None]
        out.copy_(weights.view(-1))
        return out


# Unpack one record into a new tensor (slow, only for tests and tools)
def dequantize(record: torch.Tensor, numel: int, group_size: int, dtype: torch.dtype) -> torch.Tensor:
    out = torch.empty(numel, dtype=dtype, device=record.device)
    return Dequantizer(numel, group_size, record.device).dequantize_into(record, out)
