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

# The 16 NF4 levels, exactly as in bitsandbytes / the QLoRA paper (sorted, -1 .. 1, includes 0).
NF4 = torch.tensor([
    -1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
    -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
    0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224,
    0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0,
], dtype=torch.float32)

# Decision boundaries between neighbouring levels: m_k = (NF4[k] + NF4[k+1]) / 2.
_MIDPOINTS = (NF4[:-1] + NF4[1:]) / 2

QUANT_FORMATS = ("nf4",)


# Function: pack_nibbles
# Params:
#     codes (Tensor uint8 [n]): values in 0..15, n even.
# Returns:
#     Tensor uint8 [n/2]: byte k = codes[2k] | (codes[2k+1] << 4).
# Description:
#     Packs two 4-bit codes into each byte, the even element in the low nibble.
# Usage:
#     packed = pack_nibbles(codes)
def pack_nibbles(codes: torch.Tensor) -> torch.Tensor:
    if codes.numel() % 2:
        raise ValueError("need an even number of codes to pack")
    pairs = codes.reshape(-1, 2).to(torch.uint8)
    return pairs[:, 0] | (pairs[:, 1] << 4)  # low | high << 4


# Function: unpack_nibbles
# Params:
#     packed (Tensor uint8 [n/2]): bytes from pack_nibbles.
# Returns:
#     Tensor uint8 [n]: the codes, element 2k = byte k & 0xF, element 2k+1 = byte k >> 4.
# Description:
#     Inverse of pack_nibbles.
# Usage:
#     codes = unpack_nibbles(packed)
def unpack_nibbles(packed: torch.Tensor) -> torch.Tensor:
    return torch.stack([packed & 0xF, packed >> 4], dim=-1).reshape(-1)


# Function: nf4_quantize
# Params:
#     w (Tensor [n]): weights (any float dtype, any shape; flattened), n divisible by G.
#     group_size (int): G, weights per scale.
# Returns:
#     (codes Tensor uint8 [n/2] packed, absmax Tensor float32 [n/G])
# Description:
#     For each group g of G consecutive weights:
#         a_g    = max |w_i|                          (a_g = 0 -> every code is the level 0.0)
#         x_i    = w_i / a_g                          in [-1, 1]
#         code_i = nearest level = bucketize(x_i, midpoints)
#     bucketize returns k with m_{k-1} < x <= m_k, i.e. the nearest level (ties go down).
#     Works in float32. The largest-magnitude weight of each group maps to +-1 exactly, so
#     it is reproduced exactly.
# Usage:
#     codes, absmax = nf4_quantize(expert_weight, 64)
def nf4_quantize(w: torch.Tensor, group_size: int = 64) -> tuple[torch.Tensor, torch.Tensor]:
    flat = w.reshape(-1).float()
    if flat.numel() % group_size:
        raise ValueError(f"{flat.numel()} weights are not a multiple of the group size {group_size}")
    groups = flat.view(-1, group_size)
    absmax = groups.abs().amax(dim=1)  # a_g = max |w_i|
    safe = torch.where(absmax == 0, torch.ones_like(absmax), absmax)
    x = groups / safe[:, None]  # x_i = w_i / a_g
    codes = torch.bucketize(x, _MIDPOINTS.to(x.device))  # nearest NF4 level
    return pack_nibbles(codes.reshape(-1)), absmax


# Function: _pair_table
# Params:
#     device (torch.device): where to build the table.
# Returns:
#     Tensor float32 [256, 2]: row b = (NF4[b & 0xF], NF4[b >> 4]).
# Description:
#     Maps one packed byte straight to its two levels, so dequantization is a single
#     index_select instead of unpack + lookup.
# Usage:
#     table = _pair_table(device)
def _pair_table(device) -> torch.Tensor:
    b = torch.arange(256)
    return torch.stack([NF4[b & 0xF], NF4[b >> 4]], dim=1).to(device)


# Function: split_quant_record
# Params:
#     record (Tensor uint8 [>= payload_bytes]): one quantized expert record.
#     numel (int): weights in the expert (3 * I * H).
#     group_size (int): G.
# Returns:
#     (codes Tensor uint8 [numel/2], absmax Tensor float32 [numel/G]): views, no copy.
# Description:
#     Codes occupy bytes [0, numel/2), the float32 scales the next 4 * numel / G bytes.
# Usage:
#     codes, absmax = split_quant_record(dev_buf[slot], layout.numel, layout.group_size)
def split_quant_record(record: torch.Tensor, numel: int, group_size: int):
    nc = numel // 2
    return record[:nc], record[nc : nc + 4 * (numel // group_size)].view(torch.float32)


class Dequantizer:
    """Turns quantized expert records back into weights on one device."""

    # Function: __init__
    # Params:
    #     numel (int): weights per expert (3 * I * H).
    #     group_size (int): G.
    #     device (torch.device | str): where records live and weights are produced.
    #     fused (bool | None): use the fused Triton kernel (nf4_kernel) when it can write
    #         the output. None = whenever available; False = always the torch path.
    # Returns:
    #     None
    # Description:
    #     Builds the byte -> (low level, high level) table and the 16 NF4 levels on the
    #     device once.
    # Usage:
    #     dq = Dequantizer(layout.numel, layout.group_size, cache.device)
    def __init__(self, numel: int, group_size: int, device, fused: bool | None = None):
        self.numel, self.group_size = numel, group_size
        self.table = _pair_table(device)
        self.levels = NF4.to(device)
        self.fused = fused is not False

    # Function: dequantize_into
    # Params:
    #     record (Tensor uint8 [>= payload_bytes]): a quantized record on the table's device.
    #     out (Tensor [numel]): destination in the compute dtype (same device).
    # Returns:
    #     Tensor: `out`, now holding w'_i = a_g * NF4[code_i].
    # Description:
    #     levels = table[codes] gives [numel/2, 2] = the levels of elements (2k, 2k+1);
    #     viewed as [numel/G, G] they are multiplied by their group scale in float32 (one
    #     rounding), then cast into `out` (a second rounding if `out` isn't float32). The
    #     same two operations run on every device, so CPU and GPU results are bitwise equal.
    #     On CUDA/ROCm with Triton, nf4_kernel does the same math in one pass (read the
    #     packed record once, write `out` once); the result is bitwise equal.
    # Usage:
    #     dq.dequantize_into(dev_buf[slot], scratch)
    def dequantize_into(self, record: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        codes, absmax = split_quant_record(record, self.numel, self.group_size)
        if self.fused and nf4_kernel.usable(out):
            return nf4_kernel.dequantize_into(codes, absmax, self.levels, out, self.group_size)
        levels = self.table.index_select(0, codes.int())  # [numel/2, 2]
        w = levels.view(-1, self.group_size) * absmax[:, None]  # w' = a_g * NF4[code]
        out.copy_(w.view(-1))
        return out


# Function: dequantize
# Params:
#     record (Tensor uint8 [>= payload_bytes]): a quantized expert record.
#     numel (int): weights per expert.
#     group_size (int): G.
#     dtype (torch.dtype): compute dtype of the result.
# Returns:
#     Tensor [numel] of `dtype` on the record's device.
# Description:
#     Convenience wrapper (allocates the table and the output each call); bitwise equal to
#     Dequantizer.dequantize_into.
# Usage:
#     w = dequantize(store_record, layout.numel, layout.group_size, torch.bfloat16)
def dequantize(record: torch.Tensor, numel: int, group_size: int, dtype: torch.dtype) -> torch.Tensor:
    out = torch.empty(numel, dtype=dtype, device=record.device)
    return Dequantizer(numel, group_size, record.device).dequantize_into(record, out)
