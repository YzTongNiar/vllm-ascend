# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Read selected hybrid-cache pages without materializing the whole strided KV arena."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _copy_pages(
    k,
    v,
    table,
    lengths,
    out_k,
    out_v,
    pages,
    stride_k: tl.int64,
    stride_v: tl.int64,
    WIDTH: tl.constexpr,
    SIZE: tl.constexpr,
    COLS: tl.constexpr,
    TILE: tl.constexpr,
):
    tile = tl.program_id(0)
    dst = tl.program_id(1)
    page = tl.load(table + dst).to(tl.int64)
    length = tl.load(lengths + dst // COLS)
    offsets = tile * TILE + tl.arange(0, TILE)
    pos = dst % COLS * SIZE + offsets // WIDTH
    valid = (page >= 0) & (page < pages) & (pos < length)
    key = tl.load(k + page * stride_k + offsets, mask=valid, other=0.0)
    value = tl.load(v + page * stride_v + offsets, mask=valid, other=0.0)
    location = dst * SIZE * WIDTH + offsets
    tl.store(out_k + location, key)
    tl.store(out_v + location, value)


def compact_prefix(k: torch.Tensor, v: torch.Tensor, table: torch.Tensor, lengths: torch.Tensor):
    """Pack only live prefix rows in independent contiguous K and V scratch buffers."""
    batch, cols = table.shape
    pages, size, heads, dim = k.shape
    if k.shape != v.shape or lengths.shape != (batch, 1) or not k[0].is_contiguous() or not v[0].is_contiguous():
        raise ValueError("Expected compatible K/V views with contiguous inner pages and [batch,1] lengths")
    width = heads * dim
    dense = torch.arange(batch * cols, device=k.device, dtype=torch.int32).reshape(batch, cols)
    if k.device.type == "npu":
        tile = 2048
        if size * width % tile:
            raise ValueError("SoloSpec page size must be a multiple of 2048 elements")
        out_k = k.new_empty((batch * cols, size, heads, dim))
        out_v = torch.empty_like(out_k)
        _copy_pages[(size * width // tile, batch * cols)](
            k,
            v,
            table.contiguous(),
            lengths.contiguous(),
            out_k,
            out_v,
            pages,
            k.stride(0),
            v.stride(0),
            width,
            size,
            cols,
            tile,
        )
        return out_k, out_v, dense
    positions = torch.arange(cols * size, device=k.device)
    valid = ((table >= 0) & (table < pages)).repeat_interleave(size, dim=1) & (positions < lengths)
    mask = valid.reshape(-1, size, 1, 1)
    ids = table.reshape(-1).long().clamp(0, pages - 1)
    return torch.where(mask, k[ids], 0.0), torch.where(mask, v[ids], 0.0), dense
