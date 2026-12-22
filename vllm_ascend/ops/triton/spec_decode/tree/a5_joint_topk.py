# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A5 MXFP4 joint prefix + private-ancestor Top-K selection for DSV4.1 tree verification.

Prefix winners and their exact scores come directly from ``ops.quant_lightning_indexer`` /
``ops.quant_sparse_lightning_indexer`` with ``mask_mode=0, cmp_residual_k=None, return_value=True``.
Only the ``<= max_q`` emitting private tree ancestors per query node are dequantized from the
packed scratch pages and scored against the MXFP4-quantized query, then merged with the 512
prefix winners into chronologically-valid fixed-tail-column logical indices.
"""

from __future__ import annotations

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.spec_decode.tree.a5_packed_pages import A5PlaneScratch


@triton.jit
def _dequant_e2m1_nibble(code):
    """Map 4-bit FP4 E2M1 code (sign<<3 | mag) to FP32 without lookup table."""
    mag = code & 0x07
    # mag: 0->0.0, 1->0.5, 2->1.0, 3->1.5, 4->2.0, 5->3.0, 6->4.0, 7->6.0
    val = tl.where(
        mag <= 4,
        mag.to(tl.float32) * 0.5,
        tl.where(mag == 5, 3.0, tl.where(mag == 6, 4.0, 6.0)),
    )
    neg = (code & 0x08) != 0
    return tl.where(neg, -val, val)


@triton.jit
def _dequant_mxfp4_rows_kernel(
    DataPtr,
    ScalePtr,
    OutPtr,
    NUM_ROWS,
):
    """Dequantize contiguous [NUM_ROWS, 64] uint8 + [NUM_ROWS, 4] E8M0 -> [NUM_ROWS, 128] fp32."""
    row = tl.program_id(0)
    if row >= NUM_ROWS:
        return
    pairs = tl.arange(0, 64)
    packed = tl.load(DataPtr + row * 64 + pairs).to(tl.int32)
    lo = _dequant_e2m1_nibble(packed & 0x0F)
    hi = _dequant_e2m1_nibble((packed >> 4) & 0x0F)
    grp = pairs // 16  # 16 packed bytes = 32 FP4 values per E8M0 group
    exp = tl.load(ScalePtr + row * 4 + grp).to(tl.int32)
    scale = (exp << 23).to(tl.float32, bitcast=True)
    tl.store(OutPtr + row * 128 + pairs * 2, lo * scale)
    tl.store(OutPtr + row * 128 + pairs * 2 + 1, hi * scale)


@triton.jit
def _gather_dequant_ancestors_kernel(
    Starts,
    Depths,
    Ancestors,
    ReqIds,
    Qsl,
    ReqPages,
    ReqLaneOffsets,
    KCachePtr,
    SCachePtr,
    OutKPtr,
    OutSlotsPtr,
    K_PAGE_STRIDE,
    K_ROW_STRIDE,
    S_PAGE_STRIDE,
    S_ROW_STRIDE,
    N,
    ANC_STRIDE: tl.constexpr,
    MAX_Q: tl.constexpr,
    RATIO: tl.constexpr,
    TAIL_BASE: tl.constexpr,
):
    """Gather & dequantize <= MAX_Q emitting private ancestors per tree node."""
    idx = tl.program_id(0)
    node = idx // MAX_Q
    k_slot = idx % MAX_Q
    if node >= N:
        return

    start = tl.load(Starts + node).to(tl.int32)
    depth = tl.load(Depths + node).to(tl.int32)
    req = tl.load(ReqIds + node).to(tl.int32)
    q_begin = tl.load(Qsl + req).to(tl.int32)
    page = tl.load(ReqPages + req).to(tl.int64)
    lane_off = tl.load(ReqLaneOffsets + req).to(tl.int64)

    prefix = start // RATIO
    end = (start + depth + 1) // RATIO
    pos = prefix + k_slot
    valid = pos < end
    col = (pos + 1) * RATIO - 1 - start
    safe_col = tl.where(valid, col, 0)
    anc_flat = tl.load(Ancestors + node * ANC_STRIDE + safe_col, mask=valid, other=0).to(tl.int32)
    anc_local = (anc_flat - q_begin).to(tl.int64)
    row = lane_off + anc_local

    logical_slot = tl.where(valid, TAIL_BASE + row.to(tl.int32), -1)
    tl.store(OutSlotsPtr + idx, logical_slot)

    pairs = tl.arange(0, 64)
    k_base = page * K_PAGE_STRIDE + row * K_ROW_STRIDE
    s_base = page * S_PAGE_STRIDE + row * S_ROW_STRIDE
    packed = tl.load(KCachePtr + k_base + pairs, mask=valid, other=0).to(tl.int32)
    grp = pairs // 16
    exp = tl.load(SCachePtr + s_base + grp, mask=valid, other=0).to(tl.int32)
    scale = (exp << 23).to(tl.float32, bitcast=True)
    lo = tl.where(valid, _dequant_e2m1_nibble(packed & 0x0F) * scale, 0.0)
    hi = tl.where(valid, _dequant_e2m1_nibble((packed >> 4) & 0x0F) * scale, 0.0)
    out_base = idx * 128
    tl.store(OutKPtr + out_base + pairs * 2, lo)
    tl.store(OutKPtr + out_base + pairs * 2 + 1, hi)


def merge_a5_tree_indexer_topk(
    plan: dict,
    ratio: int,
    table_width: int,
    alloc: A5PlaneScratch,
    prefix_indices: torch.Tensor,
    prefix_scores: torch.Tensor,
    q_quant: torch.Tensor,
    q_scale: torch.Tensor,
    weights: torch.Tensor,
    k_cache: torch.Tensor,
    s_cache: torch.Tensor,
    *,
    topk: int = 512,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Merge prefix QLI/QSLI winners+scores with emitting private tree ancestors.

    Returns ``(cmp_sparse_indices [n, 1, topk] int32, cmp_topk_length [n, 1] int32)``
    ready for direct consumption by ``ops.mixed_quant_sparse_flash_mla`` using the
    fixed-tail-column verification block table.
    """
    n = plan["n"]
    device = q_quant.device
    max_q = int(plan["max_q"])
    n_heads = int(q_quant.shape[1])

    if n == 0:
        return (
            torch.full((0, 1, topk), -1, dtype=torch.int32, device=device),
            torch.zeros((0, 1), dtype=torch.int32, device=device),
        )

    # 1. Dequantize MXFP4 query [n, n_heads, 128] FP32 (matches exact QLI quantized Q)
    q_deq = torch.empty((n, n_heads, 128), dtype=torch.float32, device=device)
    _dequant_mxfp4_rows_kernel[(n * n_heads,)](
        q_quant.contiguous().view(-1, 64),
        q_scale.contiguous().view(-1, 4),
        q_deq.view(-1, 128),
        n * n_heads,
    )

    # 2. Gather & dequantize <= max_q emitting private ancestors from scratch pages
    anc_k = torch.empty((n, max_q, 128), dtype=torch.float32, device=device)
    anc_slots = torch.empty((n, max_q), dtype=torch.int32, device=device)
    _gather_dequant_ancestors_kernel[(n * max_q,)](
        plan["start"],
        plan["depths"],
        plan["ancestors"],
        plan["req_ids"],
        plan["query_start_loc"],
        alloc.req_pages,
        alloc.req_lane_offsets,
        k_cache,
        s_cache,
        anc_k.view(-1, 128),
        anc_slots.view(-1),
        k_cache.stride(0),
        k_cache.stride(1),
        s_cache.stride(0),
        s_cache.stride(1),
        n,
        ANC_STRIDE=plan["ancestors"].shape[1],
        MAX_Q=max_q,
        RATIO=ratio,
        TAIL_BASE=int(table_width) * int(alloc.storage_block_size),
    )

    # 3. Score emitting private ancestors: sum_h(relu(q_h . k_anc) * w_h)
    dots = torch.bmm(anc_k, q_deq.transpose(1, 2))  # [n, max_q, n_heads]
    anc_scores = (dots.relu() * weights.float()[:, None, :]).sum(dim=-1)  # [n, max_q]
    anc_scores = anc_scores.masked_fill(anc_slots < 0, -float("inf"))

    # 4. Sanitize prefix winners (handle short/zero-prefix rows safely inside mixed/graph gears)
    prefix_len = (plan["start"] // ratio)[:, None]  # [n, 1]
    p_idx = prefix_indices.reshape(n, topk).to(torch.int32)
    p_valid = (p_idx >= 0) & (p_idx < prefix_len)
    p_idx = torch.where(p_valid, p_idx, -1)
    p_sc = prefix_scores.reshape(n, topk).float()
    p_sc = torch.where(p_valid, p_sc, -float("inf"))

    # 5. Joint Top-K over [512 prefix + max_q ancestors]
    all_slots = torch.cat((p_idx, anc_slots), dim=1)  # [n, topk + max_q]
    all_scores = torch.cat((p_sc, anc_scores), dim=1)  # [n, topk + max_q]
    order = all_scores.topk(topk, dim=-1).indices
    selected = all_slots.gather(1, order).to(torch.int32)
    lengths = (selected >= 0).sum(dim=-1, keepdim=True, dtype=torch.int32)
    return selected.unsqueeze(1).contiguous(), lengths
