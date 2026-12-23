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

import os
from typing import TYPE_CHECKING

import torch
from vllm.triton_utils import tl, triton

if TYPE_CHECKING:
    from vllm_ascend.ops.triton.spec_decode.tree.a5_packed_pages import A5PlaneScratch


def _op_a_enabled() -> bool:
    return os.environ.get("VLLM_ASCEND_TREE_A5_OP_A", "1") == "1"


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
    row = tl.where(valid, lane_off + anc_local, 0)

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


@triton.jit
def _decode_pairs(packed, exponent):
    scale = (exponent.to(tl.int32) << 23).to(tl.float32, bitcast=True)
    bits = packed.to(tl.int32)
    return _dequant_e2m1_nibble(bits & 15) * scale, _dequant_e2m1_nibble((bits >> 4) & 15) * scale


@triton.jit
def _score_private_kernel(
    Starts,
    Depths,
    Ancestors,
    ReqIds,
    Qsl,
    NumNodes,
    AttnScale,
    Pages,
    Lanes,
    Q,
    QS,
    Weights,
    K,
    KS,
    Scores,
    Slots,
    K_PAGE,
    K_ROW,
    S_PAGE,
    S_ROW,
    N_REQ: tl.constexpr,
    HAS_NUM_NODES: tl.constexpr,
    HAS_ATTN_SCALE: tl.constexpr,
    ANC_STRIDE: tl.constexpr,
    MAX_Q: tl.constexpr,
    RATIO: tl.constexpr,
    TAIL_BASE: tl.constexpr,
    HEADS: tl.constexpr,
    BA: tl.constexpr,
    BH: tl.constexpr,
):
    node = tl.program_id(0)
    start = tl.load(Starts + node).to(tl.int32)
    depth = tl.load(Depths + node).to(tl.int32)
    req = tl.load(ReqIds + node).to(tl.int32)
    valid_req = True
    if HAS_NUM_NODES:
        req_ok = (req >= 0) & (req < N_REQ)
        nodes = tl.load(NumNodes + tl.where(req_ok, req, 0), mask=req_ok, other=0).to(tl.int32)
        valid_req = req_ok & (nodes > 0)
    if HAS_ATTN_SCALE:
        active = tl.load(AttnScale).to(tl.int32) != 0
        valid_req = valid_req & active
    root = tl.load(Qsl + req).to(tl.int32)
    page = tl.load(Pages + req).to(tl.int64)
    lane = tl.load(Lanes + req).to(tl.int32)

    # Only completion tokens emit for C2. Ancestors are flat node IDs,
    # including the root. Preserve multiplicity just like the gather kernel.
    a = tl.arange(0, BA)
    pos = start // RATIO + a
    col = (pos + 1) * RATIO - 1 - start
    valid = valid_req & (a < MAX_Q) & (col >= 0) & (col <= depth) & (col < ANC_STRIDE)
    flat = tl.load(Ancestors + node * ANC_STRIDE + tl.where(valid, col, 0), valid, other=0).to(tl.int32)
    row = tl.where(valid, lane + flat - root, 0)
    out = node * MAX_Q + tl.where(a < MAX_Q, a, 0)
    tl.store(Slots + out, tl.where(valid, TAIL_BASE + row, -1), a < MAX_Q)

    pair = tl.arange(0, 64)
    kb = tl.where(valid, page * K_PAGE + row.to(tl.int64) * K_ROW, 0)
    sb = tl.where(valid, page * S_PAGE + row.to(tl.int64) * S_ROW, 0)
    k = tl.load(K + kb[:, None] + pair[None, :], valid[:, None], other=0)
    ks = tl.load(KS + sb[:, None] + (pair // 16)[None, :], valid[:, None], other=0)
    kl, kh = _decode_pairs(k, ks)
    # Keep low/high nibbles separate. Each broadcast product is at most
    # 8 x 4 x 64 FP32 (8 KiB), including the nine-column depth-8 gear
    # which uses 16 x 2 x 64. No matrix-core precision conversion.
    scores = tl.full((BA,), 0.0, tl.float32)
    for first in range(0, HEADS, BH):
        h = node * HEADS + first + tl.arange(0, BH)
        q = tl.load(Q + h[:, None] * 64 + pair[None, :])
        qs = tl.load(QS + h[:, None] * 4 + (pair // 16)[None, :])
        ql, qh = _decode_pairs(q, qs)
        w = tl.load(Weights + h).to(tl.float32)
        dots = tl.sum(kl[:, None, :] * ql[None, :, :] + kh[:, None, :] * qh[None, :, :], axis=2)
        scores += tl.sum(tl.maximum(dots, 0.0) * w[None, :], axis=1)
    tl.store(Scores + out, tl.where(valid, scores, -float("inf")), a < MAX_Q)


@triton.jit
def _merge_private_kernel(
    Starts,
    ReqIds,
    NumNodes,
    AttnScale,
    PrefixIds,
    PrefixScores,
    Slots,
    Scores,
    Selected,
    Lengths,
    N_REQ: tl.constexpr,
    HAS_NUM_NODES: tl.constexpr,
    HAS_ATTN_SCALE: tl.constexpr,
    RATIO: tl.constexpr,
    MAX_Q: tl.constexpr,
    TOPK: tl.constexpr,
):
    node = tl.program_id(0)
    lane = tl.arange(0, TOPK)
    base = node * TOPK
    req = tl.load(ReqIds + node).to(tl.int32)
    valid_req = True
    if HAS_NUM_NODES:
        req_ok = (req >= 0) & (req < N_REQ)
        nodes = tl.load(NumNodes + tl.where(req_ok, req, 0), mask=req_ok, other=0).to(tl.int32)
        valid_req = req_ok & (nodes > 0)
    if HAS_ATTN_SCALE:
        active = tl.load(AttnScale).to(tl.int32) != 0
        valid_req = valid_req & active
    prefix = tl.load(Starts + node).to(tl.int32) // RATIO
    ids = tl.load(PrefixIds + base + lane).to(tl.int32)
    values = tl.load(PrefixScores + base + lane).to(tl.float32)
    valid = valid_req & (ids >= 0) & (ids < prefix)
    ids = tl.where(valid, ids, -1)
    values = tl.where(valid, values, -float("inf"))
    for a in range(0, MAX_Q):
        slot = tl.load(Slots + node * MAX_Q + a)
        if slot >= 0:
            score = tl.load(Scores + node * MAX_Q + a)
            low = tl.min(values, axis=0)
            # Select exactly one minimum even when many lanes are padding.
            first = tl.min(tl.where(values == low, lane, TOPK), axis=0)
            replace = valid_req & (lane == first) & (score > low)
            values = tl.where(replace, score, values)
            ids = tl.where(replace, slot, ids)

    live = (valid_req & (ids >= 0)).to(tl.int32)
    length = tl.where(valid_req, tl.sum(live, axis=0), 0)
    tl.store(Lengths + node, length)
    # MLA consumes the first length entries. Compact even non-trailing
    # invalid QLI winners, with a unique destination for every padding lane.
    if length < TOPK:
        rank = tl.cumsum(live, axis=0)
        dst = tl.where(live != 0, rank - 1, length + lane - rank)
        tl.store(Selected + base + dst, tl.where(valid_req, ids, -1))
    else:
        tl.store(Selected + base + lane, tl.where(valid_req, ids, -1))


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
    num_nodes: torch.Tensor | None = None,
    attn_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Merge prefix QLI/QSLI winners+scores with emitting private tree ancestors.

    Returns ``(cmp_sparse_indices [n, 1, topk] int32, cmp_topk_length [n, 1] int32)``
    ready for direct consumption by ``ops.mixed_quant_sparse_flash_mla`` using the
    fixed-tail-column verification block table.
    """
    n = plan["n"]
    n_req = int(plan["n_req"])
    device = q_quant.device
    max_q = int(plan["max_q"])
    n_heads = int(q_quant.shape[1])

    if n == 0:
        return (
            torch.full((0, 1, topk), -1, dtype=torch.int32, device=device),
            torch.zeros((0, 1), dtype=torch.int32, device=device),
        )

    has_num_nodes = num_nodes is not None
    has_attn_scale = attn_scale is not None
    num_nodes_ptr = num_nodes if has_num_nodes else plan["start"]
    attn_scale_ptr = attn_scale if has_attn_scale else plan["start"]

    if (
        _op_a_enabled()
        and topk == 512
        and ratio in (1, 2)
        and 0 < max_q <= 16
        and n_heads % 4 == 0
        and q_quant.is_contiguous()
        and q_scale.is_contiguous()
        and weights.is_contiguous()
        and prefix_indices.is_contiguous()
        and prefix_scores.is_contiguous()
    ):
        anc_scores = torch.empty((n, max_q), dtype=torch.float32, device=device)
        anc_slots = torch.empty((n, max_q), dtype=torch.int32, device=device)
        selected = torch.empty((n, 1, topk), dtype=torch.int32, device=device)
        lengths = torch.empty((n, 1), dtype=torch.int32, device=device)
        _score_private_kernel[(n,)](
            plan["start"],
            plan["depths"],
            plan["ancestors"],
            plan["req_ids"],
            plan["query_start_loc"],
            num_nodes_ptr,
            attn_scale_ptr,
            alloc.req_pages,
            alloc.req_lane_offsets,
            q_quant,
            q_scale,
            weights,
            k_cache,
            s_cache,
            anc_scores,
            anc_slots,
            k_cache.stride(0),
            k_cache.stride(1),
            s_cache.stride(0),
            s_cache.stride(1),
            N_REQ=n_req,
            HAS_NUM_NODES=has_num_nodes,
            HAS_ATTN_SCALE=has_attn_scale,
            ANC_STRIDE=plan["ancestors"].shape[1],
            MAX_Q=max_q,
            RATIO=ratio,
            TAIL_BASE=int(table_width) * int(alloc.storage_block_size),
            HEADS=n_heads,
            BA=triton.next_power_of_2(max_q),
            BH=4 if max_q <= 8 else 2,
        )
        _merge_private_kernel[(n,)](
            plan["start"],
            plan["req_ids"],
            num_nodes_ptr,
            attn_scale_ptr,
            prefix_indices,
            prefix_scores,
            anc_slots,
            anc_scores,
            selected,
            lengths,
            N_REQ=n_req,
            HAS_NUM_NODES=has_num_nodes,
            HAS_ATTN_SCALE=has_attn_scale,
            RATIO=ratio,
            MAX_Q=max_q,
            TOPK=topk,
        )
        return selected, lengths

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
    if has_num_nodes or has_attn_scale:
        row_valid = torch.ones((n, 1), dtype=torch.bool, device=device)
        if has_num_nodes:
            row_valid = row_valid & (num_nodes.index_select(0, plan["req_ids"]).unsqueeze(1) > 0)
        if has_attn_scale:
            row_valid = row_valid & (attn_scale.view(1, 1) != 0)
        selected = torch.where(row_valid, selected, -1)
        lengths = torch.where(row_valid, lengths, 0)
    return selected.unsqueeze(1).contiguous(), lengths
