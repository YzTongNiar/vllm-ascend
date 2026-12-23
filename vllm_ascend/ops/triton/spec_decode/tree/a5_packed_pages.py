# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Row-partitioned scratch pages and fixed-tail-column indexing for A5 DSV4.1 tree verification.

Every live cache plane (SWA or long/index source) claims deterministic tail pages
from ``[scratch_base, total_blocks)`` in the same backing tensor as history pages.
Requests share scratch pages at disjoint ``lane_stride`` row offsets.

Verification installs each request's scratch page at fixed column ``W`` of
``verify_bt[n_req, W + 1]`` (where ``W`` is the history block-table width).
Any private tree node ``u`` of request ``r`` therefore has logical KV index
``W * storage_bs + req_lane_offset[r] + u``, completely independent of dynamic
prefix length and 100% ACLGraph-static.
"""

from __future__ import annotations

import math
import os
import threading
from dataclasses import dataclass
from typing import Callable

import torch
from vllm.triton_utils import tl, triton


_W3_REUSE_SCRATCH_SLOTS = os.environ.get("VLLM_ASCEND_A5_TREE_REUSE_SCRATCH_SLOTS", "0").strip() == "1"
_W3_STATIC_SLOT_CACHE: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}
_W3_STATIC_SLOT_LOCK = threading.RLock()


def _w3_is_capturing() -> bool:
    fn = getattr(torch.npu, "is_current_stream_capturing", None)
    if fn is None:
        return True
    return bool(fn())


def make_w3_static_slot_key(
    *,
    device_idx: int,
    n: int,
    n_req: int,
    storage_bs: int,
    ratio: int,
    req_pages_cpu: tuple[int, ...],
    req_lane_offsets_cpu: tuple[int, ...],
    qsl_cpu,
) -> tuple | None:
    if not _W3_REUSE_SCRATCH_SLOTS:
        return None
    if ratio == 2 or n <= 0 or n_req <= 0 or storage_bs <= 0:
        return None
    if not isinstance(qsl_cpu, (tuple, list)) or len(qsl_cpu) != n_req + 1:
        return None
    qsl_t = tuple(int(v) for v in qsl_cpu)
    if qsl_t[0] != 0 or qsl_t[-1] != n:
        return None
    if len(req_pages_cpu) != n_req or len(req_lane_offsets_cpu) != n_req:
        return None
    return (device_idx, n, n_req, storage_bs, req_pages_cpu, req_lane_offsets_cpu, qsl_t)


def get_or_build_w3_scratch_slots(
    *,
    key: tuple | None,
    build: Callable[[], tuple[torch.Tensor, torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor]:
    if key is None:
        return build()
    cached = _W3_STATIC_SLOT_CACHE.get(key)
    if cached is not None:
        return cached
    if _w3_is_capturing():
        return build()
    with _W3_STATIC_SLOT_LOCK:
        cached = _W3_STATIC_SLOT_CACHE.get(key)
        if cached is not None:
            return cached
        flat_slots, coords_2d = build()
        device_idx = key[0]
        if (
            flat_slots.device.type != "npu"
            or coords_2d.device.type != "npu"
            or flat_slots.device.index != device_idx
            or coords_2d.device.index != device_idx
        ):
            return flat_slots, coords_2d
        torch.npu.current_stream(device_idx).synchronize()
        result = (flat_slots, coords_2d)
        _W3_STATIC_SLOT_CACHE[key] = result
        return result


def _op_a_enabled() -> bool:
    # Read at launch time so AB/BA runs can switch between graph captures.
    return os.environ.get("VLLM_ASCEND_TREE_A5_OP_A", "1") == "1"


@dataclass(frozen=True)
class A5PlaneScratch:
    req_pages: torch.Tensor
    req_lane_offsets: torch.Tensor
    req_pages_cpu: tuple[int, ...]
    req_lane_offsets_cpu: tuple[int, ...]
    lane_stride: int
    storage_block_size: int
    pages_used: int


def compute_a5_lane_stride(qsl_cpu: list[int] | tuple[int, ...]) -> int:
    max_nodes = max((b - a for a, b in zip(qsl_cpu, qsl_cpu[1:])), default=1)
    lane_stride = max(16, 1 << max(max_nodes - 1, 1).bit_length())
    if lane_stride > 64:
        raise ValueError(f"A5 tree row-partitioned scratch supports <= 64 nodes/req, got {max_nodes}")
    return lane_stride


def allocate_a5_scratch_plane(
    plan: dict,
    cache: torch.Tensor,
    plane_key: tuple,
    storage_block_size: int,
    *,
    scratch_base: int,
) -> A5PlaneScratch:
    """Deterministically assign tail scratch pages and row-lane offsets to a plane."""
    allocs = plan.setdefault("a5_plane_alloc", {})
    existing = allocs.get(plane_key)
    if existing is not None:
        return existing

    n_req = plan["n_req"]
    lane_stride = compute_a5_lane_stride(plan["req_cu"])
    if storage_block_size % lane_stride != 0:
        raise ValueError(f"storage_block_size={storage_block_size} is not divisible by lane_stride={lane_stride}")
    lanes_per_page = storage_block_size // lane_stride
    pages_needed = math.ceil(n_req / lanes_per_page)

    storage_ptr = cache.untyped_storage().data_ptr()
    cursors = plan.setdefault("a5_scratch_cursor", {})
    start_page = cursors.get(storage_ptr, int(scratch_base))
    end_page = start_page + pages_needed
    if end_page > int(cache.shape[0]):
        raise RuntimeError(
            f"A5 tree scratch pages exhausted on backing buffer: need [{start_page}, {end_page}), "
            f"cache has {cache.shape[0]} total pages (scratch_base={scratch_base})"
        )
    cursors[storage_ptr] = end_page

    req_pages_cpu = tuple(start_page + (r // lanes_per_page) for r in range(n_req))
    req_lane_offsets_cpu = tuple((r % lanes_per_page) * lane_stride for r in range(n_req))

    from vllm_ascend.worker.v2.spec_decode.tree import chain_pack as cp

    req_pages, req_lane_offsets = cp._upload_metadata(
        cache.device,
        (list(req_pages_cpu), torch.int32, (n_req,)),
        (list(req_lane_offsets_cpu), torch.int32, (n_req,)),
        host_buffers=plan["host_uploads"],
    )
    alloc = A5PlaneScratch(
        req_pages=req_pages,
        req_lane_offsets=req_lane_offsets,
        req_pages_cpu=req_pages_cpu,
        req_lane_offsets_cpu=req_lane_offsets_cpu,
        lane_stride=lane_stride,
        storage_block_size=storage_block_size,
        pages_used=pages_needed,
    )
    allocs[plane_key] = alloc
    return alloc


@triton.jit
def _build_a5_scratch_slots_kernel(
    ReqIds,
    Qsl,
    Starts,
    Depths,
    ReqPages,
    ReqLaneOffsets,
    FlatSlots,
    Coords2D,
    N,
    STORAGE_BS: tl.constexpr,
    RATIO: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    req = tl.load(ReqIds + offs, mask=mask, other=0).to(tl.int64)
    q_begin = tl.load(Qsl + req, mask=mask, other=0).to(tl.int64)
    local_u = offs.to(tl.int64) - q_begin
    page = tl.load(ReqPages + req, mask=mask, other=0).to(tl.int64)
    lane_off = tl.load(ReqLaneOffsets + req, mask=mask, other=0).to(tl.int64)
    row = lane_off + local_u

    valid = mask
    if RATIO == 2:
        start = tl.load(Starts + offs, mask=mask, other=0).to(tl.int64)
        depth = tl.load(Depths + offs, mask=mask, other=0).to(tl.int64)
        valid = valid & (((start + depth + 1) % 2) == 0)

    flat = tl.where(valid, page * STORAGE_BS + row, -1)
    p_out = tl.where(valid, page, -1).to(tl.int32)
    r_out = tl.where(valid, row, -1).to(tl.int32)
    tl.store(FlatSlots + offs, flat, mask=mask)
    tl.store(Coords2D + offs * 2, p_out, mask=mask)
    tl.store(Coords2D + offs * 2 + 1, r_out, mask=mask)


def build_a5_scratch_write_slots(
    plan: dict,
    alloc: A5PlaneScratch,
    ratio: int,
    *,
    flat_out: torch.Tensor | None = None,
    coords_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute flat int64 slots and [N,2] int32 coords for writing packed node rows."""
    n = plan["n"]
    device = plan["start"].device
    step_ratio = ratio if ratio in (1, 2) else 1
    if flat_out is None:
        flat_out = torch.empty((n,), dtype=torch.int64, device=device)
    if coords_out is None:
        coords_out = torch.empty((n, 2), dtype=torch.int32, device=device)
    if n:
        block = 256
        _build_a5_scratch_slots_kernel[(triton.cdiv(n, block),)](
            plan["req_ids"],
            plan["query_start_loc"],
            plan["start"],
            plan["depths"],
            alloc.req_pages,
            alloc.req_lane_offsets,
            flat_out,
            coords_out,
            n,
            STORAGE_BS=alloc.storage_block_size,
            RATIO=step_ratio,
            BLOCK=block,
        )
    return flat_out, coords_out


def build_a5_verify_block_table(
    block_table: torch.Tensor,
    alloc: A5PlaneScratch,
    n_req: int,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Build [n_req, W + 1] block table with history pages in 0..W-1 and scratch page at W."""
    w = int(block_table.shape[1])
    if out is None:
        out = torch.empty((n_req, w + 1), dtype=torch.int32, device=block_table.device)
    out[:, :w].copy_(block_table[:n_req])
    out[:, w].copy_(alloc.req_pages)
    return out


@triton.jit
def _build_a5_fixed_tail_indices_kernel(
    Starts,
    Depths,
    Ancestors,
    ReqIds,
    Qsl,
    NumNodes,
    AttnScale,
    Indices,
    Lengths,
    N_REQ: tl.constexpr,
    HAS_NUM_NODES: tl.constexpr,
    HAS_ATTN_SCALE: tl.constexpr,
    ANC_STRIDE: tl.constexpr,
    WIDTH: tl.constexpr,
    RATIO: tl.constexpr,
    SWA: tl.constexpr,
    TAIL_BASE: tl.constexpr,
    LANE_STRIDE: tl.constexpr,
    LANES_PER_PAGE: tl.constexpr,
):
    row = tl.program_id(0)
    lane = tl.arange(0, WIDTH)
    start = tl.load(Starts + row).to(tl.int32)
    depth = tl.load(Depths + row).to(tl.int32)
    req = tl.load(ReqIds + row).to(tl.int32)
    valid = True
    if HAS_NUM_NODES:
        req_ok = (req >= 0) & (req < N_REQ)
        nodes = tl.load(NumNodes + tl.where(req_ok, req, 0), mask=req_ok, other=0).to(tl.int32)
        valid = req_ok & (nodes > 0)
    if HAS_ATTN_SCALE:
        active = tl.load(AttnScale).to(tl.int32) != 0
        valid = valid & active
    q_begin = tl.load(Qsl + req).to(tl.int32)
    req_lane_off = (req % LANES_PER_PAGE) * LANE_STRIDE

    prefix = start // RATIO
    end = (start + depth + 1) // RATIO
    begin = 0
    if SWA:
        begin = tl.maximum(0, end - WIDTH)
    pos = begin + lane
    col = (pos + 1) * RATIO - 1 - start
    is_tree = valid & (pos >= prefix) & (pos < end)
    safe_col = tl.where(is_tree, col, 0)
    anc_flat = tl.load(Ancestors + row * ANC_STRIDE + safe_col, mask=is_tree, other=0).to(tl.int32)
    anc_local = anc_flat - q_begin
    slot = tl.where(is_tree, TAIL_BASE + req_lane_off + anc_local, pos)
    tl.store(Indices + row * WIDTH + lane, tl.where(valid & (pos < end), slot, -1))
    tl.store(Lengths + row, tl.where(valid, tl.minimum(end - begin, WIDTH), 0))


@triton.jit
def _fixed_tail_rows_kernel(
    Starts,
    Depths,
    Ancestors,
    ReqIds,
    Qsl,
    NumNodes,
    AttnScale,
    Indices,
    Lengths,
    N,
    N_REQ: tl.constexpr,
    HAS_NUM_NODES: tl.constexpr,
    HAS_ATTN_SCALE: tl.constexpr,
    ANC_STRIDE: tl.constexpr,
    WIDTH: tl.constexpr,
    RATIO: tl.constexpr,
    SWA: tl.constexpr,
    TAIL_BASE: tl.constexpr,
    LANE_STRIDE: tl.constexpr,
    LANES_PER_PAGE: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    node = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    live = node < N
    row = tl.where(live, node, 0)
    start = tl.load(Starts + row).to(tl.int32)
    depth = tl.load(Depths + row).to(tl.int32)
    req = tl.load(ReqIds + row).to(tl.int32)
    valid = live
    if HAS_NUM_NODES:
        req_ok = live & (req >= 0) & (req < N_REQ)
        nodes = tl.load(NumNodes + tl.where(req_ok, req, 0), mask=req_ok, other=0).to(tl.int32)
        valid = req_ok & (nodes > 0)
    if HAS_ATTN_SCALE:
        active = tl.load(AttnScale).to(tl.int32) != 0
        valid = valid & active
    root = tl.load(Qsl + req).to(tl.int32)
    base = TAIL_BASE + (req % LANES_PER_PAGE) * LANE_STRIDE - root
    end = start + depth + 1
    prefix = start
    if RATIO == 2:
        end = end >> 1
        prefix = start >> 1
    begin = tl.maximum(0, end - WIDTH) if SWA else tl.full((ROWS,), 0, tl.int32)
    lane = tl.arange(0, BLOCK)
    pos = begin[:, None] + lane[None, :]
    tree = valid[:, None] & (pos >= prefix[:, None]) & (pos < end[:, None])
    col = (pos + 1) * RATIO - 1 - start[:, None]
    src = row[:, None] * ANC_STRIDE + tl.where(tree, col, 0)
    flat = tl.load(Ancestors + src, tree, other=0).to(tl.int32)
    slot = tl.where(tree, base[:, None] + flat, pos)
    dst = row[:, None] * WIDTH + tl.where(lane < WIDTH, lane, 0)[None, :]
    tl.store(
        Indices + dst,
        tl.where(valid[:, None] & (pos < end[:, None]), slot, -1),
        live[:, None] & (lane[None, :] < WIDTH),
    )
    tl.store(Lengths + row, tl.where(valid, tl.minimum(end - begin, WIDTH), 0), live)


def build_a5_tree_ori_indices(
    plan: dict,
    table_width: int,
    lane_stride: int,
    *,
    storage_bs: int = 128,
    window_size: int = 128,
    indices_out: torch.Tensor | None = None,
    lengths_out: torch.Tensor | None = None,
    num_nodes: torch.Tensor | None = None,
    attn_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build [T, 1, window_size] logical SWA indices + [T, 1] lengths for fixed-tail-column MLA."""
    n = plan["n"]
    n_req = int(plan["n_req"])
    device = plan["start"].device
    if indices_out is None:
        indices_out = torch.empty((n, 1, window_size), dtype=torch.int32, device=device)
    if lengths_out is None:
        lengths_out = torch.empty((n, 1), dtype=torch.int32, device=device)
    has_num_nodes = num_nodes is not None
    has_attn_scale = attn_scale is not None
    num_nodes_ptr = num_nodes if has_num_nodes else plan["start"]
    attn_scale_ptr = attn_scale if has_attn_scale else plan["start"]
    if n and _op_a_enabled():
        block = triton.next_power_of_2(window_size)
        rows = 4 if block <= 128 else 2
        _fixed_tail_rows_kernel[(triton.cdiv(n, rows),)](
            plan["start"],
            plan["depths"],
            plan["ancestors"],
            plan["req_ids"],
            plan["query_start_loc"],
            num_nodes_ptr,
            attn_scale_ptr,
            indices_out,
            lengths_out,
            n,
            N_REQ=n_req,
            HAS_NUM_NODES=has_num_nodes,
            HAS_ATTN_SCALE=has_attn_scale,
            ANC_STRIDE=plan["ancestors"].shape[1],
            WIDTH=window_size,
            RATIO=1,
            SWA=True,
            TAIL_BASE=int(table_width) * int(storage_bs),
            LANE_STRIDE=int(lane_stride),
            LANES_PER_PAGE=int(storage_bs) // int(lane_stride),
            ROWS=rows,
            BLOCK=block,
        )
    elif n:
        _build_a5_fixed_tail_indices_kernel[(n,)](
            plan["start"],
            plan["depths"],
            plan["ancestors"],
            plan["req_ids"],
            plan["query_start_loc"],
            num_nodes_ptr,
            attn_scale_ptr,
            indices_out,
            lengths_out,
            N_REQ=n_req,
            HAS_NUM_NODES=has_num_nodes,
            HAS_ATTN_SCALE=has_attn_scale,
            ANC_STRIDE=plan["ancestors"].shape[1],
            WIDTH=window_size,
            RATIO=1,
            SWA=True,
            TAIL_BASE=int(table_width) * int(storage_bs),
            LANE_STRIDE=int(lane_stride),
            LANES_PER_PAGE=int(storage_bs) // int(lane_stride),
        )
    return indices_out, lengths_out


def build_a5_tree_cmp_short_indices(
    plan: dict,
    table_width: int,
    lane_stride: int,
    storage_bs: int,
    ratio: int,
    *,
    topk: int = 512,
    indices_out: torch.Tensor | None = None,
    lengths_out: torch.Tensor | None = None,
    num_nodes: torch.Tensor | None = None,
    attn_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build [T, 1, topk] logical CMP indices + [T, 1] lengths for short-context fixed-tail-column MLA."""
    if ratio not in (1, 2):
        raise ValueError(f"Expected C1 or C2 ratio, got {ratio}")
    n = plan["n"]
    n_req = int(plan["n_req"])
    device = plan["start"].device
    if indices_out is None:
        indices_out = torch.empty((n, 1, topk), dtype=torch.int32, device=device)
    if lengths_out is None:
        lengths_out = torch.empty((n, 1), dtype=torch.int32, device=device)
    has_num_nodes = num_nodes is not None
    has_attn_scale = attn_scale is not None
    num_nodes_ptr = num_nodes if has_num_nodes else plan["start"]
    attn_scale_ptr = attn_scale if has_attn_scale else plan["start"]
    if n:
        _build_a5_fixed_tail_indices_kernel[(n,)](
            plan["start"],
            plan["depths"],
            plan["ancestors"],
            plan["req_ids"],
            plan["query_start_loc"],
            num_nodes_ptr,
            attn_scale_ptr,
            indices_out,
            lengths_out,
            N_REQ=n_req,
            HAS_NUM_NODES=has_num_nodes,
            HAS_ATTN_SCALE=has_attn_scale,
            ANC_STRIDE=plan["ancestors"].shape[1],
            WIDTH=topk,
            RATIO=ratio,
            SWA=False,
            TAIL_BASE=int(table_width) * int(storage_bs),
            LANE_STRIDE=int(lane_stride),
            LANES_PER_PAGE=int(storage_bs) // int(lane_stride),
        )
    return indices_out, lengths_out
