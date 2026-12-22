# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the VLLM project
"""Freeze accepted node deltas over baseline pages before KV relocation.

Grid layout is one program per job: each program resolves the accepted node
set for its job once as BN-wide vectors, then walks the page rows in a loop
overlaying the winning node row (or the original row) into staging.

History and rationale: the original one-program-per-page-row grid multiplied
per-program descriptor loads and NPU program-launch overhead by ``max_rows``
(a few hundred page rows x hundreds of jobs per DSV4 round) while moving only
a few MB. An intermediate one-program-per-row-chunk grid removed most of that
but still paid, per program, a 2D ``(RBLK x BN)`` reduction and
``(RBLK x CBLOCK)`` copy tiles in the Ascend core unified buffer (~192 KiB
per core; 32x1024 tiles overflowed it with
"ub overflow, requires 2763264 bits while 1572864 bits available"). One
program per job keeps the unified buffer usage tiny (one row's copy tile plus
BN-wide vectors), avoids 2D reductions, and runs the per-node gathers once
per job instead of once per row chunk. The per-row selection and copy rules
are unchanged.
"""

import os

from vllm.triton_utils import tl, triton

# Byte-vector width for the row copies (one row is copied in slices of this
# many bytes; small so the copy tiles stay out of the unified buffer hot
# path).
BYTE_BLOCK = 512


def _op_a_enabled() -> bool:
    return os.environ.get("VLLM_ASCEND_TREE_A5_OP_A", "1") == "1"


@triton.jit
def freeze_node_pages(
    Desc,
    Ancestors,
    Depths,
    Starts,
    Req,
    Winners,
    Active,
    Staging,
    PageActive,
    N: tl.constexpr,
    MAX_Q: tl.constexpr,
    BN: tl.constexpr,
    CBLOCK: tl.constexpr = BYTE_BLOCK,
):
    job = tl.program_id(0)
    d = Desc + job * 10
    original = tl.load(d).to(tl.pointer_type(tl.uint8))
    row_stride = tl.load(d + 1)
    row_bytes = tl.load(d + 2)
    rows = tl.load(d + 3)
    node_data = tl.load(d + 4).to(tl.pointer_type(tl.uint8))
    table = tl.load(d + 5).to(tl.pointer_type(tl.int32))
    width = tl.load(d + 6)
    page_id = tl.load(d + 7)
    stage_offset = tl.load(d + 8)
    # SWA (0), C1 and legacy state (1) all transport one row per token.
    ratio = tl.maximum(tl.load(d + 9), 1)
    node = tl.arange(0, BN)
    req = tl.load(Req + node, node < N, other=0)
    winner = tl.load(Winners + req)
    depth = tl.load(Depths + node, node < N, other=0)
    win_depth = tl.load(Depths + winner)
    ancestor = tl.load(Ancestors + winner * MAX_Q + depth)
    selected = (node < N) & (depth <= win_depth) & (ancestor == node) & tl.load(Active + req)
    pos = tl.load(Starts + node, node < N, other=0) + depth
    # C2 and legacy C4/C128 emit only at the completion token.
    selected = selected & ((pos + 1) % ratio == 0)
    # Before the first emission the quotient is zero. Keep even masked
    # addresses inside the table, since Ascend may form them before masking.
    position = tl.maximum((pos + 1) // ratio - 1, 0)
    row_of = position % rows
    col_of = position // rows
    col = tl.where(col_of < width, col_of, 0)
    page = tl.load(table + req * width + col, (node < N) & (col_of < width), other=0)
    on_page = selected & (page > 0) & (page == page_id)
    enabled = tl.sum(on_page.to(tl.int32), 0) > 0
    tl.store(PageActive + job, enabled)
    if enabled:
        # Ascending request priority, latest accepted depth within a request.
        priority = (N - req) * (MAX_Q + 1) + depth
        lanes = tl.arange(0, CBLOCK)
        for r in range(0, rows):
            match = on_page & (row_of == r)
            best = tl.max(tl.where(match, priority, -1))
            chosen = tl.max(tl.where(match & (priority == best), node, -1))
            if chosen >= 0:
                src = node_data + chosen * row_bytes
            else:
                src = original + r * row_stride
            for begin in range(0, row_bytes, CBLOCK):
                # The FP16 scale plane has only two bytes per row. Do not
                # round its physical stride or staging offsets up to a vector.
                offset = begin + lanes
                value = tl.load(src + offset, offset < row_bytes, other=0)
                tl.store(Staging + stage_offset + r * row_bytes + offset, value, offset < row_bytes)


@triton.jit
def commit_node_pages(Desc, Staging, Active, CBLOCK: tl.constexpr = BYTE_BLOCK):
    job = tl.program_id(0)
    d = Desc + job * 10
    if tl.load(Active + job):
        rows = tl.load(d + 3)
        target = tl.load(d).to(tl.pointer_type(tl.uint8))
        stride = tl.load(d + 1)
        size = tl.load(d + 2)
        stage = tl.load(d + 8)
        lanes = tl.arange(0, CBLOCK)
        for r in range(0, rows):
            for begin in range(0, size, CBLOCK):
                offset = begin + lanes
                value = tl.load(Staging + stage + r * size + offset, offset < size, other=0)
                tl.store(target + r * stride + offset, value, offset < size)


@triton.jit
def commit_node_rows_direct(
    Desc,
    Ancestors,
    Depths,
    Starts,
    Winners,
    Active,
    MAX_Q: tl.constexpr,
    CBLOCK: tl.constexpr = BYTE_BLOCK,
):
    """Write only the accepted chain rows directly into target KV pages.

    Safe whenever original KV compaction is a no-op (e.g. DSV4.1, where SWA
    and long-context caches are committed via node_records without in-place
    relocation). Eliminates full-page staging and 128-row copy loops.
    """
    job = tl.program_id(0)
    d = Desc + job * 10
    req = tl.load(d + 9).to(tl.int64)
    if not tl.load(Active + req):
        return
    original = tl.load(d + 0).to(tl.pointer_type(tl.uint8))
    row_stride = tl.load(d + 1)
    row_bytes = tl.load(d + 2)
    rows = tl.load(d + 3)
    node_data = tl.load(d + 4).to(tl.pointer_type(tl.uint8))
    table = tl.load(d + 5).to(tl.pointer_type(tl.int32))
    width = tl.load(d + 6)
    ratio = tl.maximum(tl.load(d + 7), 1)
    page_stride = tl.load(d + 8)

    winner = tl.load(Winners + req).to(tl.int64)
    win_depth = tl.load(Depths + winner)
    lanes = tl.arange(0, CBLOCK)
    for depth in range(0, MAX_Q):
        if depth <= win_depth:
            chosen = tl.load(Ancestors + winner * MAX_Q + depth).to(tl.int64)
            if chosen >= 0:
                pos = tl.load(Starts + chosen).to(tl.int64) + depth
                if (pos + 1) % ratio == 0:
                    position = (pos + 1) // ratio - 1
                    col_of = position // rows
                    row_of = position % rows
                    if (col_of >= 0) & (col_of < width):
                        page = tl.load(table + req * width + col_of).to(tl.int64)
                        if page > 0:
                            src = node_data + chosen * row_bytes
                            dst = original + page * page_stride + row_of * row_stride
                            for begin in range(0, row_bytes, CBLOCK):
                                offset = begin + lanes
                                mask = offset < row_bytes
                                value = tl.load(src + offset, mask, other=0)
                                tl.store(dst + offset, value, mask)


@triton.jit
def commit_packed_scratch_rows_direct(
    Desc,
    Ancestors,
    Depths,
    Starts,
    Winners,
    Active,
    MAX_Q: tl.constexpr,
    CBLOCK: tl.constexpr = BYTE_BLOCK,
):
    """Copy accepted tree rows directly from A5 tail scratch pages to history pages.

    Each 12-word descriptor covers one ``(cache_plane, request)`` pair:
    ``[cache_base, row_stride, row_bytes, storage_bs, table_ptr, table_width,
       ratio, page_stride, req, scratch_page, lane_offset, qsl_req]``.
    """
    job = tl.program_id(0)
    d = Desc + job * 12
    req = tl.load(d + 8).to(tl.int64)
    if not tl.load(Active + req):
        return
    cache_base = tl.load(d + 0).to(tl.pointer_type(tl.uint8))
    row_stride = tl.load(d + 1)
    row_bytes = tl.load(d + 2)
    rows = tl.load(d + 3)
    table = tl.load(d + 4).to(tl.pointer_type(tl.int32))
    width = tl.load(d + 5)
    ratio = tl.maximum(tl.load(d + 6), 1)
    page_stride = tl.load(d + 7)
    scratch_page = tl.load(d + 9)
    lane_offset = tl.load(d + 10)
    qsl_req = tl.load(d + 11)

    winner = tl.load(Winners + req).to(tl.int64)
    win_depth = tl.load(Depths + winner)
    lanes = tl.arange(0, CBLOCK)
    for depth in range(0, MAX_Q):
        if depth <= win_depth:
            chosen = tl.load(Ancestors + winner * MAX_Q + depth).to(tl.int64)
            if chosen >= 0:
                pos = tl.load(Starts + chosen).to(tl.int64) + depth
                if (pos + 1) % ratio == 0:
                    position = (pos + 1) // ratio - 1
                    col_of = position // rows
                    row_of = position % rows
                    if (col_of >= 0) & (col_of < width):
                        dst_page = tl.load(table + req * width + col_of).to(tl.int64)
                        if dst_page > 0:
                            local_u = chosen - qsl_req
                            src = cache_base + scratch_page * page_stride + (lane_offset + local_u) * row_stride
                            dst = cache_base + dst_page * page_stride + row_of * row_stride
                            for begin in range(0, row_bytes, CBLOCK):
                                offset = begin + lanes
                                mask = offset < row_bytes
                                value = tl.load(src + offset, mask, other=0)
                                tl.store(dst + offset, value, mask)


@triton.jit
def _build_accepted_index_slots_kernel(
    Ancestors,
    Depths,
    Starts,
    Winners,
    Active,
    Table,
    OutSlots,
    TABLE_WIDTH,
    ROWS: tl.constexpr,
    RATIO: tl.constexpr,
    MAX_Q: tl.constexpr,
):
    """Build [n_req * MAX_Q, 2] int32 (page, row) coords for post-commit folded refresh."""
    idx = tl.program_id(0)
    req = idx // MAX_Q
    depth = idx % MAX_Q
    out_page = -1
    out_row = -1
    if tl.load(Active + req):
        winner = tl.load(Winners + req).to(tl.int64)
        win_depth = tl.load(Depths + winner)
        if depth <= win_depth:
            chosen = tl.load(Ancestors + winner * MAX_Q + depth).to(tl.int64)
            if chosen >= 0:
                pos = tl.load(Starts + chosen).to(tl.int64) + depth
                if (pos + 1) % RATIO == 0:
                    position = (pos + 1) // RATIO - 1
                    col_of = position // ROWS
                    row_of = position % ROWS
                    if (col_of >= 0) & (col_of < TABLE_WIDTH):
                        dst_page = tl.load(Table + req * TABLE_WIDTH + col_of).to(tl.int32)
                        if dst_page > 0:
                            out_page = dst_page
                            out_row = row_of.to(tl.int32)
    tl.store(OutSlots + idx * 2, out_page)
    tl.store(OutSlots + idx * 2 + 1, out_row)


@triton.jit
def _accepted_request_slots(
    Ancestors,
    Depths,
    Starts,
    Winners,
    Active,
    Table,
    OutSlots,
    TABLE_WIDTH,
    ROWS: tl.constexpr,
    RATIO: tl.constexpr,
    MAX_Q: tl.constexpr,
    BLOCK: tl.constexpr,
):
    req = tl.program_id(0)
    depth = tl.arange(0, BLOCK)
    active = tl.load(Active + req).to(tl.int1)
    winner = tl.where(active, tl.load(Winners + req), 0).to(tl.int32)
    last = tl.load(Depths + winner).to(tl.int32)
    valid = active & (depth < MAX_Q) & (depth <= last)
    index = winner * MAX_Q + tl.where(valid, depth, 0)
    chosen = tl.load(Ancestors + index, valid, other=-1).to(tl.int32)
    end = tl.load(Starts + tl.where(chosen >= 0, chosen, 0)).to(tl.int32) + depth + 1
    pos = end // RATIO - 1
    col = pos // ROWS
    emit = (chosen >= 0) & (end % RATIO == 0) & (pos >= 0) & (col < TABLE_WIDTH)
    page = tl.load(Table + tl.where(emit, req * TABLE_WIDTH + col, 0), emit, other=0)
    out = OutSlots + (req * MAX_Q + tl.where(depth < MAX_Q, depth, 0)) * 2
    tl.store(out, tl.where(page > 0, page, -1), depth < MAX_Q)
    tl.store(out + 1, tl.where(page > 0, pos % ROWS, -1), depth < MAX_Q)


class _AcceptedSlotsLauncher:
    def __getitem__(self, grid):
        def launch(
            Ancestors, Depths, Starts, Winners, Active, Table, OutSlots, TABLE_WIDTH, ROWS, RATIO, MAX_Q, **kwargs
        ):
            args = (Ancestors, Depths, Starts, Winners, Active, Table, OutSlots, TABLE_WIDTH, ROWS, RATIO, MAX_Q)
            if _op_a_enabled() and grid == (OutSlots.shape[0],) and OutSlots.shape[0] % MAX_Q == 0:
                return _accepted_request_slots[(grid[0] // MAX_Q,)](
                    *args, BLOCK=triton.next_power_of_2(MAX_Q), **kwargs
                )
            return _build_accepted_index_slots_kernel[grid](*args, **kwargs)

        return launch


# Both eager and full-graph callers use kernel[grid](...). Dispatch when
# launched, even if a benchmark retains the same bound launch function.
build_accepted_index_slots_kernel = _AcceptedSlotsLauncher()
