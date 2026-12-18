# SPDX-License-Identifier: Apache-2.0
"""Atlas A3 tree KV staging. All dispatch decisions use static gear metadata.

Plan rows are request-major. Ancestors are flat plan IDs, including self.
For multiple requests query_start_loc is the exclusive scan of node counts.
Shared callers guarantee <=128 nodes/request and, for CMP, end <=512.
Unused shared rows are unreachable through the sparse list.
"""
import torch
try:
    from vllm.triton_utils import tl, triton
except ImportError:
    import triton
    import triton.language as tl


@triton.jit
def _shared_indices(Start, Depth, Anc, Requests, Cu, Idx, Len,
                    STRIDE: tl.constexpr, WIDTH: tl.constexpr,
                    RATIO: tl.constexpr, MULTI: tl.constexpr):
    row = tl.program_id(0)
    first = 0
    if MULTI:
        req = tl.load(Requests + row).to(tl.int32)
        first = tl.load(Cu + req).to(tl.int32)
    start = tl.load(Start + row).to(tl.int32)
    depth = tl.load(Depth + row).to(tl.int32)
    prefix = start // RATIO
    end = (start + depth + 1) // RATIO
    begin = 0
    base = 0
    if WIDTH == 128:
        begin = tl.maximum(0, end - 128)
        base = tl.maximum(0, start - 127)
    lane = tl.arange(0, WIDTH)
    pos = begin + lane
    col = (pos + 1) * RATIO - 1 - start
    tree = (pos >= prefix) & (pos < end)
    safe_col = tl.where(tree, col, 0)
    node = tl.load(Anc + row * STRIDE + safe_col, tree, other=0).to(tl.int32)
    local = tl.where(tree, WIDTH + node - first, pos - base)
    tl.store(Idx + row * WIDTH + lane, tl.where(pos < end, local, -1))
    tl.store(Len + row, tl.minimum(WIDTH, end - begin))


def _layout(plan, width, ratio):
    n, requests = plan["n"], plan.get("n_req", 1)
    if ratio not in (1, 2) or not 1 <= requests <= n <= 128 * requests:
        raise ValueError("Invalid shared gear")
    if width == 512 and requests != 1:
        raise ValueError("Shared CMP requires one request")
    start = plan["start"]
    cu = plan["query_start_loc"] if requests > 1 else start
    assert start.is_contiguous() and cu.is_contiguous()
    if requests > 1:
        assert cu.numel() >= requests + 1 and plan["req_ids"].is_contiguous()
    return n, requests, start, cu


def _indices(plan, width, ratio):
    n, requests, start, cu = _layout(plan, width, ratio)
    anc = plan["ancestors"]
    assert anc.stride(1) == 1 and plan["depths"].is_contiguous()
    idx = start.new_empty((n, 1, width), dtype=torch.int32)
    length = idx.new_empty((n, 1))
    _shared_indices[(n,)](start, plan["depths"], anc, plan.get("req_ids", start),
                          cu, idx, length, anc.stride(0), width, ratio, requests > 1)
    return idx, length


def build_tree_swa_shared_indices_triton(plan):
    return _indices(plan, 128, 1)


def build_tree_cmp_short_shared_indices_triton(plan, ratio):
    return _indices(plan, 512, ratio)


@triton.jit
def _fill_pages(Start, Cu, Table, History, Nodes, Pages,
                N: tl.constexpr, WIDTH: tl.constexpr, RATIO: tl.constexpr,
                MULTI: tl.constexpr, BS: tl.constexpr, TS0: tl.constexpr,
                TS1: tl.constexpr, HS0: tl.constexpr, HS1: tl.constexpr,
                DIM: tl.constexpr, TILE: tl.constexpr, PER_REQ: tl.constexpr,
                TOTAL: tl.constexpr, PROGS: tl.constexpr):
    cols = tl.arange(0, DIM)
    for tile in range(tl.program_id(0), TOTAL, PROGS):
        req = tile // PER_REQ
        first = 0
        count = N
        if MULTI:
            first = tl.load(Cu + req).to(tl.int32)
            count = tl.load(Cu + req + 1).to(tl.int32) - first
        offset = (tile % PER_REQ) * TILE
        dst = req * (WIDTH + 128) + offset
        if offset < WIDTH:
            start = tl.load(Start + tl.where(count > 0, first, 0)).to(tl.int32)
            prefix = start // RATIO
            base = 0
            if WIDTH == 128:
                base = tl.maximum(0, start - 127)
            if (count > 0) & (base + offset < prefix):
                pos = base + offset + tl.arange(0, TILE)
                mask = pos < prefix
                safe = tl.where(mask, pos, 0)
                page = tl.load(Table + req * TS0 + (safe // BS) * TS1, mask, other=0)
                src = page.to(tl.int64) * HS0 + (safe % BS) * HS1
                rows = tl.load(History + src[:, None] + cols[None, :],
                               mask[:, None], other=0)
                dest = dst + tl.arange(0, TILE)
                tl.store(Pages + dest[:, None] * DIM + cols[None, :], rows, mask[:, None])
        else:
            if offset - WIDTH < count:
                local = offset - WIDTH + tl.arange(0, TILE)
                valid = local < count
                node = tl.where(valid, first + local, 0)
                data = tl.load(Nodes + node[:, None] * DIM + cols[None, :],
                               valid[:, None], other=0)
                dest_node = dst + tl.arange(0, TILE)
                tl.store(Pages + dest_node[:, None] * DIM + cols[None, :],
                         data, valid[:, None])


def _plane(n, table, history, nodes, out):
    dim = history.shape[-1]
    assert table.ndim == 2 and history.stride(-1) == 1
    assert nodes.is_contiguous() and nodes.numel() >= n * dim
    assert out.is_contiguous() and out.dtype == history.dtype == nodes.dtype
    assert 0 < dim <= 512 and dim & (dim - 1) == 0
    assert history.element_size() <= 2
    return history.shape[1], *table.stride(), *history.stride()[:2], dim


def _fill(plan, width, ratio, table, history, nodes, pages):
    n, requests, start, cu = _layout(plan, width, ratio)
    strides = _plane(n, table, history, nodes, pages)
    assert pages.shape == (requests * (width // 128 + 1), 128, 1, history.shape[-1])
    tile = 4 if width == 128 else 8
    per_req = triton.cdiv(width + (128 if requests > 1 else n), tile)
    total = requests * per_req
    progs = min(total, 48)
    _fill_pages[(progs,)](start, cu, table, history, nodes, pages, n, width, ratio,
                           requests > 1, *strides, tile, per_req, total, progs)
    return pages


def gather_tree_swa_shared_triton(plan, table, history, nodes, pages):
    return _fill(plan, 128, 1, table, history, nodes, pages)


def gather_tree_cmp_short_shared_triton(plan, ratio, table, history, nodes, pages):
    return _fill(plan, 512, ratio, table, history, nodes, pages)


@triton.jit
def _persistent_rows(Slots, Start, Requests, Table, History, Nodes, Out,
                     WIDTH: tl.constexpr, RATIO: tl.constexpr, BS: tl.constexpr,
                     TS0: tl.constexpr, TS1: tl.constexpr, HS0: tl.constexpr,
                     HS1: tl.constexpr, DIM: tl.constexpr, TILE: tl.constexpr,
                     TOTAL: tl.constexpr, PROGS: tl.constexpr):
    cols = tl.arange(0, DIM)
    for tile in range(tl.program_id(0), TOTAL, PROGS):
        row = tile // (WIDTH // TILE)
        offsets = tile * TILE + tl.arange(0, TILE)
        slots = tl.load(Slots + offsets).to(tl.int32)
        dst = Out + offsets[:, None] * DIM + cols[None, :]
        high = tl.max(slots, axis=0)
        if high < 0:
            tl.store(dst, tl.full((TILE, DIM), 0, Out.dtype.element_ty))
        else:
            prefix = tl.load(Start + row).to(tl.int32) // RATIO
            req = tl.load(Requests + row).to(tl.int32)
            hist = (slots >= 0) & (slots < prefix)
            safe = tl.where(hist, slots, 0)
            page = tl.load(Table + req * TS0 + (safe // BS) * TS1, hist, other=0)
            src = page.to(tl.int64) * HS0 + (safe % BS) * HS1
            old = tl.load(History + src[:, None] + cols[None, :], hist[:, None], other=0)
            if high < prefix:
                tl.store(dst, old)
            else:
                tree = slots >= prefix
                node = tl.where(tree, slots - prefix, 0)
                new = tl.load(Nodes + node[:, None] * DIM + cols[None, :],
                              tree[:, None], other=0)
                tl.store(dst, tl.where(tree[:, None], new, old))


def gather_tree_rows_fast(plan, slots, ratio, table, history, nodes, out):
    """Original global slot ABI, including zero padding for indexer rescoring."""
    n, groups, width = slots.shape
    assert groups == 1 and slots.is_contiguous() and ratio in (1, 2)
    assert plan["start"].is_contiguous() and plan["req_ids"].is_contiguous()
    strides = _plane(n, table, history, nodes, out)
    assert out.numel() == n * width * history.shape[-1] and width % 16 == 0
    tile = 32 if history.shape[-1] * history.element_size() <= 512 and width % 32 == 0 else 16
    total = n * (width // tile)
    progs = min(total, 48)
    if total:
        _persistent_rows[(progs,)](slots, plan["start"], plan["req_ids"], table,
                                   history, nodes, out, width, ratio, *strides,
                                   tile, total, progs)
    return out


def tree_mla_inputs(plan, workspace, q, slots, lengths, ratio, table, history, nodes,
                    *, use_shared=False, single_sequence=False):
    """Refresh pages before consulting the per-plan schedule cache."""
    n, heads, dim = q.shape
    width = slots.shape[-1]
    assert width in (128, 512) and n == plan["n"]
    assert not single_sequence or (use_shared and plan["n_req"] == 1)
    blocks = width // 128 + int(use_shared)
    owners = plan["n_req"] if use_shared else n
    batch = 1 if single_sequence else n
    shared = plan["query_metadata"]
    key = ("v41_p0_pages", width, use_shared, single_sequence, n, owners, dim, history.dtype)
    if key not in shared:
        shape = (owners * blocks, 128, 1, dim)
        pages = workspace.buffers.acquire(f"v41_p0_{width}_{blocks}", shape, history.dtype, q.device)
        mapping = torch.arange(owners * blocks, dtype=torch.int32, device=q.device).view(owners, blocks)
        if use_shared and not single_sequence:
            if owners == 1:
                mapping = mapping.repeat(n, 1)
            else:
                mapping = mapping.index_select(0, plan["req_ids"].long().view(-1))
        shared[key] = pages, mapping
    pages, mapping = shared[key]
    if not use_shared:
        gather_tree_rows_fast(plan, slots, ratio, table, history, nodes, pages)
    elif width == 128:
        assert ratio == 1
        gather_tree_swa_shared_triton(plan, table, history, nodes, pages)
    else:
        gather_tree_cmp_short_shared_triton(plan, ratio, table, history, nodes, pages)

    schedule_key = ("v41_p0_mla", key, heads, ratio, id(slots), id(lengths))
    if schedule_key not in shared:
        local = slots
        if not use_shared:
            lanes = torch.arange(width, dtype=torch.int32, device=q.device)
            local = torch.where(lanes < lengths, lanes, -1).unsqueeze(1)
        cu = (torch.arange(2, dtype=torch.int32, device=q.device) * n
              if single_sequence else plan["query_cu"])
        capacity = blocks * 128
        common = dict(
            cu_seqlens_q=cu,
            seqused_ori_kv=lengths.new_full((batch,), capacity),
            ori_topk_length=lengths, cmp_ratio=0, ori_mask_mode=0, cmp_mask_mode=0,
            ori_win_left=0, ori_win_right=0, layout_q="TND", layout_kv="PA_BBND",
        )
        schedule = torch.ops._C_ascend.npu_sparse_flash_mla_metadata(
            heads, 1, dim, batch_size=batch, max_seqlen_q=n if single_sequence else 1,
            max_seqlen_ori_kv=capacity, max_seqlen_cmp_kv=0, ori_topk=width,
            cmp_topk=0, has_ori_kv=True, has_cmp_kv=False, **common,
        )
        shared[schedule_key] = dict(
            ori_kv=pages, ori_block_table=mapping, ori_sparse_indices=local,
            metadata=schedule, topk_value_mode=1, return_softmax_lse=True, **common,
        )
    return shared[schedule_key]
