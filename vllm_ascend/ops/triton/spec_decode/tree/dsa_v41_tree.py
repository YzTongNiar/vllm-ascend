# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A3 V4.1 tree verification. No canonical cache is written here.

Slot IDs below the request's committed length address paged history. Above
that boundary, subtract the length to obtain a *flat plan node ID*. Only
the ancestor map can introduce these IDs. SparseFlashMLA has one ori_kv
pointer, so we gather the selected rows into bounded request-local pages
and rebase the sparse list before each pass.
"""

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _visible_indices(
    Start,
    Depth,
    Ancestors,
    Indices,
    Lengths,
    STRIDE: tl.constexpr,
    WIDTH: tl.constexpr,
    RATIO: tl.constexpr,
    SWA: tl.constexpr,
    NODES_ONLY: tl.constexpr,
):
    row = tl.program_id(0)
    lane = tl.arange(0, WIDTH)
    start = tl.load(Start + row)
    depth = tl.load(Depth + row).to(tl.int32)
    prefix = start // RATIO
    end = (start + depth + 1) // RATIO
    begin = 0
    if SWA:
        begin = tl.maximum(0, end - WIDTH)
    if NODES_ONLY:
        begin = prefix
    pos = begin + lane
    # Compressed row p is emitted by absolute position (p+1)*ratio-1.
    # This includes an odd C2 root paired with the committed ring tail.
    column = (pos + 1) * RATIO - 1 - start
    tree = (pos >= prefix) & (pos < end)
    safe_col = tl.where(tree, column, 0)
    node = tl.load(Ancestors + row * STRIDE + safe_col, tree, other=0).to(tl.int32)
    slot = tl.where(tree, prefix + node, pos)
    tl.store(Indices + row * WIDTH + lane, tl.where(pos < end, slot, -1))
    tl.store(Lengths + row, tl.minimum(end - begin, WIDTH))


def _visible(plan, width, ratio, *, swa=False, nodes_only=False):
    if ratio not in (1, 2):
        raise ValueError("Tree index compression must be C1 or C2")
    n = plan["n"]
    indices = plan["start"].new_empty((n, 1, width), dtype=torch.int32)
    lengths = indices.new_empty((n, 1))
    if n:
        _visible_indices[(n,)](
            plan["start"],
            plan["depths"],
            plan["ancestors"],
            indices,
            lengths,
            plan["ancestors"].shape[1],
            width,
            ratio,
            swa,
            nodes_only,
        )
    return indices, lengths


def build_tree_swa_indices_triton(plan):
    """Return [T,1,128] prefix/ancestor slots and [T,1] visible counts."""
    return _visible(plan, 128, 1, swa=True)


def build_tree_cmp_short_indices_triton(plan, ratio):
    """Select every completed compressed row for a short-context gear."""
    return _visible(plan, 512, ratio)


@triton.jit
def _gather_rows(
    Slots,
    Start,
    Requests,
    Table,
    History,
    Nodes,
    Out,
    WIDTH: tl.constexpr,
    RATIO: tl.constexpr,
    BS: tl.constexpr,
    TS0: tl.constexpr,
    TS1: tl.constexpr,
    HS0: tl.constexpr,
    HS1: tl.constexpr,
    DIM: tl.constexpr,
    TILE: tl.constexpr,
):
    # Only touch the selected rows, even for strided hybrid cache planes.
    tile = tl.program_id(0)
    row = tile // (WIDTH // TILE)
    offsets = tile * TILE + tl.arange(0, TILE)
    slots = tl.load(Slots + offsets)
    prefix = tl.load(Start + row) // RATIO
    req = tl.load(Requests + row)
    hist = (slots >= 0) & (slots < prefix)
    safe_slots = tl.where(hist, slots, 0)
    page = tl.load(Table + req * TS0 + (safe_slots // BS) * TS1, hist, other=0)
    cols = tl.arange(0, DIM)
    base = page.to(tl.int64) * HS0 + (safe_slots % BS) * HS1
    old = tl.load(History + base[:, None] + cols[None, :], hist[:, None], other=0)
    is_node = slots >= prefix
    safe_node = tl.where(is_node, slots - prefix, 0)
    new = tl.load(Nodes + safe_node[:, None] * DIM + cols[None, :], is_node[:, None], other=0)
    value = tl.where(hist[:, None], old, tl.where(is_node[:, None], new, 0))
    tl.store(Out + offsets[:, None] * DIM + cols[None, :], value)


def gather_tree_rows(plan, slots, ratio, table, history, nodes, out):
    """Gather one BF16, INT8 or FP16 plane. Nodes and output are dense."""
    n, _, width = slots.shape
    dim = history.shape[-1]
    assert history.stride(-1) == 1 and nodes.is_contiguous() and slots.is_contiguous()
    assert out.is_contiguous() and out.numel() == n * width * dim
    tile = 16
    assert width % tile == 0
    _gather_rows[(n * (width // tile),)](
        slots,
        plan["start"],
        plan["req_ids"],
        table,
        history,
        nodes,
        out,
        width,
        ratio,
        history.shape[1],
        *table.stride(),
        *history.stride()[:2],
        dim,
        tile,
    )
    return out


def _joint_topk(query, query_scale, weights, keys, key_scale, slots):
    # INT8 products and their 128-term sums are exactly representable in FP32.
    # Use the same rounded scales and weights as QLI, including signed weights.
    dots = torch.bmm(keys.float(), query.float().transpose(1, 2))
    dots = dots * query_scale.float()[:, None, :] * key_scale.float()
    scores = (dots.relu() * weights.float()[:, None, :]).sum(-1)
    scores = scores.masked_fill(slots < 0, -float("inf"))
    order = scores.topk(512, dim=-1).indices
    selected = slots.gather(1, order)
    lengths = (selected >= 0).sum(-1, keepdim=True, dtype=torch.int32)
    return selected.unsqueeze(1).contiguous(), lengths


def merge_tree_indexer_topk(
    plan,
    ratio,
    prefix_indices,
    query,
    query_scale,
    weights,
    history,
    nodes,
    table,
):
    """Rescore QLI's prefix winners and just the emitted ancestors.

    A mixed or replayed batch can include short rows. For those requests
    enumerate the entire prefix, ignoring QLI padding and candidate filters.
    No host branch depends on replay-time lengths or tree topology.
    """
    import os

    joint_mode = os.getenv("VLLM_TREE_FAST_JOINT_TOPK", "triton").strip().lower()
    if joint_mode not in ("off", "bf16", "fp16", "triton"):
        raise ValueError(f"Invalid VLLM_TREE_FAST_JOINT_TOPK={joint_mode!r}")
    if query.device.type == "npu" and joint_mode != "off":
        from .fast_joint_topk import merge_tree_indexer_topk_fast

        return merge_tree_indexer_topk_fast(
            plan,
            ratio,
            prefix_indices,
            query,
            query_scale,
            weights,
            history,
            nodes,
            table,
            mode=joint_mode,
        )

    n = plan["n"]
    prefix = plan["start"][:, None] // ratio
    selected = prefix_indices.reshape(n, 512).int()
    all_ids = torch.arange(512, device=query.device, dtype=torch.int32)
    selected = torch.where(prefix <= 512, all_ids, selected)
    selected = torch.where((selected >= 0) & (selected < prefix), selected, -1)
    width = max(16, triton.next_power_of_2(plan["ancestors"].shape[1]))
    emitted, _ = _visible(plan, width, ratio, nodes_only=True)
    slots = torch.cat((selected, emitted[:, 0]), dim=1)
    import os
    use_fast = query.device.type == "npu" and os.getenv("VLLM_TREE_P0_SHARED", "1") != "0"
    if use_fast:
        from vllm_ascend.ops.triton.spec_decode.tree.dsa_v41_tree_p0 import gather_tree_rows_fast
    gather_fn = gather_tree_rows_fast if use_fast else gather_tree_rows
    planes = []
    for cache, staged in zip(history, nodes):
        out = cache.new_empty((n, 512 + width, cache.shape[-1]))
        planes.append(gather_fn(plan, slots.unsqueeze(1), ratio, table, cache, staged, out))
    return _joint_topk(query, query_scale, weights, *planes, slots)


@triton.jit
def _lse_merge(Out1, Lse1, Out2, Lse2, Lengths, Out, HEADS: tl.constexpr, DIM: tl.constexpr):
    row = tl.program_id(0)
    valid = tl.load(Lengths + row // HEADS) > 0
    a = tl.load(Lse1 + row).to(tl.float32)
    b = tl.where(valid, tl.load(Lse2 + row).to(tl.float32), -float("inf"))
    m = tl.maximum(a, b)
    wa = tl.exp(a - m)
    wb = tl.exp(b - m)
    offsets = row * DIM + tl.arange(0, DIM)
    x = tl.load(Out1 + offsets).to(tl.float32)
    # A zero weight alone would still propagate an undefined NaN output.
    y = tl.where(valid, tl.load(Out2 + offsets).to(tl.float32), 0.0)
    value = (wa * x + wb * y) / (wa + wb)
    tl.store(Out + offsets, tl.where(valid, value, x))


def lse_merge_tree_triton(out1, lse1, out2, lse2, cmp_lengths, out):
    """Merge natural-log [1,T,H] partitions, with one final BF16 store."""
    n, heads, dim = out1.shape
    assert dim == 512 and out.shape == out1.shape == out2.shape
    assert lse1.shape == lse2.shape == (1, n, heads)
    assert lse1.dtype == lse2.dtype == torch.float32 and out.dtype == torch.bfloat16
    assert cmp_lengths.numel() == n and out.is_contiguous()
    if n:
        _lse_merge[(n * heads,)](
            out1.contiguous(),
            lse1.contiguous(),
            out2.contiguous(),
            lse2.contiguous(),
            cmp_lengths.contiguous(),
            out,
            heads,
            dim,
        )
    return out


def tree_sparse_flash_mla(q, scale, sinks, swa_inputs, long_inputs, neg_sinks):
    """A3 only supports a single sparse ori list per pass. Count the sink once."""
    mla = torch.ops._C_ascend.npu_sparse_flash_mla
    first, lse1 = mla(q, sinks=sinks, softmax_scale=scale, **swa_inputs)
    if long_inputs is None:
        return first
    assert neg_sinks is not None
    second, lse2 = mla(q, sinks=neg_sinks, softmax_scale=scale, **long_inputs)
    return lse_merge_tree_triton(first, lse1, second, lse2, long_inputs["ori_topk_length"], torch.empty_like(first))
