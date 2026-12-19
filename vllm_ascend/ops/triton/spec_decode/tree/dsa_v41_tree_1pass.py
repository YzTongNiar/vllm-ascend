# SPDX-License-Identifier: Apache-2.0
"""Single-request A3 BF16 tree attention, with per-forward schedule ownership.

Use a fresh plan["query_metadata"] for each eager forward or graph capture.
Replay the recorded gathers, packing and metadata ops on the same stream.
Only host gear parameters control dispatch. Device lengths can change at replay.
"""

import torch

try:
    from vllm.triton_utils import tl, triton
except ImportError:
    import triton
    import triton.language as tl

if __package__:
    from . import dsa_v41_tree_p0 as p0
else:
    import dsa_v41_tree_p0 as p0


@triton.jit
def _pack_swa_long_indices(Swa, SLen, Long, LLen, Out, Length, LOCAL: tl.constexpr):
    row = tl.program_id(0)
    ns = tl.load(SLen + row)
    nl = tl.load(LLen + row)
    total = ns + nl
    j = tl.arange(0, 1024)
    left = (j < ns) & (j < 128)
    s_off = tl.where(left, row * 128 + j, 0)
    s = tl.load(Swa + s_off, left, other=-1)
    k = j - ns
    right = (k >= 0) & (k < nl) & (k < 512)
    if LOCAL:
        l_off = tl.where(right, row * 512 + k, 0)
        local = tl.load(Long + l_off, right, other=0)
    else:
        local = k
    packed = tl.where(left, s, tl.where(right, 256 + local, -1))
    write = j < 640
    dst = tl.where(write, row * 640 + j, 0)
    tl.store(Out + dst, packed, write)
    tl.store(Length + row, total)


def pack_swa_long_indices_triton(swa_idx, swa_len, long_idx, long_len,
                                 long_is_local, out_idx, out_len):
    n = swa_idx.shape[0]
    if not 0 < n <= 128 or type(long_is_local) is not bool:
        raise ValueError("expected static n in [1,128] and a boolean gear")
    for x, shape in ((swa_idx, (n, 1, 128)), (long_idx, (n, 1, 512)),
                     (out_idx, (n, 1, 640)), (swa_len, (n, 1)),
                     (long_len, (n, 1)), (out_len, (n, 1))):
        if (x.shape != shape or x.dtype != torch.int32 or not x.is_contiguous()
                or x.device != swa_idx.device):
            raise ValueError(f"expected contiguous int32 {shape} on {swa_idx.device}")
    _pack_swa_long_indices[(n,)](
        swa_idx, swa_len, long_idx, long_len, out_idx, out_len, long_is_local
    )
    return out_idx, out_len


def _workspace(plan, workspace, q, short_long):
    n = plan["n"]
    shared = plan["query_metadata"]
    key = ("v41_1pass_pages", short_long, n)
    if key not in shared:
        blocks = 7 if short_long else 2 + 4 * n
        name = "v41_1pass_short" if short_long else f"v41_1pass_long_n{n}"
        pages = workspace.buffers.acquire(name, (blocks, 128, 1, 512), q.dtype, q.device)
        if not pages.is_contiguous():
            raise ValueError("packed MLA needs dense pages")
        if short_long:
            table = torch.arange(7, dtype=torch.int32, device=q.device).repeat(n, 1)
        else:
            table = torch.empty((n, 6), dtype=torch.int32, device=q.device)
            table[:, :2] = torch.arange(2, dtype=torch.int32, device=q.device)
            table[:, 2:] = torch.arange(2, blocks, dtype=torch.int32, device=q.device).view(n, 4)
        shared[key] = pages, table
    return shared[key]


def _inputs(plan, q, pages, table, indices, lengths):
    n, heads, dim = q.shape
    capacity = table.shape[1] * 128
    common = dict(
        cu_seqlens_q=plan["query_cu"],
        seqused_ori_kv=lengths.new_full((n,), capacity),
        ori_topk_length=lengths, cmp_ratio=0, ori_mask_mode=0, cmp_mask_mode=0,
        ori_win_left=0, ori_win_right=0, layout_q="TND", layout_kv="PA_BBND",
    )
    schedule = torch.ops._C_ascend.npu_sparse_flash_mla_metadata(
        heads, 1, dim, batch_size=n, max_seqlen_q=1,
        max_seqlen_ori_kv=capacity, max_seqlen_cmp_kv=0,
        ori_topk=indices.shape[-1], cmp_topk=0,
        has_ori_kv=True, has_cmp_kv=False, **common,
    )
    return dict(
        ori_kv=pages, ori_block_table=table, ori_sparse_indices=indices,
        metadata=schedule, topk_value_mode=1, return_softmax_lse=False, **common,
    )


def build_1pass_mla_inputs(
    plan, workspace, q, swa_table, swa_history, swa_nodes, *,
    short_long, has_long_context, index_source_id=None, ratio=None,
    long_table=None, long_history=None, long_nodes=None, long_slots=None, long_len=None,
):
    n = plan["n"]
    if (plan["n_req"] != 1 or not 0 < n <= 128 or q.shape[0] != n
            or q.shape[-1] != 512 or q.dtype != torch.bfloat16
            or type(short_long) is not bool or type(has_long_context) is not bool):
        raise ValueError("expected BS=1, 1..128 BF16 queries of dimension 512 and static flags")
    shared = plan["query_metadata"]
    active = "v41_1pass_active"
    source = index_source_id is not None
    if source:
        if not has_long_context or ratio not in (1, 2) or type(index_source_id) not in (str, int):
            raise ValueError("expected a C1/C2 index source with a stable layer ID")
        if short_long:
            bound = plan.get("max_kv")
            if type(bound) is not int or bound < 0 or bound // ratio > 512:
                raise ValueError("short mode requires a static bound on start + depth + 1")
        elif long_slots is None or long_len is None:
            raise ValueError("private pages require the indexer's global slots and lengths")
    elif has_long_context:
        if active not in shared:
            raise RuntimeError("Long consumer before the first index source")
        short_long, index_source_id = shared[active]

    pages, table = _workspace(plan, workspace, q, short_long)
    if "v41_1pass_swa" not in shared:
        shared["v41_1pass_swa"] = p0.build_tree_swa_shared_indices_triton(plan)
    swa_idx, swa_len = shared["v41_1pass_swa"]
    p0.gather_tree_swa_shared_triton(plan, swa_table, swa_history, swa_nodes, pages[:2])
    key = ("v41_1pass_mla", short_long, index_source_id)
    if not has_long_context:
        if key not in shared:
            shared[key] = _inputs(plan, q, pages[:2], table[:, :2].contiguous(), swa_idx, swa_len)
        return shared[key]

    if source:
        if short_long:
            p0.gather_tree_cmp_short_shared_triton(
                plan, ratio, long_table, long_history, long_nodes, pages[2:7]
            )
            visibility = ("v41_1pass_short", ratio)
            if visibility not in shared:
                long_slots, long_len = p0.build_tree_cmp_short_shared_indices_triton(plan, ratio)
            else:
                shared[key] = shared[visibility]
        else:
            p0.gather_tree_rows_fast(
                plan, long_slots, ratio, long_table, long_history, long_nodes, pages[2:]
            )
        if key not in shared:
            idx = swa_idx.new_empty((n, 1, 640))
            lengths = swa_len.new_empty((n, 1))
            pack_swa_long_indices_triton(
                swa_idx, swa_len, long_slots, long_len, short_long, idx, lengths
            )
            shared[key] = _inputs(plan, q, pages, table, idx, lengths)
            if short_long:
                shared[visibility] = shared[key]
        shared[active] = short_long, index_source_id
    return shared[key]
