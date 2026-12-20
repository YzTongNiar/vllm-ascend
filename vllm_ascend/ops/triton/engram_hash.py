# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Engram hash kernels; model code owns buffers and launch scheduling."""

from vllm.triton_utils import tl, triton


@triton.jit(do_not_specialize=["num_tokens", "num_query_rows"])
def _engram_req_index_kernel(
    query_start_loc,
    req_ids,
    num_tokens,
    num_query_rows,
    query_stride,
    BLOCK_T: tl.constexpr,
):
    """Map each token to the request row whose chunk contains it.

    Split out of ``_hash_ids_kernel``: the Ascend bishengir backend aborts on
    the per-token search when it shares a kernel with the hash body
    ("LLVM ERROR: The buffer memory has been released"), while both halves
    compile on their own. Hoisting also runs the search once per token instead
    of once per (token, layer) program.
    """
    token = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    valid = token < num_tokens
    lo = tl.full((BLOCK_T,), 0, tl.int32)
    hi = tl.full((BLOCK_T,), num_query_rows, tl.int32)
    while tl.sum((lo < hi).to(tl.int32), 0) > 0:
        mid = (lo + hi) // 2
        end = tl.load(query_start_loc + (mid + 1) * query_stride, lo < hi, other=0)
        right = token >= end
        active = lo < hi
        lo = tl.where(active & right, mid + 1, lo)
        hi = tl.where(active & ~right, mid, hi)
    tl.store(req_ids + token, tl.minimum(lo, num_query_rows - 1), mask=valid)


@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "num_slots",
        "num_table_rows",
        "max_blocks",
    ]
)
def _hash_ids_kernel(
    input_ids,
    token_map,
    dead_mask,
    positions,
    block_table,
    query_start_loc,
    req_ids,
    multipliers,
    primes,
    offsets,
    cache,
    lookback_token_ids,
    lookback_dead_mask,
    output,
    num_tokens,
    num_slots,
    pad_id,
    input_stride,
    mask_stride,
    position_stride,
    table_stride,
    table_col_stride,
    query_stride,
    num_table_rows,
    max_blocks,
    cache_block_size,
    MAX_NGRAM: tl.constexpr,
    num_heads,
    BLOCK_T: tl.constexpr,
    BLOCK_H: tl.constexpr,
    dead_id,
    lookback_depth,
    lookback_row_stride,
    lookback_col_stride,
    lookback_mask_row_stride,
    lookback_mask_col_stride,
    tree_parents=None,
    tree_parents_stride=0,
    tree_num_nodes=None,
    IS_TREE: tl.constexpr = False,
):
    token = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    layer = tl.program_id(1)
    num_layers = tl.num_programs(1)
    valid = token < num_tokens
    # The request search lives in _engram_req_index_kernel (see its docstring).
    if req_ids is None:
        req = tl.full((BLOCK_T,), 0, tl.int64)
    else:
        req = tl.load(req_ids + token, valid, other=0).to(tl.int64)
    chunk_idx = tl.load(query_start_loc + req * query_stride)
    chunk_idx = tl.minimum(chunk_idx, num_tokens - 1).to(tl.int64)
    chunk_start = tl.load(positions + chunk_idx * position_stride)
    if IS_TREE:
        # Nonnegative cursors address chunk rows, -1 is committed P-1.
        # A zero count denotes a linear request in a mixed batch.
        cur_node = token - chunk_idx
        count = tl.load(tree_num_nodes + req, valid, other=0)
        tree_row = (count > 0) & (cur_node <= count) & (cur_node <= tree_parents_stride)
    else:
        position = tl.load(positions + token * position_stride, valid, other=0).to(tl.int64)
    head = tl.arange(0, BLOCK_H)
    blocked = tl.full((BLOCK_T,), False, tl.int1)
    rolling = tl.full((BLOCK_T,), 0, tl.int64)
    for shift in tl.static_range(MAX_NGRAM):
        if IS_TREE:
            if shift > 0:
                walk = tree_row & (cur_node > 0)
                slot = tl.where(walk, cur_node - 1, 0)
                parent = tl.load(tree_parents + req * tree_parents_stride + slot, walk, other=0)
                # A topological parent must precede its child. Never let a
                # stale padded link address another request or its history.
                bad = walk & ((parent < 0) | (parent >= cur_node))
                blocked |= bad
                cur_node = tl.where(walk, tl.where(bad, 0, parent), cur_node - 1)
            in_batch = cur_node >= 0
            batch_idx = chunk_idx + tl.maximum(cur_node, 0)
            # Only negative cursors use absolute positions (history/cache).
            lookback = chunk_start + tl.minimum(cur_node, 0)
        else:
            lookback = position - shift
            in_batch = lookback >= chunk_start
            batch_idx = tl.maximum(token - shift, 0)
        batch_token = tl.load(input_ids + batch_idx * input_stride, valid & in_batch, other=0)
        batch_source = tl.load(token_map + batch_token, valid & in_batch, other=0)
        batch_dead = tl.load(dead_mask + batch_idx * mask_stride, valid & in_batch, other=False)
        batch_source = tl.where(batch_dead, dead_id, batch_source)

        col = chunk_start - 1 - lookback
        in_window = valid & ~in_batch & (col >= 0) & (col < lookback_depth)
        col = tl.minimum(tl.maximum(col, 0), lookback_depth - 1)
        window_token = tl.load(
            lookback_token_ids + req * lookback_row_stride + col * lookback_col_stride,
            in_window,
            other=-1,
        )
        known = in_window & (window_token >= 0)
        window_source = tl.load(token_map + window_token, known, other=0)
        window_dead = tl.load(
            lookback_dead_mask + req * lookback_mask_row_stride + col * lookback_mask_col_stride,
            known,
            other=False,
        )
        window_source = tl.where(window_dead, dead_id, window_source)

        if cache is not None:
            clamped = tl.minimum(tl.maximum(lookback, 0), max_blocks * cache_block_size - 1)
            block_row = tl.minimum(req, num_table_rows - 1)
            needs_cache = valid & ~in_batch & ~known
            block = tl.load(
                block_table + block_row * table_stride + (clamped // cache_block_size) * table_col_stride,
                needs_cache,
                other=0,
            ).to(tl.int64)
            slot = tl.minimum(
                tl.maximum(block * cache_block_size + clamped % cache_block_size, 0),
                num_slots - 1,
            )
            fallback = tl.load(cache + slot, needs_cache, other=0)
        else:
            fallback = tl.full((BLOCK_T,), pad_id, tl.int32)
        source = tl.where(in_batch, batch_source, tl.where(known, window_source, fallback)).to(tl.int64)
        blocked |= (lookback < 0) | (source == dead_id)
        value = tl.where(blocked, pad_id, source)
        multiplier = tl.load(multipliers + layer * MAX_NGRAM + shift)
        rolling ^= value * multiplier
        if shift > 0:
            col = (shift - 1) * num_heads + head
            param_offset = layer * (MAX_NGRAM - 1) * num_heads + col
            prime = tl.load(primes + param_offset, head < num_heads, other=1)
            offset = tl.load(offsets + param_offset, head < num_heads, other=0)
            hashed = rolling[:, None] % prime[None, :] + offset[None, :]
            out_offset = (token.to(tl.int64) * num_layers + layer)[:, None] * ((MAX_NGRAM - 1) * num_heads) + col[
                None, :
            ]
            tl.store(output + out_offset, hashed, valid[:, None] & (head < num_heads))


def tree_hash_ids(state, input_ids, positions, query_start_loc, dead_mask, history, history_dead, parents, counts):
    """MRV2 tree launch. Preserve the separate request search on BiShengIR."""
    import torch
    from vllm.models.deepseek_v41.common.engram import DEAD_ID

    tokens = input_ids.shape[0]
    layers, ngram = state.multipliers.shape
    heads = state.primes.shape[-1]
    output = input_ids.new_empty((tokens, layers, (ngram - 1) * heads), dtype=torch.int32)
    if tokens == 0:
        return output
    from vllm_ascend import envs

    blocks = triton.cdiv(tokens, 32)
    # min(lower_bound, num_query_rows - 1) is zero for one row,
    # including padded tokens. Keep multi-row search separate on Ascend.
    if envs.VLLM_ASCEND_TREE_O4_BARRIER and query_start_loc.numel() == 2:
        req_ids = None
    else:
        req_ids = input_ids.new_empty(tokens, dtype=torch.int32)
        _engram_req_index_kernel[(blocks,)](
            query_start_loc, req_ids, tokens, query_start_loc.numel() - 1, query_start_loc.stride(0), BLOCK_T=32
        )
    _hash_ids_kernel[(blocks, layers)](
        input_ids, state.token_map, dead_mask, positions, None, query_start_loc, req_ids,
        state.multipliers, state.primes, state.offsets, None, history, history_dead, output,
        tokens, 0, state.pad_id,
        input_stride=input_ids.stride(0),
        mask_stride=dead_mask.stride(0),
        position_stride=positions.stride(0),
        table_stride=0,
        table_col_stride=0,
        query_stride=query_start_loc.stride(0),
        num_table_rows=0,
        max_blocks=0,
        cache_block_size=state.block_size,
        MAX_NGRAM=ngram,
        num_heads=heads,
        BLOCK_T=32,
        BLOCK_H=triton.next_power_of_2(heads),
        dead_id=DEAD_ID,
        lookback_depth=history.shape[1],
        lookback_row_stride=history.stride(0),
        lookback_col_stride=history.stride(1),
        lookback_mask_row_stride=history_dead.stride(0),
        lookback_mask_col_stride=history_dead.stride(1),
        tree_parents=parents,
        tree_parents_stride=parents.stride(0),
        tree_num_nodes=counts,
        IS_TREE=True,
        num_warps=4,
    )
    return output
