# SPDX-License-Identifier: Apache-2.0
"""Optional A3 tree rescoring. All dispatch and allocation sizes are static."""
import torch
try:
    from vllm.triton_utils import tl, triton
except ImportError:
    import triton
    import triton.language as tl


@triton.jit
def _gather_pair(Slots, Start, Requests, Table, KH, KN, SH, SN, KO, SO,
                 RATIO: tl.constexpr, BS: tl.constexpr,
                 T0: tl.constexpr, T1: tl.constexpr,
                 K0: tl.constexpr, K1: tl.constexpr,
                 S0: tl.constexpr, S1: tl.constexpr,
                 PER_ROW: tl.constexpr, TOTAL: tl.constexpr):
    col = tl.arange(0, 128)
    for tile in range(tl.program_id(0), TOTAL, 48):
        row = tile // PER_ROW
        off = tile * 16 + tl.arange(0, 16)
        slot = tl.load(Slots + off).to(tl.int32)
        prefix = tl.load(Start + row).to(tl.int32) // RATIO
        req = tl.load(Requests + row).to(tl.int32)
        hist = (slot >= 0) & (slot < prefix)
        pos = tl.where(hist, slot, 0)
        index = tl.where(hist, req * T0 + (pos // BS) * T1, 0)
        page = tl.load(Table + index, hist, other=0).to(tl.int64)
        within = pos % BS
        kb = tl.where(hist, page * K0 + within * K1, 0)
        sb = tl.where(hist, page * S0 + within * S1, 0)
        k = tl.load(KH + kb[:, None] + col[None, :], hist[:, None], other=0)
        s = tl.load(SH + sb, hist, other=0)
        if tl.max(slot, axis=0) >= prefix:
            tree = (slot >= 0) & (slot >= prefix)
            node = tl.where(tree, slot - prefix, 0)
            nk = tl.load(KN + node[:, None] * 128 + col[None, :],
                         tree[:, None], other=0)
            ns = tl.load(SN + node, tree, other=0)
            k = tl.where(tree[:, None], nk, k)
            s = tl.where(tree, ns, s)
        tl.store(KO + off[:, None] * 128 + col[None, :], k)
        tl.store(SO + off, s)


def gather_indexer_kv_and_scale_triton(plan, slots, ratio, table, k_hist, k_nodes,
                                       s_hist, s_nodes, k_out, s_out):
    n, groups, width = slots.shape
    assert n == plan["n"] and groups == 1 and width % 16 == 0
    assert slots.is_contiguous() and ratio in (1, 2) and table.ndim == 2
    assert plan["start"].is_contiguous() and plan["req_ids"].is_contiguous()
    assert k_hist.shape[:2] == s_hist.shape[:2]
    for hist, nodes, out, dim, dtype in (
        (k_hist, k_nodes, k_out, 128, torch.int8),
        (s_hist, s_nodes, s_out, 1, torch.float16),
    ):
        assert hist.shape[-1] == dim and hist.stride(-1) == 1
        assert hist.dtype == nodes.dtype == out.dtype == dtype
        assert nodes.is_contiguous() and nodes.numel() >= n * dim
        assert out.is_contiguous() and out.numel() == n * width * dim
    if n:
        _gather_pair[(48,)](
            slots, plan["start"], plan["req_ids"], table, k_hist, k_nodes,
            s_hist, s_nodes, k_out, s_out, ratio, k_hist.shape[1],
            *table.stride(), *k_hist.stride()[:2], *s_hist.stride()[:2],
            width // 16, n * (width // 16))
    return k_out, s_out


@triton.jit
def _post(Dots, QS, W, KS, Slots, Out, H: tl.constexpr,
          Q0: tl.constexpr, Q1: tl.constexpr, W0: tl.constexpr, W1: tl.constexpr,
          PER_ROW: tl.constexpr, TOTAL: tl.constexpr):
    h = tl.arange(0, H)
    for tile in range(tl.program_id(0), TOTAL, 48):
        row = tile // PER_ROW
        off = tile * 16 + tl.arange(0, 16)
        q = tl.load(QS + row * Q0 + h * Q1).to(tl.float32)
        w = tl.load(W + row * W0 + h * W1).to(tl.float32)
        d = tl.load(Dots + off[:, None] * H + h[None, :]).to(tl.float32)
        score = tl.sum(tl.maximum(d, 0.0) * (q * w)[None, :], axis=1)
        score = score * tl.load(KS + off).to(tl.float32)
        valid = tl.load(Slots + off) >= 0
        tl.store(Out + off, tl.where(valid, score, -float("inf")))


def _scores(query, query_scale, weights, keys, key_scale, slots, mode):
    if mode == "fp16":
        dtype = torch.float16
        k = keys.to(dtype).mul_(1.0 / 256.0)
    elif mode in ("bf16", "triton"):
        dtype = torch.bfloat16
        k = keys.to(dtype)
    else:
        raise ValueError(f"Invalid joint topk mode {mode!r}")
    dots = torch.bmm(k, query.to(dtype).transpose(1, 2))
    if mode == "triton":
        n, width, heads = dots.shape
        assert width % 16 == 0 and heads == triton.next_power_of_2(heads)
        assert dots.is_contiguous() and slots.is_contiguous() and key_scale.is_contiguous()
        scores = dots.new_empty((n, width), dtype=torch.float32)
        if n:
            _post[(48,)](dots, query_scale, weights, key_scale, slots, scores,
                         heads, *query_scale.stride(), *weights.stride(),
                         width // 16, n * (width // 16))
        return scores
    dots.relu_()
    eff = (query_scale.float() * weights.float()).to(dtype)
    scores = torch.bmm(dots, eff.unsqueeze(-1)).squeeze(-1).float()
    return scores.mul_(key_scale.squeeze(-1).float()).masked_fill_(slots < 0, -float("inf"))


def _select(scores, slots):
    order = scores.topk(512, dim=-1).indices
    selected = slots.gather(1, order).int()
    lengths = (selected >= 0).sum(-1, keepdim=True, dtype=torch.int32)
    return selected.unsqueeze(1).contiguous(), lengths


def joint_topk_bf16_factored(query, query_scale, weights, keys, key_scale, slots):
    return _select(_scores(query, query_scale, weights, keys, key_scale, slots, "bf16"), slots)


def joint_topk_scaled_fp16(query, query_scale, weights, keys, key_scale, slots):
    return _select(_scores(query, query_scale, weights, keys, key_scale, slots, "fp16"), slots)


def joint_topk_fused_post_triton(query, query_scale, weights, keys, key_scale, slots):
    return _select(_scores(query, query_scale, weights, keys, key_scale, slots, "triton"), slots)


VARIANTS = {"bf16": joint_topk_bf16_factored, "fp16": joint_topk_scaled_fp16,
            "triton": joint_topk_fused_post_triton}


def merge_tree_indexer_topk_fast(plan, ratio, prefix_indices, query, query_scale,
                                 weights, history, nodes, table, *, mode="bf16"):
    if __package__:
        from .dsa_v41_tree import _visible
    else:
        from dsa_v41_tree import _visible
    score = VARIANTS[mode]
    n = plan["n"]
    prefix = plan["start"][:, None] // ratio
    selected = prefix_indices.reshape(n, 512).int()
    all_ids = torch.arange(512, device=query.device, dtype=torch.int32)
    selected = torch.where(prefix <= 512, all_ids, selected)
    selected = torch.where((selected >= 0) & (selected < prefix), selected, -1)
    width = max(16, triton.next_power_of_2(plan["ancestors"].shape[1]))
    emitted, _ = _visible(plan, width, ratio, nodes_only=True)
    slots = torch.cat((selected, emitted[:, 0]), dim=1)
    keys = history[0].new_empty((n, 512 + width, 128))
    scales = history[1].new_empty((n, 512 + width, 1))
    gather_indexer_kv_and_scale_triton(plan, slots.unsqueeze(1), ratio, table,
                                       history[0], nodes[0], history[1], nodes[1],
                                       keys, scales)
    return score(query, query_scale, weights, keys, scales, slots)
