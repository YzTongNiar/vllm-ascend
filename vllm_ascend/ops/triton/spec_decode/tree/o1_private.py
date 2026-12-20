# SPDX-License-Identifier: Apache-2.0
"""Opt-in O1-B private CMP builder for B4 BS1."""
import torch

from vllm_ascend.ops.triton.spec_decode.tree import dsa_v41_tree_1pass as b4
from vllm_ascend.ops.triton.spec_decode.tree import dsa_v41_tree_p0 as p0


def o1_capacity(cap, o6_safe=None):
    if type(cap) is not int:
        return False
    if cap in (256, 512, 1024):
        from vllm_ascend import envs

        return o6_safe is True and envs.VLLM_ASCEND_TREE_O1_SHORT
    if cap in (2048, 4096):
        return True
    from vllm_ascend import envs

    return envs.VLLM_ASCEND_TREE_O1_LONG and (
        cap in (8192, 16384, 32768) or (cap == 65536 and envs.VLLM_ASCEND_TREE_O1_LONG_64K))


def eligible(plan, q, enabled):
    # max_kv comes from chain_pack: exact host bound or next power of two.
    # O6 capacity can be optimistic. Require an independent floor for
    # the unmasked SWA window or use the existing B4 builder.
    if not plan.get("o6_private_safe", True):
        return False
    cap = plan.get("max_kv")
    return (enabled and plan["n_req"] == 1 and plan["n"] in (16, 24)
            and q.shape == (plan["n"], 8, 512) and q.dtype == torch.bfloat16
            and q.device.type == "npu" and plan.get("max_q") == 8
            and o1_capacity(cap, plan.get("o6_private_safe")))


def _init(plan, workspace, q, cmp_block):
    n = plan["n"]
    pages = workspace.buffers.acquire("o1_private", (5*n, 128, 1, 512), q.dtype, q.device)
    assert pages.is_contiguous()
    step = torch.arange(128, device=q.device, dtype=torch.int32)[None, :]
    col = step + plan["depths"].int()[:, None] - 127
    node = plan["ancestors"].gather(1, col.clamp_min(0).long()).int()
    sw = plan["start"][:, None] + torch.where(col < 0, col, node)
    blocks = 512 // cmp_block
    return dict(
        sw=sw[:, None].contiguous(), pages=pages, cmp_block=cmp_block,
        st=torch.arange(n, device=q.device, dtype=torch.int32).view(n, 1),
        ct=torch.arange(n*blocks, device=q.device, dtype=torch.int32).view(n, blocks),
        ranks=torch.arange(512, device=q.device, dtype=torch.int32).view(1, 1, 512),
        used=plan["start"].new_full((n,), 128),
    )


def _short_cmp_slots(plan, ratio):
    # B4 stores history at [0, 512) and tree rows at 512 + node.
    # The private gather expects floor(start / ratio) + node instead.
    if ratio not in (1, 2) or plan["max_kv"] // ratio > 512:
        raise ValueError("Invalid short CMP gear")
    local, lengths = p0.build_tree_cmp_short_shared_indices_triton(plan, ratio)
    prefix = plan["start"][:, None, None] // ratio
    return torch.where(local >= 512, local - 512 + prefix, local).contiguous(), lengths


def build_o1_inputs(plan, workspace, q, swa_table, swa_history, swa_nodes, *,
                    enabled=False, compact_swa=False, o3=False, cmp_block=128, short_long, has_long_context,
                    index_source_id=None, ratio=None, long_table=None, long_history=None,
                    long_nodes=None, long_slots=None, long_len=None):
    """Caller owns one fresh query_metadata per eager forward or graph capture.

    All layers in one Long group share a source selection and are serialized.
    Borrow the returned inputs for one MLA. Never write canonical history here.
    """
    if not eligible(plan, q, enabled) or (not has_long_context and not compact_swa):
        return b4.build_1pass_mla_inputs(
            plan, workspace, q, swa_table, swa_history, swa_nodes, short_long=short_long,
            has_long_context=has_long_context, index_source_id=index_source_id, ratio=ratio,
            long_table=long_table, long_history=long_history, long_nodes=long_nodes,
            long_slots=long_slots, long_len=long_len)
    if cmp_block not in (64, 128):
        raise ValueError("Inconsistent Long gear or page size")
    n = plan["n"]
    shared = plan["query_metadata"]
    if "o1_private" not in shared:
        shared["o1_private"] = _init(plan, workspace, q, cmp_block)
    state = shared["o1_private"]
    if state["cmp_block"] != cmp_block:
        raise ValueError("CMP block size changed within a graph")
    pages = state["pages"]
    if not has_long_context:
        # These layers consume only two B4 pages before any Long source.
        # All layers execute serially. Only scratch is borrowed, never history.
        if "active" in state:
            raise RuntimeError("SWA-only layer after Long source")
        if "swa_only" not in state:
            idx, lengths = p0.build_tree_swa_shared_indices_triton(plan)
            table = torch.arange(2, dtype=torch.int32, device=q.device).repeat(n, 1)
            state["swa_only"] = b4._inputs(plan, q, pages[:2], table, idx, lengths)
        p0.gather_tree_swa_shared_triton(plan, swa_table, swa_history, swa_nodes, pages[:2])
        return state["swa_only"]
    fast_swa = False
    if o3:
        from .o3 import try_swa
        fast_swa = try_swa(plan, state["sw"], swa_table, swa_history, swa_nodes, pages[:n])
    if not fast_swa:
        p0.gather_tree_rows_fast(plan, state["sw"], 1, swa_table, swa_history, swa_nodes, pages[:n])
    if index_source_id is not None:
        if short_long:
            # Visibility depends on topology and ratio only. The captured
            # tensor operations recompute it on every replay.
            key = ("short_cmp", ratio)
            if key not in state:
                state[key] = _short_cmp_slots(plan, ratio)
            long_slots, long_len = state[key]
        if ratio not in (1, 2) or long_slots.shape != (n, 1, 512) or long_len.shape != (n, 1):
            raise ValueError("Expected B4 C1/C2 selected slots and lengths")
        p0.gather_tree_rows_fast(plan, long_slots, ratio, long_table, long_history, long_nodes, pages[n:])
        used = long_len.reshape(n)
        # QLI can supply padding. A capture-time comparison cannot certify replay.
        cache = None
        if o3 and not torch.npu.is_current_stream_capturing():
            cache = state.setdefault("o3_schedules", {})
            key = (ratio, cmp_block)
            hit = cache.get(key)
            if hit is not None and torch.equal(used, hit["seqused_cmp_kv"]):
                state["active"] = hit
                return hit
        sparse = torch.where(state["ranks"] < used[:, None, None], state["ranks"], -1)
        common = dict(cu_seqlens_q=plan["query_cu"], seqused_ori_kv=state["used"],
                      seqused_cmp_kv=used, cmp_ratio=ratio, ori_mask_mode=4,
                      cmp_mask_mode=3, ori_win_left=127, ori_win_right=0,
                      layout_q="TND", layout_kv="PA_BBND")
        if ratio == 2:
            if o3 and "o3_residual" in state:
                common["cmp_residual_kv"] = state["o3_residual"]
            else:
                common["cmp_residual_kv"] = (plan["start"] + plan["depths"].int() + 1) % 2
                if o3:
                    state["o3_residual"] = common["cmp_residual_kv"]
        metadata = torch.ops._C_ascend.npu_sparse_flash_mla_metadata(
            8, 1, 512, batch_size=n, max_seqlen_q=1, max_seqlen_ori_kv=128,
            max_seqlen_cmp_kv=512, ori_topk=0, cmp_topk=512,
            has_ori_kv=True, has_cmp_kv=True, **common)
        state["active"] = dict(ori_kv=pages[:n], ori_block_table=state["st"],
                               cmp_kv=pages[n:].view(-1, cmp_block, 1, 512),
                               cmp_block_table=state["ct"], cmp_sparse_indices=sparse,
                               metadata=metadata, topk_value_mode=1, return_softmax_lse=False, **common)
        if cache is not None:
            cache[key] = state["active"]
    if "active" not in state:
        raise RuntimeError("Long consumer before source")
    return state["active"]
