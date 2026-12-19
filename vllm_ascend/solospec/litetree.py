# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Ascend NPU TP-aware LiteTreeScorer (Two-Pass) and OnePassScorer (One-Pass)."""

import heapq
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file


def _ranks_of(tokens: torch.Tensor, rows: torch.Tensor, k: int) -> torch.Tensor:
    """For each token in `tokens[..., S]`, find its first index in `rows[..., K]`, else `k`."""
    eq = tokens.unsqueeze(-1) == rows.unsqueeze(-2)
    any_eq = eq.any(dim=-1)
    first = eq.to(torch.int64).argmax(dim=-1)
    return torch.where(any_eq, first, k)


def build_tree_best_first(
    scores: torch.Tensor,
    ids: torch.Tensor,
    root: int,
    budget: int = 32,
    live_rows: int = 31,
    mask_id: int = 248063,
):
    """Exact best-first tree builder matching litetree_kernels.py & qwen_onepass_runtime.py.

    scores: [31, 21, 20] FP32 log-probs (slot 20 = root at depth 0, slots 0..19 = parent rank at depth >= 1)
    ids:    [31, 20] int64 candidate token IDs
    """
    k = ids.shape[1]
    ids_cpu = ids[:live_rows].cpu().tolist()
    vals_cpu = scores[:live_rows].cpu().tolist()
    tokens = [int(root)]
    parents = [-1]
    depths = [0]
    queue = []

    def offer(parent_node: int, slot: int, cost: float):
        level = depths[parent_node]
        if level < live_rows:
            row_vals = vals_cpu[level][slot]
            for rank, lp in enumerate(row_vals):
                heapq.heappush(queue, (cost - lp, parent_node, rank))

    offer(0, k, 0.0)
    while queue and len(tokens) < budget:
        cost, parent_node, rank = heapq.heappop(queue)
        level = depths[parent_node]
        tokens.append(ids_cpu[level][rank])
        parents.append(parent_node)
        depths.append(level + 1)
        offer(len(tokens) - 1, rank, cost)

    valid = len(tokens)
    while len(tokens) < budget:
        parent_node = (len(tokens) - 1) // k
        tokens.append(mask_id)
        parents.append(parent_node)
        depths.append(depths[parent_node] + 1)
    return tokens, parents, depths, valid


def select_best_chain(
    scores: torch.Tensor,
    ids: torch.Tensor,
    num_steps: int,
) -> torch.Tensor:
    """Select a linear draft chain of length ``num_steps`` from LiteTree scores.

    Args:
        scores: ``[..., D, K + 1, K]`` FP32 log-probabilities where slot ``K`` is the
            root anchor at depth 0 and slots ``0..K-1`` condition on the rank
            chosen at the previous depth.
        ids: ``[..., D, K]`` int64 candidate token IDs.
        num_steps: Number of speculative draft tokens to emit (``<= D``).

    Returns:
        ``[..., num_steps]`` int64 draft token IDs on ``ids.device``.
    """
    depth_limit, top_k = ids.shape[-2:]
    if num_steps < 1 or num_steps > depth_limit:
        raise ValueError(f"num_steps must be in [1, {depth_limit}], got {num_steps}")
    # Each depth maps a parent slot to a child rank, with the same first-rank
    # tie breaking as the scalar argmax. Compose adjacent maps in a parallel
    # prefix scan, keeping intermediate ranks on device for graph replay.
    ranks = scores[..., :num_steps, :, :].argmax(dim=-1)
    stride = 1
    while stride < num_steps:
        composed = ranks[..., stride:, :].gather(-1, ranks[..., :-stride, :])
        ranks = torch.cat((ranks[..., :stride, :], composed), dim=-2)
        stride *= 2
    # Every map now starts at depth zero, whose parent is the root anchor.
    root_ranks = ranks[..., top_k : top_k + 1]
    return ids[..., :num_steps, :].gather(-1, root_ranks).squeeze(-1).long()


class AscendLiteTreeScorer:
    """Pure-PyTorch Ascend NPU implementation of Two-Pass LiteTreeScorer (matches litetree_kernels.py:12-89).

    Supports full embedding [248320, 5120] and TP-sharded VocabParallelEmbedding
    via `vocab_start_index` + all_reduce.
    """

    @torch.no_grad()
    def __init__(
        self,
        pair_dir: str,
        embed_weight_shard: torch.Tensor,
        device: torch.device,
        vocab_start_index: int = 0,
        vocab_end_index: int | None = None,
        tp_all_reduce_fn=None,
    ) -> None:
        state = load_file(str(Path(pair_dir) / "litetree/head.safetensors"), device="cpu")
        state = {k: v.to(device=device, dtype=torch.float32) for k, v in state.items()}
        self.device = device
        self.state = state
        self.vocab_start = int(vocab_start_index)
        self.vocab_end = (
            int(vocab_end_index) if vocab_end_index is not None else self.vocab_start + embed_weight_shard.shape[0]
        )
        self.tp_all_reduce = tp_all_reduce_fn

        # Preproject local vocab shard into (unary [V_local], child Tv [V_local, 512], parent Tu [V_local, 512])
        v_local = embed_weight_shard.shape[0]
        unary = torch.empty((v_local,), device=device, dtype=torch.float32)
        child = torch.empty((v_local, 512), device=device, dtype=torch.float32)
        parent = torch.empty((v_local, 512), device=device, dtype=torch.float32)
        for start in range(0, v_local, 16384):
            stop = min(start + 16384, v_local)
            rows = embed_weight_shard[start:stop].to(device=device, dtype=torch.float32)
            rows = rows * torch.rsqrt(rows.pow(2).mean(-1, keepdim=True) + 1e-5)
            rows_bf16 = rows.to(torch.bfloat16)
            u_b = F.linear(rows_bf16, state["w.weight"].to(torch.bfloat16)).float().squeeze(-1)
            c_b = F.linear(rows_bf16, state["Wv.weight"].to(torch.bfloat16)).float()
            p_b = F.linear(rows_bf16, state["Wu.weight"].to(torch.bfloat16)).float()
            unary[start:stop] = u_b
            child[start:stop] = c_b
            parent[start:stop] = F.layer_norm(p_b, (512,))
        self.unary = unary
        self.child = child
        self.parent = parent

        self.wh_bf16 = state["Wh.weight"].to(torch.bfloat16).contiguous()
        self.q_nxt, self.q_prv = state["q.weight"][0].split(21)
        self.eye_d = torch.eye(31, device=device, dtype=torch.float32)
        self.eye_s = torch.eye(21, device=device, dtype=torch.float32)

    def _lookup_tables(self, token_ids: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
        """TP-sharded vocab table lookup with 1 tiny AllReduce."""
        mask = (token_ids >= self.vocab_start) & (token_ids < self.vocab_end)
        local_ids = torch.where(mask, token_ids - self.vocab_start, torch.zeros_like(token_ids))
        out = table[local_ids]
        if table.ndim == 1:
            out = torch.where(mask, out, torch.zeros_like(out))
        else:
            out = torch.where(mask.unsqueeze(-1), out, torch.zeros_like(out))
        if self.tp_all_reduce is not None:
            out = self.tp_all_reduce(out)
        return out

    @torch.no_grad()
    def scores(self, ids: torch.Tensor, lp: torch.Tensor, root: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        """Exact port of litetree_head.py + litetree_kernels.py:12-89.
        ids: [31, 20] long, lp: [31, 20] fp32, root: scalar long, hidden: [31, 5120] bf16.
        Returns: [31, 21, 20] fp32 log-probs.
        """
        w = self.state
        D, K, NS = 31, 20, 21
        ids = ids.long()
        lp = lp.float()

        # 1. Hidden RMSNorm + projection + LayerNorm + M/Wm
        h_f = hidden.float()
        h_norm = (h_f * torch.rsqrt(h_f.pow(2).mean(-1, keepdim=True) + 1e-5)).to(torch.bfloat16)
        h_raw = F.linear(h_norm, self.wh_bf16).float()  # [31, 512]
        hp = F.layer_norm(h_raw, (512,))  # [31, 512]
        Mh = F.linear(hp, w["M.weight"])  # [31, 512]
        hm = F.linear(hp, w["Wm.weight"])  # [31, 32]

        # 2. Tail probability none0 [31]
        mass = torch.logsumexp(lp, dim=-1).clamp_max(0.0)
        none0 = torch.log((-torch.expm1(mass)).clamp_min(1e-6))

        # 3. Predecessor tokens ptok [31, 21] and plp [31, 21]
        rt = root.reshape(1, 1).long()
        prev_ids = torch.cat([rt.expand(1, K), ids[:-1]], dim=0)  # [31, 20] (row 0 unused -> root)
        prev_lp = F.pad(lp[:-1], (0, 0, 1, 0))  # [31, 20], row 0 is 0.0
        ptok = torch.cat([prev_ids, rt.expand(D, 1)], dim=1)  # [31, 21]
        plp = F.pad(prev_lp, (0, 1))  # [31, 21], slot 20 is 0.0

        # 4. Parent-in-row rank & neighbor features q(cf)
        eqm = ptok.unsqueeze(-1) == ids.unsqueeze(1)  # [31, 21, 20]
        pin = torch.where(eqm.any(-1), eqm.to(torch.int64).argmax(-1), K)  # [31, 21]
        pin_oh = self.eye_s[pin]  # [31, 21, 21]

        ids_next = F.pad(ids[1:], (0, 0, 0, 1), value=-1)  # [31, 20]
        ids_prev_cmp = F.pad(ids[:-1], (0, 0, 1, 0), value=-1)  # [31, 20]
        rn = _ranks_of(ids, ids_next, K)  # [31, 20]
        rp = _ranks_of(ids, ids_prev_cmp, K)  # [31, 20]
        qcf = self.q_nxt[rn] + self.q_prv[rp]  # [31, 20]

        # 5. MLP input [31, 21, 147]. Feature order:
        # [lp(20), prev_lp(20), none0(1), depth_oh(31), slot_oh(21), plp(1), pin_oh(21), hm(32)]
        ctx = torch.cat([lp, prev_lp, none0.unsqueeze(-1), self.eye_d], dim=-1)  # [31, 72]
        feat = torch.cat(
            [
                ctx.unsqueeze(1).expand(D, NS, 72),
                self.eye_s.unsqueeze(0).expand(D, NS, NS),
                plp.unsqueeze(-1),
                pin_oh,
                hm.unsqueeze(1).expand(D, NS, 32),
            ],
            dim=-1,
        )  # [31, 21, 147]
        mlp_hidden = F.silu(F.linear(feat, w["mlp.0.weight"], w["mlp.0.bias"]))
        o = F.linear(mlp_hidden, w["mlp.2.weight"], w["mlp.2.bias"])  # [31, 21, 22]
        o_cand = o[..., :K]  # [31, 21, 20]
        o_none = o[..., K]  # [31, 21]
        t_val = o[..., K + 1]  # [31, 21]

        # 6. Bilinear query-child similarity & unary
        tu = self._lookup_tables(ptok, self.parent)  # [31, 21, 512]
        tv = self._lookup_tables(ids, self.child)  # [31, 20, 512]
        tw = self._lookup_tables(ids, self.unary)  # [31, 20]

        gm = (w["g"] + Mh).unsqueeze(1)  # [31, 1, 512]
        ghv = (w["gh"] * hp).unsqueeze(1)  # [31, 1, 512]
        q_vec = tu * gm + ghv  # [31, 21, 512]
        bilin = torch.einsum("dsr,dkr->dsk", q_vec, tv) * (1.0 / math.sqrt(512.0))

        temp = torch.exp(w["log_a"].unsqueeze(-1) + t_val)  # [31, 21]
        z = (
            temp.unsqueeze(-1) * lp.unsqueeze(1)
            + o_cand
            + w["T"]
            + (tw + qcf).unsqueeze(1)
            + w["eq"].view(D, 1, 1) * eqm.float()
            + bilin
        )
        zn = none0.unsqueeze(-1) + w["bn"].unsqueeze(-1) + o_none  # [31, 21]
        all_z = torch.cat([z, zn.unsqueeze(-1)], dim=-1)  # [31, 21, 21]
        return F.log_softmax(all_z, dim=-1)[..., :K].contiguous()
