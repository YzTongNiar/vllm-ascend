#!/usr/bin/env python3
"""0-card PyTorch path-by-path Reference Oracles + Sibling-Perturbation harness for Stage 2a."""
from dataclasses import dataclass
import torch


@dataclass(frozen=True)
class TreeCase:
    """Single-request or batched tree topology (root=0, draft nodes 1..num_nodes)."""
    parents: list[int]  # length B: parents[v-1] = parent node id of node v (1..B)
    tokens: list[int]   # length B+1: tokens[0]=root token, tokens[v]=draft token for node v
    prefix_tokens: list[int]  # committed history tokens [0..P-1]

    @property
    def num_nodes(self) -> int:
        return len(self.parents)

    def path_to_root(self, node_id: int) -> list[int]:
        """Return node ids from root (0) down to node_id inclusive."""
        chain = [node_id]
        cur = node_id
        while cur > 0:
            cur = self.parents[cur - 1]
            chain.append(cur)
        chain.reverse()
        return chain

    def depth(self, node_id: int) -> int:
        return len(self.path_to_root(node_id)) - 1


def oracle_engram_ngram_tokens(case: TreeCase, max_ngram: int = 4, pad_id: int = 2) -> list[list[int]]:
    """Reference per-node n-gram window [shift=0..max_ngram-1] along true ancestor chain."""
    out = []
    P = len(case.prefix_tokens)
    for node_id in range(len(case.tokens)):
        chain = case.path_to_root(node_id)
        # Full linear sequence for this branch: prefix + chain tokens
        seq = list(case.prefix_tokens) + [case.tokens[n] for n in chain]
        end = len(seq) - 1
        win = []
        for shift in range(max_ngram):
            idx = end - shift
            win.append(seq[idx] if idx >= 0 else pad_id)
        out.append(win)
    return out


def oracle_c2_tree_compress(
    case: TreeCase,
    proj_kv: torch.Tensor,      # [N, D] FP32
    proj_score: torch.Tensor,   # [N, D] FP32
    hist_ring_kv: torch.Tensor, # [32, D] FP32 (committed positions p stored at p % 32)
    hist_ring_sc: torch.Tensor, # [32, D] FP32
) -> tuple[torch.Tensor, list[bool]]:
    """Reference C2 (ratio=2) FP32 softmax pooling along each node's ancestor path.

    Invariant:
      - pos(v) = P + depth(v).
      - When pos(v) % 2 == 1, node v pairs with its immediate predecessor (parent(v) if depth>=1,
        or committed ring[(P - 1) % 32] if v == root and P > 0) to emit a compressed row.
      - hist_ring is strictly READ-ONLY during tree verification.
    """
    P = len(case.prefix_tokens)
    N, D = proj_kv.shape
    emitted = torch.zeros((N, D), dtype=torch.float32)
    has_emit = [False] * N
    for v in range(N):
        pos = P + case.depth(v)
        if pos % 2 == 1:
            has_emit[v] = True
            kv_hi = proj_kv[v]
            sc_hi = proj_score[v]
            if v == 0:
                assert P > 0, "Root at odd pos requires P >= 1"
                slot = (P - 1) % 32
                kv_lo = hist_ring_kv[slot]
                sc_lo = hist_ring_sc[slot]
            else:
                par = case.parents[v - 1]
                kv_lo = proj_kv[par]
                sc_lo = proj_score[par]
            # 2-element FP32 softmax pooling
            m = torch.maximum(sc_lo, sc_hi)
            w_lo = torch.exp(sc_lo - m)
            w_hi = torch.exp(sc_hi - m)
            emitted[v] = (w_lo * kv_lo + w_hi * kv_hi) / (w_lo + w_hi)
    return emitted, has_emit


def oracle_c2_ring_commit(
    case: TreeCase,
    accepted_path: list[int],  # node ids [0, n_1, ..., n_m]
    proj_kv: torch.Tensor,
    proj_score: torch.Tensor,
    hist_ring_kv: torch.Tensor,
    hist_ring_sc: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, set[int]]:
    """Apply deferred C2 ring commit strictly along accepted_path; return new ring & mutated slots."""
    P = len(case.prefix_tokens)
    new_kv = hist_ring_kv.clone()
    new_sc = hist_ring_sc.clone()
    mutated = set()
    for step, node_id in enumerate(accepted_path):
        pos = P + step
        slot = pos % 32
        new_kv[slot] = proj_kv[node_id]
        new_sc[slot] = proj_score[node_id]
        mutated.add(slot)
    return new_kv, new_sc, mutated


def oracle_tree_swa_visible(case: TreeCase, window: int = 128) -> list[list[int]]:
    """Return legal visible logical token positions (prefix + ancestor chain) within SWA window."""
    P = len(case.prefix_tokens)
    vis = []
    for v in range(len(case.tokens)):
        chain = case.path_to_root(v)
        pos = P + len(chain) - 1
        lo = max(0, pos - window + 1)
        # Committed prefix positions in [lo, P-1] plus ancestor chain node positions in [P, pos]
        prefix_pos = list(range(lo, P))
        chain_pos = [P + d for d in range(len(chain)) if (P + d) >= lo]
        vis.append(prefix_pos + chain_pos)
    return vis


def verify_sibling_perturbation_invariants():
    """Self-test: perturb invisible sibling nodes and assert target node & accepted commit are bit-identical."""
    torch.manual_seed(0)
    # Branching tree: 0 -> {1 -> {3, 4}, 2 -> {5, 6}}
    parents = [0, 0, 1, 1, 2, 2]
    prefix = [100, 101, 102, 103, 104]  # P=5 (odd -> root pos=5 is odd!)
    tokens_a = [10, 11, 12, 13, 14, 15, 16]
    tokens_b = [10, 11, 999, 13, 888, 777, 666]  # perturb siblings of branch 0->1->3 (nodes 2,4,5,6)

    case_a = TreeCase(parents=parents, tokens=tokens_a, prefix_tokens=prefix)
    case_b = TreeCase(parents=parents, tokens=tokens_b, prefix_tokens=prefix)

    # 1. Engram invariance on target branch [0, 1, 3]
    eng_a = oracle_engram_ngram_tokens(case_a)
    eng_b = oracle_engram_ngram_tokens(case_b)
    for nid in (0, 1, 3):
        assert eng_a[nid] == eng_b[nid], f"Engram leaked sibling into node {nid}: {eng_a[nid]} vs {eng_b[nid]}"
    assert eng_a[2] != eng_b[2]

    # 2. C2 tree compress & deferred ring commit invariance
    N, D = len(tokens_a), 16
    kv_a = torch.randn(N, D)
    sc_a = torch.randn(N, D)
    kv_b = kv_a.clone()
    sc_b = sc_a.clone()
    for sib in (2, 4, 5, 6):
        kv_b[sib] = torch.randn(D) * 100.0
        sc_b[sib] = torch.randn(D) * 100.0
    ring_kv = torch.randn(32, D)
    ring_sc = torch.randn(32, D)
    ring_kv_orig = ring_kv.clone()

    em_a, has_a = oracle_c2_tree_compress(case_a, kv_a, sc_a, ring_kv, ring_sc)
    em_b, has_b = oracle_c2_tree_compress(case_b, kv_b, sc_b, ring_kv, ring_sc)
    assert torch.equal(ring_kv, ring_kv_orig), "Ring mutated during verify!"
    assert has_a == has_b
    for nid in (0, 1, 3):
        assert torch.equal(em_a[nid], em_b[nid]), f"C2 leaked sibling into node {nid}"

    rk_a, rs_a, mut_a = oracle_c2_ring_commit(case_a, [0, 1, 3], kv_a, sc_a, ring_kv, ring_sc)
    rk_b, rs_b, mut_b = oracle_c2_ring_commit(case_b, [0, 1, 3], kv_b, sc_b, ring_kv, ring_sc)
    assert mut_a == mut_b == {5, 6, 7}
    assert torch.equal(rk_a, rk_b) and torch.equal(rs_a, rs_b)
    print("ALL 0-CARD ORACLE & SIBLING-PERTURBATION INVARIANTS PASSED!")


if __name__ == "__main__":
    verify_sibling_perturbation_invariants()
