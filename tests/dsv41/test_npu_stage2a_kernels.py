import os
import sys

# Ensure custom OPP libs are discoverable before importing torch_npu
_WT = "/mnt/share/t00886357/tree_261025/.worktrees/integration"
_OPP = os.path.join(_WT, "vllm_ascend", "_cann_ops_custom", "vendors", "custom_transformer")
if os.path.isdir(_OPP):
    cur = os.environ.get("ASCEND_CUSTOM_OPP_PATH", "")
    os.environ["ASCEND_CUSTOM_OPP_PATH"] = f"{_OPP}:{cur}" if cur else _OPP

import vllm_ascend
vllm_ascend.register()
import torch
import torch_npu  # noqa: F401
import vllm_ascend.vllm_ascend_C  # noqa: F401

sys.path.insert(0, os.path.join(_WT, "tests", "dsv41", "reference"))
import oracles  # noqa: E402

from vllm_ascend.ops.triton.compressor.compressor_triton import (  # noqa: E402
    _cube_core_num,
    commit_c2_ring_tree,
    compressor_from_projected_tree,
)
from types import SimpleNamespace  # noqa: E402
from vllm_ascend.ops.triton.engram_hash import tree_hash_ids  # noqa: E402
from vllm_ascend.ops.triton.spec_decode.tree.dsa_v41_tree import (  # noqa: E402
    build_tree_cmp_short_indices_triton,
    build_tree_swa_indices_triton,
    gather_tree_rows,
    lse_merge_tree_triton,
    merge_tree_indexer_topk,
    tree_sparse_flash_mla,
)
from vllm_ascend.worker.v2.spec_decode.tree import chain_pack  # noqa: E402
from vllm_ascend.worker.v2.spec_decode.tree.acceptance import TreeAcceptance  # noqa: E402

DEVICE = torch.device("npu:0")


def _make_tree(budget: int, max_depth: int = 7):
    # Deterministic branching tree of size `budget` (non-root nodes 1..budget)
    parents = []
    depths = []
    # Root (0) has children 1..min(4, budget), then expand breadth-first up to max_depth
    q = [(0, 0)]
    qi = 0
    while len(parents) < budget:
        p, d = q[qi % len(q)]
        qi += 1
        if d >= max_depth:
            p, d = 0, 0
        node_id = len(parents) + 1
        parents.append(p)
        depths.append(d + 1)
        if d + 1 < max_depth:
            q.append((node_id, d + 1))
    return parents, depths


def test_engram_tree_npu():
    for budget in (16, 64):
        parents, depths = _make_tree(budget)
        n = 1 + budget
        torch.manual_seed(42 + budget)
        toks = torch.randint(10, 5000, (n,), dtype=torch.int32, device=DEVICE)
        lookback = torch.randint(10, 5000, (1, 3), dtype=torch.int32, device=DEVICE)
        pos = torch.tensor([10] + [10 + d for d in depths], dtype=torch.int32, device=DEVICE)
        qsl = torch.tensor([0, n], dtype=torch.int32, device=DEVICE)
        dead = torch.zeros(n, dtype=torch.bool, device=DEVICE)
        lb_dead = torch.zeros((1, 3), dtype=torch.bool, device=DEVICE)
        p_t = torch.tensor([parents], dtype=torch.int32, device=DEVICE)
        cnt_t = torch.tensor([budget], dtype=torch.int32, device=DEVICE)

        num_heads = 4
        max_ngram = 3
        layers = 2
        state = SimpleNamespace(
            token_map=torch.arange(6000, dtype=torch.int32, device=DEVICE),
            multipliers=torch.tensor([[131, 257, 521], [137, 263, 523]], dtype=torch.int64, device=DEVICE),
            primes=torch.tensor(
                [[[4093, 4099, 4111, 4127], [4129, 4133, 4139, 4153]]] * layers,
                dtype=torch.int64,
                device=DEVICE,
            ),
            offsets=torch.zeros((layers, max_ngram - 1, num_heads), dtype=torch.int64, device=DEVICE),
            pad_id=-1,
            block_size=128,
        )
        out = tree_hash_ids(state, toks, pos, qsl, dead, lookback, lb_dead, p_t, cnt_t)
        # Sibling perturbation check: flip node 2's token, verify node 0 and node 1 hashes unchanged
        toks2 = toks.clone()
        toks2[2] = (toks2[2] + 777) % 5000 + 10
        out2 = tree_hash_ids(state, toks2, pos, qsl, dead, lookback, lb_dead, p_t, cnt_t)
        assert torch.equal(out[0], out2[0]) and torch.equal(out[1], out2[1]), f"Engram sibling leak budget={budget}"
        print(f"[PASS] engram_hash tree NPU budget={budget}")


def test_c2_tree_and_commit_npu():
    cores = _cube_core_num()
    for prefix_len in (10, 11):
        for budget in (16, 64):
            parents, depths = _make_tree(budget)
            n = 1 + budget
            torch.manual_seed(100 + prefix_len + budget)
            kv = torch.randn((n, 512), dtype=torch.float32, device=DEVICE)
            scores = torch.randn((n, 512), dtype=torch.float32, device=DEVICE)
            ring = torch.randn((4, 32, 1024), dtype=torch.float32, device=DEVICE)
            ring_orig = ring.clone()

            p_t = torch.tensor([parents], dtype=torch.int32, device=DEVICE)
            d_t = torch.tensor([depths], dtype=torch.int32, device=DEVICE)
            req_ids = torch.zeros(n, dtype=torch.int64, device=DEVICE)
            pref_t = torch.tensor([prefix_len], dtype=torch.int32, device=DEVICE)
            blk_t = torch.tensor([2], dtype=torch.int32, device=DEVICE)
            qsl = torch.tensor([0, n], dtype=torch.int32, device=DEVICE)
            staged = torch.empty((n, 1024), dtype=torch.float32, device=DEVICE)
            pooled = torch.empty((n, 512), dtype=torch.bfloat16, device=DEVICE)
            emit = torch.empty(n, dtype=torch.bool, device=DEVICE)

            out, emit_out = compressor_from_projected_tree(
                kv, scores, ring, p_t, d_t, req_ids, pref_t, blk_t, qsl, staged, pooled, emit, num_cores=cores
            )
            assert torch.equal(ring, ring_orig), "C2 verify mutated ring!"

            # Compare emitted rows against PyTorch FP32 reference
            emit_cpu = emit_out.cpu().tolist()
            for idx in range(n):
                abs_pos = prefix_len + (0 if idx == 0 else depths[idx - 1])
                expected_emit = (abs_pos % 2) == 1
                assert emit_cpu[idx] == expected_emit, f"emit mismatch at {idx}: {emit_cpu[idx]} vs {expected_emit}"
                if expected_emit:
                    if idx == 0:
                        row_lo = ring_orig[2, (prefix_len - 1) % 32]
                        lo, sc_lo = row_lo[:512], row_lo[512:]
                    else:
                        par = parents[idx - 1]
                        lo, sc_lo = kv[par], scores[par]
                    hi, sc_hi = kv[idx], scores[idx]
                    m = torch.maximum(sc_lo, sc_hi)
                    wa, wb = torch.exp(sc_lo - m), torch.exp(sc_hi - m)
                    ref = ((wa * lo + wb * hi) / (wa + wb)).to(torch.bfloat16)
                    diff = (out[idx].float() - ref.float()).abs().max().item()
                    assert diff < 1e-2, f"C2 pool diff={diff} at idx={idx}"

            # Commit accepted path [0, 1, child_of_1]
            acc_path = torch.tensor([[0, 1, -1]], dtype=torch.int32, device=DEVICE)
            acc_len = torch.tensor([2], dtype=torch.int32, device=DEVICE)
            commit_c2_ring_tree(staged, ring, acc_path, acc_len, pref_t, blk_t, qsl, num_cores=cores)
            assert torch.allclose(ring[2, prefix_len % 32, :512], kv[0])
            assert torch.allclose(ring[2, (prefix_len + 1) % 32, :512], kv[1])
            assert torch.equal(ring[2, (prefix_len + 2) % 32], ring_orig[2, (prefix_len + 2) % 32])
            print(f"[PASS] C2 tree verify+commit NPU prefix={prefix_len} budget={budget}")


def test_dsa_v41_tree_and_commit_npu():
    for budget in (16, 64):
        parents, depths = _make_tree(budget)
        n = 1 + budget
        prefix_len = 800  # > 512 so long-context QLI V3 + merge path runs!
        p_t = torch.tensor([parents], dtype=torch.int32, device=DEVICE)
        d_t = torch.tensor([depths], dtype=torch.int32, device=DEVICE)
        cnt_t = torch.tensor([budget], dtype=torch.int32, device=DEVICE)
        qsl = torch.tensor([0, n], dtype=torch.int32, device=DEVICE)

        num_blocks = 16
        bs = 128
        table = torch.arange(1, 1 + num_blocks, dtype=torch.int32, device=DEVICE).unsqueeze(0)
        host_tables = {
            "swa": ([table[0].cpu().tolist()], [num_blocks]),
            "c1_kv": ([table[0].cpu().tolist()], [num_blocks]),
            "c2_kv": ([table[0].cpu().tolist()], [num_blocks]),
        }
        chain_pack.set_tree_chain_layout(
            p_t,
            cnt_t,
            d_t,
            qsl,
            query_start_loc_cpu=[0, n],
            start_pos_cpu=[prefix_len],
            max_depth=7,
            host_tables=host_tables,
            hidden_slice_ok=True,
        )
        try:
            plan = chain_pack._build_plan(n, DEVICE)
            swa_slots, swa_lens = build_tree_swa_indices_triton(plan)
            assert swa_slots.shape == (n, 1, 128)
            assert (swa_lens == 128).all()

            # Test 2-pass SparseFlashMLA + FP32 LSE merge on real A3 hardware
            heads = 16
            dim = 512
            torch.manual_seed(7 + budget)
            q = torch.randn((n, heads, dim), dtype=torch.bfloat16, device=DEVICE) * 0.1
            swa_hist = torch.randn((num_blocks + 2, bs, 1, dim), dtype=torch.bfloat16, device=DEVICE) * 0.1
            swa_nodes = torch.randn((n, 1, dim), dtype=torch.bfloat16, device=DEVICE) * 0.1
            swa_pages = torch.empty((n, bs, 1, dim), dtype=torch.bfloat16, device=DEVICE)
            gather_tree_rows(plan, swa_slots, 1, table, swa_hist, swa_nodes, swa_pages)

            lanes128 = torch.arange(128, dtype=torch.int32, device=DEVICE)
            local128 = torch.where(lanes128 < swa_lens, lanes128, -1).unsqueeze(1)
            pt128 = torch.arange(n, dtype=torch.int32, device=DEVICE).view(n, 1)
            common128 = dict(
                cu_seqlens_q=plan["query_cu"],
                seqused_ori_kv=torch.full((n,), 128, dtype=torch.int32, device=DEVICE),
                ori_topk_length=swa_lens,
                cmp_ratio=0,
                ori_mask_mode=0,
                cmp_mask_mode=0,
                ori_win_left=0,
                ori_win_right=0,
                layout_q="TND",
                layout_kv="PA_BBND",
            )
            sched128 = torch.ops._C_ascend.npu_sparse_flash_mla_metadata(
                heads, 1, dim, batch_size=n, max_seqlen_q=1, max_seqlen_ori_kv=128,
                max_seqlen_cmp_kv=0, ori_topk=128, cmp_topk=0, has_ori_kv=True, has_cmp_kv=False, **common128
            )
            swa_inputs = dict(
                ori_kv=swa_pages, ori_block_table=pt128, ori_sparse_indices=local128,
                metadata=sched128, topk_value_mode=1, return_softmax_lse=True, **common128
            )

            # Long context QLI V3 (mask_mode=0) + merge_tree_indexer_topk (ratio=1)
            k_hist = torch.randint(-64, 64, (num_blocks + 2, bs, 1, 128), dtype=torch.int8, device=DEVICE)
            ks_hist = torch.rand((num_blocks + 2, bs, 1, 1), dtype=torch.float16, device=DEVICE) * 0.1 + 0.01
            k_nodes = torch.randint(-64, 64, (n, 1, 128), dtype=torch.int8, device=DEVICE)
            ks_nodes = torch.rand((n, 1, 1), dtype=torch.float16, device=DEVICE) * 0.1 + 0.01
            q_idx = torch.randint(-64, 64, (n, 32, 128), dtype=torch.int8, device=DEVICE)
            qs_idx = torch.rand((n, 32), dtype=torch.float16, device=DEVICE) * 0.1 + 0.01
            w_idx = torch.randn((n, 32), dtype=torch.float16, device=DEVICE) * 0.1

            qli_common = dict(
                cu_seqlens_q=qsl,
                seqused_k=torch.tensor([prefix_len], dtype=torch.int32, device=DEVICE),
                max_seqlen_q=n,
                layout_q="TND",
                layout_k="PA_BBND",
                mask_mode=0,
                cmp_ratio=1,
            )
            qli_meta = torch.ops._C_ascend.npu_quant_lightning_indexer_v2_metadata(
                32, 1, 128, 512, 2, batch_size=1, max_seqlen_k=prefix_len + 8, **qli_common
            )
            sel, _, _ = torch.ops._C_ascend.npu_quant_lightning_indexer_v3(
                q_idx, k_hist, w_idx, qs_idx, ks_hist.squeeze(-1), 512, 2,
                block_table=table, metadata=qli_meta, candidate_topk_index=None,
                candidate_mode=3, candidate_topk_blocks=128, candidate_block_size=16, **qli_common
            )
            long_slots, long_lens = merge_tree_indexer_topk(
                plan, 1, sel, q_idx, qs_idx, w_idx, (k_hist, ks_hist), (k_nodes, ks_nodes), table
            )
            assert long_slots.shape == (n, 1, 512)
            assert (long_lens == 512).all()

            long_pages = torch.empty((n * 4, bs, 1, dim), dtype=torch.bfloat16, device=DEVICE)
            gather_tree_rows(plan, long_slots, 1, table, swa_hist, swa_nodes, long_pages)
            lanes512 = torch.arange(512, dtype=torch.int32, device=DEVICE)
            local512 = torch.where(lanes512 < long_lens, lanes512, -1).unsqueeze(1)
            pt512 = torch.arange(n * 4, dtype=torch.int32, device=DEVICE).view(n, 4)
            common512 = dict(
                cu_seqlens_q=plan["query_cu"],
                seqused_ori_kv=torch.full((n,), 512, dtype=torch.int32, device=DEVICE),
                ori_topk_length=long_lens,
                cmp_ratio=0,
                ori_mask_mode=0,
                cmp_mask_mode=0,
                ori_win_left=0,
                ori_win_right=0,
                layout_q="TND",
                layout_kv="PA_BBND",
            )
            sched512 = torch.ops._C_ascend.npu_sparse_flash_mla_metadata(
                heads, 1, dim, batch_size=n, max_seqlen_q=1, max_seqlen_ori_kv=512,
                max_seqlen_cmp_kv=0, ori_topk=512, cmp_topk=0, has_ori_kv=True, has_cmp_kv=False, **common512
            )
            long_inputs = dict(
                ori_kv=long_pages, ori_block_table=pt512, ori_sparse_indices=local512,
                metadata=sched512, topk_value_mode=1, return_softmax_lse=True, **common512
            )
            sinks = torch.randn((heads,), dtype=torch.float32, device=DEVICE) * 0.1
            neg_sinks = torch.full_like(sinks, -1e9)
            out = tree_sparse_flash_mla(q, 1.0 / (dim ** 0.5), sinks, swa_inputs, long_inputs, neg_sinks)
            assert out.shape == (n, heads, dim) and torch.isfinite(out).all()

            # Test register_tree_cache_commit + prepare_winner + commit_winner (ratio=0, 1, 2)
            chain_pack.register_tree_cache_commit(swa_hist, swa_nodes, table, 0, cache_group_key="swa")
            c1_hist = swa_hist.clone()
            chain_pack.register_tree_cache_commit(c1_hist, swa_nodes, table, 1, cache_group_key="c1_kv")
            c2_hist = swa_hist.clone()
            chain_pack.register_tree_cache_commit(c2_hist, swa_nodes, table, 2, cache_group_key="c2_kv")

            acc = TreeAcceptance.from_path(
                torch.tensor([[1, -1, -1]], dtype=torch.int32, device=DEVICE),
                torch.tensor([2], dtype=torch.int32, device=DEVICE),
            )
            prep = chain_pack.prepare_winner(acc)
            chain_pack.commit_winner(prep)

            # Verify accepted root (pos=800) and node 1 (pos=801) committed to SWA & C1, and pair 400 committed to C2!
            p800, o800 = table[0, 800 // bs].item(), 800 % bs
            p801, o801 = table[0, 801 // bs].item(), 801 % bs
            p400, o400 = table[0, 400 // bs].item(), 400 % bs
            assert torch.equal(swa_hist[p800, o800], swa_nodes[0])
            assert torch.equal(swa_hist[p801, o801], swa_nodes[1])
            assert torch.equal(c1_hist[p800, o800], swa_nodes[0])
            assert torch.equal(c1_hist[p801, o801], swa_nodes[1])
            assert torch.equal(c2_hist[p400, o400], swa_nodes[1])
            print(f"[PASS] DSA-V4.1 tree + QLI V3 + 2-pass MLA + commit NPU budget={budget}")
        finally:
            chain_pack.clear_tree_chain_layout()


if __name__ == "__main__":
    test_engram_tree_npu()
    test_c2_tree_and_commit_npu()
    test_dsa_v41_tree_and_commit_npu()
    print("ALL_NPU_STAGE2A_KERNEL_TESTS_PASSED")
