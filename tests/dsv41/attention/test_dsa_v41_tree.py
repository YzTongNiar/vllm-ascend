# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests. Execute the actual Triton bodies with NumPy pointer semantics.

Use CPU torch for the vectorized selection when installed. The small NumPy
adapter also permits running this file on an offline host without torch/vLLM.
"""

import runpy
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
TREE = ROOT / "vllm_ascend/ops/triton/spec_decode/tree/dsa_v41_tree.py"


class Array(np.ndarray):
    def to(self, dtype):
        return self.astype(dtype)

    def float(self):
        return self.to(np.float32)

    def int(self):
        return self.to(np.int32)

    def long(self):
        return self.to(np.int64)

    def index_select(self, axis, indices):
        return self.take(indices, axis=axis)

    def unsqueeze(self, axis):
        return np.expand_dims(self, axis)

    def transpose(self, a, b):
        return self.swapaxes(a, b)

    def relu(self):
        return np.maximum(self, 0)

    def masked_fill(self, mask, value):
        return array(np.where(mask, value, self))

    def topk(self, k, dim):
        return SimpleNamespace(indices=np.argsort(-self, axis=dim)[:, :k])

    def gather(self, axis, ids):
        return np.take_along_axis(self, ids, axis)

    def sum(self, axis, keepdim=False, dtype=None):
        return array(self.view(np.ndarray).sum(axis, keepdims=keepdim, dtype=dtype))

    def new_empty(self, shape, dtype=None):
        return array(np.empty(shape, dtype=dtype or self.dtype))

    def numel(self):
        return self.size

    def is_contiguous(self):
        return self.flags.c_contiguous

    def contiguous(self):
        return array(np.ascontiguousarray(self))

    def stride(self, dim=None):
        strides = tuple(s // self.itemsize for s in self.strides)
        return strides if dim is None else strides[dim]

    device = SimpleNamespace(type="cpu")


def array(x):
    return np.asarray(x).view(Array)


try:
    import torch
except ModuleNotFoundError:
    torch = SimpleNamespace(
        Tensor=Array,
        int32=np.int32,
        arange=lambda n, dtype, device: array(np.arange(n, dtype=dtype)),
        where=lambda *args: array(np.where(*args)),
        cat=lambda xs, dim: array(np.concatenate(xs, axis=dim)),
        bmm=np.matmul,
        as_tensor=array,
    )


class Pointer:
    def __init__(self, data, offset=0):
        self.data, self.offset = data, offset

    def __add__(self, offset):
        return Pointer(self.data, self.offset + offset)

    @staticmethod
    def load(p, mask=True, other=0):
        # A masked lane must never dereference its address.
        index = np.where(mask, p.offset, 0)
        assert np.all((index >= 0) & (index < p.data.size))
        return array(np.where(mask, p.data[index], other).astype(p.data.dtype))

    @staticmethod
    def store(p, value):
        p.data[p.offset] = value


def pointer(x):
    if hasattr(x, "numpy"):
        x = x.numpy()
    # Preserve the storage holes of a strided page or block-table view.
    span = 1 + sum((n - 1) * s for n, s in zip(x.shape, x.strides)) // x.itemsize
    return Pointer(np.lib.stride_tricks.as_strided(x, (span,), (x.itemsize,)))


class Kernel:
    def __init__(self, body):
        self.body = body

    def __getitem__(self, grid):
        def launch(*args):
            args = [pointer(a) if isinstance(a, torch.Tensor) else a for a in args]
            for pid in range(grid[0]):
                tl.pid = pid
                self.body(*args)

        return launch


tl = SimpleNamespace(
    constexpr=int,
    int32=np.int32,
    int64=np.int64,
    float32=np.float32,
    program_id=lambda _: tl.pid,
    load=Pointer.load,
    store=Pointer.store,
    arange=np.arange,
    where=np.where,
    maximum=np.maximum,
    minimum=np.minimum,
    exp=np.exp,
)
triton = SimpleNamespace(jit=Kernel, next_power_of_2=lambda x: 1 << (x - 1).bit_length())
with patch.dict(sys.modules, {"torch": torch, "vllm.triton_utils": SimpleNamespace(tl=tl, triton=triton)}):
    ops = SimpleNamespace(**runpy.run_path(str(TREE)))
    ref = SimpleNamespace(**runpy.run_path(str(ROOT / "tests/dsv41/reference/oracles.py")))


def tree(prefixes):
    cases = []
    starts, depths, ancestors, req_ids = [], [], [], []
    for req, p in enumerate(prefixes):
        case = ref.TreeCase([0, 0, 1, 1, 2, 2], list(range(7)), list(range(p)))
        cases.append(case)
        base = len(starts)
        for v in case.tokens:
            path = case.path_to_root(v)
            ancestors.append([base + i for i in path] + [base] * (4 - len(path)))
            starts.append(p)
            depths.append(case.depth(v))
            req_ids.append(req)
    return cases, dict(
        n=len(starts),
        start=torch.as_tensor(np.int32(starts)),
        depths=torch.as_tensor(np.int64(depths)),
        ancestors=torch.as_tensor(np.int64(ancestors)),
        req_ids=torch.as_tensor(np.int64(req_ids)),
    )


def visible(case, v, ratio, base=0):
    p = len(case.prefix_tokens)
    emitted = [base + node + p // ratio for d, node in enumerate(case.path_to_root(v)) if (p + d) % ratio == ratio - 1]
    return list(range(p // ratio)) + emitted


def bf16(x):
    # Round to nearest even with the same mantissa as an A3 BF16 store.
    bits = np.asarray(x, np.float32).view(np.uint32)
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000).view(np.float32)


class TestTreeAttention(unittest.TestCase):
    def test_swa(self):
        cases, plan = tree([0, 1, 126, 127, 128, 129, 2048])
        slots, lengths = map(np.asarray, ops.build_tree_swa_indices_triton(plan))
        self.assertEqual(slots.shape, (49, 1, 128))
        self.assertEqual(lengths.shape, (49, 1))
        for r, case in enumerate(cases):
            p = len(case.prefix_tokens)
            for v, expected in enumerate(ref.oracle_tree_swa_visible(case)):
                row = 7 * r + v
                ids = slots[row, 0, : lengths[row, 0]].tolist()
                self.assertEqual(
                    ids,
                    list(range(max(0, p + case.depth(v) - 127), p))
                    + [p + 7 * r + node for node in case.path_to_root(v)],
                )
                self.assertEqual([i if i < p else p + case.depth(i - p - 7 * r) for i in ids], expected)
                self.assertTrue(np.all(slots[row, 0, len(ids) :] == -1))

    def test_short_selection_and_boundaries(self):
        for ratio in (1, 2):
            cases, plan = tree([0, 1, 2, 3, 509 * ratio, 510 * ratio, 511 * ratio, 512 * ratio - 1])
            ids, lengths = map(np.asarray, ops.build_tree_cmp_short_indices_triton(plan, ratio))
            self.assertEqual(ids.shape, (56, 1, 512))
            for r, case in enumerate(cases):
                for v in case.tokens:
                    expected = visible(case, v, ratio, 7 * r)
                    if len(expected) > 512:
                        continue
                    row = 7 * r + v
                    self.assertEqual(lengths[row, 0], len(expected))
                    self.assertEqual(ids[row, 0].tolist(), expected + [-1] * (512 - len(expected)))

    def test_exact_joint_topk(self):
        for ratio in (1, 2):
            for prefix in (510, 511, 512, 513, 800):
                for parity in range(ratio):
                    with self.subTest(ratio=ratio, prefix=prefix, parity=parity):
                        self.check_selection(ratio, prefix * ratio + parity)

    def check_selection(self, ratio, p):
        (case,), plan = tree([p])
        rng = np.random.default_rng(50 + p)
        prefix = p // ratio
        n, h, d, bs = 7, 32, 128, 64
        q = rng.integers(-127, 128, (n, h, d), dtype=np.int8)
        qs = rng.uniform(0.001, 0.05, (n, h)).astype(np.float16)
        weights = rng.uniform(-1, 2, (n, h)).astype(np.float16)
        keys = rng.integers(-127, 128, (prefix + n, d), dtype=np.int8)
        scales = rng.uniform(0.001, 0.05, (prefix + n, 1)).astype(np.float16)
        # A sibling with a deliberately dominant key must never enter row 3.
        pages = (prefix + bs - 1) // bs
        table = np.arange(pages, 0, -1, dtype=np.int32)[None, :]
        history = []
        for values in (keys, scales):
            plane = np.zeros((pages + 1, bs + 4, 1, values.shape[-1]), dtype=values.dtype)
            for i in range(prefix):
                plane[table[0, i // bs], i % bs, 0] = values[i]
            history.append(torch.as_tensor(plane[:, :bs]))
        reference = []
        winners = np.full((n, 1, 512), -1, dtype=np.int32)
        for v in case.tokens:
            valid = visible(case, v, ratio)
            deq = keys[valid].astype(np.float64) * scales[valid]
            dots = deq @ (q[v].astype(np.float64) * qs[v, :, None]).T
            score = np.maximum(0, dots) @ weights[v].astype(np.float64)
            best = np.argsort(-score[:prefix])[:512]
            winners[v, 0, : len(best)] = best
            reference.append(set(np.take(valid, np.argsort(-score)[:512]).tolist()))

        def select():
            staged = tuple(torch.as_tensor(x[prefix:]) for x in (keys, scales))
            return tuple(
                map(
                    np.asarray,
                    ops.merge_tree_indexer_topk(
                        plan,
                        ratio,
                        *map(torch.as_tensor, (winners, q, qs, weights)),
                        history,
                        staged,
                        torch.as_tensor(table),
                    ),
                )
            )

        ids, lengths = select()
        for v, expected in enumerate(reference):
            self.assertEqual(lengths[v, 0], len(expected))
            self.assertEqual(set(ids[v, 0, : len(expected)].tolist()), expected)
            self.assertTrue(np.all(ids[v, 0, len(expected) :] == -1))
        for sib in (2, 4, 5, 6):
            keys[prefix + sib] = q[3, 0]
            scales[prefix + sib] = 100
        changed, _ = select()
        np.testing.assert_array_equal(ids[[0, 1, 3]], changed[[0, 1, 3]])

    def test_mla_passes(self):
        from unittest.mock import Mock

        first, second, a, b = object(), object(), object(), object()
        mla = Mock(side_effect=[(first, a), (first, a), (second, b)])
        merge = Mock()
        backend = SimpleNamespace(
            ops=SimpleNamespace(_C_ascend=SimpleNamespace(npu_sparse_flash_mla=mla)), empty_like=lambda x: x
        )
        sink = np.array([1, 2], np.float32)
        neg = np.full_like(sink, -1e9)
        swa = dict(ori_topk_length=[128], ori_mask_mode=0, return_softmax_lse=True)
        long = dict(ori_topk_length=[0], ori_mask_mode=0, return_softmax_lse=True)
        with patch.dict(ops.tree_sparse_flash_mla.__globals__, torch=backend, lse_merge_tree_triton=merge):
            self.assertIs(ops.tree_sparse_flash_mla(None, 0.1, sink, swa, None, None), first)
            self.assertEqual(mla.call_count, 1)
            merge.assert_not_called()
            ops.tree_sparse_flash_mla(None, 0.1, sink, swa, long, neg)
        self.assertEqual(mla.call_count, 3)
        self.assertIs(mla.call_args_list[1].kwargs["sinks"], sink)
        self.assertIs(mla.call_args_list[2].kwargs["sinks"], neg)
        merge.assert_called_once_with(first, a, second, b, long["ori_topk_length"], first)

    def test_qli_contract(self):
        from unittest.mock import MagicMock, Mock

        # Load the real select_tree method without importing the NPU model.
        modules = {
            name: MagicMock()
            for name in (
                "torch_npu",
                "vllm.model_executor.layers.layernorm",
                "vllm.model_executor.layers.linear",
                "vllm_ascend.attention.dsa_v41",
                "vllm_ascend.device.device_op",
                "vllm_ascend.models.deepseek_v41.cache_config",
                "vllm_ascend.worker.device_metadata",
                "vllm_ascend.ops.triton.fold_indexer_cache",
                "vllm_ascend.ops.triton.prepare_indexer_indices",
                "vllm_ascend.ops.triton.quantize_indexer_query",
                "vllm_ascend.ops.triton.quantize_mxfp4_indexer",
            )
        }
        blocks = object()
        qli = Mock(return_value=(object(), np.empty(0), blocks))
        schedule = Mock()
        backend = SimpleNamespace(npu_quant_lightning_indexer_v3=qli, npu_quant_lightning_indexer_v2_metadata=schedule)
        layout = dict(qsl=torch.as_tensor(np.int32([0, 7, 14])))
        modules.update(
            {
                "torch": SimpleNamespace(nn=SimpleNamespace(Module=object), ops=SimpleNamespace(_C_ascend=backend)),
                "vllm_ascend.worker.v2.spec_decode.tree": SimpleNamespace(chain_pack=SimpleNamespace(_LAYOUT=layout)),
                "vllm_ascend.ops.triton.spec_decode.tree.dsa_v41_tree": SimpleNamespace(
                    build_tree_cmp_short_indices_triton=ops.build_tree_cmp_short_indices_triton,
                    merge_tree_indexer_topk=Mock(),
                ),
            }
        )
        topology = SimpleNamespace(candidate_source_layer_id=20, candidate_topk_blocks=2048, candidate_block_size=8)
        with patch.dict(sys.modules, modules):
            indexer = runpy.run_path(str(ROOT / "vllm_ascend/models/deepseek_v41/indexer.py"))["DeepseekV41Indexer"]
            for ratio in (1, 2):
                model = MagicMock(compress_ratio=ratio, index_topk=512, width=128, n_heads=32)
                model.quantize_query.return_value = (object(), object())
                _, plan = tree([800 * ratio + ratio - 1, 560 * ratio])
                plan.update(n_req=2, req_cu=[0, 7, 14], query_metadata={}, max_kv=810 * ratio)
                role = SimpleNamespace(is_candidate_source=ratio == 1, uses_candidate_filter=False)
                args = (model, None, None, None, None, (None, MagicMock()), None, MagicMock(), role, topology, plan)
                indexer.select_tree(*args)
                self.assertEqual(qli.call_args.kwargs["candidate_mode"], 1 if ratio == 1 else 3)
                for op in (schedule, qli):
                    kwargs = op.call_args.kwargs
                    self.assertEqual(kwargs["mask_mode"], 0)
                    self.assertEqual(kwargs["cmp_ratio"], ratio)
                    self.assertEqual(kwargs["seqused_k"].tolist(), [800, 560])
                self.assertFalse(any(k.startswith("candidate_") for k in schedule.call_args.kwargs))
                if ratio == 1:
                    role.is_candidate_source = False
                    role.uses_candidate_filter = True
                    for _ in (24, 28, 32, 36):
                        indexer.select_tree(*args)
                        self.assertEqual(qli.call_args.kwargs["candidate_mode"], 2)
                        self.assertIs(qli.call_args.kwargs["candidate_topk_index"], blocks)
                    layout["v41_candidate_mode2"] = False
                    indexer.select_tree(*args)
                    self.assertEqual(qli.call_args.kwargs["candidate_mode"], 3)
                    self.assertIsNone(qli.call_args.kwargs["candidate_topk_index"])
                qli.reset_mock()
                schedule.reset_mock()
                plan.update(tree([2, 3])[1], max_kv=512 * ratio)
                ids, _ = indexer.select_tree(*args)
                self.assertEqual(ids.shape, (14, 1, 512))
                qli.assert_not_called()
                schedule.assert_not_called()

    def test_merge(self):
        rng = np.random.default_rng(42)
        n, h, d = 4, 3, 512
        lengths = np.array([0, 1, 8, 3], np.int32)
        values = rng.uniform(-1, 1, (n, h, 13, d)).astype(np.float32)
        logits = rng.normal(size=(n, h, 13)).astype(np.float32)
        logits[2, :, 5:] += 1000
        logits[3, :, 5:] -= 1000
        for i, count in enumerate(lengths):
            logits[i, :, 5 + count :] = -np.inf

        def partition(start, end, sink):
            x = logits[:, :, start:end]
            m = np.maximum(x.max(-1), sink)
            e = np.exp(x - m[..., None])
            den = e.sum(-1) + np.exp(sink - m)
            value = (e[..., None] * values[:, :, start:end]).sum(-2) / den[..., None]
            return value, (m + np.log(den))[None]

        for sink in (np.float32(-3), np.float32(2), np.float32(1000)):
            expected, _ = partition(0, 13, sink)
            first, a = partition(0, 5, sink)
            second, b = partition(5, 13, np.float32(-1e9))
            second[0] = np.nan
            b[:, 0] = np.nan
            result = np.empty_like(first)
            args = (bf16(first), a, bf16(second), b, lengths, result)
            ops._lse_merge[(n * h,)](*map(torch.as_tensor, args), h, d)
            actual = bf16(result)
            np.testing.assert_array_equal(actual[0], bf16(first[0]))
            self.assertLess(np.abs(actual - expected).max(), 1e-2)
            self.assertTrue(np.isfinite(actual).all())


if __name__ == "__main__":
    unittest.main()
