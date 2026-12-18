# SPDX-License-Identifier: Apache-2.0
"""Run the actual Triton kernel bodies on CPU without vLLM or an NPU driver."""

import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OPS = ROOT / "vllm_ascend/ops/triton"
MODEL = ROOT / "vllm_ascend/models/deepseek_v41"
TREE = ROOT / "vllm_ascend/worker/v2/spec_decode/tree"


def load(path, modules):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, modules):
        spec.loader.exec_module(module)
    return module


def bf16(x):
    """Round finite FP32 values to BF16, ties to even, retaining FP32 storage."""
    bits = np.asarray(x, np.float32).view(np.uint32)
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000).view(np.float32)


class Array(np.ndarray):
    addresses = {}

    def clone(self):
        return self.copy()

    def to(self, dtype):
        if dtype == "pointer":
            return Pointer(self.addresses[int(self)])
        return bf16(self) if dtype == "bf16" else self.astype(dtype)

    def data_ptr(self):
        return self.ctypes.data

    def untyped_storage(self):
        base = self
        while isinstance(base.base, np.ndarray):
            base = base.base
        return SimpleNamespace(data_ptr=lambda: base.ctypes.data)

    def storage_offset(self):
        return (self.data_ptr() - self.untyped_storage().data_ptr()) // self.itemsize

    def stride(self, dim=None):
        strides = tuple(s // self.itemsize for s in self.strides)
        return strides if dim is None else strides[dim]

    def element_size(self):
        return self.itemsize

    def numel(self):
        return self.size

    def is_contiguous(self):
        return self.flags.c_contiguous

    def new_zeros(self, shape):
        return np.zeros(shape, self.dtype)

    @property
    def device(self):
        return "cpu"


try:
    import torch
except ImportError:
    # Allow running the same reference functions on a NumPy-only workstation.
    torch = SimpleNamespace(
        Tensor=Array,
        float32=np.float32,
        maximum=np.maximum,
        exp=np.exp,
        zeros=np.zeros,
        from_numpy=lambda a: a.view(Array),
    )

oracle = load(ROOT / "tests/dsv41/reference/oracles.py", {"torch": torch})


class Pointer:
    def __init__(self, data, index=0):
        self.data = data.reshape(-1)
        self.index = index

    def __add__(self, offset):
        return Pointer(self.data, self.index + offset)


class Language:
    """Only interpret the loads, stores and vector operations these kernels use."""

    constexpr = int
    int32, int64, float32, bfloat16 = np.int32, np.int64, np.float32, "bf16"
    arange, maximum, exp = np.arange, np.maximum, np.exp
    full = staticmethod(np.full)
    uint8 = np.uint8
    pointer_type = staticmethod(lambda dtype: "pointer")
    sum, max = staticmethod(np.sum), staticmethod(np.max)

    @staticmethod
    def zeros(shape, dtype):
        return np.zeros(shape, dtype).view(Array)

    @staticmethod
    def where(*args):
        return np.where(*args).view(Array)

    @staticmethod
    def load(ptr, mask=True, other=0):
        idx = np.where(mask, ptr.index, 0)
        return np.where(mask, ptr.data[idx], other).astype(ptr.data.dtype).view(Array)

    @staticmethod
    def store(ptr, value, mask=True):
        idx = np.asarray(ptr.index)
        ptr.data[idx[mask]] = np.asarray(value)[mask]

    def program_id(self, axis):
        return self.pid

    def num_programs(self, axis):
        return self.grid

    def run(self, kernel, grid, *args):
        self.grid = grid
        for self.pid in reversed(range(grid)):
            kernel(*(Pointer(x) if isinstance(x, np.ndarray) else x for x in args))


tl = Language()
triton = MagicMock()
triton.jit.side_effect = lambda fn=None, **kw: fn if fn else lambda f: f
triton.autotune.return_value = lambda f: f
imports = {"torch": torch, "vllm.triton_utils": SimpleNamespace(tl=tl, triton=triton)}
ops = load(OPS / "compressor/compressor_triton.py", imports)
commit_ops = load(OPS / "spec_decode/tree/node_commit.py", imports)


def array(values, dtype=np.int32):
    return np.asarray(values, dtype=dtype).view(Array)


# Only the descriptor uploader and device launch syntax are replaced. Run
# node_pool's own page enumeration, byte addressing and freeze/commit order.
cpu = SimpleNamespace(
    int32=np.int32,
    int64=np.int64,
    bool=bool,
    uint8=np.uint8,
    float32=np.float32,
    cat=lambda tensors, dim: np.concatenate(tensors, axis=dim).view(Array),
    empty=lambda shape, dtype, device: np.empty(shape, dtype).view(Array),
)
cp = load(
    TREE / "chain_pack.py",
    {
        "torch": cpu,
        "vllm_ascend.ops.triton.spec_decode.tree.node_pool": MagicMock(),
        "vllm_ascend.worker.v2.spec_decode.tree.acceptance": MagicMock(),
    },
)


class Launch:
    def __init__(self, kernel):
        self.kernel = kernel

    def __getitem__(self, grid):
        return lambda *args: tl.run(self.kernel, grid[0], *args)


triton.next_power_of_2.side_effect = lambda x: 1 << (x - 1).bit_length()
pool = load(
    TREE / "node_pool.py",
    {
        **imports,
        "torch": cpu,
        "vllm_ascend.ops.triton.spec_decode.tree.native_attention": MagicMock(),
        "vllm_ascend.ops.triton.spec_decode.tree.node_commit": SimpleNamespace(
            freeze_node_pages=Launch(commit_ops.freeze_node_pages),
            commit_node_pages=Launch(commit_ops.commit_node_pages),
        ),
    },
)


class TestC2(unittest.TestCase):
    def test_ring_layout_and_private_storage(self):
        ring = array(np.zeros((2, 33, 1, 1024)), np.float32)[:, :32]
        staged = array(np.zeros((3, 1024)), np.float32)
        controls = array([31]), array([1]), array([0, 3]), 4
        with patch.object(ops, "torch", cpu):
            for view in (ring, ring.squeeze(2)):
                self.assertEqual(ops._check_tree_ring(staged, view, *controls), 1)
                with self.assertRaisesRegex(ValueError, "private storage"):
                    ops._check_tree_ring(ring[1, :3, 0], view, *controls)
            with self.assertRaisesRegex(ValueError, "aligned pages"):
                ops._check_tree_ring(staged, ring[:, :31], *controls)

    def test_verify_and_commit(self):
        rng = np.random.default_rng(42)
        parents = np.array([[0, 0, 1, 1, 2, 2]] * 4, dtype=np.int32)
        depths = np.array([[1, 1, 2, 2, 2, 2]] * 4, dtype=np.int32)
        prefix = np.array([31, 0, 32, 65], np.int32)
        blocks = np.array([4, 2, 1, 3], np.int32)
        qsl = np.array([0, 7, 12, 13, 20], np.int32)
        req = np.repeat(np.arange(4), np.diff(qsl))
        paths = np.array([[0, 1, 3], [0, 1, 4], [0, -1, -1], [-1, -1, -1]])
        lengths = np.array([3, 3, 1, 0], np.int32)
        layers = {}
        for layer in (2, 8, 14):
            # Padding detects any accidental contiguous-page assumption.
            ring = rng.standard_normal((5, 33, 1024), dtype=np.float32)
            kv, sc = rng.standard_normal((2, 20, 512), dtype=np.float32)
            sc[:, :8] *= 1000
            staged = np.empty((20, 1024), np.float32)
            pooled = np.empty_like(kv)
            emit = np.empty(20, bool)
            before = ring.copy()
            expected = ring.copy()

            def verify():
                tl.run(
                    ops._pool_c2_tree_kernel,
                    3,
                    kv,
                    sc,
                    ring,
                    parents,
                    depths,
                    req,
                    prefix,
                    blocks,
                    qsl,
                    staged,
                    pooled,
                    emit,
                    len(kv),
                    4,
                    6,
                    5,
                    33 * 1024,
                    512,
                )

            verify()
            np.testing.assert_array_equal(staged, np.concatenate((kv, sc), axis=1))
            for r, block in enumerate(blocks):
                rows = slice(qsl[r], qsl[r + 1])
                case = oracle.TreeCase(parents[r].tolist(), list(range(len(kv[rows]))), [1] * int(prefix[r]))
                inputs = tuple(
                    map(torch.from_numpy, (kv[rows], sc[rows], ring[block, :32, :512], ring[block, :32, 512:]))
                )
                ref, mask = oracle.oracle_c2_tree_compress(case, *inputs)
                np.testing.assert_array_equal(pooled[rows], bf16(ref))
                np.testing.assert_array_equal(emit[rows], mask)
                k, s, slots = oracle.oracle_c2_ring_commit(case, paths[r, : lengths[r]].tolist(), *inputs)
                expected[block, :32] = np.concatenate((k, s), axis=1)
                self.assertEqual(slots, ({31, 0, 1}, {0, 1, 2}, {0}, set())[r])

            target = pooled[[0, 1, 3]].copy()
            kv[[2, 4, 5, 6]] += 100
            sc[[2, 4, 5, 6]] -= 200
            verify()
            np.testing.assert_array_equal(target, pooled[[0, 1, 3]])
            np.testing.assert_array_equal(ring, before)
            layers[layer] = ring, staged, expected

        for ring, staged, expected in layers.values():
            tl.run(
                ops._commit_c2_tree_kernel,
                5,
                staged,
                ring,
                paths,
                lengths,
                prefix,
                blocks,
                qsl,
                20,
                4,
                3,
                5,
                33 * 1024,
                1024,
            )
            np.testing.assert_array_equal(ring, expected)

    def test_module_owns_staging(self):
        class Module:
            def register_buffer(self, name, value, persistent):
                setattr(self, name, value)

        mock_torch = MagicMock()
        mock_torch.nn.Module = Module
        mock_torch.empty.side_effect = lambda *shape, **kw: np.empty(shape, np.float32)
        model = load(
            MODEL / "compressor.py",
            {
                "torch": mock_torch,
                "vllm.model_executor.layers.layernorm": MagicMock(),
                "vllm.v1.kv_cache_interface": MagicMock(),
                "vllm_ascend.attention.dsa_v41": MagicMock(),
                "vllm_ascend.core.kv_cache_interface": MagicMock(),
                "vllm_ascend.models.deepseek_v41.cache_config": MagicMock(),
            },
        )
        cfg = SimpleNamespace(head_dim=512, hidden_size=5120, rms_norm_eps=1e-6)
        vcfg = SimpleNamespace(scheduler_config=SimpleNamespace(max_num_batched_tokens=17))
        sources = {i: model.DeepseekV41Compressor(cfg, 2, vcfg, str(i)) for i in (2, 8, 14)}
        for layer, module in sources.items():
            module._tree_staged_proj.fill(layer)
        for layer, module in sources.items():
            self.assertEqual(module._tree_staged_proj.shape, (17, 1024))
            np.testing.assert_array_equal(module._tree_staged_proj, layer)


class TestCommit(unittest.TestCase):
    def setUp(self):
        self.enterContext(
            patch.dict(
                sys.modules,
                {
                    "vllm_ascend.worker.v2.spec_decode.tree": SimpleNamespace(chain_pack=cp),
                    "vllm_ascend.worker.v2.spec_decode.tree.node_pool": pool,
                },
            )
        )
        self.enterContext(
            patch.object(
                cp, "_upload_metadata", lambda device, field, **kw: (array(field[0], np.int64).reshape(field[2]),)
            )
        )
        self.addCleanup(Array.addresses.clear)
        cp._LAYOUT = {"qsl": array([0, 3]), "host_tables": {"source": ([[1]], [1]), "other": ([[2]], [1])}}
        cp._PLAN = {
            "n": 3,
            "n_req": 1,
            "max_q": 3,
            "committed": False,
            "node_kv": {},
            "req_cu": [0, 3],
            "prefixes": [1] * 3,
            "prefix_lens": array([1]),
            "start": array([1] * 3),
            "query_start_loc": cp._LAYOUT["qsl"],
            "req_ids": array([0, 0, 0]),
            "depths": array([0, 1, 2]),
            "ancestors": array([[0, 0, 0], [0, 1, 0], [0, 1, 2]]),
            "node_records": [],
            "c2_rings": {},
            "host_uploads": [],
        }
        self.acceptance = SimpleNamespace(
            path_node_ids=array([[1, 2]]), endpoint_node=array([2]), active=array([True], bool)
        )

    def test_shared_planes_and_overlapping_freeze(self):
        # BF16 payloads transported bytewise as uint16, with padded page
        # strides and nonzero view offsets into one shared backing storage.
        raw = np.arange(3 * 16384, dtype=np.uint8).reshape(3, -1)
        table = array([[1]])
        Array.addresses[table.data_ptr()] = table
        expected = raw.copy()
        for offset, dtype, width, ratio in (
            (32, np.uint16, 512, 0),
            (4128, np.uint16, 512, 1),
            (8224, np.uint16, 512, 2),
            (12320, np.int8, 128, 2),
            (12832, np.float16, 1, 2),
            (12864, np.int8, 128, 1),
            (13376, np.float16, 1, 1),
        ):
            row = np.dtype(dtype).itemsize * width
            span = slice(offset, offset + 4 * row)
            view = raw[:, span].view(dtype).reshape(3, 4, 1, width).view(Array)
            # Source and destination overlap. Give each row a distinct value.
            raw[1, span].reshape(4, row)[:] = np.arange(4)[:, None] + 9
            snapshot = view[1, :3]
            Array.addresses[snapshot.data_ptr()] = raw[1, span]
            for alias in (view, view.view()):
                cp.register_tree_cache_commit(alias, snapshot, table, ratio, cache_group_key="source")
            source = raw[1, span].reshape(4, row)
            target = expected[1, span].reshape(4, row)
            target[:] = source
            if ratio == 2:
                target[:2] = source[[0, 2]]
            else:
                target[1:] = source[:3]
        self.assertEqual(len(cp._PLAN["node_records"]), 7)
        callback = MagicMock()
        ring = array(np.zeros((2, 32, 1024)), np.float32)
        module = SimpleNamespace(state_cache=SimpleNamespace(kv_cache=[ring]), ratio=2, commit_ring_tree=callback)
        cp.register_c2_ring_commit(module, array([1]))
        before = raw.copy()
        prepared = cp.prepare_winner(self.acceptance)
        callback.assert_not_called()
        np.testing.assert_array_equal(before, raw)
        self.assertEqual(len(prepared[0]), 7)
        for cache, *_ in cp._PLAN["node_records"]:
            cache[1].fill(0)
        cp.commit_winner(prepared)
        np.testing.assert_array_equal(raw, expected)
        with self.assertRaises(RuntimeError):
            cp.commit_winner(prepared)
        callback.assert_called_once()

    def test_page_identity_and_legacy_ratios(self):
        cache = array(np.zeros((3, 128, 1, 512)), np.uint16)
        rows = cache[1, :3]
        for group, block in (("source", 1), ("other", 2)):
            cp.register_tree_cache_commit(cache.view(), rows, array([[block]]), 0, cache_group_key=group)
        records = cp._PLAN["node_records"]
        self.assertEqual([r[3] for r in cp._unique_node_records(records * 2)], [(1,), (2,)])
        self.assertNotEqual(cp._commit_key(cache, 0), cp._commit_key(cache, 1))
        self.assertNotEqual(cp._commit_key(cache[:-1], 0), cp._commit_key(cache[1:], 0))
        self.assertNotEqual(cp._commit_key(cache, 1), cp._commit_key(cache.view(np.float16), 1))
        self.assertNotEqual(cp._commit_key(cache, 1), cp._commit_key(cache[:, ::-1], 1))
        for ratio in (4, 128):
            table = array([[1]])
            nodes = array(np.arange(3 * 8).reshape(3, 8), np.uint8)
            page = array(np.zeros((2, 4, 8)), np.uint8)
            for data in (table, nodes, page[1]):
                Array.addresses[data.data_ptr()] = data
            plan = dict(cp._PLAN, start=array([ratio - 2] * 3), node_records=[(page, nodes, table, [1], ratio)])
            pool.commit_nodes(pool.prepare_nodes(plan, array([2]), array([True], bool)))
            np.testing.assert_array_equal(page[1, 0], nodes[1])
            np.testing.assert_array_equal(page[1, 1:], 0)

    def test_storage_identity(self):
        if hasattr(torch, "bfloat16"):
            backing = torch.empty(4096, dtype=torch.uint8)
            planes = [backing.view(dtype) for dtype in (torch.bfloat16, torch.int8, torch.float16, torch.float32)]
        else:
            backing = array(np.zeros(4096), np.uint8)
            planes = [backing.view(dtype) for dtype in (np.uint16, np.int8, np.float16, np.float32)]
        for plane in planes:
            view = plane[32:96].reshape(4, 16)
            key = cp._commit_key(view, 2)
            self.assertEqual(key, (backing.data_ptr(), 32, (4, 16), (16, 1), plane.dtype, 2))
            self.assertEqual(key, cp._commit_key(plane[32:96].reshape(4, 16), 2))
            self.assertNotEqual(key, cp._commit_key(view.clone(), 2))

    def test_ring_callbacks_share_frozen_acceptance(self):
        blocks = array([1])
        calls = []
        for layer in (2, 8, 14):
            ring = array(np.zeros((2, 32, 1, 1024)), np.float32)
            source = SimpleNamespace(
                state_cache=SimpleNamespace(kv_cache=[ring]),
                ratio=2,
                commit_ring_tree=lambda *args, layer=layer, ring=ring: calls.append((layer, *args)),
            )
            cp.register_c2_ring_commit(source, blocks)
            source.state_cache.kv_cache[0] = ring.view()
            cp.register_c2_ring_commit(source, blocks)
        blocks.fill(0)
        prepared = cp.prepare_winner(self.acceptance)
        self.assertFalse(calls)
        self.acceptance.path_node_ids.fill(-1)
        cp.commit_winner(prepared)
        self.assertEqual([c[0] for c in calls], [2, 8, 14])
        for _, path, lengths, prefixes, ids, qsl in calls:
            np.testing.assert_array_equal(path, [[0, 1, 2]])
            np.testing.assert_array_equal(lengths, [3])
            np.testing.assert_array_equal(ids, [1])
        plan = dict(cp._PLAN, n_req=2, c2_rings={1: (None, blocks)})
        frozen = cp.prepare_c2_ring_commits(plan, array([[-1], [-1]]), array([True, False], bool))
        np.testing.assert_array_equal(frozen[0][2], [1, 0])


if __name__ == "__main__":
    unittest.main()
