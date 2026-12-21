# SPDX-License-Identifier: Apache-2.0
"""CPU contract tests. Run directly with Python and NumPy, without an Ascend runtime."""

import ast
import dataclasses
import itertools
import py_compile
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
ASCEND = ROOT / "vllm_ascend"
SPEC = ASCEND / "worker/v2/spec_decode"
TREE = SPEC / "tree"
MODEL = ASCEND / "models/deepseek_v41"
ATTN = ASCEND / "attention/tree_spec.py"
HASH = ASCEND / "ops/triton/engram_hash.py"
STATE = MODEL / "engram/model_state.py"
SPEC_MODULE = "vllm_ascend.worker.v2.spec_decode"


def definitions(path, *names, **bindings):
    """Execute production definitions without importing vLLM or NPU extensions."""
    module = ast.parse(path.read_text(encoding="utf-8"))
    module.body = [node for node in module.body if getattr(node, "name", None) in names]
    for node in module.body:
        if isinstance(node, ast.FunctionDef):
            node.decorator_list = []
    namespace = dict(__name__=__name__, dataclass=dataclasses.dataclass, **bindings)
    import __future__

    exec(compile(module, str(path), "exec", flags=__future__.annotations.compiler_flag), namespace)
    return NS(**namespace)


class Tensor(np.ndarray):
    def to(self, dtype):
        return self.astype(dtype)

    def stride(self, dim):
        return self.strides[dim] // self.itemsize

    def new_empty(self, shape, dtype):
        return np.empty(shape, dtype=dtype).view(Tensor)

    def clamp_(self, low, high):
        return self.clip(low, high, out=self)

    def index_fill_(self, dim, indices, value):
        self[indices] = value

    def numel(self):
        return self.size

    def copy_(self, other):
        self[...] = other
        return self

    def fill_(self, value):
        self.fill(value)
        return self

    def zero_(self):
        return self.fill_(0)


def allocate(*shape, dtype, device):
    return np.zeros(shape[0] if len(shape) == 1 else shape, dtype=dtype).view(Tensor)


torch = NS(
    nn=NS(Module=object), int32=np.int32, int64=np.int64, bool=np.bool_, float32=np.float32,
    zeros=allocate, empty=allocate, empty_like=np.empty_like,
    full=lambda shape, value, **kw: allocate(shape, **kw).fill_(value),
    arange=lambda n, dtype, device: np.arange(n, dtype=dtype),
)


class DraftBase:
    def __init__(self, config, device):
        self.vllm_config = config
        self.speculative_config = config.speculative_config
        self.num_speculative_steps = self.speculative_config.num_speculative_tokens
        self.use_local_argmax_reduction = False
        self.max_num_tokens, self.max_num_reqs, self.dtype = 34, 2, np.float16
        self.draft_tokens = np.zeros((2, self.num_speculative_steps), dtype=np.int32)

    def _sample_logits(self):
        pass

    def _sample_sequential(self):
        pass


class TestDSpark(unittest.TestCase):
    def setUp(self):
        shape = definitions(TREE / "shape.py", "TreeShape").TreeShape
        gates = definitions(
            SPEC / "__init__.py", "_config_arches", "_config_model_type", "_is_dsv4_model_type",
            "_is_dsv4_config", "_is_tree_dspark", "dsv4_dspark_draft", "init_speculator",
            _DSV4_DSPARK_ARCHES=("DSparkDraftModel", "DeepSeekV4MTPModel"),
            _DSV4_TARGET_ARCHES=("DeepseekV4ForCausalLM",), _NON_DSV4_DSPARK_ARCHES=("Qwen3DSparkModel",),
            dflash_tree_spec_enabled=definitions(ATTN, "tree_spec_enabled").tree_spec_enabled,
        )
        scoring = definitions(TREE / "scoring.py", "IndependentScorer", "MarkovScorer", "DominoCorrectionScorer")
        builder = definitions(TREE / "builder.py", "TreeBuilder", "create_tree_builder", MarkovScorer=scoring.MarkovScorer)
        tree = NS(budget=16, topk=8, candidate_size=64, depth_penalty=None, keep_origin_chain=False)
        host = definitions(
            TREE / "speculator.py", "AscendTreeSpeculator", "_dspark_swa_prefix", "_gid_for_swa_prefix",
            "_hf_dflash_config", AscendDFlashSpeculator=DraftBase, DSparkSpeculator=DraftBase, torch=torch,
            get_ascend_config=lambda: NS(tree_spec_config=tree), TreeGraphStats=Mock, TreeLayout=NS, TreeShape=shape,
            create_tree_builder=builder.create_tree_builder, logger=Mock(), CUDAGraphMode=NS(NONE=0),
        )
        utils = definitions(ASCEND / "utils.py", "is_deepseek_v41", get_rotation_path=lambda cfg: None,
                            get_rotation_matrix=None)
        self.scoring = scoring
        self.gates = gates
        self.tree = tree
        self.model = NS(model=NS())
        modules = {
            SPEC_MODULE: gates, SPEC_MODULE + ".tree.speculator": host, SPEC_MODULE + ".tree.scoring": scoring,
            SPEC_MODULE + ".tree.shape": NS(TreeShape=shape), "vllm_ascend.utils": utils,
            "vllm_ascend.models.qwen3_dspark": NS(process_weight=None),
            "vllm.v1.worker.gpu.spec_decode.dspark.utils": NS(load_dspark_model=lambda *args: self.model),
        }
        module_patch = patch.dict(sys.modules, modules)
        module_patch.start()
        self.addCleanup(module_patch.stop)

    def host(self, depth=7, v41=True):
        text = NS(hidden_size=5120, dspark_target_layer_ids=[37, 38, 39], dspark_block_size=5, sliding_window=128)
        hf = NS(model_type="deepseek_v41", text_config=text) if v41 else NS(model_type="deepseek_v4", hidden_size=4096)
        draft = NS(hf_config=hf, hf_text_config=text, architectures=["DeepseekV41DSparkModel" if v41 else "DSparkDraftModel"])
        target = NS(enforce_eager=True, architectures=["DeepseekV41ForCausalLM"], hf_config=hf, hf_text_config=text)
        spec = NS(num_speculative_tokens=depth, use_dspark=lambda: True, method="dspark", enforce_eager=False,
                  draft_model_config=draft, target_model_config=target)
        cfg = NS(speculative_config=spec, model_config=target, parallel_config=NS(),
                 additional_config={"tree_spec_config": dict(enabled=True, budget=16, topk=self.tree.topk)})
        return self.gates.init_speculator(cfg, "cpu")

    def test_width_capture_and_markov(self):
        for depth in (5, 7):
            host = self.host(depth)
            self.assertTrue(host.packed_dsv4_verify())
            self.assertTrue(host.sample_from_anchor)
            self.assertEqual(host.num_query_per_req, depth)
            self.assertEqual(host._draft_hidden_buf.shape, (2 * depth, 5120))
            self.assertEqual(host.tree_shape.target_query_len, 17)
            attn = definitions(ATTN, "_dsa_window", "tree_decode_threshold")
            self.assertEqual(attn._dsa_window(host.vllm_config.model_config), 128)
            self.assertEqual(attn.tree_decode_threshold(host.vllm_config), 17)
            target = Mock()
            host.model = host.load_draft_model(target, set())
            target.set_aux_hidden_state_layers.assert_called_once_with((38, 39, 40))
            host._bind_correction_heads(target)
            self.assertIsInstance(host.tree_builder.scorer, self.scoring.MarkovScorer)
            self.assertIs(host.tree_builder.scorer.model, self.model)

    def test_v4_and_chain(self):
        self.assertEqual(self.host(v41=False).hidden_size, 4096)
        self.tree.topk = 1
        for depth in (5, 7):
            host = self.host(depth)
            self.assertFalse(host.packed_dsv4_verify())
            self.assertEqual(host.tree_shape.target_query_len, depth + 1)

    def test_group_binding_and_positional_fallback(self):
        host = self.host()
        model = definitions(MODEL / "dspark.py", "DeepseekV41DSparkModel", torch=torch).DeepseekV41DSparkModel
        inner = object.__new__(model)
        names = ["mtp.0.swa", "mtp.1.swa", "mtp.2.swa"]
        inner.layers = {n: NS(self_attn=NS(dsa_attn=NS(swa_cache_layer=NS(prefix=n)))) for n in names}
        inner._project_shared_kv = Mock()
        inner._store_standard_swa_kv = Mock()
        host.model = NS(model=inner, precompute_and_store_context_kv=inner.precompute_and_store_context_kv)
        host.draft_kv_cache_group_ids = [1, 0]
        host._context_slot_mappings = np.array([[20, 21, 22], [10, 11, 12]])
        groups = [NS(layer_names=[names[0], names[1], names[2]]), NS(layer_names=[names[1]])]
        host._install_dspark_all_group_context_kv(NS(kv_cache_groups=groups))
        self.assertEqual(host._layer_group_idx, [1, 0, 1])
        states = np.arange(2).view(Tensor)
        host.model.precompute_and_store_context_kv(states, states)
        self.assertEqual([c.args[1].tolist() for c in inner._store_standard_swa_kv.call_args_list],
                         [[10, 11], [20, 21], [10, 11]])
        self.assertIsNone(inner._draft_kv_slots_by_name)
        inner.precompute_and_store_context_kv(states, states, [None, None, states])
        self.assertIs(inner._store_standard_swa_kv.call_args.args[1], states)

    def test_compact_all_aux(self):
        host = self.host()
        batch = NS(tree_acceptance=object(), query_start_loc=[0, 17], positions=object())
        last = np.empty((17, 5120))
        aux = [np.empty_like(last) for _ in range(3)]
        host.tree_commit = Mock()
        host.tree_commit.compact_queries.side_effect = StopIteration
        chain = NS(_LAYOUT={}, clear_tree_chain_layout=Mock())
        with patch.dict(sys.modules, {SPEC_MODULE + ".tree": NS(chain_pack=chain),
                                      SPEC_MODULE + ".tree.chain_pack": chain}):
            with self.assertRaises(ValueError):
                host.propose(batch, {}, {}, last, aux[:2], *([None] * 6))
            with self.assertRaises(StopIteration):
                host.propose(batch, {}, {}, last, aux, *([None] * 6))
        self.assertEqual(host.tree_commit.compact_queries.call_args.args[0], [last, *aux])


oracle = definitions(ROOT / "tests/dsv41/reference/oracles.py", "TreeCase", "oracle_engram_ngram_tokens")
Case = oracle.TreeCase


def walk(case):
    """Simulate the signed cursor independently of the oracle's path construction."""
    history = case.prefix_tokens[::-1]
    result = []
    for node in range(len(case.tokens)):
        window = []
        for shift in range(4):
            if shift:
                node = case.parents[node - 1] if node > 0 else node - 1
            if node >= 0:
                window.append(case.tokens[node])
            else:
                window.append(history[-node - 1] if -node <= len(history) else 2)
        result.append(window)
    return result


def tensor(values, dtype=np.int32):
    return np.asarray(values, dtype=dtype).view(Tensor)


class Pointer:
    def __init__(self, data, index=0):
        self.data, self.index = data.reshape(-1), index

    def __add__(self, offset):
        return Pointer(self.data, self.index + offset)


class Language:
    """Small NumPy interpreter for the two unmodified Triton function bodies."""
    int1, int32, int64 = np.bool_, np.int32, np.int64
    static_range = range
    minimum, maximum, sum = np.minimum, np.maximum, staticmethod(np.sum)
    arange = staticmethod(lambda start, end: tensor(range(start, end)))
    full = staticmethod(lambda shape, value, dtype: np.full(shape, value, dtype=dtype).view(Tensor))
    where = staticmethod(lambda *args: np.where(*args).view(Tensor))

    def program_id(self, axis):
        return self.pid[axis]

    def num_programs(self, axis):
        return self.grid[axis]

    def load(self, ptr, mask=True, other=0):
        idx = np.where(mask, ptr.index, 0)
        if np.any(idx < 0):
            raise IndexError("negative address")
        return self.where(mask, ptr.data[idx], np.asarray(other, dtype=ptr.data.dtype))

    def store(self, ptr, data, mask):
        ptr.data[ptr.index[mask]] = data[mask]

    def kernel(self, fn):
        class Grid:
            def __getitem__(_, grid):
                def launch(*args, **kwargs):
                    def convert(x):
                        return Pointer(x) if isinstance(x, np.ndarray) else x

                    kwargs.pop("num_warps", None)
                    self.grid = grid
                    for self.pid in np.ndindex(grid):
                        fn(*map(convert, args), **{k: convert(v) for k, v in kwargs.items()})

                return launch

        return Grid()


class BaseState:
    kvpp_is_dummy_run = False
    pcp_context = None

    def __init__(self, config, model, encoder_cache, device):
        self.max_num_reqs, self.model = 4, model

    def finish_execution(self, *, failed):
        pass


class TestEngram(unittest.TestCase):
    def setUp(self):
        tl = Language()
        triton = NS(cdiv=lambda x, y: (x + y - 1) // y, next_power_of_2=lambda x: 1 << (x - 1).bit_length())
        kernels = definitions(HASH, "_engram_req_index_kernel", "_hash_ids_kernel", "tree_hash_ids", tl=tl, triton=triton)
        self.launch = kernels.tree_hash_ids
        self.launch.__globals__.update(
            _engram_req_index_kernel=tl.kernel(kernels._engram_req_index_kernel),
            _hash_ids_kernel=tl.kernel(kernels._hash_ids_kernel),
        )
        self.triton = triton
        self.mixed = NS(prefill=NS(request_indices=[1]))
        modules = {
            "torch": torch,
            "vllm.models.deepseek_v41.common.engram": NS(DEAD_ID=-7),
            "vllm_ascend": NS(envs=NS(VLLM_ASCEND_TREE_O4_BARRIER=False)),
            "vllm_ascend.ops.triton.engram_hash": kernels,
            "vllm_ascend.ops.triton.engram_lookback": NS(_gather_lookback_kernel={4: Mock(), (4,): Mock()}),
            SPEC_MODULE + ".tree": NS(chain_pack=NS(_LAYOUT={"mixed_batch": self.mixed})),
        }
        module_patch = patch.dict(sys.modules, modules)
        module_patch.start()
        self.addCleanup(module_patch.stop)
        self.original = Mock(return_value="linear")
        self.hash = NS(
            use_slot_cache=False, forward=self.original, block_size=2, pad_id=2, token_map=tensor(range(4096)),
            multipliers=tensor([[3, 7, 11, 19], [13, 17, 23, 29]], np.int64),
            primes=tensor([[[101, 103], [107, 109], [113, 127]]] * 2),
            offsets=tensor(np.arange(12).reshape(2, 3, 2) * 200),
        )
        self.config = NS(additional_config={"tree_spec_config": dict(enabled=True, topk=8, budget=16)},
                         parallel_config=NS(prefill_context_parallel_size=1))
        self.model = NS(token_lookback_depth=3, model=NS(engram_hash=self.hash), supports_engram_graph_producer=True,
                        register_forward_pre_hook=Mock(), retire_engram_lookups=Mock())
        self.state_cls = definitions(
            STATE, "EngramModelState", AscendModelState=BaseState, torch=torch, np=np, triton=triton,
            CpuGpuBuffer=Mock(), CUDAGraphMode=NS(FULL=1), ring_state_update_skipped=lambda: False,
        ).EngramModelState
        self.state = self.state_cls(self.config, self.model, None, "cpu")

    def hashes(self, windows):
        values = np.array(windows, dtype=np.int64)[:, None, :]
        rolling = np.bitwise_xor.accumulate(values * self.hash.multipliers, axis=-1)
        return (rolling[:, :, 1:, None] % self.hash.primes + self.hash.offsets).reshape(len(values), 2, 6)

    def run_cases(self, *cases, dead=(), linear=False, cache=False, mixed=False):
        # Feed the real tree launch through both kernels, optionally substituting
        # the V1 cache arguments or the existing linear launch defaults.
        parents = tensor([c.parents + [-1] * (16 - c.num_nodes) for c in cases])
        counts = tensor([c.num_nodes for c in cases])
        if mixed:
            counts[1] = 0
            parents[1].fill(0)
        self.state.set_tree_parents(parents, counts)
        tokens = tensor([v for c in cases for v in c.tokens])
        positions = tensor([len(c.prefix_tokens) + c.depth(i) for c in cases for i in range(len(c.tokens))], np.int64)
        qsl = tensor(np.cumsum([0] + [len(c.tokens) for c in cases]))
        history = tensor([(c.prefix_tokens[::-1] + [-1] * 3)[:3] for c in cases])
        if cache:
            history[:, 1:] = -1
        args = tokens, positions, qsl, tensor(np.isin(tokens, dead), bool), history, tensor(np.isin(history, dead), bool)
        if not (linear or cache):
            return self.hash.forward(*args, None, None)
        kernel = self.launch.__globals__["_hash_ids_kernel"]

        def override(*args, **kw):
            if linear:
                for name in ("tree_parents", "tree_num_nodes", "tree_parents_stride", "IS_TREE"):
                    del kw[name]
            if cache:
                # Physical blocks 2,1 hold prefix [50,51,52,53] in reverse block order.
                args = list(args)
                args[4], args[10], args[15] = tensor([[2, 1]]), tensor([0, 0, 52, 53, 50, 51]), 6
                kw.update(table_stride=2, table_col_stride=1, num_table_rows=1, max_blocks=2)
            kernel[(1, 2)](*args, **kw)

        with patch.dict(self.launch.__globals__, _hash_ids_kernel={(1, 2): override}):
            return self.hash.forward(*args, None, None)

    def check_cases(self, *cases, **kwargs):
        expected = []
        for case in cases:
            windows = oracle.oracle_engram_ngram_tokens(case)
            self.assertEqual(walk(case), windows)
            expected.extend(windows)
        actual = self.run_cases(*cases, **kwargs)
        np.testing.assert_array_equal(actual, self.hashes(expected))
        return actual

    def test_oracle_and_hash_ids(self):
        parents = [0, 0, 1, 1, 2, 2, 3, 5, 7, 8, 2, 9, 0, 7, 14, 1]
        for length in range(6):
            prefix = [100 + i for i in range(length)]
            self.check_cases(Case([], [2], prefix), Case(parents, list(range(10, 27)), prefix),
                             Case(parents, list(range(30, 47)), [2, 99, 98, 97]))
        # Exhaust every topological layout through six draft nodes.
        for parents in itertools.product(*(range(i) for i in range(1, 7))):
            case = Case(list(parents), list(range(7)), [2, 77])
            self.assertEqual(walk(case), oracle.oracle_engram_ngram_tokens(case))

    def test_sibling_invariance_and_dead_ancestors(self):
        case = Case([0, 0, 1, 1, 2, 2, 3], list(range(10, 18)), [100, 101, 102])
        changed = Case(case.parents, [10, 11, 900, 13, 901, 902, 903, 17], case.prefix_tokens)
        before, after = self.check_cases(case), self.check_cases(changed)
        np.testing.assert_array_equal(before[[0, 1, 3, 7]], after[[0, 1, 3, 7]])
        self.assertFalse(np.array_equal(before[2], after[2]))
        dead = self.run_cases(case, dead=[11, 101])
        expected = [[10, 102, 2, 2], [2] * 4, [12, 10, 102, 2], [13, 2, 2, 2], [17, 13, 2, 2]]
        np.testing.assert_array_equal(dead[[0, 1, 2, 3, 7]], self.hashes(expected))

    def test_cache_linear_and_mixed(self):
        tree = Case([0, 0, 1, 3], [10, 11, 12, 13, 14], [50, 51, 52, 53])
        chain = Case(list(range(16)), list(range(17)), [66])
        self.check_cases(tree, cache=True)
        self.check_cases(tree, chain, mixed=True)
        np.testing.assert_array_equal(self.check_cases(chain), self.check_cases(chain, linear=True))

    def test_persistent_buffers_and_reset(self):
        state = self.state
        parents, counts = state._tree_parents, state._tree_num_nodes
        self.assertEqual(parents.shape, (4, 16))
        self.assertEqual(parents.dtype, np.int32)
        state.set_tree_parents(tensor([[0, 1], [0, 0]]))
        self.assertEqual(counts.tolist(), [2, 2, 0, 0])
        state.set_tree_parents(tensor([[0]]), tensor([1]))
        self.assertEqual(counts.tolist(), [1, 0, 0, 0])
        self.assertIs(parents, state._tree_parents)
        self.assertIs(counts, state._tree_num_nodes)
        with self.assertRaises(ValueError):
            state.set_tree_parents(tensor([[0] * 17]))
        with self.assertRaises(ValueError):
            state.set_tree_parents(tensor([[0]]), tensor([1, 1]))
        state.set_tree_parents(None)
        self.assertFalse(state._tree_active)
        self.assertFalse(counts.any())
        self.assertEqual(self.hash.forward(*([None] * 8)), "linear")
        self.config.additional_config = {}
        self.hash.forward = self.original
        disabled = self.state_cls(self.config, self.model, None, "cpu")
        self.assertIsNone(disabled._tree_parents)
        self.assertIs(self.hash.forward, self.original)

    def test_lazy_capture_preserves_first_batch(self):
        state = self.state
        state._cg_mode = 1
        state.lookback_token_ids.fill_(42)
        batch = NS(is_dummy=False, num_draft_tokens=2, tree_parents=tensor([[0, 0], [0, 1]]),
                   tree_num_nodes=tensor([2, 2]), has_prefill=True, num_reqs=2, num_tokens=9,
                   query_start_loc=tensor([0, 3, 9]), idx_mapping=tensor([1, 0]))
        reqs = NS(all_token_ids=NS(gpu=tensor([[42], [42]])), num_computed_tokens=NS(gpu=tensor([1, 1])))
        inputs = state.prepare_engram_inputs(batch, reqs)
        self.assertEqual(state._tree_num_nodes.tolist(), [2, 0, 0, 0])
        dummy = state.prepare_engram_dummy_inputs(2, 9)
        for name, buffer in inputs.items():
            self.assertIs(buffer, dummy[name])
        self.assertTrue((dummy["lookback_token_ids"] == 42).all())
        self.assertEqual(dummy["engram_query_start_loc"].tolist(), [0, 3, 9, 9, 9])
        self.assertEqual(dummy["engram_valid_token_count"].tolist(), [9])
        state.finish_execution(failed=False)
        self.assertFalse(state._tree_active)
        self.assertFalse(state.prepare_engram_dummy_inputs(2, 9)["engram_valid_token_count"].any())


class TestCompile(unittest.TestCase):
    def test_compile(self):
        with tempfile.NamedTemporaryFile(delete=False) as tmp:
            pass
        try:
            for path in (TREE / "speculator.py", MODEL / "dspark.py", ATTN, STATE, HASH, Path(__file__)):
                py_compile.compile(str(path), cfile=tmp.name, doraise=True)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
