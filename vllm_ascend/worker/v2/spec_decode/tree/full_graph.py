# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FULL target and accepted-state graphs for the DSV4 shared-node tree path.

Host code selects shape/capacity gears and copies scheduler metadata to stable
inputs. Tree topology, node state and commitment remain device computations.
Target sampling and rejection stay outside these graphs, as in chain decoding.
"""

import copy
import os
from dataclasses import fields, is_dataclass
from math import prod

_A5_TREE_REPLAY_FASTPATH = os.environ.get("VLLM_ASCEND_A5_TREE_REPLAY_FASTPATH", "0").strip() == "1"
_A5_MC2_PARTIAL_TARGET = os.environ.get("VLLM_ASCEND_A5_MC2_PARTIAL_TARGET", "0").strip() == "1"

import torch
from vllm.logger import init_logger
from vllm.triton_utils import triton

from vllm_ascend.worker.v2.spec_decode.tree import chain_pack as cp
from vllm_ascend.worker.v2.spec_decode.tree.acceptance import TreeAcceptance
from vllm_ascend.worker.v2.spec_decode.tree.kv_binding import bind_original_kv
from vllm_ascend.worker.v2.spec_decode.tree.kv_project import TreeKvCompact
from vllm_ascend.worker.v2.spec_decode.tree.metrics import TreeGraphStats

logger = init_logger(__name__)


def _a5_tree_capacity(raw_cap: int, max_model_len: int) -> int:
    """Bucket A5 DSV4.1 tree prefix capacity into its 3 exact indexer regimes."""
    if raw_cap <= 512:
        return 512
    if raw_cap <= 1024:
        return 1024
    return max(int(max_model_len), 2048)


class PrefixStaging:
    """Reuse pinned prefix inputs only after their asynchronous H2D completes.

    Event queries never wait. If every retained slot is still in flight, grow
    the small staging pool instead of overwriting a live source or adding a
    synchronization. Steady sequential decoding reuses its existing slots.
    """

    def __init__(self, size, device):
        self.size = size
        self.is_npu = torch.device(device).type == "npu"
        self.slots = []

    def upload(self, destination, values):
        if len(values) != self.size:
            raise RuntimeError("Tree FULL prefix batch changed within a graph gear")
        for host, event in self.slots:
            if event is None or event.query():
                break
        else:
            host = torch.empty(self.size, dtype=torch.int32, device="cpu", pin_memory=self.is_npu)
            event = torch.npu.Event() if self.is_npu else None
            self.slots.append((host, event))
        host.numpy()[...] = values  # CPU-only scheduler metadata.
        destination.copy_(host, non_blocking=True)  # H2D at the scheduler boundary.
        if event is not None:
            event.record()


class GraphMetadata:
    """Clone mutable metadata tensors once, retaining aliases and source paths."""

    _STATIC_FIELDS = frozenset(
        ("full_compress_cos", "full_compress_sin", "hadamard", "full_cos", "full_sin", "cos_cache", "sin_cache")
    )
    _A5_UNUSED_FIELDS = frozenset(
        (
            "slot_mapping",
            "flat_slot_mapping",
            "ori_sparse_indices",
            "ori_topk_length",
            "seq_lens",
            "cache_seq_lens",
            "cmp_residual",
            "is_prefilling",
            "query_start_loc",
            "positions",
        )
    )

    def __init__(self, metadata, *, skip_fields=(), input_block_tables=()):
        self.copies = []
        self.bound_tables = []
        # Only gathered, batch-ordered tables have the persistent addresses
        # shared by get_dummy_block_tables and gather_block_tables. The raw
        # request-state tables (block_tables[g].gpu) are in a different order.
        tables = {table.data_ptr(): table for table in input_block_tables}
        memo = {}
        ignored = self._STATIC_FIELDS | frozenset(skip_fields)

        def clone(value, path=(), name=""):
            if name in ignored:
                return value
            if isinstance(value, torch.Tensor):
                key = (value.data_ptr(), tuple(value.shape), tuple(value.stride()), value.dtype, value.device)
                if key not in memo:
                    table = tables.get(key[0]) if name == "block_table" else None
                    if (
                        table is not None
                        and len(path) == 3
                        and path[0] == "attention"
                        and is_dataclass(metadata["attention"][path[1]])
                        and value.ndim == 2
                        and value.shape[0] <= table.shape[0]
                        and value.shape[1] == table.shape[1]
                        and value.stride() == table.stride()
                        and value.dtype == table.dtype
                        and value.device == table.device
                    ):
                        memo[key] = value
                        self.bound_tables.append((path, value))
                        return value
                    memo[key] = value.clone()
                    self.copies.append((path, memo[key]))
                return memo[key]
            if is_dataclass(value) and not isinstance(value, type):
                result = copy.copy(value)
                for field in fields(value):
                    object.__setattr__(
                        result, field.name, clone(getattr(value, field.name), path + (field.name,), field.name)
                    )
                return result
            if isinstance(value, dict):
                return {key: clone(item, path + (key,), str(key)) for key, item in value.items()}
            if isinstance(value, (tuple, list)):
                result = [clone(item, path + (i,)) for i, item in enumerate(value)]
                return type(value)(*result) if hasattr(value, "_fields") else type(value)(result)
            return value

        self.value = clone(metadata)
        self._fast_bound_tables = tuple(
            (
                path,
                path[1],
                table,
                table.data_ptr(),
                table.dtype,
                table.stride(),
                table.shape[0],
                table.shape[1:],
            )
            for path, table in self.bound_tables
        )
        fast_copies = []
        for path, destination in self.copies:
            cur = metadata
            steps = []
            for key in path:
                is_dc = is_dataclass(cur)
                steps.append((is_dc, key))
                cur = getattr(cur, key) if is_dc else cur[key]
            if len(steps) == 3 and not steps[0][0] and path[0] == "attention" and not steps[1][0] and steps[2][0]:
                kind = 3
                spec = (path[1], path[2])
            elif (
                len(steps) == 4
                and not steps[0][0]
                and path[0] == "attention"
                and not steps[1][0]
                and steps[2][0]
                and steps[3][0]
            ):
                kind = 4
                spec = (path[1], path[2], path[3])
            else:
                kind = 0
                spec = tuple(steps)
            fast_copies.append(
                (
                    kind,
                    spec,
                    path,
                    destination,
                    destination.dtype,
                    destination.shape,
                    len(destination.shape),
                    destination.shape[0] if destination.ndim >= 1 else 0,
                    destination.shape[1:],
                    destination.data_ptr(),
                )
            )
        self._fast_copies = tuple(fast_copies)

    def update(self, metadata):
        if _A5_TREE_REPLAY_FASTPATH:
            attn = metadata.get("attention")
            for path, layer_key, table, ptr, dtype, stride, rows, tail_shape in self._fast_bound_tables:
                value = attn[layer_key].block_table
                vshape = value.shape
                if (
                    value.data_ptr() != ptr
                    or value.dtype != dtype
                    or value.stride() != stride
                    or vshape[1:] != tail_shape
                    or vshape[0] > rows
                ):
                    raise RuntimeError(f"Tree FULL gathered block table changed at {path}")
                if vshape[0] < rows:
                    table[vshape[0] :].zero_()
            for kind, spec, path, destination, dtype, shape, ndim, rows, tail_shape, dst_ptr in self._fast_copies:
                if kind == 3:
                    value = getattr(attn[spec[0]], spec[1])
                elif kind == 4:
                    value = getattr(getattr(attn[spec[0]], spec[1]), spec[2])
                else:
                    value = metadata
                    for is_dc, key in spec:
                        value = getattr(value, key) if is_dc else value[key]
                if value is None:
                    continue
                if value.dtype != dtype:
                    raise RuntimeError(f"Tree FULL metadata shape changed at {path}")
                vshape = value.shape
                if vshape == shape:
                    if value.data_ptr() != dst_ptr:
                        destination.copy_(value)
                elif len(vshape) == ndim and ndim >= 1 and vshape[1:] == tail_shape and vshape[0] < rows:
                    destination[: vshape[0]].copy_(value)
                    destination[vshape[0] :].zero_()
                else:
                    raise RuntimeError(f"Tree FULL metadata shape changed at {path}")
            return
        # The gather kernel clears padded and previously dirty rows before
        # replay. A short view may omit the padded tail. Never write a
        # replacement table into an unrelated runner-owned allocation.
        for path, table in self.bound_tables:
            value = metadata["attention"][path[1]].block_table
            if (
                value.data_ptr() != table.data_ptr()
                or value.dtype != table.dtype
                or value.stride() != table.stride()
                or value.shape[1:] != table.shape[1:]
                or value.shape[0] > table.shape[0]
            ):
                raise RuntimeError(f"Tree FULL gathered block table changed at {path}")
            if value.shape[0] < table.shape[0]:
                table[value.shape[0] :].zero_()
        for path, destination in self.copies:
            value = metadata
            for key in path:
                value = getattr(value, key) if is_dataclass(value) else value[key]
            if value is None:
                continue
            if value.dtype != destination.dtype:
                raise RuntimeError(f"Tree FULL metadata shape changed at {path}")
            if value.shape == destination.shape:
                if value.data_ptr() != destination.data_ptr():
                    destination.copy_(value)
            elif (
                len(value.shape) == len(destination.shape)
                and len(value.shape) >= 1
                and value.shape[1:] == destination.shape[1:]
                and value.shape[0] < destination.shape[0]
            ):
                # Padded DP rank: live metadata carries fewer active rows than
                # the captured FULL gear; copy active prefix and zero the tail.
                destination[: value.shape[0]].copy_(value)
                destination[value.shape[0] :].zero_()
            else:
                raise RuntimeError(f"Tree FULL metadata shape changed at {path}")


class GraphNodeCommit:
    """Stable descriptors cover all pages a depth-limited accepted chain can touch."""

    def __init__(self, plan, prefixes):
        from vllm_ascend.ops.triton.spec_decode.tree.graph_commit import update_commit_descriptors

        self.plan, self.prefixes = plan, prefixes
        records, direct_records, total, max_rows = [], [], 0, 1
        for original, nodes, table, _, ratio in cp._unique_node_records(plan["node_records"]):
            step_ratio = ratio or 1
            size = original.element_size()
            row_bytes = prod(original.shape[2:]) * size
            if nodes.stride(0) * nodes.element_size() != row_bytes:
                raise RuntimeError("Tree FULL commitment requires contiguous node rows")
            rows = original.shape[1]
            for req in range(plan["n_req"]):
                direct_records.append(
                    (
                        original.data_ptr(),
                        original.stride(1) * size,
                        row_bytes,
                        rows,
                        nodes.data_ptr(),
                        table.data_ptr(),
                        table.shape[1],
                        step_ratio,
                        original.stride(0) * size,
                        req,
                    )
                )
                for page_offset in range(triton.cdiv(plan["max_q"] - 1, rows * step_ratio) + 1):
                    records.append(
                        (
                            original.data_ptr(),
                            original.stride(1) * size,
                            row_bytes,
                            rows,
                            nodes.data_ptr(),
                            table.data_ptr(),
                            table.shape[1],
                            step_ratio,
                            original.stride(0) * size,
                            req,
                            page_offset,
                            total,
                        )
                    )
                    total += rows * row_bytes
            max_rows = max(max_rows, rows)
        (self.base,) = cp._upload_metadata(
            prefixes.device, (records, torch.int64, (len(records), 12)), host_buffers=plan["host_uploads"]
        )
        self.descriptors = torch.empty((len(records), 10), dtype=torch.int64, device=prefixes.device)
        self.enabled = torch.empty(len(records), dtype=torch.bool, device=prefixes.device)
        self.staging = torch.empty(total, dtype=torch.uint8, device=prefixes.device)
        (self.direct_desc,) = cp._upload_metadata(
            prefixes.device, (direct_records, torch.int64, (len(direct_records), 10)), host_buffers=plan["host_uploads"]
        )
        a5_records = []
        qsl_cpu = plan["req_cu"]
        for cache, alloc, table, ratio in plan.get("a5_scratch_records", []):
            step_ratio = ratio or 1
            size = cache.element_size()
            row_bytes = prod(cache.shape[2:]) * size
            rows = cache.shape[1]
            for req in range(plan["n_req"]):
                a5_records.append(
                    (
                        cache.data_ptr(),
                        cache.stride(1) * size,
                        row_bytes,
                        rows,
                        table.data_ptr(),
                        table.shape[1],
                        step_ratio,
                        cache.stride(0) * size,
                        req,
                        alloc.req_pages_cpu[req],
                        alloc.req_lane_offsets_cpu[req],
                        qsl_cpu[req],
                    )
                )
        (self.a5_direct_desc,) = cp._upload_metadata(
            prefixes.device, (a5_records, torch.int64, (len(a5_records), 12)), host_buffers=plan["host_uploads"]
        )
        self.a5_folded_jobs = [
            (
                k_cache,
                s_cache,
                folded_cache,
                table,
                ratio or 1,
                torch.full((plan["n_req"] * plan["max_q"], 2), -1, dtype=torch.int32, device=prefixes.device),
            )
            for k_cache, s_cache, folded_cache, table, ratio in plan.get("a5_folded_records", [])
        ]
        self.max_rows = max_rows
        self.update_descriptors = update_commit_descriptors

    def commit_direct(self, winner, active):
        from vllm_ascend.ops.triton.fold_indexer_cache import fold_indexer_cache_rows
        from vllm_ascend.ops.triton.spec_decode.tree.node_commit import (
            build_accepted_index_slots_kernel,
            commit_node_rows_direct,
            commit_packed_scratch_rows_direct,
        )

        plan = self.plan
        jobs = self.direct_desc.shape[0]
        if jobs:
            commit_node_rows_direct[(jobs,)](
                self.direct_desc,
                plan["ancestors"],
                plan["depths"],
                plan["start"],
                winner,
                active,
                plan["max_q"],
            )
        a5_jobs = self.a5_direct_desc.shape[0]
        if a5_jobs:
            commit_packed_scratch_rows_direct[(a5_jobs,)](
                self.a5_direct_desc,
                plan["ancestors"],
                plan["depths"],
                plan["start"],
                winner,
                active,
                plan["max_q"],
            )
        for k_cache, s_cache, folded_cache, table, ratio, slots_buf in self.a5_folded_jobs:
            build_accepted_index_slots_kernel[(slots_buf.shape[0],)](
                plan["ancestors"],
                plan["depths"],
                plan["start"],
                winner,
                active,
                table,
                slots_buf,
                table.shape[1],
                ROWS=k_cache.shape[1],
                RATIO=ratio,
                MAX_Q=plan["max_q"],
            )
            fold_indexer_cache_rows((k_cache, s_cache), folded_cache, slots_buf)

    def freeze(self, winner, active):
        from vllm_ascend.ops.triton.spec_decode.tree.node_commit import freeze_node_pages

        plan = self.plan
        jobs = self.descriptors.shape[0]
        self.update_descriptors[(jobs,)](self.base, self.prefixes, self.descriptors)
        freeze_node_pages[(jobs,)](
            self.descriptors,
            plan["ancestors"],
            plan["depths"],
            plan["start"],
            plan["req_ids"],
            winner,
            active,
            self.staging,
            self.enabled,
            plan["n"],
            plan["max_q"],
            triton.next_power_of_2(plan["n"]),
        )

    def commit(self):
        from vllm_ascend.ops.triton.spec_decode.tree.node_commit import commit_node_pages

        commit_node_pages[(self.descriptors.shape[0],)](
            self.descriptors,
            self.staging,
            self.enabled,
        )


class TreeTargetGraph:
    """One exact tree shape and prefix-capacity gear, with private storage.

    A5 pre-captures uniform gears with inactive commitment. Other targets
    can capture lazily once real cache-group bindings exist.
    """

    def __init__(self, runner, desc, capacity, layout, *, pool=None, stream=None, stats=None):
        from vllm.config import set_current_vllm_config
        from vllm.config.compilation import CUDAGraphMode
        from vllm.distributed.parallel_state import GraphCaptureContext, get_dp_group, get_pp_group, get_tp_group
        from vllm.forward_context import set_forward_context

        from vllm_ascend.attention.tree_spec import build_tree_ori_sparse_indices
        from vllm_ascend.worker.v2.aclgraph_utils import ModelWithContext
        from vllm_ascend.worker.v2.utils import communicator_switch

        self.runner, self.desc = runner, desc
        self.pool, self.stream = pool, stream
        self.stats = stats if stats is not None else TreeGraphStats()
        self.arch_opt = layout.get("a5_precapture", False) and cp._arch_opt_enabled()
        skip_fields = GraphMetadata._A5_UNUSED_FIELDS if int(layout.get("a5_scratch_base", 0)) > 0 else ()
        tables = ()
        if self.arch_opt:
            # Pure A5 tree attention uses block tables and RoPE views. CPU
            # lengths and boundaries are consumed by the builder, not replay.
            skip_fields = skip_fields | {"seq_lens_cpu", "query_start_loc_cpu"}
            if not runner.use_pp and runner.pcp_manager is None and runner.block_tables.cp_size == 1:
                tables = runner.block_tables.input_block_tables
        self.metadata = GraphMetadata(
            {"attention": runner.model_state.attn_metadata, "tree_indices": layout.get("graph_tree_indices", [])},
            skip_fields=skip_fields,
            input_block_tables=tables,
        )
        # Index outputs share the attention metadata views and are produced
        # inside the target graph; copying their old contents is unnecessary.
        output_pointers = {job["buffer"].data_ptr() for job in self.metadata.value["tree_indices"]}
        self.metadata.copies = [
            (path, tensor) for path, tensor in self.metadata.copies if tensor.data_ptr() not in output_pointers
        ]
        self.topology = GraphMetadata({key: layout[key] for key in ("parents", "depths", "num_nodes", "qsl")})
        # Keep the captured QSL clone alive. The manager keys these
        # graphs by every boundary, so only three inputs can change.
        self.fixed_qsl = layout.get("o4_fixed_qsl", False)
        if self.fixed_qsl:
            self.topology.copies = [(p, t) for p, t in self.topology.copies if p != ("qsl",)]
        self.layout = {**layout, **self.topology.value, "graph_capacity": capacity, "graph_workspaces": {}}
        self.layout.pop("prefix_source", None)
        self.layout.pop("a5_precapture", None)
        self.num_reqs = len(layout["start_cpu"])
        self.width = (
            desc.num_tokens // self.num_reqs
            if self.num_reqs > 0 and desc.num_tokens % self.num_reqs == 0
            else 0
        )
        self.prefixes = torch.empty(self.num_reqs, dtype=torch.int32, device=runner.device)
        self.prefix_staging = PrefixStaging(self.num_reqs, runner.device)
        self._refresh_prefixes(layout)
        self.layout["graph_prefixes"] = self.prefixes
        self.layout["full_graph"] = self
        self.post_graph = None
        self.query_graphs = {}
        self._last_n_real = self.num_reqs
        self.replays = 0
        n = desc.num_tokens
        self._engram_dp_tokens = torch.full([runner.dp_size], n, device="cpu") if self.arch_opt else None
        num_tokens_across_dp = (
            torch.full((runner.dp_size,), n, dtype=torch.int32, device="cpu")
            if getattr(runner, "dp_size", 1) > 1
            else None
        )
        model = ModelWithContext(runner.model)
        inputs = dict(
            input_ids=runner.input_buffers.input_ids[:n],
            positions=runner.input_buffers.positions[:n],
            **runner.model_state.prepare_dummy_inputs(self.num_reqs, n),
        )

        def forward():
            cp._LAYOUT, cp._PLAN = self.layout, None
            self.layout.pop("_ori_commit_bindings", None)
            for arguments in self.metadata.value["tree_indices"]:
                build_tree_ori_sparse_indices(**arguments)
            with (
                set_current_vllm_config(runner.vllm_config),
                set_forward_context(
                    self.metadata.value["attention"],
                    runner.vllm_config,
                    num_tokens=n,
                    cudagraph_runtime_mode=CUDAGraphMode.NONE,
                    num_tokens_across_dp=num_tokens_across_dp,
                    slot_mapping=None,
                    is_padding=runner.input_buffers.is_padding[:n],
                ),
            ):
                self.output = model(**inputs)
            self.plan = cp._PLAN

        # The upstream wrapper now always creates a new stream. Enter its
        # group contexts directly so all tree graphs retain the shared stream
        # required by their shared memory pool.
        capture_context = GraphCaptureContext(stream if stream is not None else torch.npu.Stream(device=runner.device))
        saved_engram_inputs = getattr(runner.model_state, "_engram_inputs", None)
        if saved_engram_inputs is not None:
            runner.model_state._engram_inputs = None
        try:
            with (
                communicator_switch(),
                get_tp_group().graph_capture(capture_context),
                get_pp_group().graph_capture(capture_context),
                get_dp_group().graph_capture(capture_context),
                torch.inference_mode(),
            ):
                forward()
                # Build a fresh Python plan while recording all topology operations.
                self.graph = torch.npu.NPUGraph()
                with torch.npu.graph(self.graph, pool=pool, stream=stream):
                    forward()
        finally:
            if saved_engram_inputs is not None:
                runner.model_state._engram_inputs = saved_engram_inputs
        if self.plan is None or self.plan["node_kv"]:
            raise RuntimeError("Tree FULL target requires finalized shared-node state")
        self.stats.record_capture("target")
        retained = [
            self.prefixes,
            *(tensor for _, tensor in self.metadata.copies),
            *(tensor for _, tensor in self.topology.copies),
        ]
        if self.fixed_qsl:
            retained.append(self.topology.value["qsl"])
        for workspace in self.layout["graph_workspaces"].values():
            retained.extend(tensor for buffers in workspace.buffers._buffers.values() for tensor in buffers)
            retained.extend(tensor for views in workspace.views.values() for tensor in views)
        retained.extend(blocks for _, blocks in self.plan.get("c2_rings", {}).values())
        self.stats.set_workspace_bytes("target", id(self), self.stats.tensor_bytes(retained))
        logger.info("Captured DSV4 tree FULL target tokens=%s capacity=%s", n, capacity)

    def _refresh_prefixes(self, layout):
        source = layout.get("prefix_source")
        cap_reqs = getattr(self, "num_reqs", self.prefixes.shape[0])
        n_real = len(layout["start_cpu"])
        if source is None:
            values = layout["start_cpu"]
            if n_real < cap_reqs:
                values = list(values) + [0] * (cap_reqs - n_real)
            self.prefix_staging.upload(self.prefixes, values)
            return
        counts, rows = source
        if (
            len(rows.shape) != 1
            or rows.shape[0] != n_real
            or n_real > cap_reqs
            or counts.device != self.prefixes.device
            or rows.device != counts.device
        ):
            raise RuntimeError("Invalid FULL tree device prefix source")
        # Main stream after post-update. Keep this address stable through
        # target replay and the corresponding accepted-state graph.
        if n_real == cap_reqs:
            torch.index_select(counts, 0, rows, out=self.prefixes)
        else:
            torch.index_select(counts, 0, rows, out=self.prefixes[:n_real])
            if not self.arch_opt or not cp._arch_opt_enabled() or n_real < self._last_n_real:
                self.prefixes[n_real:].zero_()

    def _stage_target(self, layout):
        cap_reqs = getattr(self, "num_reqs", self.prefixes.shape[0])
        n_real = len(layout["start_cpu"])
        if getattr(self, "arch_opt", False) and cp._arch_opt_enabled() and 0 < n_real <= cap_reqs:
            # QSL is fixed by lookup_a5. Only newly inactive rows can
            # contain stale topology from an earlier replay of this gear.
            topology = self.topology.value
            if _A5_TREE_REPLAY_FASTPATH and n_real == cap_reqs and cap_reqs == 1:
                topology["parents"].copy_(layout["parents"])
                topology["depths"].copy_(layout["depths"])
                topology["num_nodes"].copy_(layout["num_nodes"])
            else:
                for key in ("parents", "depths", "num_nodes"):
                    destination = topology[key]
                    if n_real == cap_reqs:
                        destination.copy_(layout[key])
                    else:
                        destination[:n_real].copy_(layout[key])
                    if n_real < self._last_n_real:
                        destination[n_real : self._last_n_real].zero_()
        elif n_real == cap_reqs:
            self.topology.update({key: layout[key] for key in self.topology.value})
        elif 0 < n_real < cap_reqs:
            topo = self.topology.value
            topo["parents"][:n_real].copy_(layout["parents"])
            topo["parents"][n_real:].zero_()
            topo["depths"][:n_real].copy_(layout["depths"])
            topo["depths"][n_real:].zero_()
            topo["num_nodes"][:n_real].copy_(layout["num_nodes"])
            topo["num_nodes"][n_real:].zero_()
        else:
            raise RuntimeError(f"Tree FULL request count {n_real} exceeds captured gear {cap_reqs}")
        self._last_n_real = n_real
        self.metadata.update(
            {"attention": self.runner.model_state.attn_metadata, "tree_indices": layout.get("graph_tree_indices", [])}
        )
        if "prefix_source" not in layout:
            self._refresh_prefixes(layout)

    def replay(self, layout):
        from vllm.config import set_current_vllm_config
        from vllm.forward_context import set_forward_context

        # Snapshot live counts on the replay stream before either staging
        # path. The captured plan expands this buffer into per-node start.
        if "prefix_source" in layout:
            self._refresh_prefixes(layout)

        # Slotless Engram reads the live batch, not the graph's private
        # copies. Let its producer stream wait only for the live inputs.
        early = (
            self.fixed_qsl and self.replays > 0
            and getattr(self.runner.model_state, "_engram_inputs", None) is not None
        )
        if not early:
            self._stage_target(layout)
        prepare_engram = getattr(self.runner.model_state, "prepare_engram", None)
        if prepare_engram is not None and getattr(self.runner.model_state, "_engram_inputs", None) is not None:
            n = self.desc.num_tokens
            with (
                set_current_vllm_config(self.runner.vllm_config),
                set_forward_context(
                    self.runner.model_state.attn_metadata,
                    self.runner.vllm_config,
                    num_tokens=n,
                    cudagraph_runtime_mode=self.desc.cg_mode,
                    num_tokens_across_dp=(
                        self._engram_dp_tokens
                        if getattr(self, "_engram_dp_tokens", None) is not None and cp._arch_opt_enabled()
                        else torch.full([self.runner.dp_size], n)
                    ),
                    batch_descriptor=None,
                    slot_mapping=None,
                ),
            ):
                prepare_engram()
        if early:
            self._stage_target(layout)
        from vllm_ascend.ascend_forward_context import apply_a5_idle_dp_mc2_mask, apply_a5_idle_dp_zero_attn
        _is_dummy = bool(getattr(self.runner, "_a5_dp_dummy_step", False))
        _mc2_active_tokens = None
        if not _is_dummy and _A5_MC2_PARTIAL_TARGET:
            _n_real = len(layout["start_cpu"])
            _qsl_cpu = layout.get("qsl_cpu")
            if (
                bool(layout.get("hidden_slice_ok", False))
                and self.width > 0
                and 0 < _n_real <= self.num_reqs
                and self.desc.num_tokens == self.num_reqs * self.width
                and _qsl_cpu is not None
                and len(_qsl_cpu) >= _n_real + 1
                and _qsl_cpu[0] == 0
                and _qsl_cpu[_n_real] == _n_real * self.width
                and all(_qsl_cpu[i + 1] - _qsl_cpu[i] == self.width for i in range(_n_real))
            ):
                _mc2_active_tokens = _n_real * self.width
        apply_a5_idle_dp_mc2_mask(self.desc.num_tokens, _is_dummy, active_tokens=_mc2_active_tokens)
        apply_a5_idle_dp_zero_attn(_is_dummy)
        cp._LAYOUT, cp._PLAN = self.layout, self.plan
        self.plan["committed"] = False
        self.graph.replay()
        self.replays += 1
        self.stats.record_replay("target")
        return self.output

    def commit(self, idx_mapping, acceptance: TreeAcceptance):
        if self.plan["committed"]:
            raise RuntimeError("Tree FULL state committed twice")
        self.stats.record_lookup("post", self.post_graph is not None)
        if self.post_graph is None:
            self.post_graph = TreePostGraph(self)
        self.post_graph.replay(idx_mapping, acceptance)
        self.plan["committed"] = True

    def precapture_queries(self):
        """Bind exactly the target outputs that GPUModelRunner passes to propose."""
        from vllm.v1.worker.gpu.spec_decode.utils import get_drafter_hidden_states

        hidden, aux = self.output if isinstance(self.output, tuple) else (self.output, ())
        tensors = [get_drafter_hidden_states(self.runner.model, hidden), *(aux or ())]
        positions = self.runner.input_buffers.positions[: self.desc.num_tokens]
        key = tuple(cp._key(tensor) for tensor in [*tensors, positions])
        compactor = self.post_graph.compactor
        # compact_tree_query_along_path only reads path and active. Both
        # are disabled during capture, and refreshed in order by post replay.
        acceptance = TreeAcceptance.from_path(
            compactor._path[: self.num_reqs],
            torch.zeros(self.num_reqs, device=self.runner.device, dtype=torch.int32),
        )
        acceptance.active = compactor._active[: self.num_reqs]
        self.query_graphs[key] = TreeQueryGraph(
            tensors,
            self.layout["qsl"],
            acceptance,
            positions,
            pool=self.pool,
            stream=self.stream,
            stats=self.stats,
            staged=True,
        )

    def compact_queries(self, tensors, qsl, acceptance, positions):
        if self.arch_opt and cp._arch_opt_enabled():
            # The sampler publishes the same object to commit and propose.
            # Only active rows write, so one capacity graph covers all DP tails.
            key = tuple(cp._key(tensor) for tensor in [*tensors, positions])
            graph = self.query_graphs.get(key)
            hit = graph is not None and self.plan["committed"] and self.post_graph.staged_acceptance is acceptance
            self.stats.record_lookup("query", hit)
            if hit:
                graph.replay(qsl, acceptance)
            else:
                # A different output binding must never trigger live capture.
                from vllm_ascend.worker.v2.spec_decode.tree.kv_layout import compact_tree_query_along_path

                compact_tree_query_along_path(tensors, qsl, acceptance, positions)
            return
        key = (
            tuple(cp._key(tensor) for tensor in [*tensors, positions]),
            tuple(acceptance.path_node_ids.shape),
            tuple(qsl.shape),
        )
        graph = self.query_graphs.get(key)
        self.stats.record_lookup("query", graph is not None)
        if graph is None:
            graph = TreeQueryGraph(
                tensors, qsl, acceptance, positions, pool=self.pool, stream=self.stream, stats=self.stats
            )
            self.query_graphs[key] = graph
        graph.replay(qsl, acceptance)


class TreeQueryGraph:
    """Accepted hidden/aux rows and logical positions for the next draft."""

    def __init__(self, tensors, qsl, acceptance, positions, *, pool=None, stream=None, stats=None, staged=False):
        from vllm_ascend.worker.v2.spec_decode.tree import kv_layout

        self.staged = staged
        self.qsl = qsl if staged else qsl.clone()
        self.acceptance = (
            acceptance
            if staged
            else TreeAcceptance.from_path(
                torch.full_like(acceptance.path_node_ids, -1), torch.zeros_like(acceptance.num_sampled)
            )
        )
        self.stats = stats if stats is not None else TreeGraphStats()
        self.replays = 0

        self.compact_workspace = None
        if kv_layout._W3_COMPACT_ENABLED and qsl.device.type == "npu":
            from vllm_ascend.ops.triton.spec_decode.tree.fused_compact_query import CompactQueryWorkspace

            num_reqs, spec_len = self.acceptance.path_node_ids.shape
            if 0 < num_reqs <= 32 and 1 <= spec_len <= 15:
                self.compact_workspace = CompactQueryWorkspace.allocate(num_reqs, spec_len + 1, qsl.device)

        def run():
            kv_layout.compact_tree_query_along_path(
                tensors, self.qsl, self.acceptance, positions, compact_workspace=self.compact_workspace
            )

        # Disabled request rows make warmup/capture non-mutating.
        with torch.inference_mode():
            run()
            self.graph = torch.npu.NPUGraph()
            with torch.npu.graph(self.graph, pool=pool, stream=stream):
                run()
        if staged:
            # Growing the module's constant caches for a larger gear replaces
            # their entries. Keep the addresses recorded by this graph alive.
            self._constants = tuple(
                cache[qsl.device]
                for cache in (kv_layout._root_col, kv_layout._valid_root_col, kv_layout._dst_off_arange)
                if qsl.device in cache
            )
        self.stats.record_capture("query")
        retained = [self.acceptance.num_sampled, self.acceptance.num_accepted, self.acceptance.endpoint_node]
        if self.compact_workspace is not None:
            retained.extend((self.compact_workspace.src, self.compact_workspace.dst))
        if not staged:
            retained.extend((self.qsl, self.acceptance.path_node_ids, self.acceptance.active))
        self.stats.set_workspace_bytes("query", id(self), self.stats.tensor_bytes(retained))

    def replay(self, qsl, acceptance):
        if not self.staged:
            self.qsl.copy_(qsl)
            for field in fields(TreeAcceptance):
                getattr(self.acceptance, field.name).copy_(getattr(acceptance, field.name))
        self.graph.replay()
        self.replays += 1
        self.stats.record_replay("query")


class TreePostGraph:
    """Freeze node state, relocate original KV, and commit the accepted chain."""

    def __init__(self, target):
        self.target = target
        runner, plan = target.runner, target.plan
        # Each target gear retains its own gather scratch and input addresses.
        # Other gears and intervening eager batches cannot replace these views.
        self.compactor = TreeKvCompact(runner, bind_groups=bind_original_kv)
        self.num_reqs = plan["n_req"]
        self.endpoint = torch.zeros(self.num_reqs, dtype=torch.long, device=runner.device)
        self.nodes = GraphNodeCommit(plan, target.prefixes)
        self.replays = 0
        self._last_n_real = 0
        self.staged_acceptance = None
        # Warmup/capture must not relocate real KV twice. Empty paths are a
        # device no-op, while recording precisely the same operations.
        self.compactor._idx[: self.num_reqs].zero_()
        self.compactor._path[: self.num_reqs].fill_(-1)
        with torch.inference_mode():
            self._run()
            self.graph = torch.npu.NPUGraph()
            with torch.npu.graph(self.graph, pool=target.pool, stream=target.stream):
                self._run()
        target.stats.record_capture("post")
        retained = [
            self.endpoint,
            self.compactor._idx,
            self.compactor._path,
            self.compactor._active,
            self.nodes.base,
            self.nodes.descriptors,
            self.nodes.enabled,
            self.nodes.direct_desc,
            self.nodes.a5_direct_desc,
            self.nodes.staging,
            *(slots_buf for *_, slots_buf in self.nodes.a5_folded_jobs),
        ]
        if target.arch_opt:
            retained.append(self.compactor._depth)
        retained.extend(self.compactor._binding_scratch.values())
        target.stats.set_workspace_bytes("post", id(self), target.stats.tensor_bytes(retained))
        logger.info("Captured DSV4 tree FULL accepted-state requests=%s", self.num_reqs)

    def _run(self):
        n, compactor = self.num_reqs, self.compactor
        winner = self.target.layout["qsl"][:n].long() + self.endpoint
        compactor._groups = compactor.bind_groups(compactor, n)
        if compactor._groups:
            self.nodes.freeze(winner, compactor._active[:n])
            compactor._compact(n)
            self.nodes.commit()
        else:
            self.nodes.commit_direct(winner, compactor._active[:n])
        c2_prepared = cp.prepare_c2_ring_commits(self.target.plan, compactor._path[:n], compactor._active[:n])
        cp.commit_c2_rings(c2_prepared)

    def replay(self, idx_mapping, acceptance):
        n = self.num_reqs
        n_real = acceptance.path_node_ids.shape[0]
        if n_real > n:
            raise RuntimeError(f"TreePostGraph replay reqs {n_real} > captured {n}")
        optimized = self.target.arch_opt and cp._arch_opt_enabled()
        # Direct A5 scratch commitment uses batch-order tables, not state IDs.
        needs_idx = not optimized or bool(self.compactor._groups)
        if needs_idx:
            self.compactor._idx[:n_real].copy_(idx_mapping[:n_real])
        self.compactor._path[:n_real].copy_(acceptance.path_node_ids)
        self.compactor._active[:n_real].copy_(acceptance.active)
        self.endpoint[:n_real].copy_(acceptance.endpoint_node)
        # All four buffers start disabled and the captured kernels only read
        # them. Growing fills every new row, shrinking invalidates the delta.
        end = self._last_n_real if optimized else n
        if n_real < end:
            if needs_idx:
                self.compactor._idx[n_real:end].zero_()
            self.compactor._path[n_real:end].fill_(-1)
            self.compactor._active[n_real:end].fill_(False)
            self.endpoint[n_real:end].zero_()
        self._last_n_real = n_real
        self.staged_acceptance = acceptance if optimized else None
        self.graph.replay()
        self.replays += 1
        self.target.stats.record_replay("post")


class TreeFullGraphManager:
    """Tree-only lazy FULL gears; regular model graph dispatch is unchanged."""

    def __init__(self, runner):
        self.runner = runner
        self.graphs = {}
        self.a5_width = None
        self.stats = TreeGraphStats()
        # Serialized tree phases/gears reuse temporary allocations. Persistent
        # metadata, outputs and plans remain owned by each graph. Separate pools
        # otherwise strand scratch memory needed by the next eager prefill.
        self.pool = torch.npu.graph_pool_handle()
        self.stream = torch.npu.Stream(device=runner.device)

    def precapture_a5(
        self,
        model_state,
        input_buffers,
        block_tables,
        attn_groups,
        kv_cache_config,
        full_descs,
        *,
        pcp_manager=None,
    ):
        """Lockstep-capture A5 DSV4.1 tree target FULL graphs across all DP ranks."""
        from vllm.config.compilation import CUDAGraphMode
        from vllm.v1.worker.gpu import cudagraph_utils

        from vllm_ascend.worker.v2.spec_decode.tree.speculator import AscendTreeSpeculator

        runner = self.runner
        speculator = getattr(runner, "speculator", None)
        if not (isinstance(speculator, AscendTreeSpeculator) and speculator.packed_dsv4_verify()):
            return
        if not any(
            getattr(b, "_uses_a5_packed_cache", False)
            for groups in attn_groups
            for g in groups
            for b in getattr(g, "metadata_builders", ())
        ):
            return
        torch.npu.synchronize()
        scratch_base = int(getattr(kv_cache_config, "num_blocks", 0))
        if scratch_base <= 0:
            return
        width = int(speculator.tree_shape.target_query_len)
        max_depth = int(speculator.num_speculative_steps)
        pwidth = int(runner.req_states.tree_parents.shape[1])
        max_len = int(runner.model_config.max_model_len)
        capacities = [512]
        if max_len > 512:
            capacities.append(1024)
        if max_len > 1024:
            capacities.append(_a5_tree_capacity(max_len, max_len))

        target_descs = [
            d
            for d in full_descs
            if d.cg_mode == CUDAGraphMode.FULL
            and d.num_reqs is not None
            and d.num_reqs > 0
            and d.num_tokens == d.num_reqs * width
            and d.num_active_loras == 0
            and d.num_ubatches == 1
        ]
        if not target_descs:
            return

        metadata = getattr(model_state, "device_metadata", None)
        saved_layout, saved_plan = cp._LAYOUT, cp._PLAN
        captured = 0
        try:
            for desc in target_descs:
                n_req = desc.num_reqs
                n = desc.num_tokens
                parents = torch.zeros((n_req, pwidth), dtype=torch.int32, device=runner.device)
                depths = torch.ones((n_req, pwidth), dtype=torch.int32, device=runner.device)
                num_nodes = torch.full((n_req,), pwidth, dtype=torch.int32, device=runner.device)
                qsl_cpu = [i * width for i in range(n_req + 1)]
                qsl = torch.tensor(qsl_cpu, dtype=torch.int32, device=runner.device)
                for cap in capacities:
                    key = ("a5_precaptured", n_req, n, cap)
                    if key in self.graphs:
                        continue
                    dummy_start = 0 if cap <= 512 else 64
                    dummy_layout = {
                        "parents": parents,
                        "depths": depths,
                        "num_nodes": num_nodes,
                        "qsl": qsl,
                        "plan": None,
                        "qsl_cpu": qsl_cpu,
                        "start_cpu": [dummy_start] * n_req,
                        "max_depth": max_depth,
                        "host_tables": {},
                        "hidden_slice_ok": True,
                        "a5_scratch_base": scratch_base,
                        "a5_precapture": True,
                        "o4_fixed_qsl": True,
                        "o6_private_safe": False,
                    }
                    cp._LAYOUT, cp._PLAN = dummy_layout, None
                    attn_state = cudagraph_utils.prepare_inputs_to_capture(
                        n_req,
                        n,
                        model_state,
                        input_buffers,
                        block_tables,
                        attn_groups,
                        kv_cache_config,
                        full_cudagraph=True,
                        max_query_len=width,
                        pcp_manager=pcp_manager,
                    )
                    model_state.attn_metadata = attn_state.attn_metadata
                    input_buffers.is_padding.fill_(True)
                    target = TreeTargetGraph(
                        runner, desc, cap, dummy_layout, pool=self.pool, stream=self.stream, stats=self.stats
                    )
                    if target.arch_opt:
                        # All ranks enter in the same descriptor/capacity order.
                        # Keep the target layout bound through post capture.
                        target.post_graph = TreePostGraph(target)
                        if not runner.use_pp and pcp_manager is None:
                            target.precapture_queries()
                    target.plan["committed"] = True
                    self.graphs[key] = target
                    captured += 1
                    cp._LAYOUT = cp._PLAN = None
                    if metadata is not None:
                        metadata.finish()
        finally:
            cp._LAYOUT, cp._PLAN = saved_layout, saved_plan
            if metadata is not None:
                metadata.finish()
            torch.npu.synchronize()
        self.a5_width = width
        if captured and cp._arch_opt_enabled():
            logger.info(
                "A5 FULL gathered tables=%d mutable paths=%s graph stats=%s",
                len(target.metadata.bound_tables),
                [path for path, _ in target.metadata.copies],
                self.stats.snapshot(),
            )
        logger.info(
            "Pre-captured %d A5 DSV4 tree FULL target graphs (reqs=%s, capacities=%s)",
            captured,
            [d.num_reqs for d in target_descs],
            capacities,
        )

    def _run_eager_fallback(self, desc, layout):
        from vllm.config import set_current_vllm_config
        from vllm.config.compilation import CUDAGraphMode
        from vllm.forward_context import set_forward_context

        from vllm_ascend.worker.v2.aclgraph_utils import ModelWithContext

        runner = self.runner
        n = desc.num_tokens
        num_tokens_across_dp = (
            torch.full((runner.dp_size,), n, dtype=torch.int32, device="cpu")
            if getattr(runner, "dp_size", 1) > 1
            else None
        )
        model = ModelWithContext(runner.model)
        inputs = dict(
            input_ids=runner.input_buffers.input_ids[:n],
            positions=runner.input_buffers.positions[:n],
            **runner.model_state.prepare_dummy_inputs(len(layout["start_cpu"]), n),
        )
        with (
            set_current_vllm_config(runner.vllm_config),
            set_forward_context(
                runner.model_state.attn_metadata,
                runner.vllm_config,
                num_tokens=n,
                cudagraph_runtime_mode=CUDAGraphMode.NONE,
                num_tokens_across_dp=num_tokens_across_dp,
                slot_mapping=None,
                is_padding=runner.input_buffers.is_padding[:n],
            ),
        ):
            return model(**inputs)

    def lookup_a5(self, desc, qsl_cpu, raw_cap):
        """Select only an exact uniform gear, allowing a padded DP suffix."""
        if not desc.num_reqs or not 0 < len(qsl_cpu) - 1 <= desc.num_reqs:
            return None
        width, remainder = divmod(desc.num_tokens, desc.num_reqs)
        if remainder or width <= 0 or any(offset != i * width for i, offset in enumerate(qsl_cpu)):
            return None
        capacity = _a5_tree_capacity(raw_cap, self.runner.model_config.max_model_len)
        return self.graphs.get(("a5_precaptured", desc.num_reqs, desc.num_tokens, capacity))

    def run(self, desc):
        layout = cp._LAYOUT
        # Input preparation already checked every boundary for a borrowed
        # layout. Do not re-walk the batch on the dispatch hot path.
        target = layout.get("precaptured_target")
        if target is not None and target.desc == desc:
            self.stats.record_lookup("target", True)
            return target.replay(layout)
        raw_cap = max(layout["start_cpu"]) + layout["max_depth"] + 1
        is_a5 = int(layout.get("a5_scratch_base", 0)) > 0
        if is_a5:
            capacity = _a5_tree_capacity(raw_cap, self.runner.model_config.max_model_len)
            qsl_cpu = layout["qsl_cpu"]
            target = self.lookup_a5(desc, qsl_cpu, raw_cap)
            if target is not None:
                self.stats.record_lookup("target", True)
                return target.replay(layout)
            if getattr(self.runner, "dp_size", 1) > 1 or (self.a5_width and cp._arch_opt_enabled()):
                self.stats.record_lookup("target", False)
                if self.a5_width and cp._arch_opt_enabled() and "prefix_source" in layout:
                    # Preserve rejection-corrected counts on a truncated
                    # single-rank gear, which used to capture lazily.
                    counts, rows = layout["prefix_source"]
                    layout["graph_prefixes"] = counts.index_select(0, rows)
                logger.warning_once(
                    "[tree_full_graph] A5 miss for desc=%r qsl=%s cap=%s; falling back to 1-pass eager",
                    desc,
                    qsl_cpu,
                    capacity,
                )
                return self._run_eager_fallback(desc, layout)
        else:
            capacity = triton.next_power_of_2(raw_cap)
        # Exact boundaries cover short final trees without reusing a graph
        # whose Python loop bounds or request layout differ.
        from vllm_ascend import envs

        # Keep requested flags distinct even when this gear falls back.
        flags = (
            envs.VLLM_ASCEND_TREE_O1_PRIVATE,
            envs.VLLM_ASCEND_TREE_O2_SWA,
            envs.VLLM_ASCEND_TREE_O1_LONG,
            envs.VLLM_ASCEND_TREE_O1_LONG_64K,
            envs.VLLM_ASCEND_TREE_O3_OPT,
            envs.VLLM_ASCEND_TREE_O4_BARRIER,
            envs.VLLM_ASCEND_TREE_O6_ASYNC_PREFIX,
            envs.VLLM_ASCEND_TREE_O1_SHORT,
        )
        # None denotes host staging. False is a device gather with B4 fallback.
        safe = layout["o6_private_safe"] if "prefix_source" in layout else None
        o1 = flags[0] and safe is not False
        if o1:
            from vllm_ascend.ops.triton.spec_decode.tree.o1_private import o1_capacity

            o1 = o1_capacity(capacity, safe)
        key = (
            desc, tuple(layout["qsl_cpu"]), capacity, o1, o1 and flags[1],
            flags, layout.get("o4_fixed_qsl", False), safe,
        )
        target = self.graphs.get(key)
        self.stats.record_lookup("target", target is not None)
        if target is None:
            if getattr(self.runner, "dp_size", 1) > 1:
                logger.warning_once(
                    "[tree_full_graph] DP>1 lazy capture disabled for desc=%r; falling back to 1-pass eager",
                    desc,
                )
                return self._run_eager_fallback(desc, layout)
            target = TreeTargetGraph(
                self.runner, desc, capacity, layout, pool=self.pool, stream=self.stream, stats=self.stats
            )
            self.graphs[key] = target
            if envs.VLLM_ASCEND_TREE_TELEMETRY:
                rank = getattr(self.runner, "rank", None)
                msg = (
                    f"[tree_full_graph] captured target key=(capacity={capacity}, o1={o1}, "
                    f"o2={key[4]}, n={desc.num_tokens}, qsl={key[1]}, rank={rank}, desc={desc!r}, "
                    f"flags(o1,o2,long,long64k,o3,o4,o6,o1_short)={flags}, fixed_qsl={key[6]}, o6_safe={safe})"
                )
                logger.info("%s", msg)
        return target.replay(layout)
