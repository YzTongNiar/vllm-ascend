"""Native tree verification plans and accepted-node commitment.

Persistent history stays shared during verification. Node rows remain private
until the accepted branch is frozen and committed on device.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from math import prod
from types import SimpleNamespace

import torch

from vllm_ascend.ops.triton.spec_decode.tree.node_pool import build_ancestors
from vllm_ascend.worker.v2.spec_decode.tree.acceptance import TreeAcceptance

_LAYOUT: dict | None = None
_PLAN: dict | None = None
_KV_STACK: list[list[torch.Tensor]] = []


def _arch_opt_enabled() -> bool:
    """A5 tree staging experiment, read at use time for AB/BA runs."""
    return os.environ.get("VLLM_ASCEND_TREE_A5_ARCH", "1") == "1"


class TreeHostMetadata:
    """CPU-only block IDs supplied by the scheduler, owned by the tree runner.

    This observes request updates without changing framework block allocation,
    staged device writes or synchronization. New requests replace old slot data.
    """

    def __init__(self):
        self.blocks: dict[str, list[list[int]]] = {}

    def add_requests(self, requests):
        for request in requests:
            self.blocks[request.req_id] = [list(ids) for ids in request.block_ids]

    def update_requests(self, requests, live_req_ids):
        self.blocks = {key: value for key, value in self.blocks.items() if key in live_req_ids}
        for req_id, groups in zip(requests.req_ids, requests.new_block_ids):
            if groups is not None:
                for saved, new in zip(self.blocks[req_id], groups):
                    saved.extend(new)

    def snapshot(self, req_ids, block_tables, cache_config):
        result = {}
        for group_id, group in enumerate(cache_config.kv_cache_groups):
            width = block_tables.block_tables[group_id].gpu.shape[1]
            expansion = block_tables.blocks_per_kv_block[group_id]
            rows, lengths = [], []
            for req_id in req_ids:
                ids = [
                    block * expansion + offset for block in self.blocks[req_id][group_id] for offset in range(expansion)
                ]
                if len(ids) > width:
                    raise RuntimeError("Tree CPU block-table mirror exceeds device row capacity")
                lengths.append(len(ids))
                rows.append(ids + [0] * (width - len(ids)))
            for layer_name in group.layer_names:
                result[layer_name] = rows, lengths
        return result


class _LayerBuffers:
    """Module-owned node storage reused between serialized verification rounds.

    Every acquire has distinct storage. Reset only after attention and accepted
    node commitment have been enqueued on the same stream. Plan inputs and
    cached TopK must never use this pool.
    """

    def __init__(self) -> None:
        self._buffers: dict[tuple, list[torch.Tensor]] = {}
        self._used: dict[tuple, int] = {}

    def acquire(
        self,
        kind: str,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device | str,
    ) -> torch.Tensor:
        key = (kind, torch.device(device), dtype, tuple(shape[1:]))
        buffers = self._buffers.setdefault(key, [])
        index = self._used.get(key, 0)
        self._used[key] = index + 1
        if index == len(buffers):
            buffers.append(torch.empty(shape, dtype=dtype, device=device))
        elif buffers[index].shape[0] < shape[0]:
            buffers[index] = torch.empty(shape, dtype=dtype, device=device)
        return buffers[index][: shape[0]]

    def reset(self) -> None:
        self._used.clear()


def _upload_metadata(
    device: torch.device,
    *fields: tuple[list, torch.dtype, tuple[int, ...]],
    host_buffers: list[torch.Tensor],
) -> tuple[torch.Tensor, ...]:
    """Upload immutable plan metadata once, independently of layer scratch.

    Typed views retain each field's dtype and alignment. The NumPy views
    reference CPU storage only; no device values are read on host.
    """
    offsets, nbytes = [], 0
    for _, dtype, shape in fields:
        size = dtype.itemsize
        begin = (nbytes + size - 1) // size * size
        nbytes = begin + prod(shape) * size
        offsets.append((begin, nbytes))
    host = torch.empty(nbytes, dtype=torch.uint8, device="cpu", pin_memory=torch.device(device).type == "npu")
    target = torch.empty(nbytes, dtype=torch.uint8, device=device)
    result = []
    for (values, dtype, shape), (begin, end) in zip(fields, offsets):
        if end > begin:
            host[begin:end].view(dtype).view(shape).numpy()[...] = values
        result.append(target[begin:end].view(dtype).view(shape))
    # H2D: the runner retains this immutable pinned source with the round until
    # the next metadata boundary has completed. Layer scratch never owns it.
    host_buffers.append(host)
    target.copy_(host, non_blocking=True)
    return tuple(result)


def _key(tensor):
    return (tensor.data_ptr(), tuple(tensor.shape), tuple(tensor.stride()), tensor.dtype)


def _commit_key(tensor, ratio):
    # Offset and strides are in elements of the keyed dtype. data_ptr() on
    # the view already includes the byte offset when building page descriptors.
    return (
        tensor.untyped_storage().data_ptr(),
        tensor.storage_offset(),
        tuple(tensor.shape),
        tuple(tensor.stride()),
        tensor.dtype,
        ratio,
    )


def set_tree_chain_layout(
    parents,
    num_nodes,
    depths,
    query_start_loc,
    *,
    query_start_loc_cpu,
    start_pos_cpu,
    max_depth,
    host_tables,
    hidden_slice_ok=False,
    full_graph=None,
) -> dict:
    global _LAYOUT, _PLAN
    if _PLAN is not None and not _PLAN.get("committed", False):
        raise RuntimeError("Previous tree verification was not committed")
    # Only a confirmed pre-capture hit can borrow the current batch. Replay
    # stages it into gear-owned storage before proposal can recycle inputs.
    # Eager, mixed and missing gears still need a round-owned snapshot.
    borrow = full_graph is not None and _arch_opt_enabled()
    _LAYOUT = dict(
        parents=parents if borrow else parents.clone(),
        num_nodes=num_nodes if borrow else num_nodes.clone(),
        depths=depths if borrow else depths.clone(),
        qsl=query_start_loc if borrow else query_start_loc.clone(),
        plan=None,
        qsl_cpu=[int(value) for value in query_start_loc_cpu],
        start_cpu=[int(value) for value in start_pos_cpu],
        max_depth=int(max_depth),
        host_tables=host_tables,
        hidden_slice_ok=bool(hidden_slice_ok),
    )
    if borrow:
        _LAYOUT["precaptured_target"] = full_graph
    _PLAN = None
    return _LAYOUT


def clear_tree_chain_layout() -> None:
    global _LAYOUT, _PLAN
    if _PLAN is not None and not _PLAN.get("committed", False):
        raise RuntimeError("Cannot discard uncommitted tree state")
    _LAYOUT = None
    _PLAN = None


def chain_layout_active() -> bool:
    return _LAYOUT is not None


@contextmanager
def linear_prefill_scope():
    """Run ordinary prefill kernels without exposing the decode node plan."""
    global _LAYOUT, _PLAN
    layout, plan = _LAYOUT, _PLAN
    if _KV_STACK:
        raise RuntimeError("Cannot enter prefill inside a tree compressor scope")
    _LAYOUT = _PLAN = None
    try:
        yield
    finally:
        _LAYOUT, _PLAN = layout, plan


@contextmanager
def chain_kv_scope(caches):
    _KV_STACK.append([cache for cache in caches if cache is not None])
    try:
        yield
    finally:
        _KV_STACK.pop()


def _build_plan(num_tokens: int, device) -> dict | None:
    """Build a fixed-capacity device plan; host inputs were already CPU metadata."""
    global _PLAN
    if _PLAN is not None:
        return _PLAN
    if _LAYOUT is None:
        return None
    layout = _LAYOUT
    qsl, prefixes = layout["qsl_cpu"], layout["start_cpu"]
    n_req, depth_limit = len(prefixes), layout["max_depth"]
    if (
        n_req == 0
        or depth_limit <= 0
        or len(qsl) != n_req + 1
        or qsl[0] != 0
        or qsl[-1] > num_tokens
        or any(end <= begin for begin, end in zip(qsl, qsl[1:]))
        or min(prefixes) < 0
    ):
        raise RuntimeError("Invalid host tree query boundaries/capacity")
    req_index = [req for req in range(n_req) for _ in range(qsl[req], qsl[req + 1])]
    # record_nodes needs host prefixes even when graph inputs stay on device.
    device_only = "graph_prefixes" in layout and "o6_private_safe" in layout
    prefix_of = [prefixes[req] for req in req_index]
    n = len(req_index)
    host_buffers = []
    prefix_fields = () if device_only else ((prefixes, torch.int32, (n_req,)),)
    req_ids, host_qsl, *host_start = _upload_metadata(
        device,
        (req_index, torch.long, (n,)),
        (qsl, torch.int32, (n_req + 1,)),
        *prefix_fields,
        host_buffers=host_buffers,
    )
    tokens = torch.arange(n, dtype=torch.long, device=device)
    ancestor_ids, _, depths, hidden_ids, _ = build_ancestors(
        layout["parents"],
        layout["depths"],
        layout["num_nodes"],
        req_ids,
        host_qsl,
        depth_limit,
    )
    lens = (depths + 1).to(torch.int32)
    # FULL tree graphs read the current device prefixes on every replay.
    prefix_lens = layout["graph_prefixes"] if "graph_prefixes" in layout else host_start[0]
    start = prefix_lens.index_select(0, req_ids)
    _PLAN = {
        "n": n,
        "n_req": n_req,
        "hidden_slice_ok": bool(layout.get("hidden_slice_ok", False)),
        "req_cu": qsl,
        "prefixes": prefix_of,
        "req_ids": req_ids,
        "prefix_lens": prefix_lens,
        "query_start_loc": host_qsl,
        "depths": depths,
        "num_nodes": layout["num_nodes"],
        "ancestors": ancestor_ids,
        "hidden_ids": hidden_ids,
        "max_q": depth_limit + 1,
        "max_kv": layout.get("graph_capacity", max(prefixes) + depth_limit + 1),
        "query_cu": torch.arange(n + 1, dtype=torch.int32, device=device),
        "start": start,
        "seqused": start + lens,
        "token_index": tokens,
        "host_uploads": host_buffers,
        "cache_views": {},
        "index_topk": {},
        "query_metadata": {},
        "node_kv": {},
        "node_records": [],
        "a5_scratch_records": [],
        "a5_folded_records": [],
        "c2_rings": {},
        "committed": False,
    }
    if device_only:
        _PLAN["o6_private_safe"] = layout["o6_private_safe"]
    layout["plan"] = _PLAN
    return _PLAN


def _new_cache_views(buffers: _LayerBuffers, caches, num_pages):
    """Preserve aliases such as packed FP8 key/scale/full-cache views."""
    groups, result = [], [None] * len(caches)
    order = sorted(range(len(caches)), key=lambda i: caches[i].data_ptr())
    for i in order:
        cache = caches[i]
        if cache.ndim < 2 or any(stride < 0 for stride in cache.stride()):
            raise RuntimeError("Unsupported cache tensor strides")
        size = cache.element_size()
        step = int(cache.stride(0)) * size
        span = size + sum((int(n) - 1) * int(s) * size for n, s in zip(cache.shape[1:], cache.stride()[1:]))
        if step <= 0 or span > step:
            raise RuntimeError("Overlapping/invalid physical cache pages")
        storage = cache.untyped_storage().data_ptr()
        group = next(
            (
                g
                for g in groups
                if g["storage"] == storage
                and g["step"] == step
                and cache.data_ptr() - g["base"] >= 0
                and cache.data_ptr() - g["base"] + span <= step
            ),
            None,
        )
        if group is None:
            group = {
                "storage": storage,
                "step": step,
                "base": cache.data_ptr(),
                "bytes": buffers.acquire("cache", (num_pages * step,), torch.uint8, cache.device),
            }
            # Clear the full active workspace, including null page and padding.
            group["bytes"].zero_()
            groups.append(group)
        offset = cache.data_ptr() - group["base"]
        if offset % size:
            raise RuntimeError("Misaligned packed-cache view")
        result[i] = torch.empty(0, dtype=cache.dtype, device=cache.device).set_(
            group["bytes"].untyped_storage(),
            offset // size,
            (num_pages, *cache.shape[1:]),
            tuple(cache.stride()),
        )
    return result


def tree_cache_view(cache):
    """Resolve the cache matching temporary compressor slot IDs/block tables."""
    if cache is None or _LAYOUT is None:
        return cache
    if _PLAN is None or _key(cache) not in _PLAN["cache_views"]:
        raise RuntimeError("Tree cache writer/reader has no private workspace")
    return _PLAN["cache_views"][_key(cache)]


def cache_tree_topk(buffer, indices, offset=0):
    if _PLAN is None or buffer is None or offset != 0:
        raise RuntimeError("Invalid packed TopK cache write")
    if int(indices.shape[0]) != _PLAN["n"]:
        raise RuntimeError("TopK output does not use unique endpoint query rows")
    # The indexer owns a fresh output tensor; subsequent layers only read it.
    _PLAN["index_topk"][_key(buffer)] = indices


def get_tree_topk(buffer, offset=0):
    if _PLAN is None or buffer is None or offset != 0:
        raise RuntimeError("Invalid packed TopK cache read")
    indices = _PLAN["index_topk"].get(_key(buffer))
    if indices is None:
        raise RuntimeError("No TopK producer for this tree verification step")
    return indices


def finish_tree_layer() -> None:
    """Release layer cache bindings after all native consumers are queued."""
    if _PLAN is None:
        return
    if _KV_STACK:
        raise RuntimeError("Tree layer finished inside a compressor scope")
    _PLAN["cache_views"].clear()


def _registration_plan():
    if _PLAN is None or _PLAN["committed"] or "prepared" in _PLAN:
        raise RuntimeError("Cache registration requires an open tree verification plan")
    return _PLAN


def register_tree_cache_commit(cache, node_rows, block_table, ratio, *, cache_group_key):
    """Register one V4.1 SWA, long KV, index K or scale plane, in flat node order.

    cache_group_key names the scheduler's host table. Aliased SWA layers can
    share a physical view but own disjoint page sets in different groups.
    """
    from vllm_ascend.worker.v2.spec_decode.tree.node_pool import record_nodes

    plan = _registration_plan()
    if ratio not in (0, 1, 2) or cache.ndim < 3 or min(cache.shape) <= 0:
        raise ValueError("Expected a V4.1 cache plane and ratio 0, 1 or 2")
    if (
        node_rows.dtype != cache.dtype
        or node_rows.device != cache.device
        or node_rows.shape[0] != plan["n"]
        or prod(node_rows.shape[1:]) != prod(cache.shape[2:])
        or not node_rows.is_contiguous()
        or not cache[0, 0].is_contiguous()
        or cache.stride(1) < prod(cache.shape[2:])
        or cache.stride(0) < (cache.shape[1] - 1) * cache.stride(1) + prod(cache.shape[2:])
    ):
        raise ValueError("Expected one dense, dtype-matched source row per tree node")
    if (
        block_table.ndim != 2
        or block_table.shape[1] == 0
        or block_table.shape[0] < plan["n_req"]
        or block_table.dtype != torch.int32
        or block_table.device != cache.device
        or not block_table.is_contiguous()
    ):
        raise ValueError("Expected a contiguous INT32 device block table")
    key = _commit_key(cache, ratio)
    groups = plan.setdefault("cache_groups", {}).setdefault(key, set())
    host_rows, _ = _LAYOUT["host_tables"][cache_group_key]
    if id(host_rows) in groups:
        return
    # node_pool and GraphNodeCommit both use the ratio as a divisor.
    # SWA stores every token just like C1, but retains a distinct identity.
    metadata = SimpleNamespace(cache_group_key=cache_group_key, block_table=block_table)
    record_nodes(plan, cache, node_rows, metadata, ratio or 1)
    if ratio == 0 and "graph_prefixes" not in _LAYOUT:
        records = plan["node_records"]
        records[-1] = (*records[-1][:-1], 0)
    groups.add(id(host_rows))


def _unique_node_records(records):
    """Keep one freeze job per backing view, ratio and physical page."""
    seen = {}
    for cache, nodes, table, pages, ratio in records:
        used = seen.setdefault(_commit_key(cache, ratio), set())
        fresh = tuple(page for page in dict.fromkeys(pages) if page not in used)
        if fresh:
            used.update(fresh)
            yield cache, nodes, table, fresh, ratio


def register_a5_scratch_commit(cache, alloc, block_table, ratio, *, cache_group_key):
    """Register an A5 packed cache plane whose tree rows live in tail scratch pages."""
    plan = _registration_plan()
    if ratio not in (0, 1, 2) or cache.ndim < 3 or min(cache.shape) <= 0:
        raise ValueError("Expected an A5 V4.1 cache plane and ratio 0, 1 or 2")
    if (
        block_table.ndim != 2
        or block_table.shape[1] == 0
        or block_table.shape[0] < plan["n_req"]
        or block_table.dtype != torch.int32
        or block_table.device != cache.device
        or not block_table.is_contiguous()
    ):
        raise ValueError("Expected a contiguous INT32 device block table")
    key = _commit_key(cache, ratio)
    groups = plan.setdefault("a5_cache_groups", {}).setdefault(key, set())
    host_tables = _LAYOUT.get("host_tables") or {}
    group_id = id(host_tables[cache_group_key][0]) if cache_group_key in host_tables else cache_group_key
    if group_id in groups:
        return
    plan["a5_scratch_records"].append((cache, alloc, block_table[: plan["n_req"]], ratio))
    groups.add(group_id)


def register_a5_folded_commit(k_cache, s_cache, folded_cache, block_table, ratio):
    """Register post-commit 8-row folded indexer refresh for candidate source layers."""
    plan = _registration_plan()
    key = _commit_key(folded_cache, ratio)
    seen = plan.setdefault("a5_folded_keys", set())
    if key in seen:
        return
    plan["a5_folded_records"].append((k_cache, s_cache, folded_cache, block_table[: plan["n_req"]], ratio))
    seen.add(key)


def commit_a5_scratch_and_folded(plan, winner, active):
    """Eagerly copy accepted A5 scratch rows to history and refresh folded indexers."""
    from vllm_ascend.ops.triton.fold_indexer_cache import fold_indexer_cache_rows
    from vllm_ascend.ops.triton.spec_decode.tree.node_commit import (
        build_accepted_index_slots_kernel,
        commit_packed_scratch_rows_direct,
    )

    records = plan.get("a5_scratch_records", [])
    if records:
        qsl_cpu = plan["req_cu"]
        desc_rows = []
        for cache, alloc, table, ratio in records:
            step_ratio = ratio or 1
            size = cache.element_size()
            row_bytes = prod(cache.shape[2:]) * size
            rows = cache.shape[1]
            for req in range(plan["n_req"]):
                desc_rows.append(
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
        (desc,) = _upload_metadata(
            winner.device,
            (desc_rows, torch.int64, (len(desc_rows), 12)),
            host_buffers=plan["host_uploads"],
        )
        commit_packed_scratch_rows_direct[(desc.shape[0],)](
            desc,
            plan["ancestors"],
            plan["depths"],
            plan["start"],
            winner,
            active,
            plan["max_q"],
        )
    folded = plan.get("a5_folded_records", [])
    for k_cache, s_cache, folded_cache, table, ratio in folded:
        slots_buf = torch.full((plan["n_req"] * plan["max_q"], 2), -1, dtype=torch.int32, device=winner.device)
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
            RATIO=ratio or 1,
            MAX_Q=plan["max_q"],
        )
        fold_indexer_cache_rows((k_cache, s_cache), folded_cache, slots_buf)


def register_c2_ring_commit(compressor, ring_block_ids):
    """Retain this source's private projection buffer until winner commitment.

    Pass the same per-request device block IDs used by pool_projected_tree.
    The runner owns the live graph inputs. Eager metadata may be recycled.
    """
    plan = _registration_plan()
    ring = compressor.state_cache.kv_cache[0]
    if (
        compressor.ratio != 2
        or ring.dtype != torch.float32
        or ring_block_ids.shape != (plan["n_req"],)
        or ring_block_ids.dtype not in (torch.int32, torch.int64)
        or ring_block_ids.device != ring.device
        or not ring_block_ids.is_contiguous()
    ):
        raise ValueError("Expected a C2 ring and contiguous per-request block IDs")
    key = _commit_key(ring, 2)
    if key not in plan["c2_rings"]:
        blocks = ring_block_ids if "graph_prefixes" in _LAYOUT else ring_block_ids.clone()
        plan["c2_rings"][key] = (compressor.commit_ring_tree, blocks)


def prepare_c2_ring_commits(plan, path_node_ids, active):
    """Freeze the sampler's root-exclusive path once for all source layers."""
    rings = plan.get("c2_rings")
    if not rings:
        return ()
    root = path_node_ids.new_zeros((plan["n_req"], 1))
    path = torch.cat((root, path_node_ids), dim=1)
    lengths = (path >= 0).sum(1, dtype=torch.int32) * active.to(torch.int32)
    return tuple(
        (commit, path, lengths, plan["prefix_lens"], blocks, plan["query_start_loc"])
        for commit, blocks in rings.values()
    )


def commit_c2_rings(prepared):
    for commit, path, lengths, prefixes, blocks, qsl in prepared:
        commit(path, lengths, prefixes, blocks, qsl)


def prepare_winner(acceptance: TreeAcceptance):
    """Freeze accepted node pages before original-KV compaction changes history."""
    from vllm_ascend.worker.v2.spec_decode.tree.node_pool import prepare_nodes

    if _PLAN is None:
        raise RuntimeError("Missing tree verification plan/accepted path")
    plan = _PLAN
    if plan["committed"] or plan["node_kv"] or "prepared" in plan:
        raise RuntimeError("Tree state committed twice or a layer was not finalized")
    n_req = plan["n_req"]
    if acceptance.path_node_ids.shape[0] != n_req:
        raise RuntimeError("Accepted-path batch differs from verification batch")
    qsl = _LAYOUT["qsl"][: n_req + 1]
    # The root is endpoint zero when a bonus is sampled without any draft.
    winner = qsl[:-1] + acceptance.endpoint_node
    plan["node_records"] = list(_unique_node_records(plan["node_records"]))
    pages = prepare_nodes(plan, winner, acceptance.active)
    rings = prepare_c2_ring_commits(plan, acceptance.path_node_ids, acceptance.active)
    plan["prepared"] = pages
    plan["prepared_rings"] = rings
    plan["a5_winner"] = (winner, acceptance.active)
    return pages


def commit_winner(prepared):
    """Commit the frozen node pages after original-KV compaction."""
    from vllm_ascend.worker.v2.spec_decode.tree.node_pool import commit_nodes

    if (
        _PLAN is None
        or _PLAN["committed"]
        or _PLAN["node_kv"]
        or prepared is None
        or _PLAN.get("prepared") is not prepared
    ):
        raise RuntimeError("Missing/unfinalized tree plan or duplicate commitment")
    commit_nodes(prepared)
    a5_winner = _PLAN.pop("a5_winner", None)
    if a5_winner is not None and (_PLAN.get("a5_scratch_records") or _PLAN.get("a5_folded_records")):
        commit_a5_scratch_and_folded(_PLAN, *a5_winner)
    commit_c2_rings(_PLAN["prepared_rings"])
    _PLAN["committed"] = True
    del _PLAN["prepared"]
    del _PLAN["prepared_rings"]
    _PLAN["node_records"].clear()
    if "a5_scratch_records" in _PLAN:
        _PLAN["a5_scratch_records"].clear()
    if "a5_folded_records" in _PLAN:
        _PLAN["a5_folded_records"].clear()
    _PLAN["c2_rings"].clear()
