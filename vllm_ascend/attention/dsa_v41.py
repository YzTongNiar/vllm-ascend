# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek V4.1 DSA metadata and fused attention execution.

The model file owns the network topology and projection modules.  This module
owns the attention execution boundary: it gathers every cache plane's metadata
before running the compressor, indexer and sparse-attention operators without
moving cache or scheduler knowledge back into the model.
"""

import os
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.config import VllmConfig
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.utils.torch_utils import direct_register_custom_op
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionMetadata,
    AttentionMetadataBuilder,
)
from vllm.v1.kv_cache_interface import CircularBufferSpec

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.attention.dsa_v1 import build_dspark_swa_indices, dsv4_dsa_overlap_stream
from vllm_ascend.core.kv_cache_interface import (
    AscendMLAAttentionSpec,
    AscendSlidingWindowMLASpec,
    get_kv_cache_compression_ratio,
    get_storage_block_size,
)
from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.ops.rope_dsv4 import (
    get_cos_and_sin_dsa,
    get_full_cos_and_sin_dsa_for_layer,
)
from vllm_ascend.ops.triton.c2_ring_metadata import build_c2_ring_metadata
from vllm_ascend.ops.tree_race import C2_ENABLED as _A5_C2_ENABLED, c2_proj as _a5_c2_proj
_A5_IDLE_DP_ZERO_ATTN = os.environ.get("VLLM_ASCEND_A5_IDLE_DP_ZERO_ATTN", "0").strip() == "1"
_A5_TREE_VALID_MASK = os.environ.get("VLLM_ASCEND_A5_TREE_VALID_MASK", "0").strip() == "1"
_A5_TREE_DSA_OVERLAP = os.environ.get("VLLM_ASCEND_A5_TREE_DSA_OVERLAP", "0").strip() == "1"
_STATIC_SMLA_META = os.environ.get("VLLM_ASCEND_STATIC_SMLA_META", "0").strip() == "1"
_A5_TREE_SKIP_LINEAR_METADATA = os.environ.get("VLLM_ASCEND_A5_TREE_SKIP_LINEAR_METADATA", "0").strip() == "1"

import threading as _a5_smla_threading

_A5_SMLA_PERMANENT_CACHE: dict[tuple, tuple] = {}
_A5_SMLA_CACHE_LOCK = _a5_smla_threading.RLock()


def _a5_smla_cache_key(n: int, device, query_start_loc: torch.Tensor) -> tuple:
    dev = torch.device(device)
    idx = dev.index if dev.index is not None else torch.npu.current_device()
    return ("a5_smla_static_v1", idx, int(n), 1, query_start_loc.dtype, False)


def _a5_smla_is_capturing() -> bool:
    fn = getattr(torch.npu, "is_current_stream_capturing", None)
    return bool(fn()) if fn is not None else False


@torch.no_grad()
def prewarm_a5_smla_metadata(attn, n: int, n_req: int, query_start_loc: torch.Tensor, device):
    if not _STATIC_SMLA_META or n_req != 1:
        return None
    key = _a5_smla_cache_key(n, device, query_start_loc)
    idx = key[1]
    if _a5_smla_is_capturing():
        raise RuntimeError(f"SMLA prewarm called during ACLGraph capture: {key}")
    with _A5_SMLA_CACHE_LOCK:
        entry = _A5_SMLA_PERMANENT_CACHE.get(key)
        if entry is not None:
            return entry[2]
        actual = query_start_loc.detach().cpu().tolist()
        if actual != [0, int(n)]:
            raise ValueError(f"BS=1 static SMLA requires [0, {n}], got {actual}")
        perm_dev = torch.device("npu", idx)
        dummy_len = torch.zeros((int(n), 1), dtype=torch.int32, device=perm_dev)
        canonical_qsl = torch.tensor([0, int(n)], dtype=query_start_loc.dtype, device=perm_dev)
        metadata = attn.packed_cache_ops.build_smla_metadata(dummy_len, canonical_qsl, split_kv=False)
        torch.npu.current_stream().synchronize()
        _A5_SMLA_PERMANENT_CACHE[key] = (dummy_len, canonical_qsl, metadata)
        return metadata


def _get_a5_static_smla_metadata(attn, n: int, n_req: int, query_start_loc: torch.Tensor, device):
    key = _a5_smla_cache_key(n, device, query_start_loc)
    entry = _A5_SMLA_PERMANENT_CACHE.get(key)
    if entry is not None:
        return entry[2]
    if _a5_smla_is_capturing():
        raise RuntimeError(f"STATIC_SMLA_META cache miss during ACLGraph capture: {key}")
    return prewarm_a5_smla_metadata(attn, n, n_req, query_start_loc, device)
from vllm_ascend.utils import (
    get_potential_max_tokens,
    npu_stream_switch,
    oproj_tp_enable,
    vllm_version_is,
)
from vllm_ascend.worker.device_metadata import (
    DeviceMetadataStage,
    DeviceMetadataTask,
    wait_for_device_metadata,
)
from vllm_ascend.worker.v2.spec_decode.tree.chain_pack import chain_layout_active

V41_METADATA_BUFFER_SIZE = 1024


def _op_b_enabled():
    return os.environ.get("VLLM_ASCEND_TREE_A5_OP_B", "1") == "1"


def _a5_table_key(table, n_req):
    # Different scheduler groups can have the same width or share a backing allocation.
    return table.device, table.data_ptr(), table.dtype, table.shape[1:], table.stride(), n_req


def _a5_table_rows(shared, table, n_req):
    if table.shape[0] == n_req and table.is_contiguous():
        return table
    key = ("a5_rows", _a5_table_key(table, n_req))
    if key not in shared:
        rows = table[:n_req]
        shared[key] = table, rows if rows.is_contiguous() else rows.contiguous()
    return shared[key][1]


def _a5_write_slots(plan, workspace, alloc, ratio, enabled):
    from vllm_ascend.ops.triton.spec_decode.tree.a5_packed_pages import (
        _W3_REUSE_SCRATCH_SLOTS,
        build_a5_scratch_write_slots,
        get_or_build_w3_scratch_slots,
        make_w3_static_slot_key,
    )

    shared = plan["query_metadata"]
    # The cursor advances per backing storage, including aliased SWA/long
    # planes. Only the immutable *result* of allocation can be shared.
    if enabled:
        key = ("a5_slots", ratio, alloc.storage_block_size, alloc.req_pages_cpu, alloc.req_lane_offsets_cpu)
        if key in shared:
            return shared[key]
    n, device = plan["n"], plan["start"].device
    if _W3_REUSE_SCRATCH_SLOTS and ratio != 2 and device.type == "npu":
        static_key = make_w3_static_slot_key(
            device_idx=device.index if device.index is not None else torch.npu.current_device(),
            n=n,
            n_req=plan["n_req"],
            storage_bs=alloc.storage_block_size,
            ratio=ratio,
            req_pages_cpu=alloc.req_pages_cpu,
            req_lane_offsets_cpu=alloc.req_lane_offsets_cpu,
            qsl_cpu=plan.get("req_cu"),
        )
        if static_key is not None:
            def _build_private():
                f_out = torch.empty((n,), dtype=torch.int64, device=device)
                c_out = torch.empty((n, 2), dtype=torch.int32, device=device)
                return build_a5_scratch_write_slots(plan, alloc, ratio, flat_out=f_out, coords_out=c_out)

            flat, coords = get_or_build_w3_scratch_slots(key=static_key, build=_build_private)
            if enabled:
                shared[key] = flat, coords
            return flat, coords
    kind = "a5_swa" if ratio == 0 else "a5_long"
    flat = workspace.buffers.acquire(kind + "_flat", (n,), torch.int64, device)
    coords = workspace.buffers.acquire(kind + "_coords", (n, 2), torch.int32, device)
    build_a5_scratch_write_slots(plan, alloc, ratio, flat_out=flat, coords_out=coords)
    if enabled:
        shared[key] = flat, coords
    return flat, coords


def _a5_verify_table(plan, workspace, table, alloc, kind, enabled):
    from vllm_ascend.ops.triton.spec_decode.tree.a5_packed_pages import build_a5_verify_block_table

    shared, n_req = plan["query_metadata"], plan["n_req"]
    if enabled:
        key = ("a5_bt", _a5_table_key(table, n_req), alloc.req_pages_cpu)
        if key in shared:
            return shared[key][1]
    # Each miss owns a separate acquire through the last read in this plan.
    buf = workspace.buffers.acquire(kind, (n_req, table.shape[1] + 1), torch.int32, table.device)
    result = build_a5_verify_block_table(table, alloc, n_req, out=buf)
    if enabled:
        shared[key] = table, result
    return result


def _a5_sinks(attn):
    sink = attn.attn_sink
    # The model stores a contiguous FP32 parameter. Cache only a detached
    # alias so in-place weight reloads remain visible even during replay.
    if sink.dtype != torch.float32 or not sink.is_contiguous():
        return sink.detach().float().contiguous()
    cached = getattr(attn, "_a5_sinks_fp32", None)
    if (
        cached is None or cached.data_ptr() != sink.data_ptr()
        or cached.shape != sink.shape or cached.device != sink.device
    ):
        cached = attn._a5_sinks_fp32 = sink.detach()
    return cached


@eager_break_during_capture
def dsa_v41_forward(
    hidden_states: torch.Tensor,
    output: torch.Tensor,
    layer_name: str,
) -> None:
    """Execute V4.1 attention behind an explicit graph side-effect boundary."""
    forward_context = get_forward_context()
    attn = forward_context.no_compile_layers[layer_name]
    attn.v41_impl.forward(attn, None, hidden_states, output)


def dsa_v41_forward_fake(
    hidden_states: torch.Tensor,
    output: torch.Tensor,
    layer_name: str,
) -> None:
    return None


direct_register_custom_op(
    op_name="dsa_v41_forward",
    op_func=dsa_v41_forward,
    mutates_args=["output"],
    fake_impl=dsa_v41_forward_fake,
    dispatch_key="PrivateUse1",
)


def _config_value(config: Any, name: str, default: Any = None) -> Any:
    """Read one field from either an HF config object or a raw config dict."""
    if isinstance(config, dict):
        return config.get(name, default)
    return getattr(config, name, default)


def build_replay_swa_visible_lens(
    window_size: int,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    replay_start: torch.Tensor,
    num_tokens: int,
) -> torch.Tensor:
    """How many ori KV entries each query token may actually see.

    Upstream's SWA kernels clamp the window per request (``start_pos =
    max(start_pos, replay_start)``), and the clamp is a correctness requirement
    rather than a refinement: a replayed request recomputes the hit's last
    window, so the sliding-window group holds no KV of its own below
    ``replay_start``. Those blocks were retired and replaced by the null block,
    whose KV upstream documents as all-zero -- the window would not read another
    request's data, it would read phantom keys that score zero and take weight
    in the replayed token's softmax.

    This operator bounds a window with one scalar for the whole call
    (``ori_win_left``), which cannot express a per-token floor, so the floor
    travels through ``ori_topk_length`` in band mode: "the number of ori KV
    entries this query token may see". Entries are counted back from the token's
    own right edge, so a count of ``position - floor + 1`` is exactly "keep the
    window ending here, but not past the floor".

    Positions are derived the way the operator derives its own, from
    ``seqused_ori_kv - actS1Size + s1``, so the two coordinate systems cannot
    drift. Device-side only: no ``.item()``, no host round trip. The caller
    guarantees ``num_tokens`` is the sum of the query lengths, as
    :func:`build_dspark_swa_indices` does for the other user of this channel.
    """
    query_lens = query_start_loc[1:] - query_start_loc[:-1]
    req_ids = torch.repeat_interleave(
        torch.arange(query_lens.shape[0], device=query_start_loc.device, dtype=torch.long),
        query_lens,
        output_size=num_tokens,
    )
    token_offsets = torch.arange(num_tokens, device=query_start_loc.device) - query_start_loc[req_ids]
    positions = seq_lens[req_ids] - query_lens[req_ids] + token_offsets
    lower = replay_start[: query_lens.shape[0]].to(positions.dtype)[req_ids]
    start_positions = torch.maximum(positions - int(window_size) + 1, lower).clamp_min(0)
    return (positions - start_positions + 1).to(torch.int32).unsqueeze(1)


@dataclass
class AscendDSAV41Metadata(AttentionMetadata):
    """Scheduler and cache-plane contract for one V4.1 cache resource.

    ``seq_lens``/``query_start_loc`` always stay in original-token
    coordinates, matching the common vLLM metadata. The ``cache_*`` fields
    describe the rows visible to the concrete cache plane. Keeping both
    coordinate systems here lets future fused kernels replace the eager path
    without rebuilding scheduling metadata in the model.
    """

    block_table: torch.Tensor
    query_start_loc: torch.Tensor
    seq_lens: torch.Tensor
    slot_mapping: torch.Tensor
    compress_ratio: int
    storage_block_size: int
    is_compressor_state: bool
    flat_slot_mapping: torch.Tensor | None = None
    cache_kind: str = "unknown"
    # MRV2 producer ownership follows this forward's metadata, including capture.
    device_metadata_executor: Any = None
    positions: torch.Tensor | None = None
    cos: Any = None
    sin: Any = None
    num_actual_tokens: int = 0
    num_input_tokens: int = 0
    num_reqs: int = 0
    num_actual_reqs: int = 0
    num_decodes: int = 0
    num_decode_tokens: int = 0
    num_prefills: int = 0
    num_prefill_tokens: int = 0
    logical_block_size: int = 0
    query_start_loc_cpu: torch.Tensor | None = None
    seq_lens_cpu: torch.Tensor | None = None
    cache_seq_lens: torch.Tensor | None = None
    max_query_len: int = 0
    max_seq_len: int = 0
    max_cache_seq_len: int = 0
    attn_state: Any = None
    is_prefilling: torch.Tensor | None = None
    causal: bool | torch.Tensor = True
    ori_sparse_indices: torch.Tensor | None = None
    ori_topk_length: torch.Tensor | None = None
    ori_mask_mode: int = 4
    ori_win_left: int = 0
    ori_win_right: int = 0
    replay_seq_lens: torch.Tensor | None = None
    replay_block_table: torch.Tensor | None = None
    replay_cache_blocks: torch.Tensor | None = None
    replay_cache_offsets: torch.Tensor | None = None
    smla_metadata: torch.Tensor | None = None
    qli_metadata: torch.Tensor | None = None
    cmp_residual: torch.Tensor | None = None
    c2_ring_metadata: torch.Tensor | None = None
    c2_complete_mask: torch.Tensor | None = None
    c2_source_positions: torch.Tensor | None = None
    c2_source_cos: torch.Tensor | None = None
    c2_source_sin: torch.Tensor | None = None
    c2_metadata_group_id: int | None = None
    global_metadata: "AscendDSAV41Metadata | None" = None
    cp_token_range: tuple[int, int, int, int] | None = None
    tree_phases: tuple["AscendDSAV41Metadata | None", "AscendDSAV41Metadata | None"] | None = None


@dataclass(frozen=True)
class DeepseekV41CompressorMetadata:
    """V4-shaped cache/state bundle consumed by the compressor stage."""

    cache: AscendDSAV41Metadata
    state: AscendDSAV41Metadata | None = None


@dataclass(frozen=True)
class DeepseekV41IndexerMetadata:
    """V4-shaped source cache bundle consumed by the indexer stage."""

    cache: AscendDSAV41Metadata


@dataclass(frozen=True)
class DeepseekV41LayerMetadata:
    """All metadata consumed by one V4.1 attention layer invocation."""

    attention: AscendDSAV41Metadata | None
    swa: AscendDSAV41Metadata
    compressor: DeepseekV41CompressorMetadata | None
    indexer: DeepseekV41IndexerMetadata | None

    @property
    def positions(self) -> torch.Tensor:
        return self.swa.positions

    def rope(self, layer_name: str, num_tokens: int):
        return self.swa.cos[layer_name][:num_tokens], self.swa.sin[layer_name][:num_tokens]


@dataclass
class DeepseekV41PreparedIndexer:
    """Query-local projections and the event guarding auxiliary quantization."""

    query: torch.Tensor | None
    weights: torch.Tensor
    quantized_query: torch.Tensor | None = None
    query_scale: torch.Tensor | None = None
    quantize_done: Any = None


def compressed_slot_mapping(slot_mapping: torch.Tensor, ratio: int) -> torch.Tensor:
    """Convert original-token physical slots to completed compressed slots.

    Logical block sizes must be divisible by ratio. Negative/padded slots and
    incomplete compression groups never produce a write.
    """
    valid = (slot_mapping >= 0) & ((slot_mapping + 1) % ratio == 0)
    return torch.where(valid, slot_mapping // ratio, -1)


def _request_counts(common: Any, num_reqs: int):
    """Return V4-shaped request counters without synchronizing the NPU."""
    is_prefilling = getattr(common, "is_prefilling", None)
    query_start_loc_cpu = getattr(common, "query_start_loc_cpu", None)
    if (
        is_prefilling is None
        or query_start_loc_cpu is None
        or getattr(is_prefilling, "device", None) is None
        or is_prefilling.device.type != "cpu"
    ):
        return 0, 0, 0, 0
    flags = is_prefilling[:num_reqs].bool()
    num_flags = min(flags.numel(), query_start_loc_cpu.numel() - 1)
    flags = flags[:num_flags]
    query_lens_cpu = query_start_loc_cpu[1 : num_flags + 1] - query_start_loc_cpu[:num_flags]
    num_prefills = int(flags.sum().item())
    num_decodes = num_flags - num_prefills
    num_prefill_tokens = int(query_lens_cpu[flags].sum().item())
    num_decode_tokens = int(query_lens_cpu[~flags].sum().item())
    return num_decodes, num_decode_tokens, num_prefills, num_prefill_tokens


def scatter_cache_sk(
    cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    values: torch.Tensor,
) -> None:
    """Store rows using builder-prepared coordinates and V4's Ascend op.

    V4.1 cache planes can be views into a larger layer-outermost slot, so the
    physical page stride is not necessarily the contiguous stride implied by
    the plane shape. ``npu_scatter_nd_update_sk`` preserves that stride and
    treats the builder's ``[-1, -1]`` coordinates as skipped rows, matching V4.
    """
    cache = cache.squeeze(-2)
    indices = slot_mapping[: values.shape[0]]
    updates = values.to(cache.dtype).contiguous()
    torch.ops._C_ascend.npu_scatter_nd_update_sk(cache, indices, updates)


def pad_sparse_indices(indices: torch.Tensor, topk: int) -> torch.Tensor:
    """Convert V4.1's compact [T, K] selection into SMLA [T, 1, topk]."""
    if indices.shape[-1] < topk:
        indices = F.pad(indices, (0, topk - indices.shape[-1]), value=-1)
    return indices.unsqueeze(1).contiguous().int()


class AscendDSAV41Impl:
    """V4.1 execution boundary backed by fused Ascend operators.

    Projection, compressor and indexer modules remain registered by the model,
    while this object resolves the complete per-layer metadata bundle and owns
    their invocation order.  That is the same separation used by ``dsa_v1``:
    model construction is independent from cache-aware attention execution.
    """

    def __init__(self, prefix, role, topology, long_kv_source_prefix, index_k_source_prefix):
        self.multistream_dsv4_dsa_overlap = get_ascend_config().multistream_dsv4_dsa_overlap
        self.prefix = prefix
        self.layer_name = f"{prefix}.attn"
        self.role = role
        self.topology = topology
        self.swa_prefix = f"{prefix}.swa_cache"
        self.long_kv_source_prefix = long_kv_source_prefix
        self.index_k_source_prefix = index_k_source_prefix
        self.compressor_state_prefix = (
            f"{prefix}.compressor.state_cache" if role.is_kv_source and role.compress_ratio == 2 else None
        )

    def _get_layer_metadata(self, metadata, *, tree_phase: int | None = None) -> DeepseekV41LayerMetadata:
        def _resolve(key):
            val = metadata[key]
            if tree_phase is not None and val.tree_phases is not None:
                return val.tree_phases[tree_phase]
            return val

        swa = _resolve(self.swa_prefix)
        long_kv = _resolve(self.long_kv_source_prefix) if self.long_kv_source_prefix is not None else None
        index_k = _resolve(self.index_k_source_prefix) if self.index_k_source_prefix is not None else None
        compressor_state = _resolve(self.compressor_state_prefix) if self.compressor_state_prefix is not None else None
        return DeepseekV41LayerMetadata(
            attention=long_kv,
            swa=swa,
            compressor=(
                DeepseekV41CompressorMetadata(long_kv, compressor_state)
                if self.role.is_kv_source and long_kv is not None
                else None
            ),
            indexer=(DeepseekV41IndexerMetadata(index_k) if index_k is not None else None),
        )

    @staticmethod
    def _apply_rotary(attn, value, cos, sin, *, inverse=False):
        return DeviceOperator.apply_partial_rotary_inplace(
            value, cos, sin, start=attn.nope_head_dim, end=attn.head_dim, inverse=inverse
        )

    @staticmethod
    def _write_swa_cache(attn, metadata, value):
        cache = attn.dsa_attn.swa_cache_layer.kv_cache[0]
        backend = getattr(attn, "packed_cache_ops", None)
        if backend is not None:
            backend.write_attention_cache(
                cache,
                metadata.flat_slot_mapping[: value.shape[0]],
                value,
                kind="win",
            )
            return
        scatter_cache_sk(cache, metadata.slot_mapping, value)

    @staticmethod
    def _write_swa_cache_on_main_stream(attn, metadata):
        # Packaged A5 prefill/mixed cache writes must be captured on the
        # current stream even when the independent Q/KV preparation overlaps.
        # A missing prefill classification also cannot qualify as pure decode.
        return getattr(attn, "packed_cache_ops", None) is not None and (
            metadata.num_prefills > 0 or metadata.num_decodes != metadata.num_reqs
        )

    @classmethod
    def _project_q(cls, attn, hidden_states, cos, sin):
        qr = attn.q_norm(attn.wq_a(hidden_states))
        q = attn.wq_b(qr).unflatten(-1, (-1, attn.head_dim))
        cls._apply_rotary(attn, q, cos, sin)
        return q.to(hidden_states.dtype), qr

    @classmethod
    def _project_kv(cls, attn, hidden_states, cos, sin):
        kv = attn.kv_norm(attn.wkv(hidden_states)).view(-1, 1, attn.head_dim)
        cls._apply_rotary(attn, kv, cos, sin)
        return kv.squeeze(1)

    @classmethod
    def _project_q_kv(cls, attn, hidden_states, cos, sin):
        q, qr = cls._project_q(attn, hidden_states, cos, sin)
        return q, qr, cls._project_kv(attn, hidden_states, cos, sin)

    def _multistream_tree_preprocess_a5(
        self, attn, hidden, cos, sin, swa_cache, flat_slots, write_swa
    ):
        if not write_swa:
            q, qr = self._project_q(attn, hidden, cos, sin)
            return q.to(hidden.dtype), qr, None, None

        main_stream = torch.npu.current_stream()
        aux_stream = dsv4_dsa_overlap_stream()
        v1_impl = attn.dsa_attn.dsa_attn.impl
        wq_a, wkv, wq_b = v1_impl.cv_wq_a, v1_impl.cv_wkv, v1_impl.cv_wq_b
        n = hidden.shape[0]

        share_quant = (
            type(wq_a._quant_method) is type(wkv._quant_method)
            and wq_a._has_communication == wkv._has_communication
        )

        # Part 1: Share input quantization whenever compatible.
        q_quant, q_scale = wq_a.quantize(hidden)
        kv_quant_done = None
        if share_quant:
            kv_quant, kv_scale = q_quant, q_scale
        else:
            q_quant_done = main_stream.record_event()
            with npu_stream_switch(aux_stream):
                aux_stream.wait_event(q_quant_done)
                kv_quant, kv_scale = wkv.quantize(hidden)
                kv_quant_done = aux_stream.record_event()

        q_a = wq_a.matmul(q_quant, q_scale, bias=attn.wq_a.bias)

        # Part 2: Q norm/quant overlaps KV matmul.
        part2_start = main_stream.record_event()
        if kv_quant_done is not None:
            main_stream.wait_event(kv_quant_done)

        with npu_stream_switch(aux_stream):
            aux_stream.wait_event(part2_start)
            kv = wkv.matmul(kv_quant, kv_scale, bias=attn.wkv.bias)
            kv_matmul_done = aux_stream.record_event()

        qr = attn.q_norm(q_a)
        q_b_quant, q_b_scale = wq_b.quantize(qr)

        # Part 3: Q_b matmul and Q RoPE overlap KV norm, RoPE and SWA write.
        part3_start = main_stream.record_event()
        main_stream.wait_event(kv_matmul_done)

        with npu_stream_switch(aux_stream):
            aux_stream.wait_event(part3_start)
            kv = attn.kv_norm(kv).view(-1, 1, attn.head_dim)
            self._apply_rotary(attn, kv, cos, sin)
            attn.packed_cache_ops.write_attention_cache(
                swa_cache, flat_slots, kv.view(n, attn.head_dim), kind="win"
            )
            aux_done = aux_stream.record_event()

        q = wq_b.matmul(
            q_b_quant, q_b_scale, bias=attn.wq_b.bias
        ).unflatten(-1, (-1, attn.head_dim))
        self._apply_rotary(attn, q, cos, sin)
        q = q.to(hidden.dtype)

        aux_keepalive = (kv_quant, kv_scale, kv, flat_slots, cos, sin)
        return q, qr, aux_done, aux_keepalive

    def _update_caches(self, attn, hidden_states, metadata):
        if hidden_states.shape[0] == 0:
            return
        positions = metadata.positions[: hidden_states.shape[0]]
        cos, sin = metadata.rope(attn.rotary_emb.layername, hidden_states.shape[0])
        kv = self._project_kv(attn, hidden_states, cos, sin)
        AscendDSAV41Impl._write_swa_cache(attn, metadata.swa, kv)
        if self.role.is_kv_source:
            self._write_compressed_source(attn, hidden_states, positions, cos, sin, metadata)

    def _prepare_inputs_and_caches(self, attn, hidden_states, metadata, metadata_by_prefix):
        return self._preprocess(attn, hidden_states, hidden_states, metadata, metadata)

    def _preprocess(self, attn, query_hidden, cache_hidden, query_metadata, cache_metadata):
        query_hidden = query_hidden[: query_metadata.swa.num_actual_tokens]
        cache_hidden = cache_hidden[: cache_metadata.swa.num_actual_tokens]
        if not query_hidden.shape[0]:
            self._update_caches(attn, cache_hidden, cache_metadata)
            return None, None, None
        cos, sin = query_metadata.rope(attn.rotary_emb.layername, query_hidden.shape[0])
        kv_cos, kv_sin = cache_metadata.rope(attn.rotary_emb.layername, cache_hidden.shape[0])
        if self.multistream_dsv4_dsa_overlap and cache_hidden.shape[0]:
            q, qr = self.multistream_preprocess(
                attn,
                query_hidden,
                cache_hidden,
                kv_cos,
                kv_sin,
                cache_metadata.swa,
                share_inputs=query_metadata is cache_metadata,
            )
        else:
            qr = attn.q_norm(attn.wq_a(query_hidden))
            q = attn.wq_b(qr).unflatten(-1, (-1, attn.head_dim))
            if cache_hidden.shape[0]:
                kv = self._project_kv(attn, cache_hidden, kv_cos, kv_sin)
                self._write_swa_cache(attn, cache_metadata.swa, kv)
        self._apply_rotary(attn, q, cos, sin)
        # Consume local Query RoPE before compression can reuse source tables.
        prepared_indexer = self._prepare_indexer_inputs(attn, query_hidden, qr, cos, sin, query_metadata)
        if self.role.is_kv_source and cache_hidden.shape[0]:
            self._write_compressed_source(
                attn,
                cache_hidden,
                cache_metadata.positions[: cache_hidden.shape[0]],
                kv_cos,
                kv_sin,
                cache_metadata,
                prepared_indexer=prepared_indexer,
            )
        else:
            self._quantize_indexer_query(attn, prepared_indexer, query_metadata)
        return q.to(query_hidden.dtype), qr, prepared_indexer

    def _indexer_hidden_states(self, hidden_states, metadata):
        return hidden_states[: metadata.swa.num_actual_tokens]

    def _prepare_indexer_inputs(self, attn, hidden_states, qr, cos, sin, metadata):
        if not self.role.has_long_context or not self.role.is_index_source:
            return None
        indexer = attn.indexer
        main_stream = torch.npu.current_stream()
        aux_stream = dsv4_dsa_overlap_stream()

        query = indexer.project_query(qr)
        weights_start = main_stream.record_event()
        with npu_stream_switch(aux_stream, enabled=True):
            aux_stream.wait_event(weights_start)
            weights = indexer.project_weights(hidden_states)
            weights_done = aux_stream.record_event()
        indexer.apply_query_rope(query, cos, sin)
        main_stream.wait_event(weights_done)
        return DeepseekV41PreparedIndexer(query=query, weights=weights)

    @staticmethod
    def _should_quantize_indexer(prepared, metadata):
        return (
            prepared is not None
            and prepared.quantized_query is None
            and prepared.query is not None
            and prepared.query.shape[0] > 0
            and metadata.indexer.cache.max_cache_seq_len > 0
        )

    def _quantize_indexer_query(self, attn, prepared, metadata):
        if not self._should_quantize_indexer(prepared, metadata):
            return
        main_stream = torch.npu.current_stream()
        aux_stream = dsv4_dsa_overlap_stream()
        quantize_start = main_stream.record_event()
        with npu_stream_switch(aux_stream, enabled=True):
            aux_stream.wait_event(quantize_start)
            prepared.quantized_query, prepared.query_scale = attn.indexer.quantize_query(prepared.query)
            prepared.quantize_done = aux_stream.record_event()

    def _project_output(self, attn, output, hidden_states, metadata, *, projected):
        padded = output
        if output.shape[0] != hidden_states.shape[0]:
            padded = output.new_zeros((hidden_states.shape[0], output.shape[1], output.shape[2]))
            padded[: output.shape[0]] = output
        attn.dsa_attn.dsa_attn.impl._forward_o_proj(padded, projected)
        return projected

    def multistream_preprocess(self, attn, query_hidden, cache_hidden, kv_cos, kv_sin, swa_metadata, *, share_inputs):
        """Overlap Q Vector work with KV Cube work, then reverse their roles.

        Reuse V1's stream and projection wrappers. V4.1 keeps floating-point
        qr for its indexer and has no post-Wq_b Q RMSNorm. Stage events serialize
        the Cube matmuls; the final join makes SWA writes visible to attention.
        """
        main_stream = torch.npu.current_stream()
        aux_stream = dsv4_dsa_overlap_stream()
        v1_impl = attn.dsa_attn.dsa_attn.impl
        wq_a, wkv, wq_b = v1_impl.cv_wq_a, v1_impl.cv_wkv, v1_impl.cv_wq_b
        share_quant = (
            share_inputs
            and type(wq_a._quant_method) is type(wkv._quant_method)
            and wq_a._has_communication == wkv._has_communication
        )
        # Part 1: Q_a matmul (Cube) overlaps independent KV quantization (Vector).
        q_quant, q_scale = wq_a.quantize(query_hidden)
        kv_quant_done = None
        if share_quant:
            kv_quant, kv_scale = q_quant, q_scale
        else:
            q_quant_done = main_stream.record_event()
            with npu_stream_switch(aux_stream):
                aux_stream.wait_event(q_quant_done)
                kv_quant, kv_scale = wkv.quantize(cache_hidden)
                kv_quant_done = aux_stream.record_event()
        q_a = wq_a.matmul(q_quant, q_scale, bias=attn.wq_a.bias)

        # Part 2: Q normalization/quantization (Vector) overlaps KV matmul (Cube).
        part2_start = main_stream.record_event()
        if kv_quant_done is not None:
            main_stream.wait_event(kv_quant_done)
        with npu_stream_switch(aux_stream):
            aux_stream.wait_event(part2_start)
            kv = wkv.matmul(kv_quant, kv_scale, bias=attn.wkv.bias)
            kv_matmul_done = aux_stream.record_event()
        qr = attn.q_norm(q_a)
        q_b_quant, q_b_scale = wq_b.quantize(qr)

        # Part 3: Q_b matmul (Cube) overlaps KV norm and RoPE (Vector).
        # A5 prefill/mixed cache publication follows the stream join below.
        write_cache_on_main = self._write_swa_cache_on_main_stream(attn, swa_metadata)
        part3_start = main_stream.record_event()
        main_stream.wait_event(kv_matmul_done)
        with npu_stream_switch(aux_stream):
            aux_stream.wait_event(part3_start)
            kv = attn.kv_norm(kv).view(-1, 1, attn.head_dim)
            self._apply_rotary(attn, kv, kv_cos, kv_sin)
            if not write_cache_on_main:
                self._write_swa_cache(attn, swa_metadata, kv.squeeze(1))
        q = wq_b.matmul(q_b_quant, q_b_scale, bias=attn.wq_b.bias).unflatten(-1, (-1, attn.head_dim))
        main_stream.wait_stream(aux_stream)
        if write_cache_on_main:
            self._write_swa_cache(attn, swa_metadata, kv.squeeze(1))
        return q, qr

    def _write_compressed_source(
        self,
        attn,
        hidden_states,
        positions,
        cos,
        sin,
        metadata,
        *,
        prepared_indexer=None,
    ):
        compressor = attn.compressor
        compressor_metadata = metadata.compressor
        indexer_metadata = metadata.indexer
        ratio = self.role.compress_ratio
        if ratio == 1:
            self._quantize_indexer_query(attn, prepared_indexer, metadata)
            latent = compressor(hidden_states)
            # C1 source positions are the current token positions. Reuse the
            # query RoPE selected by the SWA metadata builder instead of
            # indexing the global table a second time.
            source_cos = cos
            source_sin = sin
            index_slots = indexer_metadata.cache.slot_mapping[: positions.shape[0]]
            long_slots = compressor_metadata.cache.slot_mapping[: positions.shape[0]]
        else:
            state_metadata = compressor_metadata.state
            if state_metadata.c2_metadata_group_id is not None:
                wait_for_device_metadata(DeviceMetadataStage.COMPRESSOR, state_metadata.c2_metadata_group_id)
            hidden_states_fp32 = hidden_states.float()
            # Finish the input cast before query quantization starts on the
            # auxiliary stream, so the WKV matmul can overlap that quantization.
            self._quantize_indexer_query(attn, prepared_indexer, metadata)
            if _A5_C2_ENABLED and compressor.wkv.bias is None and compressor.wgate.bias is None:
                kv, score = _a5_c2_proj(hidden_states_fp32, compressor.wkv.weight, compressor.wgate.weight)
            else:
                kv = compressor.wkv(hidden_states_fp32)
                score = compressor.wgate(hidden_states_fp32)
            latent = compressor.pool_projected(kv, score, state_metadata)
            source_cos = state_metadata.c2_source_cos
            source_sin = state_metadata.c2_source_sin
            if source_cos is None or source_sin is None:
                fallback_cos, fallback_sin = get_cos_and_sin_dsa(state_metadata.c2_source_positions)
                source_cos = fallback_cos[attn.rotary_emb.layername]
                source_sin = fallback_sin[attn.rotary_emb.layername]
            source_cos = source_cos[: positions.shape[0]]
            source_sin = source_sin[: positions.shape[0]]
            index_slots = indexer_metadata.cache.slot_mapping[: positions.shape[0]]
            long_slots = compressor_metadata.cache.slot_mapping[: positions.shape[0]]

        attn.indexer.update_keys(
            latent,
            index_slots,
            source_cos,
            source_sin,
        )
        latent = latent.view(-1, 1, attn.head_dim)
        AscendDSAV41Impl._apply_rotary(attn, latent, source_cos, source_sin)
        backend = getattr(attn, "packed_cache_ops", None)
        if backend is not None:
            backend.write_attention_cache(
                attn.long_kv_cache.kv_cache[0],
                compressor_metadata.cache.flat_slot_mapping[: positions.shape[0]],
                latent.squeeze(1),
                kind="cmp",
            )
        else:
            scatter_cache_sk(
                attn.long_kv_cache.kv_cache[0],
                long_slots,
                latent.squeeze(1),
            )

    def _select_sparse_indices(self, attn, hidden_states, qr, positions, cos, sin, metadata, prepared_indexer=None):
        hidden_states = self._indexer_hidden_states(hidden_states, metadata)
        if not self.role.has_long_context:
            return None
        shared = attn.shared_state
        if not self.role.is_index_source:
            return shared.topk_indices[: hidden_states.shape[0]]

        context = get_forward_context().no_compile_layers
        source_layer = context[self.index_k_source_prefix]
        source_cache = source_layer.kv_cache[0]
        if self.role.uses_candidate_filter and getattr(attn.indexer, "packed_cache_ops", None) is not None:
            folded_name = self.index_k_source_prefix + "_folded"
            folded_cache = context[folded_name].kv_cache[0]
            source_cache = (*source_cache, folded_cache)
        assert prepared_indexer is not None
        if prepared_indexer.quantize_done is not None:
            torch.npu.current_stream().wait_event(prepared_indexer.quantize_done)
        selected, candidates = attn.indexer.select_projected(
            prepared_indexer.query,
            prepared_indexer.weights,
            positions,
            source_cache,
            metadata.indexer.cache,
            quantized_query=prepared_indexer.quantized_query,
            query_scale=prepared_indexer.query_scale,
            is_candidate_source=self.role.is_candidate_source,
            uses_candidate_filter=self.role.uses_candidate_filter,
            candidate_topk_blocks=self.topology.candidate_topk_blocks,
            candidate_block_size=self.topology.candidate_block_size,
            candidates=shared.candidates[: hidden_states.shape[0]],
            candidate_lengths=(
                None if shared.candidate_lengths is None else shared.candidate_lengths[: hidden_states.shape[0]]
            ),
            topk_lengths=(None if shared.topk_lengths is None else shared.topk_lengths[: hidden_states.shape[0]]),
            indices_output=shared.topk_indices[: hidden_states.shape[0]],
        )
        if _A5_IDLE_DP_ZERO_ATTN and shared.topk_lengths is not None:
            from vllm_ascend.ascend_forward_context import get_a5_idle_dp_attn_scale
            _attn_scale = get_a5_idle_dp_attn_scale(hidden_states.device)
            if _attn_scale is not None:
                _n_sel = hidden_states.shape[0]
                shared.topk_lengths[:_n_sel].mul_(_attn_scale)
        # An empty long-context cache does not write the stable output buffer.
        if selected.shape[1] == 0:
            shared.topk_indices[: selected.shape[0]].fill_(-1)
        elif not getattr(attn, "uses_a5_packed_cache", False):
            shared.topk_indices[: selected.shape[0]].copy_(selected)
        if self.role.is_candidate_source:
            shared.candidates[: candidates.shape[0]].copy_(candidates)
        return shared.topk_indices[: hidden_states.shape[0]]

    def _forward_attention(self, attn, q, metadata, compressed_indices, *, source_cache=None):
        """Run SparseFlashMla with the same PA metadata for both operator stages."""
        if source_cache is None and self.role.has_long_context:
            source_cache = get_forward_context().no_compile_layers[self.long_kv_source_prefix].kv_cache[0]
        backend = getattr(attn, "packed_cache_ops", None)
        if backend is not None:
            compressed_lengths = None
            if self.role.has_long_context and attn.shared_state.topk_lengths is not None:
                compressed_lengths = attn.shared_state.topk_lengths[: q.shape[0]]
            return backend.qsmla(
                q,
                attn.dsa_attn.swa_cache_layer.kv_cache[0],
                source_cache,
                metadata,
                compressed_indices,
                compressed_lengths=compressed_lengths,
                window_size=attn.window_size,
                sinks=attn.attn_sink,
                softmax_scale=attn.softmax_scale,
            )
        has_compressed = self.role.compress_ratio in (1, 2)
        ratio = self.role.compress_ratio if has_compressed else 0
        num_reqs = metadata.swa.num_reqs
        query_start_loc = metadata.swa.query_start_loc[: num_reqs + 1]
        seq_lens = metadata.swa.seq_lens[:num_reqs]
        ori_block_table = metadata.swa.block_table[:num_reqs]
        cmp_block_table = None
        cmp_seq_lens = None
        cmp_residual = None
        cmp_indices = None
        cmp_topk = 0
        if has_compressed:
            cmp_block_table = metadata.attention.block_table[:num_reqs]
            cmp_seq_lens = metadata.attention.cache_seq_lens[:num_reqs]
            cmp_residual = metadata.attention.cmp_residual
            cmp_topk = self.topology.index_topk
            cmp_indices = pad_sparse_indices(compressed_indices, cmp_topk)

        operator_metadata = metadata.attention if has_compressed else metadata.swa
        op_metadata = operator_metadata.smla_metadata
        wait_for_device_metadata(
            DeviceMetadataStage.ATTENTION,
            id(op_metadata),
        )
        swa_cache = attn.dsa_attn.swa_cache_layer.kv_cache[0]
        if metadata.swa.replay_block_table is not None:
            # Rebase only SWA: A3 CSA cannot mask its missing prefix with
            # sparse ori indices. Compressed KV retains its causal coordinates.
            swa_cache = swa_cache[metadata.swa.replay_cache_blocks, metadata.swa.replay_cache_offsets]
            swa_cache = swa_cache.reshape(-1, metadata.swa.storage_block_size, 1, swa_cache.shape[-1])
            ori_block_table = metadata.swa.replay_block_table
            seq_lens = metadata.swa.replay_seq_lens
        output, _ = torch.ops._C_ascend.npu_sparse_flash_mla(
            q,
            ori_kv=swa_cache,
            cmp_kv=source_cache,
            ori_sparse_indices=metadata.swa.ori_sparse_indices,
            ori_topk_length=metadata.swa.ori_topk_length,
            cmp_sparse_indices=cmp_indices,
            ori_block_table=ori_block_table,
            cmp_block_table=cmp_block_table,
            cu_seqlens_q=query_start_loc,
            seqused_ori_kv=seq_lens,
            seqused_cmp_kv=cmp_seq_lens,
            cmp_residual_kv=cmp_residual,
            sinks=attn.attn_sink,
            metadata=op_metadata,
            softmax_scale=attn.softmax_scale,
            cmp_ratio=ratio,
            ori_mask_mode=metadata.swa.ori_mask_mode,
            cmp_mask_mode=3 if has_compressed else 0,
            ori_win_left=metadata.swa.ori_win_left,
            ori_win_right=metadata.swa.ori_win_right,
            layout_q="TND",
            layout_kv="PA_BBND",
            topk_value_mode=1,
            return_softmax_lse=False,
        )
        return output

    @staticmethod
    def _stage_tree_plane(plan, workspace, name, metadata, cache, values, ratio, *, populate=None):
        """Bind dense private rows to the existing freeze/commit descriptor ABI."""
        from vllm_ascend.worker.v2.spec_decode.tree import chain_pack

        # Shared views can have the same storage but different byte offsets.
        # Aliased SWA layers can also share storage across distinct host groups.
        key = (
            cache.untyped_storage().data_ptr(),
            cache.storage_offset() * cache.element_size(),
            cache.shape,
            cache.stride(),
            cache.dtype,
            ratio,
            name,
        )
        planes = plan.setdefault("v41_planes", {})
        if key not in planes:
            shape = (plan["n"], *cache.shape[2:])
            rows = workspace.buffers.acquire("v41_nodes", shape, cache.dtype, cache.device)
            if populate is None:
                rows.copy_(values.view(shape))
            else:
                populate(rows)
            chain_pack.register_tree_cache_commit(
                cache,
                rows,
                metadata.block_table[: plan["n_req"]].contiguous(),
                ratio,
                cache_group_key=name,
            )
            planes[key] = rows
        return planes[key]

    def _tree_long_source(self, attn, hidden, cos, sin, metadata, plan, workspace):
        from vllm_ascend.worker.v2.spec_decode.tree import chain_pack

        ratio = self.role.compress_ratio
        compressor = attn.compressor
        cache = attn.long_kv_cache.kv_cache[0]
        keys = attn.indexer.k_cache.kv_cache[0]
        if ratio == 2:
            # C2 owns the read-only ring gather, normalization and deferred
            # projected-state record. Never call the linear ring writer here.
            layout = chain_pack._LAYOUT
            n_req = plan["n_req"]
            ring_block_ids = metadata.compressor.state.block_table[:n_req, 0].contiguous()
            x = hidden.float()
            if _A5_C2_ENABLED and compressor.wkv.bias is None and compressor.wgate.bias is None:
                c2_kv, c2_score = _a5_c2_proj(x, compressor.wkv.weight, compressor.wgate.weight)
            else:
                c2_kv, c2_score = compressor.wkv(x), compressor.wgate(x)
            latent, _ = compressor.pool_projected_tree(
                c2_kv,
                c2_score,
                layout["parents"][:n_req].contiguous(),
                layout["depths"][:n_req].contiguous(),
                plan["req_ids"],
                plan["prefix_lens"],
                ring_block_ids,
                plan["query_start_loc"],
            )
            chain_pack.register_c2_ring_commit(compressor, ring_block_ids)
            # C2 uses the first position in the pair. Linear slot metadata
            # cannot describe siblings at the same absolute position.
            pos = (plan["start"] + plan["depths"] - 1).clamp_min(0).long()
            full_cos, full_sin = get_full_cos_and_sin_dsa_for_layer(attn.rotary_emb.layername)
            cos, sin = full_cos.index_select(0, pos), full_sin.index_select(0, pos)
        else:
            latent = compressor(hidden)

        projected = attn.indexer.project_tree_keys(latent, cos, sin)
        index_nodes = tuple(
            self._stage_tree_plane(plan, workspace, self.index_k_source_prefix, metadata.indexer.cache, k, v, ratio)
            for k, v in zip(keys, projected)
        )
        latent = latent.view(-1, 1, attn.head_dim)
        self._apply_rotary(attn, latent, cos, sin)
        long_nodes = self._stage_tree_plane(
            plan, workspace, self.long_kv_source_prefix, metadata.attention, cache, latent, ratio
        )
        return cache, long_nodes, keys, index_nodes

    @staticmethod
    def _tree_mla_inputs(plan, workspace, q, slots, lengths, ratio, table, history, nodes,
                         *, use_shared=False, single_sequence=False):
        """Rebase each selected list into PA pages (shared or persistent gather)."""
        if os.getenv("VLLM_TREE_P0_SHARED", "1") != "0":
            from vllm_ascend.ops.triton.spec_decode.tree.dsa_v41_tree_p0 import tree_mla_inputs
            return tree_mla_inputs(
                plan, workspace, q, slots, lengths, ratio, table, history, nodes,
                use_shared=use_shared, single_sequence=single_sequence,
            )
        from vllm_ascend.ops.triton.spec_decode.tree.dsa_v41_tree import gather_tree_rows

        n, heads, dim = q.shape
        width = slots.shape[-1]
        blocks = width // 128
        key = ("v41_pages", width)
        shared = plan["query_metadata"]
        if key not in shared:
            pages = workspace.buffers.acquire("v41_mla", (n * blocks, 128, 1, dim), history.dtype, q.device)
            page_table = torch.arange(n * blocks, dtype=torch.int32, device=q.device).view(n, blocks)
            shared[key] = pages, page_table
        pages, page_table = shared[key]
        gather_tree_rows(plan, slots, ratio, table, history, nodes, pages)
        schedule_key = ("v41_mla", heads, dim, width, id(lengths))
        if schedule_key in shared:
            return shared[schedule_key]
        lanes = torch.arange(width, dtype=torch.int32, device=q.device)
        local = torch.where(lanes < lengths, lanes, -1).unsqueeze(1)
        common = dict(
            cu_seqlens_q=plan["query_cu"],
            seqused_ori_kv=torch.full_like(lengths.view(-1), width),
            ori_topk_length=lengths,
            cmp_ratio=0,
            ori_mask_mode=0,
            cmp_mask_mode=0,
            ori_win_left=0,
            ori_win_right=0,
            layout_q="TND",
            layout_kv="PA_BBND",
        )
        schedule = torch.ops._C_ascend.npu_sparse_flash_mla_metadata(
            heads,
            1,
            dim,
            batch_size=n,
            max_seqlen_q=1,
            max_seqlen_ori_kv=width,
            max_seqlen_cmp_kv=0,
            ori_topk=width,
            cmp_topk=0,
            has_ori_kv=True,
            has_cmp_kv=False,
            **common,
        )
        shared[schedule_key] = dict(
            ori_kv=pages,
            ori_block_table=page_table,
            ori_sparse_indices=local,
            metadata=schedule,
            topk_value_mode=1,
            return_softmax_lse=True,
            **common,
        )
        return shared[schedule_key]

    def _tree_long_source_a5(self, attn, hidden, cos, sin, metadata, plan, workspace, scratch_base):
        from vllm_ascend.ops.triton.spec_decode.tree.a5_packed_pages import (
            allocate_a5_scratch_plane,
        )
        from vllm_ascend.worker.v2.spec_decode.tree import chain_pack

        enabled = _op_b_enabled()
        shared = plan["query_metadata"]
        ratio = self.role.compress_ratio
        n = plan["n"]
        n_req = plan["n_req"]
        compressor = attn.compressor
        long_cache = attn.long_kv_cache.kv_cache[0]
        k_cache, s_cache = attn.indexer.k_cache.kv_cache[0]
        folded_cache = (
            attn.indexer.k_cache_folded.kv_cache[0]
            if getattr(attn.indexer, "k_cache_folded", None) is not None
            else None
        )
        if ratio == 2:
            layout = chain_pack._LAYOUT
            ring_table = metadata.compressor.state.block_table
            if enabled:
                ring_block_ids = _a5_table_rows(shared, ring_table[:, :1], n_req).view(-1)
                if "a5_c2_layout" not in shared:
                    shared["a5_c2_layout"] = (
                        layout["parents"][:n_req].contiguous(), layout["depths"][:n_req].contiguous()
                    )
                parents, depths = shared["a5_c2_layout"]
            else:
                ring_block_ids = ring_table[:n_req, 0].contiguous()
                parents, depths = layout["parents"][:n_req].contiguous(), layout["depths"][:n_req].contiguous()
            x = hidden.float()
            if _A5_C2_ENABLED and compressor.wkv.bias is None and compressor.wgate.bias is None:
                c2_kv, c2_score = _a5_c2_proj(x, compressor.wkv.weight, compressor.wgate.weight)
            else:
                c2_kv, c2_score = compressor.wkv(x), compressor.wgate(x)
            latent, _ = compressor.pool_projected_tree(
                c2_kv,
                c2_score,
                parents,
                depths,
                plan["req_ids"],
                plan["prefix_lens"],
                ring_block_ids,
                plan["query_start_loc"],
            )
            chain_pack.register_c2_ring_commit(compressor, ring_block_ids)
            full_cos, full_sin = get_full_cos_and_sin_dsa_for_layer(attn.rotary_emb.layername)
            rope_key = ("a5_c2_rope", id(full_cos), id(full_sin))
            if enabled and rope_key in shared:
                cos, sin = shared[rope_key]
            else:
                pos = (plan["start"] + plan["depths"] - 1).clamp_min(0).long()
                cos, sin = full_cos.index_select(0, pos), full_sin.index_select(0, pos)
                if enabled:
                    shared[rope_key] = cos, sin
        else:
            latent = compressor(hidden)

        storage_bs = int(long_cache.shape[1])
        plane_key = (
            "a5_long",
            long_cache.untyped_storage().data_ptr(),
            long_cache.storage_offset(),
            self.long_kv_source_prefix,
        )
        long_alloc = allocate_a5_scratch_plane(
            plan, long_cache, plane_key, storage_bs, scratch_base=scratch_base
        )
        flat_slots, coords_2d = _a5_write_slots(plan, workspace, long_alloc, ratio, enabled)

        # Quantize & write MXFP4 index K/scale into the same scratch pages (disjoint intra-page offset).
        idx_key = attn.indexer.k_norm(attn.indexer.wk(latent)).view(-1, 1, attn.indexer.width)
        DeviceOperator.apply_partial_rotary_inplace(
            idx_key, cos, sin, start=attn.indexer.width - attn.indexer.rope_width, end=attn.indexer.width
        )
        attn.packed_cache_ops.write_index_cache((k_cache, s_cache), coords_2d, idx_key.squeeze(1))

        # Apply forward RoPE and write MXFP4 compressed long KV into scratch pages.
        latent = latent.view(-1, 1, attn.head_dim)
        self._apply_rotary(attn, latent, cos, sin)
        attn.packed_cache_ops.write_attention_cache(
            long_cache, flat_slots, latent.view(n, attn.head_dim), kind="cmp"
        )

        # Register accepted-branch direct byte-copy commits (and post-commit folded refresh if candidate source).
        long_table, index_table = metadata.attention.block_table, metadata.indexer.cache.block_table
        long_bt = _a5_table_rows(shared, long_table, n_req) if enabled else long_table[:n_req].contiguous()
        idx_bt = _a5_table_rows(shared, index_table, n_req) if enabled else index_table[:n_req].contiguous()
        chain_pack.register_a5_scratch_commit(
            long_cache, long_alloc, long_bt, ratio, cache_group_key=self.long_kv_source_prefix
        )
        chain_pack.register_a5_scratch_commit(
            k_cache, long_alloc, idx_bt, ratio, cache_group_key=self.index_k_source_prefix
        )
        chain_pack.register_a5_scratch_commit(
            s_cache, long_alloc, idx_bt, ratio, cache_group_key=self.index_k_source_prefix
        )
        if folded_cache is not None:
            chain_pack.register_a5_folded_commit(k_cache, s_cache, folded_cache, idx_bt, ratio)

        # Fixed-tail-column verification block table [n_req, W_cmp + 1] in workspace-owned buffer.
        w_cmp = int(metadata.attention.block_table.shape[1])
        cmp_bt = _a5_verify_table(plan, workspace, long_table, long_alloc, "a5_cmp_bt", enabled)
        return long_cache, (k_cache, s_cache, folded_cache), long_alloc, cmp_bt, w_cmp

    def _forward_tree_a5(self, attn, hidden_states, metadata, output):
        from vllm_ascend.ops import packaged_attention as packaged_ops
        from vllm_ascend.ops.triton.spec_decode.tree.a5_packed_pages import (
            allocate_a5_scratch_plane,
            build_a5_tree_ori_indices,
        )
        from vllm_ascend.worker.v2.spec_decode.tree import chain_pack
        from vllm_ascend.worker.v2.spec_decode.tree.node_pool import node_workspace

        enabled = _op_b_enabled()
        plan = chain_pack._build_plan(hidden_states.shape[0], hidden_states.device)
        workspace = node_workspace(self, plan)
        shared = plan["query_metadata"]
        n = plan["n"]
        n_req = plan["n_req"]
        scratch_base = int((chain_pack._LAYOUT or {}).get("a5_scratch_base", 0))
        if scratch_base <= 0:
            raise RuntimeError("A5 tree verification requires a5_scratch_base > 0 in tree layout")

        hidden = hidden_states[:n]
        if not plan["hidden_slice_ok"]:
            hidden = hidden.index_select(0, plan["hidden_ids"])
        cos, sin = metadata.rope(attn.rotary_emb.layername, n)

        use_tree_overlap = False
        if _A5_TREE_DSA_OVERLAP and getattr(self, "multistream_dsv4_dsa_overlap", False):
            v1_impl = getattr(
                getattr(getattr(attn, "dsa_attn", None), "dsa_attn", None),
                "impl",
                None,
            )
            use_tree_overlap = (
                v1_impl is not None
                and hasattr(v1_impl, "cv_wq_a")
                and hasattr(v1_impl, "cv_wkv")
                and hasattr(v1_impl, "cv_wq_b")
                and all(
                    callable(getattr(proj, "quantize", None))
                    and callable(getattr(proj, "matmul", None))
                    for proj in (v1_impl.cv_wq_a, v1_impl.cv_wkv, v1_impl.cv_wq_b)
                )
                and all(
                    hasattr(proj, "_quant_method") and hasattr(proj, "_has_communication")
                    for proj in (v1_impl.cv_wq_a, v1_impl.cv_wkv)
                )
            )

        if not use_tree_overlap:
            q, qr, kv = self._project_q_kv(attn, hidden, cos, sin)

        # 1. SWA packed scratch plane (MXFP8, 544B/row)
        swa_cache = attn.dsa_attn.swa_cache_layer.kv_cache[0]
        swa_bs = int(swa_cache.shape[1])
        swa_plane_key = (
            "a5_swa",
            swa_cache.untyped_storage().data_ptr(),
            swa_cache.storage_offset(),
            self.swa_prefix,
        )
        swa_alloc = allocate_a5_scratch_plane(
            plan, swa_cache, swa_plane_key, swa_bs, scratch_base=scratch_base
        )
        swa_written = plan.setdefault("a5_written_planes", set())
        write_swa = swa_plane_key not in swa_written
        flat_slots = None
        if write_swa:
            flat_slots, _ = _a5_write_slots(plan, workspace, swa_alloc, 0, enabled)

        if use_tree_overlap:
            q, qr, aux_done, aux_keepalive = self._multistream_tree_preprocess_a5(
                attn, hidden, cos, sin, swa_cache, flat_slots, write_swa
            )
            w_swa = int(metadata.swa.block_table.shape[1])
            ori_bt = _a5_verify_table(
                plan, workspace, metadata.swa.block_table, swa_alloc, "a5_swa_bt", enabled
            )
            if aux_done is not None:
                torch.npu.current_stream().wait_event(aux_done)
            del aux_keepalive
        elif write_swa:
            attn.packed_cache_ops.write_attention_cache(
                swa_cache, flat_slots, kv.view(n, attn.head_dim), kind="win"
            )

        if write_swa:
            chain_pack.register_a5_scratch_commit(
                swa_cache,
                swa_alloc,
                _a5_table_rows(shared, metadata.swa.block_table, n_req)
                if enabled else metadata.swa.block_table[:n_req].contiguous(),
                0,
                cache_group_key=self.swa_prefix,
            )
            swa_written.add(swa_plane_key)

        if not use_tree_overlap:
            w_swa = int(metadata.swa.block_table.shape[1])
            ori_bt = _a5_verify_table(
                plan, workspace, metadata.swa.block_table, swa_alloc, "a5_swa_bt", enabled
            )

        ori_key = ("a5_ori_idx", w_swa, swa_alloc.lane_stride, swa_bs, attn.window_size)
        if ori_key not in shared:
            _valid_num_nodes = plan.get("num_nodes") if _A5_TREE_VALID_MASK else None
            _valid_attn_scale = None
            if _A5_IDLE_DP_ZERO_ATTN:
                from vllm_ascend.ascend_forward_context import get_a5_idle_dp_attn_scale
                _valid_attn_scale = get_a5_idle_dp_attn_scale(q.device)
            _ori_indices, _ori_lengths = build_a5_tree_ori_indices(
                plan,
                w_swa,
                swa_alloc.lane_stride,
                storage_bs=swa_bs,
                window_size=attn.window_size,
                num_nodes=_valid_num_nodes,
                attn_scale=_valid_attn_scale if _A5_TREE_VALID_MASK else None,
            )
            if not _A5_TREE_VALID_MASK and _A5_IDLE_DP_ZERO_ATTN and _valid_attn_scale is not None:
                _ori_lengths = _ori_lengths * _valid_attn_scale
            shared[ori_key] = (_ori_indices, _ori_lengths)
        ori_indices, ori_lengths = shared[ori_key]

        # 2. Optional Long-Context (C2 / C1) packed scratch plane + MXFP4 Indexer
        cmp_cache = cmp_bt = cmp_indices = cmp_lengths = None
        if self.role.has_long_context:
            source_key = ("a5_source", self.long_kv_source_prefix)
            if self.role.is_kv_source:
                shared[source_key] = self._tree_long_source_a5(
                    attn, hidden, cos, sin, metadata, plan, workspace, scratch_base
                )
            cmp_cache, idx_caches, long_alloc, cmp_bt, w_cmp = shared[source_key]
            if self.role.is_index_source:
                _valid_num_nodes = plan.get("num_nodes") if _A5_TREE_VALID_MASK else None
                _valid_attn_scale = None
                if _A5_IDLE_DP_ZERO_ATTN:
                    from vllm_ascend.ascend_forward_context import get_a5_idle_dp_attn_scale
                    _valid_attn_scale = get_a5_idle_dp_attn_scale(q.device)
                _cmp_indices, _cmp_lengths = attn.indexer.select_tree_a5(
                    hidden,
                    qr,
                    cos,
                    sin,
                    idx_caches,
                    metadata.indexer.cache.block_table,
                    long_alloc,
                    w_cmp,
                    self.role,
                    self.topology,
                    plan,
                    num_nodes=_valid_num_nodes,
                    attn_scale=_valid_attn_scale if _A5_TREE_VALID_MASK else None,
                )
                if not _A5_TREE_VALID_MASK and _A5_IDLE_DP_ZERO_ATTN and _cmp_lengths is not None and _valid_attn_scale is not None:
                    _cmp_lengths = _cmp_lengths * _valid_attn_scale
                shared["a5_long_sel"] = (_cmp_indices, _cmp_lengths)
            cmp_indices, cmp_lengths = shared["a5_long_sel"]

        # 3. Single-pass Dual-KV mixed_quant_sparse_flash_mla (split_kv=False shared metadata)
        smla_key = ("a5_smla_meta", n, n_req)
        if _STATIC_SMLA_META and n_req == 1:
            if smla_key not in shared:
                shared[smla_key] = _get_a5_static_smla_metadata(
                    attn, n, n_req, plan["query_start_loc"], q.device
                )
            smla_meta = shared[smla_key]
        else:
            if smla_key not in shared:
                dummy_len = torch.zeros((n, 1), dtype=torch.int32, device=q.device)
                shared[smla_key] = attn.packed_cache_ops.build_smla_metadata(
                    dummy_len, plan["query_start_loc"], split_kv=False
                )
            smla_meta = shared[smla_key]

        result, _ = packaged_ops.mixed_quant_sparse_flash_mla(
            q,
            ori_kv=swa_cache,
            cmp_kv=cmp_cache,
            ori_sparse_indices=ori_indices,
            cmp_sparse_indices=cmp_indices,
            ori_block_table=ori_bt,
            cmp_block_table=cmp_bt,
            cu_seqlens_q=plan["query_start_loc"],
            seqused_ori_kv=None,
            seqused_cmp_kv=None,
            ori_topk_length=ori_lengths,
            cmp_topk_length=cmp_lengths,
            sinks=_a5_sinks(attn) if enabled else attn.attn_sink.detach().float().contiguous(),
            metadata=smla_meta,
            quant_mode=1,
            softmax_scale=attn.softmax_scale,
            layout_q="TND",
            layout_kv="PA_BBND",
            return_softmax_lse=False,
        )
        self._apply_rotary(attn, result, cos, sin, inverse=True)
        if not plan["hidden_slice_ok"]:
            scattered = result.new_zeros((hidden_states.shape[0], result.shape[1], result.shape[2]))
            scattered.index_copy_(0, plan["hidden_ids"], result)
            result = scattered
        return self._project_output(attn, result, hidden_states, metadata, projected=output)

    def _forward_tree(self, attn, hidden_states, metadata, output):
        from vllm_ascend.ops.triton.spec_decode.tree.dsa_v41_tree import (
            build_tree_swa_indices_triton,
            tree_sparse_flash_mla,
        )
        from vllm_ascend.ops.triton.spec_decode.tree.dsa_v41_tree_p0 import (
            build_tree_cmp_short_shared_indices_triton,
            build_tree_swa_shared_indices_triton,
        )
        from vllm_ascend.ops.triton.spec_decode.tree.fused_tree_ops import (
            lse_merge_and_inv_rope_triton,
        )
        from vllm_ascend.worker.v2.spec_decode.tree import chain_pack
        from vllm_ascend.worker.v2.spec_decode.tree.node_pool import node_workspace

        if getattr(attn, "enable_dsa_cp", False):
            raise NotImplementedError("V4.1 tree verification requires local queries (DSA CP unsupported)")
        if getattr(attn, "packed_cache_ops", None) is not None:
            return self._forward_tree_a5(attn, hidden_states, metadata, output)
        plan = chain_pack._build_plan(hidden_states.shape[0], hidden_states.device)
        workspace = node_workspace(self, plan)
        shared = plan["query_metadata"]
        hidden = hidden_states[: plan["n"]]
        if not plan["hidden_slice_ok"]:
            hidden = hidden.index_select(0, plan["hidden_ids"])
        cos, sin = metadata.rope(attn.rotary_emb.layername, plan["n"])
        from vllm_ascend import envs

        o3 = envs.VLLM_ASCEND_TREE_O3_OPT
        if o3 and hidden.device.type == "npu" and hidden.dtype == torch.bfloat16 and (
            plan["n_req"] == 1 and plan["n"] in (16, 24)
            and attn.nope_head_dim == 448 and attn.head_dim == 512
        ):
            from vllm_ascend.ops.triton.spec_decode.tree.o3 import can_fuse, joint

            # Defer only the two forward rotations. Preserve projection dtypes.
            qr = attn.q_norm(attn.wq_a(hidden))
            q = attn.wq_b(qr).unflatten(-1, (-1, attn.head_dim))
            kv = attn.kv_norm(attn.wkv(hidden)).view(-1, 1, attn.head_dim)
            swa = attn.dsa_attn.swa_cache_layer.kv_cache[0]
            rotated = False

            def populate(rows):
                nonlocal rotated
                if can_fuse(q, kv, cos, sin, rows):
                    joint(q, kv, cos, sin, rows)
                else:
                    self._apply_rotary(attn, q, cos, sin)
                    self._apply_rotary(attn, kv, cos, sin)
                    rows.copy_(kv.view(rows.shape))
                rotated = True

            swa_nodes = self._stage_tree_plane(
                plan, workspace, self.swa_prefix, metadata.swa, swa, kv, 0, populate=populate
            )
            if not rotated:
                # An aliased plane already owns its staged KV. Only Q is consumed.
                self._apply_rotary(attn, q, cos, sin)
            q = q.to(hidden.dtype)
        else:
            q, qr, kv = self._project_q_kv(attn, hidden, cos, sin)
            swa = attn.dsa_attn.swa_cache_layer.kv_cache[0]
            swa_nodes = self._stage_tree_plane(plan, workspace, self.swa_prefix, metadata.swa, swa, kv, 0)
        if (
            os.getenv("VLLM_TREE_1PASS_MLA", "1") != "0"
            and q.device.type == "npu"
            and q.dtype == torch.bfloat16
            and q.shape[-1] == 512
            and plan["n_req"] == 1
            and 0 < plan["n"] <= 128
        ):
            from vllm_ascend.ops.triton.spec_decode.tree.o1_private import build_o1_inputs

            has_long = self.role.has_long_context
            max_kv = plan.get("max_kv")
            bounded = type(max_kv) is int and max_kv >= 0
            short_long = bounded and max_kv <= 512
            source_id = ratio = table = cache = nodes = slots = lengths = None
            if has_long:
                source = ("v41_source", self.long_kv_source_prefix)
                if self.role.is_kv_source:
                    shared[source] = self._tree_long_source(
                        attn, hidden, cos, sin, metadata, plan, workspace
                    )
                if self.role.is_index_source:
                    cache, nodes, keys, index_nodes = shared[source]
                    table = metadata.attention.block_table
                    ratio = self.role.compress_ratio
                    if ratio not in (1, 2):
                        raise ValueError("V4.1 Long source must be C1 or C2")
                    short_long = bounded and max_kv // ratio <= 512
                    source_id = shared.get("v41_1pass_source_count", 0)
                    shared["v41_1pass_source_count"] = source_id + 1
                    if not short_long:
                        slots, lengths = attn.indexer.select_tree(
                            hidden,
                            qr,
                            cos,
                            sin,
                            keys,
                            index_nodes,
                            metadata.indexer.cache.block_table,
                            self.role,
                            self.topology,
                            plan,
                        )
            inputs = build_o1_inputs(
                plan,
                workspace,
                q,
                metadata.swa.block_table,
                swa,
                swa_nodes,
                short_long=short_long,
                enabled=envs.VLLM_ASCEND_TREE_O1_PRIVATE,
                o3=o3,
                compact_swa=envs.VLLM_ASCEND_TREE_O2_SWA,
                has_long_context=has_long,
                index_source_id=source_id,
                ratio=ratio,
                long_table=table,
                long_history=cache,
                long_nodes=nodes,
                long_slots=slots,
                long_len=lengths,
            )
            result, _ = torch.ops._C_ascend.npu_sparse_flash_mla(
                q, sinks=attn.attn_sink.float(), softmax_scale=attn.softmax_scale, **inputs
            )
            self._apply_rotary(attn, result, cos, sin, inverse=True)
            if not plan["hidden_slice_ok"]:
                scattered = result.new_zeros((hidden_states.shape[0], result.shape[1], result.shape[2]))
                scattered.index_copy_(0, plan["hidden_ids"], result)
                result = scattered
            return self._project_output(attn, result, hidden_states, metadata, projected=output)

        use_p0 = os.getenv("VLLM_TREE_P0_SHARED", "1") != "0"
        one = use_p0 and plan["n_req"] == 1 and 0 < plan["n"] <= 128
        packed = one and (os.getenv("VLLM_TREE_P0_PACKED", "0") == "1" or plan.get("p0_single_sequence", False) is True)
        swa_key = ("v41_swa", one)
        if swa_key not in shared:
            shared[swa_key] = (
                build_tree_swa_shared_indices_triton(plan) if one else build_tree_swa_indices_triton(plan)
            )
        swa_inputs = self._tree_mla_inputs(
            plan, workspace, q, *shared[swa_key], 1, metadata.swa.block_table, swa, swa_nodes,
            use_shared=one, single_sequence=packed,
        )
        sinks = attn.attn_sink.float()
        long_inputs = neg_sinks = None
        if self.role.has_long_context:
            source = ("v41_source", self.long_kv_source_prefix)
            if self.role.is_kv_source:
                shared[source] = self._tree_long_source(attn, hidden, cos, sin, metadata, plan, workspace)
            # The model only owns physical K on KV sources. Later C1 index
            # sources project new Q/weights against layer 20's staged K.
            if self.role.is_index_source:
                cache, nodes, keys, index_nodes = shared[source]
                ratio = self.role.compress_ratio
                max_kv = plan.get("max_kv")
                short = (
                    one
                    and type(max_kv) is int
                    and max_kv >= 0
                    and ratio in (1, 2)
                    and max_kv // ratio <= 512
                )
                if short:
                    key = ("v41_short_shared", ratio)
                    if key not in shared:
                        shared[key] = build_tree_cmp_short_shared_indices_triton(plan, ratio)
                    slots, lengths = shared[key]
                else:
                    slots, lengths = attn.indexer.select_tree(
                        hidden,
                        qr,
                        cos,
                        sin,
                        keys,
                        index_nodes,
                        metadata.indexer.cache.block_table,
                        self.role,
                        self.topology,
                        plan,
                    )
                shared["v41_long"] = self._tree_mla_inputs(
                    plan,
                    workspace,
                    q,
                    slots,
                    lengths,
                    ratio,
                    metadata.attention.block_table,
                    cache,
                    nodes,
                    use_shared=short,
                    single_sequence=packed and short,
                )
            long_inputs = shared["v41_long"]
            if "v41_neg_sinks" not in shared:
                # Warmup and graph capture use the same persistent sink.
                if not hasattr(self, "_tree_neg_sinks"):
                    self._tree_neg_sinks = torch.full_like(sinks, -1e9)
                shared["v41_neg_sinks"] = self._tree_neg_sinks
            neg_sinks = shared["v41_neg_sinks"]
        fuse_merge_rope = (
            long_inputs is not None
            and os.getenv("VLLM_TREE_P1_MERGE_ROPE", "1") != "0"
            and attn.nope_head_dim == 448
            and attn.head_dim == 512
        )
        if fuse_merge_rope:
            mla = torch.ops._C_ascend.npu_sparse_flash_mla
            first, lse1 = mla(q, sinks=sinks, softmax_scale=attn.softmax_scale, **swa_inputs)
            assert neg_sinks is not None
            second, lse2 = mla(q, sinks=neg_sinks, softmax_scale=attn.softmax_scale, **long_inputs)
            result = lse_merge_and_inv_rope_triton(
                first,
                lse1,
                second,
                lse2,
                long_inputs["ori_topk_length"],
                cos,
                sin,
                torch.empty_like(first, memory_format=torch.contiguous_format),
                nope_dim=attn.nope_head_dim,
                round_before_rope=os.getenv("VLLM_TREE_P1_ROUND_FIRST", "1") == "1",
            )
        else:
            result = tree_sparse_flash_mla(q, attn.softmax_scale, sinks, swa_inputs, long_inputs, neg_sinks)
            self._apply_rotary(attn, result, cos, sin, inverse=True)
        if not plan["hidden_slice_ok"]:
            scattered = result.new_zeros((hidden_states.shape[0], result.shape[1], result.shape[2]))
            scattered.index_copy_(0, plan["hidden_ids"], result)
            result = scattered
        return self._project_output(attn, result, hidden_states, metadata, projected=output)

    @staticmethod
    def update_graph_params(*args, **kwargs):
        """V4.1 owns stable metadata buffers; no backend pointer patch is needed."""
        return None

    def forward(self, attn, positions, hidden_states, output: torch.Tensor | None = None):
        # The custom-op caller provides a graph-stable output buffer.  Write
        # O-projection results into it directly instead of materializing a
        # second full hidden-state tensor and copying it at the graph boundary.
        if output is None:
            output = torch.empty_like(hidden_states)
        forward_context = get_forward_context()
        if forward_context.attn_metadata is None:
            projector = attn.dsa_attn.dsa_attn.impl
            output.zero_()
            if oproj_tp_enable():
                capacity = (
                    projector._oproj_send_buf.shape[1]
                    if hasattr(projector, "_oproj_send_buf")
                    else get_potential_max_tokens()
                )
                profile_tokens = min(hidden_states.shape[0], capacity)
                o_proj_input = hidden_states.new_zeros((profile_tokens, attn.n_local_heads, attn.head_dim))
                projector._forward_o_proj(o_proj_input, output[:profile_tokens])
            elif getattr(projector, "enable_pcp_o_proj_weight_sharding", False):
                # Match V4 profiling: exercise OTP communication buffers or
                # PCP resident weight shards before graph capture.
                o_proj_input = hidden_states.new_zeros((hidden_states.shape[0], attn.n_local_heads, attn.head_dim))
                projector._forward_o_proj(o_proj_input, output)
            return output
        if chain_layout_active():
            from vllm_ascend.worker.v2.spec_decode.tree import chain_pack

            mixed = (chain_pack._LAYOUT or {}).get("mixed_batch")
            if mixed is not None:
                output.zero_()
                for phase_idx, phase in ((1, mixed.prefill), (0, mixed.decode)):
                    if phase.num_reqs == 0:
                        continue
                    phase_meta = self._get_layer_metadata(forward_context.attn_metadata, tree_phase=phase_idx)
                    phase_hidden = hidden_states.index_select(0, phase.token_indices)
                    phase_out = torch.empty_like(phase_hidden)
                    if phase.prefilling:
                        with chain_pack.linear_prefill_scope():
                            q, qr, prepared_indexer = self._prepare_inputs_and_caches(
                                attn, phase_hidden, phase_meta, forward_context.attn_metadata
                            )
                            num_tokens = phase_meta.swa.num_actual_tokens
                            if num_tokens:
                                pos = phase_meta.positions[:num_tokens]
                                cos, sin = phase_meta.rope(attn.rotary_emb.layername, num_tokens)
                                compressed_indices = self._select_sparse_indices(
                                    attn, phase_hidden, qr, pos, cos, sin, phase_meta, prepared_indexer
                                )
                                attn_out = self._forward_attention(attn, q, phase_meta, compressed_indices)
                                AscendDSAV41Impl._apply_rotary(attn, attn_out, cos, sin, inverse=True)
                            else:
                                heads = attn.n_heads if getattr(attn, "enable_dsa_cp", False) else attn.n_local_heads
                                attn_out = phase_hidden.new_empty((0, heads, attn.head_dim))
                            self._project_output(attn, attn_out, phase_hidden, phase_meta, projected=phase_out)
                    else:
                        self._forward_tree(attn, phase_hidden, phase_meta, phase_out)
                    output.index_copy_(0, phase.token_indices, phase_out)
                return output
            metadata = self._get_layer_metadata(forward_context.attn_metadata)
            return self._forward_tree(attn, hidden_states, metadata, output)
        metadata = self._get_layer_metadata(forward_context.attn_metadata)
        q, qr, prepared_indexer = self._prepare_inputs_and_caches(
            attn, hidden_states, metadata, forward_context.attn_metadata
        )
        num_tokens = metadata.swa.num_actual_tokens
        if num_tokens:
            positions = metadata.positions[:num_tokens]
            cos, sin = metadata.rope(attn.rotary_emb.layername, num_tokens)
            compressed_indices = self._select_sparse_indices(
                attn, hidden_states, qr, positions, cos, sin, metadata, prepared_indexer
            )
            attention_output = self._forward_attention(attn, q, metadata, compressed_indices)
            AscendDSAV41Impl._apply_rotary(attn, attention_output, cos, sin, inverse=True)
        else:
            heads = attn.n_heads if getattr(attn, "enable_dsa_cp", False) else attn.n_local_heads
            attention_output = hidden_states.new_empty((0, heads, attn.head_dim))
        self._project_output(attn, attention_output, hidden_states, metadata, projected=output)
        return output


class AscendDSAV41MetadataBuilder(AttentionMetadataBuilder[AscendDSAV41Metadata]):
    def __init__(
        self,
        kv_cache_spec,
        layer_names,
        vllm_config,
        device,
        *,
        build_query_metadata=True,
        build_compressor_metadata=True,
    ):
        if (
            isinstance(kv_cache_spec, AscendMLAAttentionSpec)
            and getattr(kv_cache_spec, "model_version", None) == "deepseek_v41"
        ):
            logical_block_size = vllm_config.cache_config.block_size
            if kv_cache_spec.block_size != logical_block_size:
                updates = {"block_size": logical_block_size}
                if "storage_block_size" in kv_cache_spec.__dataclass_fields__:
                    updates["storage_block_size"] = logical_block_size // get_kv_cache_compression_ratio(kv_cache_spec)
                kv_cache_spec = replace(kv_cache_spec, **updates)
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        max_tokens = getattr(vllm_config.scheduler_config, "max_num_batched_tokens", 4096)
        max_reqs = getattr(vllm_config.scheduler_config, "max_num_seqs", 256)
        self._supports_device_ops = getattr(device, "type", "cpu") != "cpu"
        # Allocate both decode and prefill owners before graph capture.
        self._build_query_metadata = build_query_metadata
        self._build_compressor_metadata = build_compressor_metadata
        if isinstance(kv_cache_spec, CircularBufferSpec):
            self._cache_kind = "compressor_state"
        elif isinstance(kv_cache_spec, AscendSlidingWindowMLASpec):
            self._cache_kind = "swa"
        elif isinstance(kv_cache_spec, AscendMLAAttentionSpec):
            # make_folded_index_cache_spec packs eight index rows into one:
            # 8 * (128 / 2 FP4 bytes + 128 / 32 scale bytes) = 544 bytes.
            # Its scales are inline (scale_dim=0), like long KV, so identify
            # this layout first to avoid treating it as compressed long KV.
            if kv_cache_spec.tokens_per_state == 8 and kv_cache_spec.head_size == 544:
                self._cache_kind = "index_k_folded"
            else:
                self._cache_kind = "index_k" if kv_cache_spec.scale_dim else "long_kv"
        else:
            raise TypeError(f"Unsupported V4.1 cache spec: {type(kv_cache_spec).__name__}")
        self._device_backend = DeviceOperator.get_dsv41_packed_cache_ops()
        self._uses_a5_packed_cache = self._device_backend is not None
        text_config = vllm_config.model_config.hf_text_config
        window_size = int(_config_value(text_config, "sliding_window", 0))
        query_metadata_size = V41_METADATA_BUFFER_SIZE if build_query_metadata else 0
        compressor_tokens = max_tokens if build_compressor_metadata else 0
        compressor_reqs = max_reqs if build_compressor_metadata else 0
        self._slot_mapping = torch.full((max_tokens,), -1, dtype=torch.int64, device=device)
        self._slot_mapping_2d = torch.full((max_tokens, 2), -1, dtype=torch.int32, device=device)
        self._flat_slot_mapping = torch.full((max_tokens,), -1, dtype=torch.int64, device=device)
        self._seq_lens = torch.zeros(max_reqs, dtype=torch.int32, device=device)
        self._max_tokens = max_tokens
        self._dspark_swa_indices = None
        self._dspark_swa_lengths = None
        self._cache_seq_lens = torch.zeros(max_reqs, dtype=torch.int32, device=device)
        self._cmp_residual = torch.zeros(max_reqs, dtype=torch.int32, device=device)
        self._smla_metadata = torch.zeros(query_metadata_size, dtype=torch.int32, device=device)
        self._qli_metadata = torch.zeros(query_metadata_size, dtype=torch.int32, device=device)
        if self._supports_device_ops and self._uses_a5_packed_cache and self._cache_kind == "swa":
            self._a5_causal_swa_indices = torch.empty((max_tokens, 1, window_size), dtype=torch.int32, device=device)
            self._a5_causal_swa_lengths = torch.empty((max_tokens, 1), dtype=torch.int32, device=device)
            self._a5_smla_metadata = torch.empty(V41_METADATA_BUFFER_SIZE, dtype=torch.int32, device=device)
            self._a5_smla_length_rows = torch.zeros((max_tokens, 1), dtype=torch.int32, device=device)
        else:
            self._a5_causal_swa_indices = None
            self._a5_causal_swa_lengths = None
            self._a5_smla_metadata = None
            self._a5_smla_length_rows = None
        self._c2_ring_metadata = torch.zeros(5 * compressor_reqs, dtype=torch.int32, device=device)
        self._c2_complete_mask = torch.zeros(compressor_tokens, dtype=torch.bool, device=device)
        self._c2_source_positions = torch.zeros(compressor_tokens, dtype=torch.int64, device=device)
        rope_dim = int(
            _config_value(
                text_config,
                "qk_rope_head_dim",
                _config_value(text_config, "head_dim"),
            )
        )
        c2_rope_rows = compressor_tokens if self._supports_device_ops and self._cache_kind == "compressor_state" else 0
        self._c2_source_cos = torch.ones(
            (c2_rope_rows, 1, 1, rope_dim),
            dtype=torch.float32,
            device=device,
        )
        self._c2_source_sin = torch.zeros_like(self._c2_source_cos)
        self._c2_rope_layer_names = tuple(
            name.removesuffix(".compressor.state_cache") + ".attn"
            for name in layer_names
            if name.endswith(".compressor.state_cache")
        )
        self._c2_full_source_rope: tuple[torch.Tensor, torch.Tensor] | None = None
        self._device_metadata_enabled = False
        # Default to eager preparation. MRV2 temporarily sets this during
        # FULL warmup/capture so producers and consumer waits share one graph.
        self._device_metadata_in_graph = False
        self._device_metadata_tasks: tuple[DeviceMetadataTask, ...] = ()
        self._tree_phase_builders: tuple["AscendDSAV41MetadataBuilder", "AscendDSAV41MetadataBuilder"] | None = None

    @classmethod
    def get_cudagraph_support(
        cls,
        vllm_config: VllmConfig,
        kv_cache_spec,
    ) -> AttentionCGSupport:
        return AttentionCGSupport.UNIFORM_BATCH

    def build_for_cudagraph_capture(
        self,
        common_attn_metadata,
        **kwargs,
    ) -> AscendDSAV41Metadata:
        return self.build(
            common_prefix_len=0,
            common_attn_metadata=common_attn_metadata,
            **kwargs,
        )

    def build_for_drafting(self, common_attn_metadata, draft_index, **kwargs):
        # DSpark issues one eager block per step. Group-local tables and slots
        # remain independent; the builder owns the operator metadata buffers.
        return self.build(0, common_attn_metadata)

    def prepare_source_rope(self) -> None:
        """Validate and cache V4.1 source RoPE tables without async tasks.

        MRV2 keeps metadata tasks synchronous (``_publish_task`` runs them
        inline), so this must NOT flip ``_device_metadata_enabled`` — only
        ``enable_device_metadata`` may turn the async task switch on.
        """
        if self._build_compressor_metadata and self._cache_kind == "compressor_state":
            source_rope = get_full_cos_and_sin_dsa_for_layer(self._c2_rope_layer_names[0])
            self._c2_full_source_rope = source_rope

    def enable_device_metadata(self) -> None:
        self._device_metadata_enabled = True
        self.prepare_source_rope()

    @contextmanager
    def defer_device_metadata(self, *, in_graph: bool = False):
        """Defer this target build without changing the drafter's builder mode."""
        was_enabled = self._device_metadata_enabled
        was_in_graph = self._device_metadata_in_graph
        if in_graph and not self._uses_a5_packed_cache:
            raise ValueError("Captured V4.1 device metadata currently requires the A5 packed-cache backend")
        self.enable_device_metadata()
        self._device_metadata_in_graph = in_graph
        try:
            yield
        finally:
            self._device_metadata_enabled = was_enabled
            self._device_metadata_in_graph = was_in_graph

    def take_device_metadata_tasks(self) -> tuple[DeviceMetadataTask, ...]:
        tasks = self._device_metadata_tasks
        self._device_metadata_tasks = ()
        return tasks

    def _publish_task(
        self,
        shared: dict[str, Any],
        key: str,
        buffer: torch.Tensor,
        stage: DeviceMetadataStage,
        run,
    ) -> torch.Tensor:
        existing = shared.get(key)
        if existing is not None:
            return existing
        shared[key] = buffer
        if self._device_metadata_enabled and not (
            self._device_metadata_in_graph and stage == DeviceMetadataStage.COMPRESSOR
        ):
            self._device_metadata_tasks = (
                *self._device_metadata_tasks,
                DeviceMetadataTask(stage, run, id(buffer)),
            )
        else:
            run()
        return buffer

    def _build_batch_metadata(self, common, num_reqs, num_actual_reqs, num_input_tokens):
        self._seq_lens[:num_reqs].copy_(common.seq_lens[:num_reqs])
        if num_actual_reqs < num_reqs:
            self._seq_lens[num_actual_reqs:num_reqs].zero_()
        seq_lens_cpu = getattr(common, "seq_lens_cpu", None)
        if seq_lens_cpu is None:
            seq_lens_cpu = getattr(common, "_seq_lens_cpu", None)
        max_seq_len = int(getattr(common, "max_seq_len", 0))
        if seq_lens_cpu is not None:
            max_seq_len = int(seq_lens_cpu[:num_actual_reqs].max().item()) if num_actual_reqs else 0
        num_decodes, num_decode_tokens, num_prefills, num_prefill_tokens = _request_counts(common, num_reqs)
        positions = common.positions
        if positions is not None:
            positions = positions[:num_input_tokens].long()
        return dict(
            query_start_loc=common.query_start_loc[: num_reqs + 1],
            query_start_loc_cpu=getattr(common, "query_start_loc_cpu", None),
            seq_lens=self._seq_lens[:num_reqs],
            seq_lens_cpu=seq_lens_cpu,
            positions=positions,
            max_cache_seq_len=max_seq_len,
            num_decodes=num_decodes,
            num_decode_tokens=num_decode_tokens,
            num_prefills=num_prefills,
            num_prefill_tokens=num_prefill_tokens,
        )

    def _build_mixed_tree_metadata(self, common_prefix_len, common_attn_metadata, mixed, fast_build, kwargs):
        from vllm_ascend.worker.v2.spec_decode.tree.chain_pack import linear_prefill_scope

        self._device_metadata_tasks = ()
        if self._tree_phase_builders is None:
            self._tree_phase_builders = tuple(
                AscendDSAV41MetadataBuilder(
                    self.kv_cache_spec,
                    self.layer_names,
                    self.vllm_config,
                    self.device,
                    build_query_metadata=self._build_query_metadata,
                    build_compressor_metadata=self._build_compressor_metadata,
                )
                for _ in range(2)
            )
            for b in self._tree_phase_builders:
                if self._c2_full_source_rope is not None:
                    b._c2_full_source_rope = self._c2_full_source_rope

        shared = kwargs.get("common_v41_metadata")
        batch_shared = kwargs.get("common_v41_batch_metadata")
        shared_phases = shared.setdefault("tree_phase_shared", ({}, {})) if isinstance(shared, dict) else ({}, {})
        batch_phases = (
            batch_shared.setdefault("tree_phase_batch", ({}, {}))
            if isinstance(batch_shared, dict)
            else ({}, {})
        )
        results: list[AscendDSAV41Metadata | None] = []
        for idx, phase in enumerate((mixed.decode, mixed.prefill)):
            if phase.num_reqs == 0:
                results.append(None)
                continue
            phase_common = phase.common_metadata(common_attn_metadata)
            phase_kwargs = dict(kwargs)
            phase_kwargs["tree_phase_build"] = True
            phase_kwargs["num_actual_reqs"] = phase.num_reqs
            phase_kwargs["common_v41_metadata"] = shared_phases[idx]
            phase_kwargs["common_v41_batch_metadata"] = batch_phases[idx]
            builder = self._tree_phase_builders[idx]
            builder._device_metadata_enabled = self._device_metadata_enabled
            builder._device_metadata_in_graph = self._device_metadata_in_graph
            if self._c2_full_source_rope is not None:
                builder._c2_full_source_rope = self._c2_full_source_rope
            if phase.prefilling:
                with linear_prefill_scope():
                    meta = builder.build(common_prefix_len, phase_common, fast_build=fast_build, **phase_kwargs)
            else:
                meta = builder.build(common_prefix_len, phase_common, fast_build=fast_build, **phase_kwargs)
            self._device_metadata_tasks = (*self._device_metadata_tasks, *builder.take_device_metadata_tasks())
            results.append(meta)
        primary = results[0] if results[0] is not None else results[1]
        assert primary is not None
        return replace(primary, tree_phases=(results[0], results[1]))

    def build(
        self,
        common_prefix_len,
        common_attn_metadata,
        fast_build=False,
        **kwargs,
    ):
        tree_phase_build = kwargs.pop("tree_phase_build", False)
        _tree_layout = None
        if not tree_phase_build:
            from vllm_ascend.worker.v2.spec_decode.tree import chain_pack

            _tree_layout = chain_pack._LAYOUT
            mixed = (_tree_layout or {}).get("mixed_batch")
            if mixed is not None:
                return self._build_mixed_tree_metadata(
                    common_prefix_len, common_attn_metadata, mixed, fast_build, kwargs
                )
        self._device_metadata_tasks = ()
        spec = self.kv_cache_spec
        common = common_attn_metadata
        cache_kind = self._cache_kind
        is_compressor_state = cache_kind == "compressor_state"
        ratio = get_kv_cache_compression_ratio(spec)

        storage_block_size = get_storage_block_size(spec)

        num_reqs = int(getattr(common, "num_reqs", common.seq_lens.shape[0]))
        num_actual_reqs = int(kwargs.get("num_actual_reqs", num_reqs))
        num_actual_reqs = min(num_actual_reqs, num_reqs)
        num_input_tokens = int(getattr(common, "num_input_tokens", common.slot_mapping.shape[0]))
        num_actual_tokens = int(getattr(common, "num_actual_tokens", num_input_tokens))
        # FULL graphs consume the runner's persistent padded request buffers.
        # Only tiling metadata is captured. C2 state preparation stays outside
        # the graph, with its actual counts and state-update policy.
        metadata_in_graph = self._device_metadata_in_graph
        metadata_tokens = num_input_tokens if metadata_in_graph else num_actual_tokens
        shared = kwargs.get("common_v41_metadata")
        if shared is None:
            shared = {}
        batch_shared = kwargs.get("common_v41_batch_metadata")
        if batch_shared is None:
            batch_shared = shared

        # The runner resets both dictionaries on each build. Batch values do
        # not depend on physical block IDs; slot mappings remain group-local.
        batch_metadata = batch_shared.get("batch")
        if batch_metadata is None:
            batch_metadata = self._build_batch_metadata(common, num_reqs, num_actual_reqs, num_input_tokens)
            batch_shared["batch"] = batch_metadata
        coordinates = dict(batch_metadata)
        seq_lens = coordinates["seq_lens"]
        positions = coordinates["positions"]
        full_graph_mode = bool(kwargs.get("full_graph_mode", False))
        skip_linear = (
            _A5_TREE_SKIP_LINEAR_METADATA
            and not tree_phase_build
            and self._uses_a5_packed_cache
            and _tree_layout is not None
            and not _tree_layout.get("mixed_batch")
            and (not kwargs.get("for_capture", False) or bool(_tree_layout.get("a5_precapture", False)))
            and coordinates["num_prefills"] == 0
            and bool(getattr(common, "causal", True))
            and common.slot_mapping is not None
            and common.slot_mapping.device.type == "npu"
        )
        # SWA uses original-token coordinates; circular state has no token slots.
        # Long KV and index K are addressed in completed compression groups.
        compressed = cache_kind in {"long_kv", "index_k"}
        if is_compressor_state:
            # State writes use ring ownership metadata; this buffer stays PAD.
            slots = self._slot_mapping[:num_input_tokens]
            flat_slots = None
        elif skip_linear:
            # Pure A5 tree consumes private packed-page tail slots; keep
            # pre-allocated metadata views stable without linear slot-map launches.
            slots = self._slot_mapping_2d[:num_input_tokens]
            flat_slots = self._flat_slot_mapping[:num_input_tokens]
        else:
            # Scope ``shared`` to one framework KV cache group in the model
            # runner. Long KV and Indexer builders with the same physical
            # layout then share one persistent [T, 2] mapping, while every SWA
            # group owns a distinct mapping buffer.
            slot_key = f"slot:coordinates:c{ratio}:b{storage_block_size}"
            flat_slot_key = f"slot:flat:c{ratio}:b{storage_block_size}"
            prepared_slots = shared.get(slot_key)
            prepared_flat_slots = shared.get(flat_slot_key)
            if prepared_slots is None or prepared_flat_slots is None:
                active_slots = common.slot_mapping[:num_input_tokens]
                if self._uses_a5_packed_cache and active_slots.device.type == "npu":
                    assert self._device_backend is not None
                    prepared_slots, prepared_flat_slots = self._device_backend.build_packed_cache_slot_mapping(
                        active_slots,
                        positions,
                        common.query_start_loc,
                        num_input_tokens,
                        num_actual_reqs,
                        num_actual_tokens,
                        storage_block_size,
                        ratio if compressed else 1,
                        skip_update=kwargs.get("skip_ring_state_update", False),
                        coordinates_output=self._slot_mapping_2d[:num_input_tokens],
                        flat_output=self._flat_slot_mapping[:num_input_tokens],
                    )
                else:
                    if compressed and ratio != 1:
                        active_slots = compressed_slot_mapping(active_slots, ratio)
                    valid = active_slots >= 0
                    if compressed and ratio == 2:
                        if kwargs.get("skip_ring_state_update", False):
                            valid.zero_()
                        else:
                            valid_end = common.query_start_loc[num_actual_reqs].clamp_max(num_actual_tokens)
                            valid &= torch.arange(num_input_tokens, device=active_slots.device) < valid_end
                            if positions is not None:
                                valid &= positions.remainder(2) == 1
                    physical = active_slots.clamp_min(0)
                    self._slot_mapping_2d[:num_input_tokens, 0].copy_(
                        torch.where(
                            valid,
                            torch.div(physical, storage_block_size, rounding_mode="floor"),
                            -1,
                        )
                    )
                    self._slot_mapping_2d[:num_input_tokens, 1].copy_(
                        torch.where(valid, physical.remainder(storage_block_size), -1)
                    )
                    self._flat_slot_mapping[:num_input_tokens].copy_(torch.where(valid, active_slots, -1))
                    prepared_slots = self._slot_mapping_2d[:num_input_tokens]
                    prepared_flat_slots = self._flat_slot_mapping[:num_input_tokens]
                shared[slot_key] = prepared_slots
                shared[flat_slot_key] = prepared_flat_slots
            slots = prepared_slots
            flat_slots = prepared_flat_slots
        plane_ratio = ratio if compressed else 1
        coordinates["cache_seq_lens"] = seq_lens
        cmp_residual_buffer = None
        if compressed and ratio == 2:
            compressed_lengths = batch_shared.get("lengths:c2")
            if compressed_lengths is None:
                torch.div(seq_lens, ratio, rounding_mode="floor", out=self._cache_seq_lens[:num_reqs])
                torch.remainder(seq_lens, ratio, out=self._cmp_residual[:num_reqs])
                compressed_lengths = (self._cache_seq_lens[:num_reqs], self._cmp_residual[:num_reqs])
                batch_shared["lengths:c2"] = compressed_lengths
            coordinates["cache_seq_lens"], cmp_residual_buffer = compressed_lengths
        # Capture the indexer path even when a dummy C2 decode has no
        # completed compression group. Device cache lengths remain exact.
        if full_graph_mode and compressed:
            coordinates["max_cache_seq_len"] = max(plane_ratio, coordinates["max_cache_seq_len"])
        coordinates["max_cache_seq_len"] //= plane_ratio
        cos = sin = None
        if cache_kind == "swa" and positions is not None:
            rope = kwargs.get("rope_views")
            if rope is None:
                rope = batch_shared.get("rope")
            if rope is None:
                rope = get_cos_and_sin_dsa(positions, use_cache=(coordinates["num_prefills"] == 0 or full_graph_mode))
                batch_shared["rope"] = rope
            cos, sin = rope
        text_config = self.vllm_config.model_config.hf_text_config
        window_size = int(_config_value(text_config, "sliding_window", 0))
        if cache_kind == "swa":
            # The window the mask floors on (this one) and the window the replay
            # padding writes out (the spec's, through ``prefix_replay_tokens``)
            # have to be the same number: the padding decides which slots the
            # replayed tokens skip, and the floor decides which positions they can
            # see. A drift between the two sources -- the text config here, the
            # cache spec there -- pads one window and bounds another, which is a
            # silent precision loss rather than a failure, so it is checked.
            spec_window = int(getattr(spec, "sliding_window", window_size))
            assert spec_window == window_size, (
                "SWA bounded replay pads the spec's sliding_window "
                f"({spec_window}) while the mask floors on the text config's ({window_size})."
            )
        n_local_heads = (
            int(_config_value(text_config, "num_attention_heads"))
            // self.vllm_config.parallel_config.tensor_parallel_size
        )
        n_local_heads = int(kwargs.get("num_query_heads", n_local_heads))
        head_dim = int(_config_value(text_config, "head_dim"))
        index_topk = int(_config_value(text_config, "index_topk"))
        ori_sparse_indices = kwargs.get("ori_sparse_indices")
        ori_topk_length = None
        replay_start = kwargs.get("replay_start")
        replay_seq_lens = replay_block_table = replay_cache_blocks = replay_cache_offsets = None
        max_ori_seq_len = int(getattr(common, "max_seq_len", 0))
        if replay_start is not None:
            replay_seq_lens = (seq_lens - replay_start).clamp_min(0)
            max_ori_seq_len = kwargs["replay_max_seq_len"]
            if cache_kind == "swa":
                blocks_per_req = (max_ori_seq_len + storage_block_size - 1) // storage_block_size
                capacity = blocks_per_req * storage_block_size
                cache_positions = replay_start[:, None] + torch.arange(capacity, device=seq_lens.device)
                cache_positions = torch.minimum(cache_positions, kwargs["replay_seq_lens"][:, None] - 1).clamp_min(0)
                replay_cache_blocks = (
                    common.block_table_tensor[:num_reqs]
                    .gather(1, cache_positions.div(storage_block_size, rounding_mode="floor").long())
                    .long()
                )
                replay_cache_offsets = cache_positions.remainder(storage_block_size).long()
                replay_block_table = torch.arange(
                    num_reqs * blocks_per_req, dtype=torch.int32, device=seq_lens.device
                ).view(num_reqs, blocks_per_req)
        noncausal = not bool(getattr(common, "causal", True))
        if noncausal and ori_sparse_indices is None:
            ori_sparse_indices, ori_topk_length = build_dspark_swa_indices(
                common.block_table_tensor[:num_reqs],
                self.vllm_config.speculative_config.num_speculative_tokens,
                window_size,
                storage_block_size,
                common.query_start_loc[: num_reqs + 1],
                seq_lens,
                num_actual_tokens,
                use_logical_indices=True,
            )
            # Full draft graphs retain these addresses from capture. Rebuild
            # the values in persistent buffers rather than returning temporary
            # tensors whose capture-time contents never advance with decoding.
            if self._dspark_swa_indices is None:
                self._dspark_swa_indices = ori_sparse_indices.new_empty(
                    (self._max_tokens, *ori_sparse_indices.shape[1:])
                )
                self._dspark_swa_lengths = ori_topk_length.new_empty((self._max_tokens, *ori_topk_length.shape[1:]))
            indices_view = self._dspark_swa_indices[:num_actual_tokens]
            assert self._dspark_swa_lengths is not None
            lengths_view = self._dspark_swa_lengths[:num_actual_tokens]
            indices_view.copy_(ori_sparse_indices)
            lengths_view.copy_(ori_topk_length)
            ori_sparse_indices, ori_topk_length = indices_view, lengths_view
        if (
            not noncausal
            and ori_sparse_indices is None
            and self._a5_causal_swa_indices is not None
            and positions is not None
        ):
            if skip_linear:
                ori_sparse_indices = self._a5_causal_swa_indices[:num_input_tokens]
                ori_topk_length = self._a5_causal_swa_lengths[:num_input_tokens]
            else:
                cache_key = f"a5-causal-swa:w{window_size}"
                cached_window = batch_shared.get(cache_key)
                if cached_window is None:
                    assert self._device_backend is not None
                    cached_window = self._device_backend.build_window_indices(
                        positions[:num_input_tokens],
                        window_size,
                        indices_output=self._a5_causal_swa_indices[:num_input_tokens],
                        lengths_output=self._a5_causal_swa_lengths[:num_input_tokens],
                    )
                    batch_shared[cache_key] = cached_window
                ori_sparse_indices, ori_topk_length = cached_window
        if ori_topk_length is None and ori_sparse_indices is not None and noncausal:
            ori_topk_length = (ori_sparse_indices >= 0).sum(dim=-1, dtype=torch.int32)

        # SWA bounded replay (vLLM #56227): a prefill admission that hit the
        # prefix cache recomputes the hit's last window, and only the
        # sliding-window group is rebuilt by it. That group's window is the one
        # that can reach below ``replay_start`` into the region it does not hold,
        # so the floor rides ``ori_topk_length``, the operator's per-token
        # channel for "how many ori KV entries this query may see". The window's
        # width stays a scalar (``ori_win_left``) and still bounds it from above,
        # so this only ever narrows the mask, and only for the requests that are
        # replaying.
        #
        # Only the sliding-window group carries it, because
        # ``_forward_attention`` reads the mask and this length from
        # ``metadata.swa`` whichever group's loop ranges it was handed, and those
        # ranges come from the same band -- so they stay a superset of the window.
        replay_start = getattr(common, "replay_start", None)
        replay_visible_lens = None
        if replay_start is not None and cache_kind == "swa":
            replay_visible_lens = build_replay_swa_visible_lens(
                window_size,
                common.query_start_loc[: num_reqs + 1],
                seq_lens,
                replay_start,
                num_actual_tokens,
            )
        # In band mode this tensor is the per-token visible length; the sparse
        # path above is its other producer, and that one pairs it with an index
        # list. The operator's mask mode is therefore the band in both cases.
        if replay_visible_lens is not None:
            ori_topk_length = replay_visible_lens
        ori_mask_mode = 0 if noncausal else 4
        ori_win_left = max(0, window_size - 1)
        ori_win_right = 0
        operator_ratio = 0 if cache_kind == "swa" else ratio
        smla_metadata = None
        qli_metadata = None

        from vllm_ascend.worker.v2.spec_decode.tree import chain_pack as _tree_cp

        _pure_tree_decode = (
            _tree_cp._LAYOUT is not None
            and not _tree_cp._LAYOUT.get("mixed_batch")
            and (not kwargs.get("for_capture", False) or bool(_tree_cp._LAYOUT.get("a5_precapture", False)))
        )

        if (
            not _pure_tree_decode
            and self._build_query_metadata
            and self._uses_a5_packed_cache
            and cache_kind == "swa"
            and self._a5_smla_metadata is not None
            and self._a5_smla_length_rows is not None
        ):

            def build_a5_smla_metadata() -> None:
                if metadata_tokens == 0:
                    self._a5_smla_metadata.zero_()
                    return
                length_rows = self._a5_smla_length_rows[:metadata_tokens]
                assert self._device_backend is not None
                value = self._device_backend.mixed_quant_sparse_flash_mla_metadata(
                    length_rows,
                    length_rows,
                    cu_seqlens_q=common.query_start_loc[: num_reqs + 1].int().contiguous(),
                    num_heads_q=64,
                    num_heads_kv=1,
                    head_dim=512,
                    quant_mode=1,
                    layout_q="TND",
                    layout_kv="PA_BBND",
                    has_ori_kv=True,
                    has_cmp_kv=True,
                    split_kv=False,
                )
                self._a5_smla_metadata.copy_(value)

            smla_metadata = self._publish_task(
                batch_shared,
                "smla:a5",
                self._a5_smla_metadata,
                DeviceMetadataStage.ATTENTION,
                build_a5_smla_metadata,
            )

        if (
            not _pure_tree_decode
            and self._build_query_metadata
            and self._supports_device_ops
            and not self._uses_a5_packed_cache
            and cache_kind in {"swa", "long_kv"}
        ):
            has_compressed = operator_ratio in (1, 2)
            cmp_seq_lens = coordinates["cache_seq_lens"] if has_compressed else None
            cmp_residual = cmp_residual_buffer

            def build_smla_metadata() -> None:
                # Keep graph event frontiers stable even when this CP rank has no query.
                if num_actual_tokens == 0:
                    self._smla_metadata.zero_()
                    return
                value = torch.ops._C_ascend.npu_sparse_flash_mla_metadata(
                    n_local_heads,
                    1,
                    head_dim,
                    cu_seqlens_q=common.query_start_loc[: num_reqs + 1].int(),
                    seqused_ori_kv=replay_seq_lens if replay_seq_lens is not None else seq_lens,
                    seqused_cmp_kv=cmp_seq_lens,
                    cmp_residual_kv=cmp_residual,
                    batch_size=num_reqs,
                    max_seqlen_q=int(getattr(common, "max_query_len", 0)),
                    max_seqlen_ori_kv=max_ori_seq_len,
                    max_seqlen_cmp_kv=(coordinates["max_cache_seq_len"] if has_compressed else 0),
                    ori_topk=ori_sparse_indices.shape[-1] if ori_sparse_indices is not None else 0,
                    ori_topk_length=ori_topk_length,
                    cmp_topk=index_topk if has_compressed else 0,
                    cmp_ratio=operator_ratio,
                    ori_mask_mode=ori_mask_mode,
                    cmp_mask_mode=3 if has_compressed else 0,
                    ori_win_left=ori_win_left,
                    ori_win_right=ori_win_right,
                    layout_q="TND",
                    layout_kv="PA_BBND",
                    has_ori_kv=True,
                    has_cmp_kv=has_compressed,
                )
                self._smla_metadata.copy_(value)

            smla_metadata = self._publish_task(
                batch_shared,
                f"smla:c{operator_ratio}",
                self._smla_metadata,
                DeviceMetadataStage.ATTENTION,
                build_smla_metadata,
            )

        if not _pure_tree_decode and self._build_query_metadata and self._supports_device_ops and cache_kind == "index_k":
            residual = cmp_residual_buffer

            if self._uses_a5_packed_cache:
                candidate_source = int(_config_value(text_config, "candidate_source_layer_id", -1))
                ratios = _config_value(text_config, "compress_ratios")
                emits_candidates = (
                    ratios is not None
                    and 0 <= candidate_source < len(ratios)
                    and int(ratios[candidate_source]) == ratio
                )
                candidate_blocks = int(_config_value(text_config, "candidate_topk_blocks")) if emits_candidates else -1
                candidate_block_size = (
                    int(_config_value(text_config, "candidate_block_size")) if emits_candidates else -1
                )

                def build_qli_metadata() -> None:
                    if num_actual_tokens == 0 and not metadata_in_graph:
                        self._qli_metadata.zero_()
                        return
                    assert self._device_backend is not None
                    value = self._device_backend.quant_lightning_indexer_metadata(
                        cu_seqlens_q=common.query_start_loc[: num_reqs + 1].int(),
                        seqused_k=coordinates["cache_seq_lens"],
                        cmp_residual_k=residual,
                        batch_size=num_reqs,
                        max_seqlen_q=-1,
                        max_seqlen_k=-1,
                        num_heads_q=int(_config_value(text_config, "index_n_heads")),
                        num_heads_k=1,
                        head_dim=int(_config_value(text_config, "index_head_dim")),
                        topk=index_topk,
                        mask_mode=3,
                        cmp_ratio=ratio,
                        layout_q="TND",
                        layout_k="PA_BBND",
                        candidate_topk_blocks=candidate_blocks,
                        candidate_block_size=candidate_block_size,
                    )
                    self._qli_metadata.copy_(value)
            else:

                def build_qli_metadata() -> None:
                    value = torch.ops._C_ascend.npu_quant_lightning_indexer_v2_metadata(
                        int(_config_value(text_config, "index_n_heads")),
                        1,
                        int(_config_value(text_config, "index_head_dim")),
                        index_topk,
                        2,
                        cu_seqlens_q=common.query_start_loc[: num_reqs + 1].int(),
                        seqused_k=coordinates["cache_seq_lens"],
                        cmp_residual_k=residual,
                        batch_size=num_reqs,
                        max_seqlen_q=int(getattr(common, "max_query_len", 0)),
                        max_seqlen_k=coordinates["max_cache_seq_len"],
                        layout_q="TND",
                        layout_k="PA_BBND",
                        mask_mode=3,
                        cmp_ratio=ratio,
                    )
                    self._qli_metadata.copy_(value)

            qli_metadata = self._publish_task(
                batch_shared,
                f"qli:c{ratio}",
                self._qli_metadata,
                DeviceMetadataStage.INDEXER,
                build_qli_metadata,
            )

        c2_ring_metadata = None
        c2_complete_mask = None
        c2_source_positions = None
        c2_source_cos = None
        c2_source_sin = None
        c2_metadata_group_id = None
        if (
            not _pure_tree_decode
            and self._build_compressor_metadata
            and kwargs.get("build_compressor_metadata", True)
            and cache_kind == "compressor_state"
            and positions is not None
        ):
            ring_meta = self._c2_ring_metadata[: 5 * num_reqs].view(5, num_reqs)
            input_positions = positions
            if self._supports_device_ops:
                assert self._c2_full_source_rope is not None, (
                    "Enable device metadata before building compressor metadata"
                )
                full_source_cos, full_source_sin = self._c2_full_source_rope
            else:
                full_source_cos = full_source_sin = None
            skip_ring_update = bool(kwargs.get("skip_ring_state_update", False))

            def build_c2_metadata() -> None:
                if self._uses_a5_packed_cache and full_source_cos is not None and full_source_sin is not None:
                    build_c2_ring_metadata(
                        common.query_start_loc,
                        seq_lens,
                        input_positions,
                        common.block_table_tensor,
                        full_source_cos,
                        full_source_sin,
                        num_reqs,
                        num_input_tokens,
                        num_actual_reqs,
                        num_actual_tokens,
                        skip_update=skip_ring_update,
                        ring_metadata_output=ring_meta,
                        complete_mask_output=self._c2_complete_mask[:num_input_tokens],
                        source_positions_output=self._c2_source_positions[:num_input_tokens],
                        cos_output=self._c2_source_cos[:num_input_tokens],
                        sin_output=self._c2_source_sin[:num_input_tokens],
                    )
                    return
                starts = common.query_start_loc[:num_reqs].int()
                ends = common.query_start_loc[1 : num_reqs + 1].int()
                query_lens = ends - starts
                live = torch.arange(num_reqs, device=starts.device) < num_actual_reqs
                used = (ends.clamp_max(num_actual_tokens) - starts).clamp_min(0)
                used = torch.where(live, used, 0)
                if skip_ring_update:
                    used = torch.zeros_like(used)
                ring_meta[0].copy_((seq_lens - query_lens).clamp_min(0))
                ring_meta[1].copy_(used)
                ring_meta[2].copy_(starts)
                ring_meta[3].copy_(starts)
                ring_meta[4].copy_(torch.where(used > 0, common.block_table_tensor[:num_reqs, 0], 0))
                valid_end = common.query_start_loc[num_actual_reqs].clamp_max(num_actual_tokens)
                valid = torch.arange(num_input_tokens, device=input_positions.device) < valid_end
                complete = (input_positions.remainder(2) == 1) & valid
                if skip_ring_update:
                    complete = torch.zeros_like(complete)
                self._c2_complete_mask[:num_input_tokens].copy_(complete)
                self._c2_source_positions[:num_input_tokens].copy_(
                    torch.where(
                        complete,
                        input_positions - 1,
                        torch.zeros_like(input_positions),
                    )
                )
                if full_source_cos is not None and full_source_sin is not None:
                    gather_idx = (
                        self._c2_source_positions[:num_input_tokens]
                        .reshape(-1, 1, 1, 1)
                        .expand(
                            num_input_tokens,
                            1,
                            1,
                            full_source_cos.shape[-1],
                        )
                    )
                    torch.gather(
                        full_source_cos,
                        0,
                        gather_idx,
                        out=self._c2_source_cos[:num_input_tokens],
                    )
                    torch.gather(
                        full_source_sin,
                        0,
                        gather_idx,
                        out=self._c2_source_sin[:num_input_tokens],
                    )

            self._publish_task(
                shared,
                "c2:compressor",
                self._c2_complete_mask,
                DeviceMetadataStage.COMPRESSOR,
                build_c2_metadata,
            )
            c2_complete_mask = self._c2_complete_mask[:num_input_tokens]
            c2_ring_metadata = ring_meta
            c2_source_positions = self._c2_source_positions[:num_input_tokens]
            if self._supports_device_ops:
                c2_source_cos = self._c2_source_cos[:num_input_tokens]
                c2_source_sin = self._c2_source_sin[:num_input_tokens]
            c2_metadata_group_id = None if metadata_in_graph else id(self._c2_complete_mask)
        return AscendDSAV41Metadata(
            block_table=common.block_table_tensor[:num_reqs],
            slot_mapping=slots,
            flat_slot_mapping=flat_slots,
            compress_ratio=ratio,
            storage_block_size=storage_block_size,
            is_compressor_state=is_compressor_state,
            cache_kind=cache_kind,
            cos=cos,
            sin=sin,
            num_actual_tokens=num_actual_tokens,
            num_input_tokens=num_input_tokens,
            num_reqs=num_reqs,
            num_actual_reqs=num_actual_reqs,
            logical_block_size=spec.block_size,
            max_query_len=int(getattr(common, "max_query_len", 0)),
            max_seq_len=int(getattr(common, "max_seq_len", 0)),
            attn_state=getattr(common, "attn_state", None),
            is_prefilling=getattr(common, "is_prefilling", None),
            causal=getattr(common, "causal", True),
            ori_sparse_indices=ori_sparse_indices,
            ori_topk_length=ori_topk_length,
            ori_mask_mode=ori_mask_mode,
            ori_win_left=ori_win_left,
            ori_win_right=ori_win_right,
            replay_seq_lens=replay_seq_lens,
            replay_block_table=replay_block_table,
            replay_cache_blocks=replay_cache_blocks,
            replay_cache_offsets=replay_cache_offsets,
            smla_metadata=smla_metadata,
            qli_metadata=qli_metadata,
            cmp_residual=cmp_residual_buffer,
            c2_ring_metadata=c2_ring_metadata,
            c2_complete_mask=c2_complete_mask,
            c2_source_positions=c2_source_positions,
            c2_source_cos=c2_source_cos,
            c2_source_sin=c2_source_sin,
            c2_metadata_group_id=c2_metadata_group_id,
            **coordinates,
        )


class DeepseekV41CacheBackend(AttentionBackend):
    """Cache-only backend: supplies layout and metadata, not an AttentionImpl."""

    @staticmethod
    def get_name():
        return "ASCEND_DSA_V41_CACHE"

    @classmethod
    def supports_batch_invariance(cls) -> bool:
        # vLLM #60271 added the batch-invariance support check in
        # `init_attn_backend` on main; the v0.31.0 lane has no such check.
        return not vllm_version_is("0.31.0")

    @staticmethod
    def get_impl_cls():
        from vllm_ascend.attention.context_parallel.dsa_v41_cp import get_v41_cp_classes

        return get_v41_cp_classes()[1]

    @staticmethod
    def get_builder_cls():
        from vllm_ascend.attention.context_parallel.dsa_v41_cp import get_v41_cp_classes

        return get_v41_cp_classes()[0]

    @classmethod
    def supports_pcp(cls) -> bool:
        return True

    @staticmethod
    def get_kv_cache_shape(num_blocks, block_size, num_kv_heads, head_size, cache_dtype_str="auto"):
        return num_blocks, block_size, num_kv_heads, head_size


class DeepseekV41CacheLayer(nn.Module, AttentionLayerBase):
    supports_dcp = False

    def __init__(self, vllm_config, prefix, spec):
        super().__init__()
        self.prefix = prefix
        self.spec = spec
        self.kv_cache = [torch.empty(0)]
        context = vllm_config.compilation_config.static_forward_context
        context[prefix] = self

    def bind_kv_cache(self, kv_cache: torch.Tensor | tuple[torch.Tensor, ...]) -> None:
        """Bind one allocated slot view, keeping the ``kv_cache[0]`` contract."""
        self.kv_cache = [kv_cache]

    def get_kv_cache_spec(self, vllm_config):
        return self.spec

    def get_attn_backend(self):
        return DeepseekV41CacheBackend
