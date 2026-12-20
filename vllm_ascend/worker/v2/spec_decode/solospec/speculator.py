# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.

"""Ascend MRV2 SoloSpec self-drafting speculator."""

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from vllm.config import CUDAGraphMode, VllmConfig
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_reduce,
)
from vllm.v1.worker.gpu.dp_utils import DPSyncState
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator

from vllm_ascend.logger import init_logger_ascend
from vllm_ascend.solospec.engine import build_conv_tap_indices
from vllm_ascend.solospec.fused_ops import (
    solospec_prepare_qkv_triton,
    solospec_tree_conv1d_triton,
)
from vllm_ascend.solospec.gdn_tree_triton import npu_recurrent_gated_delta_rule_tree_triton
from vllm_ascend.solospec.litetree import AscendLiteTreeScorer, select_best_chain
from vllm_ascend.solospec.lora import attach_twopass_lora
from vllm_ascend.worker.v2.spec_decode.solospec.config import (
    MAX_SOLOSPEC_NUM_TOKENS,
    SoloSpecSpeculatorConfig,
)
from vllm_ascend.worker.v2.spec_decode.solospec.fa3 import (
    FA3Prefix,
    fa3_graph_supported,
    fa3_pages,
    live_page_table,
    logical_kv,
    prepare_fa3_prefix,
)
from vllm_ascend.worker.v2.spec_decode.solospec.kv import compact_prefix
from vllm_ascend.worker.v2.spec_decode.solospec.state import build_gdn_groups, load_gdn_state, resolve_gdn_slots

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.states import RequestState

logger = init_logger_ascend(__name__)

_LITETREE_DEPTH = MAX_SOLOSPEC_NUM_TOKENS
_LITETREE_TOP_K = 20


def _gdn_gating(
    a_log: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    dt_bias: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    g = -a_log.float().exp() * F.softplus(a.float() + dt_bias.float())
    beta = torch.sigmoid(b.float()).to(b.dtype)
    return g, beta


def _normalize_fia_lse(lse: torch.Tensor, batch_size: int, num_heads: int, q_len: int) -> torch.Tensor:
    """Normalize CANN FIA softmax_lse output to FP32 ``[B, H, Q]``."""
    lse_f = lse.float()
    if lse_f.ndim == 4 and lse_f.shape[-1] == 1:
        lse_f = lse_f.squeeze(-1)
    if lse_f.shape == (batch_size, num_heads, q_len):
        return lse_f
    if lse_f.shape == (batch_size, q_len, num_heads):
        return lse_f.transpose(1, 2).contiguous()
    if lse_f.ndim == 2 and batch_size == 1:
        if lse_f.shape == (num_heads, q_len):
            return lse_f.unsqueeze(0)
        if lse_f.shape == (q_len, num_heads):
            return lse_f.transpose(0, 1).unsqueeze(0).contiguous()
    raise ValueError(
        f"Unexpected FIA softmax_lse shape {tuple(lse.shape)} for (B={batch_size}, H={num_heads}, Q={q_len})"
    )


def _paged_prefix_attention_fallback(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_table: torch.Tensor,
    prefix_lens: list[int],
    scale: float,
    block_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference paged prefix attention returning ``(out [B, Q, H, D], lse [B, H, Q])`` in FP32."""
    batch_size, q_len, num_q, head_dim = q.shape
    num_kv = k_cache.shape[2]
    groups = num_q // num_kv
    out = torch.zeros((batch_size, q_len, num_q, head_dim), dtype=torch.float32, device=q.device)
    lse = torch.full((batch_size, num_q, q_len), float("-inf"), dtype=torch.float32, device=q.device)
    for b, p_len in enumerate(prefix_lens):
        if p_len <= 0:
            continue
        num_blks = (p_len + block_size - 1) // block_size
        blk_ids = block_table[b, :num_blks].long()
        k_seq = k_cache.index_select(0, blk_ids).reshape(-1, num_kv, head_dim)[:p_len]
        v_seq = v_cache.index_select(0, blk_ids).reshape(-1, num_kv, head_dim)[:p_len]
        if groups > 1:
            k_seq = k_seq.repeat_interleave(groups, dim=1)
            v_seq = v_seq.repeat_interleave(groups, dim=1)
        scores = torch.einsum("qhd,khd->hqk", q[b].float(), k_seq.float()) * scale
        lse_b = torch.logsumexp(scores, dim=-1)
        probs = torch.exp(scores - lse_b.unsqueeze(-1))
        out[b] = torch.einsum("hqk,khd->qhd", probs, v_seq.float())
        lse[b] = lse_b
    return out, lse


def split_bidirectional_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_table: torch.Tensor,
    prefix_lens: list[int],
    scale: float,
    block_size: int,
    prefix_attn_fn: Callable[..., tuple[torch.Tensor, torch.Tensor]] | None = None,
    prefix_mask: torch.Tensor | None = None,
    local_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Zero-write bidirectional draft attention over committed paged prefix + local draft block.

    Computes exact softmax over ``[prefix_0..L-1, draft_0..Q-1]`` for every draft
    query without writing draft K/V into target paged KV blocks, combining prefix
    and local attention via FP32 log-sum-exp online softmax.

    Args:
        q: ``[B, Q, H_q, D]``
        k: ``[B, Q, H_kv, D]``
        v: ``[B, Q, H_kv, D]``
        k_cache: ``[num_blocks, block_size, H_kv, D]``
        v_cache: ``[num_blocks, block_size, H_kv, D]``
        block_table: ``[B, max_blocks]`` int32 physical block IDs
        prefix_lens: Committed prefix lengths (length ``B``)
        scale: Attention softmax scale
        block_size: Physical KV block size
        prefix_attn_fn: Optional override for prefix attention (FA3 or test reference)
        local_mask: Optional bool [B, 1, Q, Q] with True marking blocked packed edges

    Returns:
        ``[B, Q, H_q, D]`` tensor with ``q.dtype``.
    """
    batch_size, q_len, num_q, head_dim = q.shape
    num_kv = k.shape[2]
    groups = num_q // num_kv

    k_rep = k.repeat_interleave(groups, dim=2) if groups > 1 else k
    v_rep = v.repeat_interleave(groups, dim=2) if groups > 1 else v
    scores_loc = torch.einsum("bqhd,bkhd->bhqk", q.float(), k_rep.float()) * scale
    if local_mask is not None:
        scores_loc = scores_loc.masked_fill(local_mask, -torch.inf)
    lse_loc = torch.logsumexp(scores_loc, dim=-1)  # [B, H_q, Q]
    probs_loc = torch.exp(scores_loc - lse_loc.unsqueeze(-1))
    out_loc = torch.einsum("bhqk,bkhd->bqhd", probs_loc, v_rep.float())  # [B, Q, H_q, D]

    nz_indices = [i for i, length in enumerate(prefix_lens) if length > 0]
    if not nz_indices:
        return out_loc.to(q.dtype)

    if len(nz_indices) == batch_size:
        q_nz = q
        bt_nz = block_table
        lens_nz = prefix_lens
    else:
        idx_t = torch.tensor(nz_indices, dtype=torch.long, device=q.device)
        q_nz = q.index_select(0, idx_t)
        bt_nz = block_table.index_select(0, idx_t)
        lens_nz = [prefix_lens[i] for i in nz_indices]

    if prefix_attn_fn is not None:
        out_pre, lse_pre = prefix_attn_fn(q_nz, k_cache, v_cache, bt_nz, lens_nz, scale, block_size)
        out_pre_f = out_pre.float()
        lse_pre_f = _normalize_fia_lse(lse_pre, len(nz_indices), num_q, q_len)
    elif q.device.type == "npu":
        import torch_npu

        k_view = k_cache.view(k_cache.shape[0], block_size, -1)
        v_view = v_cache.view(v_cache.shape[0], block_size, -1)
        out_pre, lse_pre = torch_npu.npu_fused_infer_attention_score(
            q_nz.contiguous(),
            k_view,
            v_view,
            num_heads=num_q,
            num_key_value_heads=num_kv,
            input_layout="BSND",
            scale=scale,
            atten_mask=prefix_mask,
            sparse_mode=0,
            block_table=bt_nz.contiguous(),
            block_size=block_size,
            actual_seq_lengths=[q_len] * len(nz_indices),
            actual_seq_lengths_kv=lens_nz,
            softmax_lse_flag=True,
        )
        out_pre_f = out_pre.float()
        lse_pre_f = _normalize_fia_lse(lse_pre, len(nz_indices), num_q, q_len)
    else:
        out_pre_f, lse_pre_f = _paged_prefix_attention_fallback(
            q_nz, k_cache, v_cache, bt_nz, lens_nz, scale, block_size
        )

    lse_loc_nz = (
        lse_loc
        if len(nz_indices) == batch_size
        else lse_loc.index_select(0, torch.tensor(nz_indices, dtype=torch.long, device=q.device))
    )
    out_loc_nz = (
        out_loc
        if len(nz_indices) == batch_size
        else out_loc.index_select(0, torch.tensor(nz_indices, dtype=torch.long, device=q.device))
    )

    max_lse = torch.maximum(lse_pre_f, lse_loc_nz)
    w_pre = torch.exp(lse_pre_f - max_lse).transpose(1, 2).unsqueeze(-1)
    w_loc = torch.exp(lse_loc_nz - max_lse).transpose(1, 2).unsqueeze(-1)
    merged = (w_pre * out_pre_f + w_loc * out_loc_nz) / (w_pre + w_loc)

    if len(nz_indices) == batch_size:
        return merged.to(q.dtype)

    out_final = out_loc.clone()
    out_final[torch.tensor(nz_indices, dtype=torch.long, device=q.device)] = merged
    return out_final.to(q.dtype)


class _PrefixLengths:
    """Each captured FIA task consumes the same list of live prefix lengths."""

    def resolve(self, context):
        return {"actual_seq_lengths_kv": context}


def _capture_prefix_fia(q, k, v, table, lengths, scale, block_size):
    """Capture a paged FIA task with reusable workspace and an explicit FP32 LSE."""
    import torch_npu

    from vllm_ascend.compilation.updatable_graph import get_capture_resource, register_task

    batch, query_len, heads, _ = q.shape
    kwargs = dict(
        query=q.contiguous(),
        key=k.flatten(2),
        value=v.flatten(2),
        num_heads=heads,
        num_key_value_heads=k.shape[2],
        input_layout="BSND",
        scale=scale,
        actual_seq_lengths=[query_len] * batch,
        actual_seq_lengths_kv=lengths,
        block_table=table.contiguous(),
        block_size=block_size,
        atten_mask=None,
        sparse_mode=0,
        softmax_lse_flag=True,
    )
    # The 16 FA layers execute serially. Allocate the maximum workspace once
    # per captured shape, with full lengths even if capture saw a partial page.
    workspace = get_capture_resource(
        ("solospec_fia", q.shape, k.shape, q.dtype),
        lambda: torch_npu._npu_fused_infer_attention_score_get_max_workspace(
            **{**kwargs, "actual_seq_lengths_kv": [table.shape[1] * block_size] * batch}
        ),
    )
    output = torch.empty_like(kwargs["query"])
    lse = torch.empty((batch, heads, query_len, 1), device=q.device, dtype=torch.float32)
    register_task(
        torch_npu.npu_fused_infer_attention_score.out,
        {**kwargs, "workspace": workspace, "out": [output, lse]},
        _PrefixLengths(),
    )
    return output, lse


def _replay_draft(graph, update_stream, lengths):
    if update_stream is None:
        graph.replay()
        return
    from vllm_ascend.compilation.updatable_graph import ContextSource

    tasks = graph.resolve_tasks(ContextSource(lengths))
    update_stream.wait_stream(torch.npu.current_stream())
    graph.replay()
    graph.update(update_stream, tasks)


def _masked_prefix(lengths: torch.Tensor, blocks: torch.Tensor, q_len: int):
    """FIA takes host lengths. Replay with device masks and no stale or PAD block IDs."""
    columns = torch.arange(256, device=blocks.device)
    mask = (columns >= lengths)[:, None, None, :].expand(-1, 1, q_len, -1).contiguous()
    table = torch.where(columns[::128] < lengths, blocks, blocks[:, :1])
    return table, mask


def _extract_fa_kv_cache(attn_module: Any) -> tuple[torch.Tensor, torch.Tensor]:
    """Unwrap target Attention's bound ``(k_cache, v_cache)`` tensors."""
    kv = getattr(attn_module, "kv_cache", None)
    if isinstance(kv, list):
        kv = kv[0] if kv else None
    if kv is None or (isinstance(kv, torch.Tensor) and kv.numel() == 0):
        impl = getattr(attn_module, "impl", None)
        if impl is not None:
            k_c = getattr(impl, "key_cache", None)
            v_c = getattr(impl, "value_cache", None)
            if k_c is not None and v_c is not None:
                return k_c, v_c
        raise RuntimeError("Target full-attention KV cache is not bound yet")
    return kv[0], kv[1]


def _extract_conv_history(
    conv_state: torch.Tensor,
    slot: int,
    offset: int,
    conv_width: int,
    qkv_size: int,
) -> torch.Tensor:
    """Extract committed ``[conv_width - 1, qkv_size]`` conv history without mutating target cache."""
    hist = conv_width - 1
    if conv_state.shape[-1] == qkv_size:
        # Dim-last layout: [num_blocks, state_len, C]
        max_off = max(0, conv_state.shape[1] - hist)
        off = max(0, min(offset, max_off))
        return conv_state[slot, off : off + hist, :].contiguous()
    if conv_state.shape[1] == qkv_size:
        # Dim-first layout: [num_blocks, C, state_len]
        max_off = max(0, conv_state.shape[2] - hist)
        off = max(0, min(offset, max_off))
        return conv_state[slot, :, off : off + hist].transpose(0, 1).contiguous()
    raise ValueError(f"Unsupported GDN conv_state shape {tuple(conv_state.shape)} for qkv_size={qkv_size}")


class _SoloSpecDraftModule(nn.Module):
    """Lightweight placeholder module holding SoloSpec draft metadata (no extra attention layers)."""

    def __init__(self, scorer: AscendLiteTreeScorer | None) -> None:
        super().__init__()
        self.scorer = scorer


class AscendSoloSpecSpeculator(DraftModelSpeculator):
    """Native vLLM-Ascend MRV2 speculator for SoloSpec self-drafting on hybrid GDN/FA models.

    Architecture:
      * Target verification runs unmodified through vLLM-Ascend's native FA/GDN
        spec-decode and ACLGraph paths with ``lora_ctrl["mode"] == "off"``.
      * ``propose()`` enables the zero-collective RowParallel LoRA adapter inside
        a ``try/finally`` guard and executes a strictly read-only bidirectional
        draft forward over ``[anchor, MASK, ..., MASK]``:
          - Full-attention layers use :func:`split_bidirectional_attention` over
            target's live paged KV cache + local ``Q x Q`` draft attention (zero
            KV cache writes).
          - GDN layers copy each request's accepted ``(conv_state, ssm_state)``
            into a small scratch arena and run fused Ascend Triton conv1d / QKV
            norm / recurrent GDN strictly in scratch memory (zero state writes).
      * Optional ``AscendLiteTreeScorer`` selects the highest-scoring draft chain
        via :func:`select_best_chain`.
    """

    can_reuse_target_attn_metadata = False

    def __init__(
        self,
        vllm_config: VllmConfig,
        device: torch.device,
        req_states: "RequestState",
    ) -> None:
        super().__init__(vllm_config, device)
        self.req_states = req_states
        spec = vllm_config.speculative_config
        assert spec is not None
        opts = SoloSpecSpeculatorConfig.validate_options(spec.speculator_options, self.num_speculative_steps)
        self.pair_dir: str = opts["pair_dir"]
        self.mask_token_id: int = opts["mask_token_id"]
        self.draft_block_size: int = opts["draft_block_size"]
        self.use_fused_ops: bool = opts["use_fused_ops"]
        self.use_litetree_chain: bool = opts["use_litetree_chain"]
        self.slice_lm_head: bool = opts["slice_lm_head"]
        self.use_fa3: bool = opts["use_fa3"]
        self.use_fa3_target: bool = opts["use_fa3_target"]

        self.use_draft_graph = opts["use_draft_graph"] and not vllm_config.model_config.enforce_eager
        self._draft_graphs: dict[tuple[int, int], Any] = {}
        self._logged_fa3_replays: set[tuple[int, int]] = set()
        self.tp_rank = get_tensor_model_parallel_rank()
        self.tp_size = get_tensor_model_parallel_world_size()
        self.lora_ctrl: dict[str, Any] = {"mode": "off", "slice_start": 0, "slice_end": 0}

        # Populated in load_draft_model / set_attn.
        self.target_model: nn.Module | None = None
        self.language_model: Any = None
        self.scorer: AscendLiteTreeScorer | None = None
        self.layers: list[Any] = []
        self.fa_indices: list[int] = []
        self.gdn_indices: list[int] = []
        self.layer_to_gdn: dict[int, int] = {}
        self.conv_weights_t: list[torch.Tensor] = []
        self.conv_weights_2d: list[torch.Tensor] = []
        self.fa_block_size: int = 128
        self.fa_blocks_per_manager: int = 1
        self.fa_group_id: int | None = None
        self.attn_groups: list[Any] = []
        self.draft_attn_layer_names: set[str] = set()

        # Precomputed chain conv taps for Q = draft_block_size.
        chain_parents = [-1] + list(range(self.draft_block_size - 1))
        taps = build_conv_tap_indices(chain_parents, width=4, lane_offset=0)
        self._chain_conv_taps_i64 = torch.tensor(taps, dtype=torch.int64, device=device)
        self._chain_conv_taps_i32 = self._chain_conv_taps_i64.to(torch.int32)
        self._scratch_ssm: torch.Tensor | None = None

    def load_draft_model(
        self,
        target_model: nn.Module,
        target_attn_layer_names: set[str],
    ) -> nn.Module:
        self.target_model = target_model
        lm = getattr(target_model, "language_model", target_model)
        self.language_model = lm
        self.layers = list(lm.model.layers)
        self.fa_indices = [
            i for i, layer in enumerate(self.layers) if getattr(layer, "layer_type", None) == "full_attention"
        ]
        self.gdn_indices = [
            i for i, layer in enumerate(self.layers) if getattr(layer, "layer_type", None) == "linear_attention"
        ]
        self.layer_to_gdn = {idx: k for k, idx in enumerate(self.gdn_indices)}
        if not self.fa_indices or not self.gdn_indices:
            raise ValueError(
                "AscendSoloSpecSpeculator requires a hybrid full_attention + linear_attention target model "
                f"(found {len(self.fa_indices)} FA layers, {len(self.gdn_indices)} GDN layers)"
            )

        attached, rank, scale = attach_twopass_lora(lm, self.pair_dir, self.lora_ctrl, self.device)
        logger.info(
            "SoloSpec attached draft-only LoRA to %d layers (r=%d, scale=%.2f, block=%d, K=%d).",
            attached,
            rank,
            scale,
            self.draft_block_size,
            self.num_speculative_steps,
        )

        if self.use_litetree_chain:
            emb = lm.model.embed_tokens
            shard_indices = getattr(emb, "shard_indices", None)
            vocab_start = int(shard_indices.org_vocab_start_index) if shard_indices is not None else 0
            vocab_end = int(shard_indices.org_vocab_end_index) if shard_indices is not None else emb.weight.shape[0]
            self.scorer = AscendLiteTreeScorer(
                self.pair_dir,
                emb.weight,
                self.device,
                vocab_start_index=vocab_start,
                vocab_end_index=vocab_end,
                tp_all_reduce_fn=tensor_model_parallel_all_reduce if self.tp_size > 1 else None,
            )
        else:
            self.scorer = None

        la0 = self.layers[self.gdn_indices[0]].linear_attn
        self.gdn_nk = la0.num_k_heads // self.tp_size
        self.gdn_nv = la0.num_v_heads // self.tp_size
        self.gdn_dk = la0.head_k_dim
        self.gdn_dv = la0.head_v_dim
        self.gdn_qkv_size = (la0.key_dim * 2 + la0.value_dim) // self.tp_size
        self.gdn_z_size = la0.value_dim // self.tp_size
        self.gdn_conv_w = int(getattr(la0, "conv_kernel_size", 4))

        self.conv_weights_t = [
            self.layers[idx].linear_attn.conv1d.weight.squeeze(1).T.unsqueeze(0).float().contiguous()
            for idx in self.gdn_indices
        ]
        self.conv_weights_2d = [w.squeeze(0).contiguous() for w in self.conv_weights_t]

        sa0 = self.layers[self.fa_indices[0]].self_attn
        self.fa_num_q = sa0.num_heads
        self.fa_num_kv = sa0.num_kv_heads
        self.fa_head_dim = sa0.head_dim
        self.fa_scale = sa0.scaling
        self.fa_layer_name = getattr(sa0.attn, "layer_name", None)
        if self.use_fa3_target:
            from vllm_ascend.attention.flash_attention_v3 import AscendFlashAttentionImpl

            for idx in self.fa_indices:
                impl = self.layers[idx].self_attn.attn.impl
                if not isinstance(impl, AscendFlashAttentionImpl):
                    raise RuntimeError(f"SoloSpec requested FA3 but target layer {idx} uses {type(impl).__name__}")
            logger.info("SoloSpec verified FA3 implementations on %d target attention layers.", len(self.fa_indices))

        return _SoloSpecDraftModule(self.scorer)

    def set_attn(
        self,
        model_state,
        kv_cache_config,
        block_tables,
        target_input_buffers,
        target_attn_groups,
        kernel_block_sizes=None,
    ) -> None:
        self._draft_graphs.clear()
        self._logged_fa3_replays.clear()
        self.fa_group_id = None
        self.fa_blocks_per_manager = 1
        self.model_state = model_state
        self.kv_cache_config = kv_cache_config
        self.block_tables = block_tables
        self.attn_groups = []

        fa_layer_names = {getattr(self.layers[idx].self_attn.attn, "layer_name", "") for idx in self.fa_indices}
        self._physical_block_size = 0
        self.gdn_groups = build_gdn_groups(self.layers, self.gdn_indices, kv_cache_config)
        logger.info(
            "SoloSpec mapped %d GDN layers to %d cache groups.", len(self.gdn_indices), len(self.gdn_groups.groups)
        )
        for gid, group in enumerate(kv_cache_config.kv_cache_groups):
            names = set(group.layer_names)
            if self.fa_group_id is None and (names & fa_layer_names):
                self.fa_group_id = gid
                kbs = (
                    int(kernel_block_sizes[gid])
                    if kernel_block_sizes is not None and gid < len(kernel_block_sizes) and kernel_block_sizes[gid]
                    else None
                )
                mgr_bs = None
                if hasattr(group, "kv_cache_spec") and getattr(group.kv_cache_spec, "block_size", None):
                    mgr_bs = int(group.kv_cache_spec.block_size)
                elif hasattr(group, "kv_cache_specs") and group.kv_cache_specs:
                    first_spec = next(iter(group.kv_cache_specs.values()))
                    if getattr(first_spec, "block_size", None):
                        mgr_bs = int(first_spec.block_size)
                elif hasattr(block_tables, "block_sizes") and gid < len(block_tables.block_sizes):
                    mgr_bs = int(block_tables.block_sizes[gid])
                self.fa_block_size = kbs or mgr_bs or 128
                if mgr_bs and self.fa_block_size and mgr_bs % self.fa_block_size == 0:
                    self.fa_blocks_per_manager = mgr_bs // self.fa_block_size
                else:
                    self.fa_blocks_per_manager = 1

        if self.fa_group_id is None:
            raise RuntimeError("Failed to resolve SoloSpec full-attention KV cache group")

    def init_cudagraph_manager(self, cudagraph_mode: CUDAGraphMode) -> None:
        return

    def capture(self) -> None:
        return

    def _ensure_scratch_ssm(self, num_active: int, q_len: int) -> torch.Tensor:
        pages_needed = num_active * (q_len + 1)
        if self._scratch_ssm is None or self._scratch_ssm.shape[0] < pages_needed:
            self._scratch_ssm = torch.empty(
                (pages_needed, self.gdn_nv, self.gdn_dv, self.gdn_dk),
                dtype=torch.float32,
                device=self.device,
            )
        return self._scratch_ssm

    def _project_fa_qkv_gate(
        self,
        sa: Any,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        qkv, _ = sa.qkv_proj(hidden_states)
        if hasattr(sa, "_project_qkv_gate"):
            return sa._project_qkv_gate(qkv, positions)
        if getattr(sa, "attn_output_gate", False):
            q_gate, k, v = qkv.split([sa.q_size * 2, sa.kv_size, sa.kv_size], dim=-1)
            q_gate = q_gate.view(*q_gate.shape[:-1], sa.num_heads, -1)
            q, gate = torch.chunk(q_gate, 2, dim=-1)
            q = q.reshape(-1, sa.num_heads * sa.head_dim)
            gate = gate.reshape(-1, sa.num_heads * sa.head_dim)
        else:
            q, k, v = qkv.split([sa.q_size, sa.kv_size, sa.kv_size], dim=-1)
            gate = None
        q = sa.q_norm(q.view(-1, sa.num_heads, sa.head_dim)).view(-1, sa.num_heads * sa.head_dim)
        k = sa.k_norm(k.view(-1, sa.num_kv_heads, sa.head_dim)).view(-1, sa.num_kv_heads * sa.head_dim)
        q, k = sa.rotary_emb(positions, q, k)
        return q, k, v, gate

    @torch.inference_mode()
    def _run_draft_forward(
        self,
        token_ids: torch.Tensor,  # [B, Q]
        positions: torch.Tensor,  # [B, Q]
        prefix_lens: list[int],
        fa_block_table: torch.Tensor,  # [B, max_blocks]
        gdn_slots: torch.Tensor,
        prefix_mask: torch.Tensor | None = None,
        dynamic_fia: bool = False,
        fa3: FA3Prefix | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run read-only 64-layer draft forward with draft-only LoRA enabled."""
        batch_size, q_len = token_ids.shape
        total_tokens = batch_size * q_len
        flat_ids = token_ids.reshape(total_tokens)
        flat_pos = positions.reshape(total_tokens)

        hidden_states = self.language_model.model.embed_tokens(flat_ids)
        residual = None

        scratch_ssm = self._ensure_scratch_ssm(batch_size, q_len)
        # This kernel uses [base, len_0, ..., len_B-1], not cumulative offsets.
        gdn_seq_lens = torch.full((batch_size + 1,), q_len, dtype=torch.int32, device=self.device)
        gdn_seq_lens[:1].zero_()
        rows = torch.arange(total_tokens, dtype=torch.int32, device=self.device)
        gdn_init_idx = rows + rows // q_len
        gdn_ssm_idx = gdn_init_idx + 1
        use_triton = self.use_fused_ops and self.device.type == "npu"
        prefix_lengths = positions[:, :1].contiguous()
        if self.use_fa3 and max(prefix_lens) > 0 and fa3 is None:
            raise RuntimeError("SoloSpec FA3 requires device lengths and scheduler metadata")
        if fa3 is not None:
            fa_block_table = live_page_table(fa_block_table, prefix_lengths, self._physical_block_size)
        pack_kv = use_triton and min(prefix_lens) > 0 and self.fa_num_kv * self.fa_head_dim == 256

        self.lora_ctrl["mode"] = "all"
        try:
            for idx, layer in enumerate(self.layers):
                if residual is None:
                    residual = hidden_states
                    hidden_states = layer.input_layernorm(hidden_states)
                else:
                    hidden_states, residual = layer.input_layernorm(hidden_states, residual)

                if layer.layer_type == "linear_attention":
                    gi = self.layer_to_gdn[idx]
                    la = layer.linear_attn
                    mixed_qkvz, _ = la.in_proj_qkvz(hidden_states)
                    ba, _ = la.in_proj_ba(hidden_states)
                    mixed_qkv, z = mixed_qkvz.split([self.gdn_qkv_size, self.gdn_z_size], dim=-1)
                    z = z.contiguous().reshape(total_tokens, self.gdn_nv, self.gdn_dv)
                    b_t, a_t = la._split_ba_for_tp(ba)
                    g_t, beta_t = _gdn_gating(la.A_log, a_t.contiguous(), b_t.contiguous(), la.dt_bias)

                    conv_cache = la.kv_cache[0]
                    ssm_cache = la.kv_cache[1]
                    conv_outs: list[torch.Tensor] = []
                    histories = load_gdn_state(
                        conv_cache,
                        ssm_cache,
                        scratch_ssm,
                        gdn_slots[self.gdn_groups.layer_groups[gi]],
                        q_len,
                        self.gdn_conv_w,
                        self.gdn_qkv_size,
                    )
                    for b in range(batch_size):
                        hist = histories[b]
                        x_b = mixed_qkv[b * q_len : (b + 1) * q_len]
                        if use_triton:
                            conv_outs.append(
                                solospec_tree_conv1d_triton(
                                    x_b, hist, self._chain_conv_taps_i32, self.conv_weights_2d[gi]
                                )
                            )
                        else:
                            src = torch.cat([hist, x_b], dim=0)
                            win = F.embedding(self._chain_conv_taps_i64, src)
                            conv_outs.append(F.silu((win.float() * self.conv_weights_t[gi]).sum(dim=1)).to(x_b.dtype))
                    mixed_qkv_conv = conv_outs[0] if batch_size == 1 else torch.cat(conv_outs, dim=0)

                    if use_triton:
                        q_t, k_t, v_t = solospec_prepare_qkv_triton(
                            mixed_qkv_conv, self.gdn_nk, self.gdn_nv, self.gdn_dk, self.gdn_dv
                        )
                        core_out = npu_recurrent_gated_delta_rule_tree_triton(
                            q_t,
                            k_t,
                            v_t,
                            scratch_ssm,
                            beta=beta_t.contiguous(),
                            g=g_t.contiguous(),
                            scale=self.gdn_dk**-0.5,
                            actual_seq_lengths=gdn_seq_lens,
                            ssm_state_indices=gdn_ssm_idx,
                            init_state_indices=gdn_init_idx,
                        )
                    else:
                        q_t, k_t, v_t = mixed_qkv_conv.split(
                            [self.gdn_nk * self.gdn_dk, self.gdn_nk * self.gdn_dk, self.gdn_nv * self.gdn_dv],
                            dim=-1,
                        )
                        q_t = F.normalize(q_t.view(total_tokens, self.gdn_nk, self.gdn_dk).float(), dim=-1).to(
                            mixed_qkv_conv.dtype
                        )
                        k_t = F.normalize(k_t.view(total_tokens, self.gdn_nk, self.gdn_dk).float(), dim=-1).to(
                            mixed_qkv_conv.dtype
                        )
                        v_t = v_t.view(total_tokens, self.gdn_nv, self.gdn_dv).contiguous()
                        if self.device.type == "npu":
                            core_out = npu_recurrent_gated_delta_rule_tree_triton(
                                q_t,
                                k_t,
                                v_t,
                                scratch_ssm,
                                beta=beta_t.contiguous(),
                                g=g_t.contiguous(),
                                scale=self.gdn_dk**-0.5,
                                actual_seq_lengths=gdn_seq_lens,
                                ssm_state_indices=gdn_ssm_idx,
                                init_state_indices=gdn_init_idx,
                            )
                        else:
                            core_out = self._recurrent_gdn_reference(
                                q_t, k_t, v_t, scratch_ssm, beta_t, g_t, batch_size, q_len
                            )

                    core_out = la.norm(core_out.contiguous(), z)
                    attn_out, _ = la.out_proj(core_out.flatten(-2))
                else:
                    sa = layer.self_attn
                    q_t, k_t, v_t, gate = self._project_fa_qkv_gate(sa, hidden_states, flat_pos)
                    k_cache, v_cache = _extract_fa_kv_cache(sa.attn)
                    if self.use_fa3:
                        k_cache, v_cache = logical_kv(k_cache, v_cache, self.fa_num_kv)
                    fa_bs = int(k_cache.shape[1]) if k_cache.ndim >= 2 else self.fa_block_size
                    table = fa_block_table
                    # Hybrid pages interleave K/V. Passing a whole strided arena to FIA can
                    # allocate GiB-sized contiguous temporaries even for a one-page request.
                    if fa3 is not None:
                        if fa_bs != self._physical_block_size:
                            raise ValueError("SoloSpec FA3 requires a common page size across attention layers")
                    elif pack_kv and fa_bs == 128:
                        cols = table.shape[1] if dynamic_fia else (max(prefix_lens) + fa_bs - 1) // fa_bs
                        if cols > table.shape[1]:
                            raise ValueError("SoloSpec prefix exceeds the available full-attention block table")
                        k_cache, v_cache, table = compact_prefix(k_cache, v_cache, table[:, :cols], prefix_lengths)
                    attn_out = split_bidirectional_attention(
                        q_t.view(batch_size, q_len, self.fa_num_q, self.fa_head_dim),
                        k_t.view(batch_size, q_len, self.fa_num_kv, self.fa_head_dim),
                        v_t.view(batch_size, q_len, self.fa_num_kv, self.fa_head_dim),
                        k_cache,
                        v_cache,
                        table,
                        prefix_lens,
                        self.fa_scale,
                        fa_bs,
                        prefix_attn_fn=_capture_prefix_fia if dynamic_fia else fa3,
                        prefix_mask=prefix_mask,
                    ).reshape(total_tokens, self.fa_num_q * self.fa_head_dim)
                    if gate is not None:
                        attn_out = attn_out * torch.sigmoid(gate)
                    attn_out, _ = sa.o_proj(attn_out)

                hidden_states, residual = layer.post_attention_layernorm(attn_out, residual)
                hidden_states = layer.mlp(hidden_states)

            hidden_states, _ = self.language_model.model.norm(hidden_states, residual)
            hidden_3d = hidden_states.view(batch_size, q_len, -1)
            mask_hidden = hidden_3d[:, 1:, :].contiguous()  # [B, Q-1, H]
            if self.slice_lm_head:
                logits_flat = self.language_model.compute_logits(mask_hidden.reshape(-1, hidden_3d.shape[-1]))
                mask_logits = logits_flat.view(batch_size, q_len - 1, -1)
            else:
                logits_flat = self.language_model.compute_logits(hidden_states)
                mask_logits = logits_flat.view(batch_size, q_len, -1)[:, 1:, :].contiguous()
            return mask_hidden, mask_logits
        finally:
            self.lora_ctrl["mode"] = "off"

    def _recurrent_gdn_reference(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        scratch_ssm: torch.Tensor,
        beta: torch.Tensor,
        g: torch.Tensor,
        batch_size: int,
        q_len: int,
    ) -> torch.Tensor:
        """Pure-PyTorch GDN recurrence for CPU unit testing."""
        scale = self.gdn_dk**-0.5
        out = torch.empty((batch_size * q_len, self.gdn_nv, self.gdn_dv), dtype=q.dtype, device=q.device)
        rep = self.gdn_nv // self.gdn_nk
        for b in range(batch_size):
            state = scratch_ssm[b * (q_len + 1)].clone()  # [Nv, Dv, Dk]
            for t in range(q_len):
                row = b * q_len + t
                qt = q[row].float().repeat_interleave(rep, dim=0) * scale  # [Nv, Dk]
                kt = k[row].float().repeat_interleave(rep, dim=0)
                vt = v[row].float()  # [Nv, Dv]
                gt = torch.exp(g[row].float()).view(self.gdn_nv, 1, 1)
                bt = beta[row].float().view(self.gdn_nv, 1)
                state = state * gt
                pred_v = torch.einsum("nvd,nd->nv", state, kt)
                delta = (vt - pred_v) * bt
                state = state + torch.einsum("nv,nd->nvd", delta, kt)
                out[row] = torch.einsum("nvd,nd->nv", state, qt).to(q.dtype)
        return out

    def _select_draft_tokens(
        self,
        mask_hidden: torch.Tensor,  # [B, Q-1, H]
        mask_logits: torch.Tensor,  # [B, Q-1, V]
        anchors: torch.Tensor,  # [B] int64
        num_steps: int,
    ) -> torch.Tensor:
        batch_size, num_masks, _ = mask_logits.shape
        out = torch.empty((batch_size, num_steps), dtype=torch.int64, device=self.device)
        for b in range(batch_size):
            logits_b = mask_logits[b].float()
            if self.mask_token_id < logits_b.shape[-1]:
                logits_b[:, self.mask_token_id] = float("-inf")
            if self.use_litetree_chain and self.scorer is not None:
                log_p, ids = logits_b.log_softmax(-1).topk(_LITETREE_TOP_K, dim=-1)
                hidden_b = mask_hidden[b]
                if num_masks < _LITETREE_DEPTH:
                    pad = _LITETREE_DEPTH - num_masks
                    log_p = F.pad(log_p, (0, 0, 0, pad), value=float("-inf"))
                    ids = F.pad(ids, (0, 0, 0, pad), value=0)
                    hidden_b = F.pad(hidden_b, (0, 0, 0, pad), value=0.0)
                scores = self.scorer.scores(ids, log_p, anchors[b], hidden_b)
                out[b] = select_best_chain(scores, ids, num_steps=num_steps)
            else:
                out[b] = logits_b[:num_steps].argmax(dim=-1)
        return out

    def _graph_propose(self, tokens, positions, blocks, slots, lengths, fa3: FA3Prefix | None = None):
        """Capture once per batch and page capacity. Target caches stay read-only."""
        batch = tokens.shape[0]
        key = (batch, blocks.shape[1])
        dynamic = fa3 is None and blocks.shape[1] > 2
        inputs = tokens, positions, blocks, slots
        if fa3 is not None:
            inputs += tuple(fa3)
        if key not in self._draft_graphs:
            buffers = tuple(x.contiguous().clone() for x in inputs)
            stream = torch.npu.Stream()
            stream.wait_stream(torch.npu.current_stream())
            with torch.npu.stream(stream):
                for _ in range(2):
                    expected = self._graph_body(*buffers[:4], lengths, *buffers[4:])
            torch.npu.synchronize()
            if dynamic:
                from vllm_ascend.compilation.updatable_graph import UpdatableGraph

                graph = UpdatableGraph()
                update_stream = torch.npu.Stream()
            else:
                graph = torch.npu.NPUGraph()
                update_stream = None
            with torch.npu.graph(graph, stream=stream):
                output = self._graph_body(*buffers[:4], lengths, *buffers[4:], capture_dynamic=dynamic)
            if dynamic and len(graph.tasks) != len(self.fa_indices):
                raise RuntimeError("Missing SoloSpec prefix attention graph tasks")
            # Keep this exact scratch allocation alive even if a larger batch
            # subsequently replaces the eager scratch arena.
            _replay_draft(graph, update_stream, lengths)
            if not torch.equal(output, expected):
                raise RuntimeError("SoloSpec draft graph differs from same-shape eager chain")
            self._draft_graphs[key] = graph, buffers, output, self._scratch_ssm, stream, update_stream
            logger.info(
                "SoloSpec draft ACLGraph replay verified B=%d Q=32 prefix_bucket=%d backend=%s",
                batch,
                key[1] * 128,
                "FA3" if fa3 is not None else "FIA",
            )
            return output
        graph, buffers, output, _, _, update_stream = self._draft_graphs[key]
        for dst, src in zip(buffers, inputs, strict=True):
            if dst.shape != src.shape or dst.dtype != src.dtype:
                raise RuntimeError("SoloSpec graph input geometry changed")
            dst.copy_(src)
        _replay_draft(graph, update_stream, lengths)
        if fa3 is not None and key not in self._logged_fa3_replays:
            # This is a cache hit with refreshed inputs, distinct from the capture self-check.
            self._logged_fa3_replays.add(key)
            logger.info(
                "SoloSpec FA3 cached draft replay B=%d pages=%d prefix_min=%d prefix_max=%d",
                batch,
                key[1],
                min(lengths),
                max(lengths),
            )
        return output

    def _graph_body(self, tokens, positions, blocks, slots, lengths, *fa3_buffers, capture_dynamic=False):
        batch, q_len = tokens.shape
        if fa3_buffers:
            hidden, logits = self._run_draft_forward(
                tokens, positions, lengths, blocks, slots, fa3=FA3Prefix(*fa3_buffers)
            )
            return self._select_draft_tokens(hidden, logits, tokens[:, 0], self.num_speculative_steps)
        table, mask = blocks, None
        if blocks.shape[1] == 2:
            table, mask = _masked_prefix(positions[:, :1], blocks, q_len)
            lengths = [256] * batch
        hidden, logits = self._run_draft_forward(tokens, positions, lengths, table, slots, mask, capture_dynamic)
        return self._select_draft_tokens(hidden, logits, tokens[:, 0], self.num_speculative_steps)

    @torch.inference_mode()
    def propose(
        self,
        input_batch: InputBatch,
        attn_metadata: dict[str, Any],
        slot_mappings: dict[str, torch.Tensor],
        last_hidden_states: torch.Tensor,
        aux_hidden_states: list[torch.Tensor] | None,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        last_sampled: torch.Tensor,
        next_prefill_tokens: torch.Tensor,
        temperature: torch.Tensor,
        seeds: torch.Tensor,
        dp_sync_state: DPSyncState | None = None,
        dummy_run: bool = False,
        skip_attn_for_dummy_run: bool = False,
        mm_inputs: tuple[list[torch.Tensor], torch.Tensor] | None = None,
        is_profile: bool = False,
        num_speculative_tokens: int | None = None,
    ) -> torch.Tensor:
        num_reqs = input_batch.num_reqs
        num_steps = self.num_speculative_steps if num_speculative_tokens is None else num_speculative_tokens
        draft_out = self.draft_tokens[:num_reqs]
        draft_out.zero_()

        if dummy_run or is_profile or num_reqs == 0 or num_steps <= 0:
            return draft_out

        mapping = input_batch.idx_mapping[:num_reqs].long()
        counts = num_sampled[:num_reqs]
        # One host read selects the active requests and the graph bucket.
        valid = (mapping >= 0) & (counts > 0)
        if self.device.type == "cpu" and not valid.any():
            return draft_out
        lengths = self.req_states.num_computed_tokens.gpu.index_select(0, mapping.clamp_min(0))
        lengths_host = torch.where(valid, lengths, -1).tolist()
        active_batch_indices = [i for i, length in enumerate(lengths_host) if length >= 0]
        if not active_batch_indices:
            return draft_out
        prefix_lens = [int(lengths_host[i]) for i in active_batch_indices]
        active_b_t = torch.arange(num_reqs, device=self.device)
        if len(active_batch_indices) != num_reqs:
            active_b_t = torch.tensor(active_batch_indices, dtype=torch.long, device=self.device)
        req_idx_t = mapping.index_select(0, active_b_t)
        last_sampled_flat = last_sampled.reshape(-1)
        anchors = last_sampled_flat.index_select(0, req_idx_t).to(torch.int64)

        q_len = self.draft_block_size
        batch_size = len(active_batch_indices)
        token_ids = torch.full((batch_size, q_len), self.mask_token_id, dtype=torch.int64, device=self.device)
        token_ids[:, 0] = anchors

        pos_offsets = torch.arange(q_len, dtype=torch.int64, device=self.device)
        prefix_t = lengths.index_select(0, active_b_t).long().unsqueeze(1)
        positions = prefix_t + pos_offsets.unsqueeze(0)

        fa_meta = attn_metadata.get(self.fa_layer_name) if (attn_metadata and self.fa_layer_name) else None
        meta_bt = getattr(fa_meta, "block_tables", None) if fa_meta is not None else None
        if meta_bt is not None and meta_bt.shape[0] >= num_reqs:
            fa_bt = meta_bt.index_select(0, active_b_t).to(torch.int32)
        else:
            fa_bt = self.block_tables.block_tables[self.fa_group_id].gpu.index_select(0, req_idx_t)
            if self.fa_blocks_per_manager > 1:
                factor = self.fa_blocks_per_manager
                offs = torch.arange(factor, dtype=fa_bt.dtype, device=fa_bt.device)
                fa_bt = (fa_bt.unsqueeze(-1) * factor + offs).reshape(fa_bt.shape[0], -1)
        gdn_slots = resolve_gdn_slots(
            self.gdn_groups,
            attn_metadata,
            self.block_tables,
            active_b_t,
            req_idx_t,
            counts,
        )

        if (self.use_draft_graph or self.use_fa3) and not self._physical_block_size:
            cache, value_cache = _extract_fa_kv_cache(self.layers[self.fa_indices[0]].self_attn.attn)
            if self.use_fa3:
                cache, _ = logical_kv(cache, value_cache, self.fa_num_kv)
                self._fa3_dtype = cache.dtype
            self._physical_block_size = cache.shape[1]
        graph_eligible = (
            self.use_draft_graph
            and self.device.type == "npu"
            and (fa3_graph_supported(batch_size, max(prefix_lens)) if self.use_fa3 else batch_size <= 2)
            and self.tp_size == 4
            and q_len == 32
            and num_steps == self.num_speculative_steps
            and min(prefix_lens) > 0
            and self._physical_block_size == 128
        )
        fa3 = None
        if self.use_fa3:
            pages = fa3_pages(max(prefix_lens), self._physical_block_size, fa_bt.shape[1], graph_eligible)
            fa_bt = fa_bt[:, :pages]
            fa3 = prepare_fa3_prefix(
                positions,
                prefix_lens,
                pages,
                self._physical_block_size,
                self.fa_num_q,
                self.fa_num_kv,
                self.fa_head_dim,
                self._fa3_dtype,
            )
            logger.info_once("SoloSpec draft prefix uses noncausal paged FA3 with device sequence lengths")
        else:
            pages = 2 if max(prefix_lens) <= 256 else 8
            graph_eligible = (
                graph_eligible
                and max(prefix_lens) <= 1024
                and fa_bt.shape[1] >= pages
                and (pages == 2 or (self.use_fused_ops and self.fa_num_kv == 1 and self.fa_head_dim == 256))
            )
        if graph_eligible:
            selected = self._graph_propose(token_ids, positions, fa_bt[:, :pages], gdn_slots, prefix_lens, fa3)
        else:
            hidden, logits = self._run_draft_forward(token_ids, positions, prefix_lens, fa_bt, gdn_slots, fa3=fa3)
            selected = self._select_draft_tokens(hidden, logits, anchors, num_steps=num_steps)

        draft_out[:, :num_steps].index_copy_(0, active_b_t, selected.to(draft_out.dtype))
        return draft_out
