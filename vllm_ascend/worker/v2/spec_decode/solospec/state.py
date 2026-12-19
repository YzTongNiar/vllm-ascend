# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Read-only GDN state for SoloSpec drafting after target sampling."""

from dataclasses import dataclass
from typing import Any

import torch
from vllm.triton_utils import tl, triton


@dataclass(frozen=True)
class GDNCacheGroups:
    # Indices into the compact GDN group list, in GDN layer order.
    layer_groups: tuple[int, ...]
    # Each item is (KV cache group id, representative metadata key, RecoverSSM).
    groups: tuple[tuple[int, str, bool], ...]


def build_gdn_groups(layers: list[Any], gdn_indices: list[int], kv_cache_config: Any) -> GDNCacheGroups:
    """Bind each layer to the cache group that owns its physical state pages."""
    by_name = {name: gid for gid, group in enumerate(kv_cache_config.kv_cache_groups) for name in group.layer_names}
    groups: list[tuple[int, str, bool]] = []
    compact: dict[int, int] = {}
    layer_groups = []
    for idx in gdn_indices:
        layer = layers[idx].linear_attn
        name = layer.prefix
        if name not in by_name:
            raise ValueError(f"No GDN cache group for {name}")
        gid = by_name[name]
        recover = bool(getattr(layer, "use_gdn_recoverssm", False))
        if gid not in compact:
            compact[gid] = len(groups)
            groups.append((gid, name, recover))
        elif groups[compact[gid]][2] != recover:
            raise ValueError(f"Inconsistent GDN checkpoint layout in group {gid}")
        layer_groups.append(compact[gid])
    return GDNCacheGroups(tuple(layer_groups), tuple(groups))


def _spec_slots(table: torch.Tensor, sampled: torch.Tensor, recover: bool) -> torch.Tensor:
    # num_sampled includes the new bonus. The target consumed the same number
    # of tokens, starting at the previous pending root, excluding that bonus.
    first = table[:, 0].long()
    if recover:
        # postprocess_state committed the SSM and compacted the conv window.
        return torch.stack((first, torch.zeros_like(first), first), dim=1)
    offset = (sampled.long() - 1).clamp(0, table.shape[1] - 1)
    ssm = table.gather(1, offset[:, None]).squeeze(1)
    return torch.stack((first, offset, ssm.long()), dim=1)


def _group_slots(meta, block_tables, gid, recover, active, requests, sampled):
    spec = getattr(meta, "spec_state_indices_tensor", None)
    non_spec = getattr(meta, "non_spec_state_indices_tensor", None)
    if spec is None and non_spec is None:
        # In none mode the request-level Mamba block table has the same
        # columns, but its rows are persistent request indices, not batch rows.
        table = block_tables.block_tables[gid].gpu.index_select(0, requests)
        return _spec_slots(table, sampled.index_select(0, active), recover)
    if spec is None:
        first = non_spec.index_select(0, active).long()
        return torch.stack((first, torch.zeros_like(first), first), dim=1)
    if non_spec is None:
        return _spec_slots(spec.index_select(0, active), sampled.index_select(0, active), recover)

    # Mixed prefill/decode metadata compacts the two populations separately.
    # Include graph padding in the inverse map, then gather only live rows.
    si = meta.spec_sequence_indices.long()
    ni = meta.non_spec_sequence_indices.long()
    size = si.numel() + ni.numel()
    counts = torch.nn.functional.pad(sampled, (0, size - sampled.numel()), value=1)
    rows = _spec_slots(spec[: si.numel()], counts.index_select(0, si), recover)
    first = non_spec[: ni.numel()].long()
    result = rows.new_empty((size, 3))
    result.index_copy_(0, si, rows)
    result.index_copy_(0, ni, torch.stack((first, torch.zeros_like(first), first), dim=1))
    return result.index_select(0, active)


def resolve_gdn_slots(
    groups: GDNCacheGroups,
    attn_metadata: dict[str, Any],
    block_tables: Any,
    active_batch_indices: torch.Tensor,
    active_req_indices: torch.Tensor,
    num_sampled: torch.Tensor,
) -> torch.Tensor:
    """Return [G,B,3] device-resident (conv page, history offset, SSM page)."""
    active = active_batch_indices.long()
    requests = active_req_indices.long()
    return torch.stack(
        [
            _group_slots((attn_metadata or {}).get(name), block_tables, gid, recover, active, requests, num_sampled)
            for gid, name, recover in groups.groups
        ]
    )


@triton.jit
def _load_gdn_state_kernel(
    conv,
    ssm,
    slots,
    hist,
    scratch,
    conv_page_stride: tl.int64,
    conv_time_stride: tl.int64,
    conv_channel_stride: tl.int64,
    ssm_page_stride: tl.int64,
    scratch_stride: tl.int64,
    conv_pages,
    ssm_pages,
    MAX_OFF: tl.constexpr,
    CHANNELS: tl.constexpr,
    HISTORY: tl.constexpr,
    STATE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Each state page can have large padding. Gather only the live slices,
    # without materializing a contiguous copy of the entire target cache.
    chunk = tl.program_id(0)
    b = tl.program_id(1)
    state_chunks = tl.cdiv(STATE, BLOCK)
    if chunk < state_chunks:
        page = tl.load(slots + b * 3 + 2).to(tl.int64)
        valid = (page > 0) & (page < ssm_pages)
        offsets = chunk * BLOCK + tl.arange(0, BLOCK)
        x = tl.load(ssm + page * ssm_page_stride + offsets, mask=valid & (offsets < STATE), other=0.0)
        tl.store(scratch + b * scratch_stride + offsets, x, mask=offsets < STATE)
    else:
        page = tl.load(slots + b * 3).to(tl.int64)
        start = tl.load(slots + b * 3 + 1).to(tl.int64)
        valid = (page > 0) & (page < conv_pages) & (start >= 0) & (start <= MAX_OFF)
        tiles = tl.cdiv(CHANNELS, BLOCK)
        row = (chunk - state_chunks) // tiles
        cols = (chunk - state_chunks) % tiles * BLOCK + tl.arange(0, BLOCK)
        base = conv + page * conv_page_stride + (start + row) * conv_time_stride
        h = tl.load(base + cols * conv_channel_stride, mask=valid & (cols < CHANNELS), other=0.0)
        tl.store(hist + (b * HISTORY + row) * CHANNELS + cols, h, mask=cols < CHANNELS)


def load_gdn_state(
    conv_cache: torch.Tensor,
    ssm_cache: torch.Tensor,
    scratch_ssm: torch.Tensor,
    slots: torch.Tensor,
    q_len: int,
    conv_width: int,
    qkv_size: int,
) -> torch.Tensor:
    """Load [B,W-1,C] history and scratch SSM pages 0,Q+1,... without touching target state."""
    batch = slots.shape[0]
    history = conv_width - 1
    conv = conv_cache if conv_cache.shape[2] == qkv_size else conv_cache.transpose(1, 2)
    if conv.shape[2] != qkv_size or conv.shape[1] < history:
        raise ValueError(f"Invalid GDN convolution cache shape {tuple(conv_cache.shape)}")
    max_off = conv.shape[1] - history
    if slots.shape != (batch, 3) or scratch_ssm.shape[0] < batch * (q_len + 1):
        raise ValueError("Invalid GDN slots or draft scratch capacity")
    if ssm_cache.shape[1:] != scratch_ssm.shape[1:]:
        raise ValueError("Incompatible target and scratch SSM shapes")
    initial = scratch_ssm[: batch * (q_len + 1) : q_len + 1]
    if conv.device.type == "npu":
        if not ssm_cache[0].is_contiguous() or not scratch_ssm[0].is_contiguous():
            raise ValueError("GDN requires contiguous inner SSM dimensions")
        hist = conv.new_empty((batch, history, qkv_size))
        state = ssm_cache[0].numel()
        block = 4096
        grid = (triton.cdiv(state, block) + history * triton.cdiv(qkv_size, block), batch)
        _load_gdn_state_kernel[grid](
            conv,
            ssm_cache,
            slots.contiguous(),
            hist,
            initial,
            conv.stride(0),
            conv.stride(1),
            conv.stride(2),
            ssm_cache.stride(0),
            initial.stride(0),
            conv.shape[0],
            ssm_cache.shape[0],
            max_off,
            qkv_size,
            history,
            state,
            block,
        )
        return hist

    page, start, ssm_page = slots.unbind(dim=1)
    valid = (page > 0) & (page < conv.shape[0]) & (start >= 0) & (start <= max_off)
    times = start.clamp(0, max_off)[:, None] + torch.arange(history, device=conv.device)
    hist = conv[page.clamp(0, conv.shape[0] - 1)[:, None], times]
    ssm_valid = (ssm_page > 0) & (ssm_page < ssm_cache.shape[0])
    states = ssm_cache.index_select(0, ssm_page.clamp(0, ssm_cache.shape[0] - 1))
    initial.copy_(torch.where(ssm_valid[:, None, None, None], states, 0.0))
    return torch.where(valid[:, None, None], hist, 0.0)
