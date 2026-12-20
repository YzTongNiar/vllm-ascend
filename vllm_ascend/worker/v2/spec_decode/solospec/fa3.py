# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Read-only FA3 prefix attention for SoloSpec draft blocks on A3."""

from typing import NamedTuple

import torch

# Keep a 128K prompt and its decode tail in one capture (1056 physical pages).
FA3_GRAPH_BUCKETS = (256, 1024, 4096, 32768, 135168)


def fa3_graph_supported(batch: int, longest_prefix: int) -> bool:
    """Use exact active batches, including partially drained serving batches."""
    return 1 <= batch <= 8 and 0 < longest_prefix <= FA3_GRAPH_BUCKETS[-1]


def logical_kv(k: torch.Tensor, v: torch.Tensor, kv_heads: int):
    """Expose BBND pages, including a TP4 HND cache with one local head."""
    if k.ndim != 4 or k.shape != v.shape:
        raise ValueError("SoloSpec FA3 requires matching four-dimensional K and V pages")
    if k.shape[2] != kv_heads:
        if k.shape[1] != kv_heads:
            raise ValueError("Unexpected SoloSpec FA3 KV head count")
        k, v = k.transpose(1, 2), v.transpose(1, 2)
    # FA3 consumes a stride for each physical page. Avoid implicit contiguous()
    # over an entire hybrid arena if an unsupported inner layout arrives.
    _, size, heads, dim = k.shape
    if k.stride()[1:] != v.stride()[1:] or k.stride()[1:] not in (
        (heads * dim, dim, 1),
        (dim, size * dim, 1),
    ):
        raise ValueError("SoloSpec FA3 requires packed BBND or BNBD page interiors")
    return k, v


def live_page_table(table: torch.Tensor, lengths: torch.Tensor, page_size: int) -> torch.Tensor:
    """Remove stale or sentinel entries from the unused tail once per draft."""
    offsets = torch.arange(table.shape[1], dtype=torch.int32, device=table.device) * page_size
    return torch.where(offsets < lengths, table, 0)


def fa3_pages(length: int, page_size: int, available: int, graph: bool) -> int:
    """Never overrun a short block table or capture one graph per live page count."""
    required = (length + page_size - 1) // page_size
    if required > available:
        raise ValueError("SoloSpec FA3 prefix exceeds the available full-attention block table")
    if graph:
        for bucket in FA3_GRAPH_BUCKETS:
            if length <= bucket:
                return min(available, bucket // page_size)
    return required


class FA3Prefix(NamedTuple):
    """Two graph inputs, refreshed together once per proposal for all FA layers."""

    cache_seqlens: torch.Tensor
    scheduler_metadata: torch.Tensor

    def __call__(self, q, k, v, table, lengths, scale, block_size):
        from flash_attn_npu_3 import flash_attn_with_kvcache

        if q.shape[0] != self.cache_seqlens.numel() or block_size != k.shape[1]:
            raise ValueError("SoloSpec FA3 batch or page geometry mismatch")
        # Omitting k= and v= is required: they would append to the KV cache.
        out, lse, *_ = flash_attn_with_kvcache(
            q.contiguous(),
            k,
            v,
            cache_seqlens=self.cache_seqlens,
            page_table=table.contiguous(),
            softmax_scale=scale,
            causal=False,
            scheduler_metadata=self.scheduler_metadata,
            num_splits=1,
            return_softmax_lse=True,
        )
        if out.shape != q.shape or lse.dtype != torch.float32:
            raise RuntimeError("Unexpected SoloSpec FA3 attention output or log-sum-exp")
        return out, lse


def prepare_fa3_prefix(
    positions: torch.Tensor,
    prefix_lens: list[int],
    pages: int,
    page_size: int,
    q_heads: int,
    kv_heads: int,
    head_dim: int,
    dtype: torch.dtype,
) -> FA3Prefix | None:
    """Tile outside capture. AICPU scheduler events cannot be captured on all CANN versions."""
    from flash_attn_npu_3 import get_scheduler_metadata

    active = [i for i, length in enumerate(prefix_lens) if length > 0]
    if not active:
        return None  # split_bidirectional_attention returns local attention alone.
    if max(prefix_lens) > pages * page_size:
        raise ValueError("SoloSpec FA3 scheduler capacity is smaller than the active prefix")
    lengths = positions[:, 0].to(torch.int32).contiguous()
    if len(active) != len(prefix_lens):
        # Mixed zero-length requests only occur on the eager path. Match the
        # indices used to gather query rows and block tables in the split.
        lengths = lengths.index_select(0, torch.tensor(active, dtype=torch.long, device=positions.device))
    metadata = get_scheduler_metadata(
        batch_size=len(active),
        max_seqlen_q=positions.shape[1],
        max_seqlen_k=pages * page_size,
        num_heads_q=q_heads,
        num_heads_kv=kv_heads,
        headdim=head_dim,
        cache_seqlens=lengths,
        qkv_dtype=dtype,
        page_size=page_size,
        causal=False,
        num_splits=1,
    )
    return FA3Prefix(lengths, metadata)
