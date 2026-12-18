# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FP32 C2 ring compressor, ratio-1 path, and fused RMS normalization."""

import torch
from torch import nn
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.v1.kv_cache_interface import CircularBufferSpec

from vllm_ascend.attention.dsa_v41 import DeepseekV41CacheLayer
from vllm_ascend.core.kv_cache_interface import AscendCircularBufferSpec
from vllm_ascend.models.deepseek_v41.cache_config import STATE_RING_ROWS, uses_a5_packed_cache


class DeepseekV41Compressor(nn.Module):
    def __init__(self, config, ratio, vllm_config=None, prefix="compressor"):
        super().__init__()
        self.ratio = ratio
        self.width = config.head_dim
        dim = config.hidden_size
        self.wkv = nn.Linear(dim, self.width, bias=False, dtype=torch.float32 if ratio == 2 else torch.bfloat16)
        self.norm = RMSNorm(self.width, eps=config.rms_norm_eps, dtype=torch.bfloat16)
        if ratio == 2:
            self.wgate = nn.Linear(dim, self.width, bias=False, dtype=torch.float32)
            # Allocate persistent output before memory profiling, so its footprint
            # is included in the cache budget rather than added after allocation.
            if vllm_config is not None:
                capacity = getattr(vllm_config.scheduler_config, "max_num_batched_tokens", 4096)
                self.register_buffer(
                    "_ring_pooled",
                    torch.empty(capacity, self.width, dtype=torch.bfloat16, device=self.wkv.weight.device),
                    persistent=False,
                )
                # Each source must retain its own projections until sampling,
                # even after all the other source layers have run.
                self.register_buffer(
                    "_tree_staged_proj",
                    torch.empty(
                        capacity,
                        2 * self.width,
                        dtype=torch.float32,
                        device=self.wkv.weight.device,
                    ),
                    persistent=False,
                )
                self.register_buffer(
                    "_tree_emit_mask",
                    torch.empty(capacity, dtype=torch.bool, device=self.wkv.weight.device),
                    persistent=False,
                )
            # Standalone unfused-reference tests may supply pages explicitly.
            if vllm_config is not None:
                state_spec = AscendCircularBufferSpec if uses_a5_packed_cache() else CircularBufferSpec
                self.state_cache = DeepseekV41CacheLayer(
                    vllm_config,
                    f"{prefix}.state_cache",
                    state_spec(
                        block_size=STATE_RING_ROWS,
                        num_kv_heads=1,
                        head_size=2 * self.width,
                        dtype=torch.float32,
                        head_size_v=0,
                    ),
                )

    def prepare_ring_compressor(self, max_tokens, device):
        """Resolve ring-compressor hardware before capture."""
        from vllm_ascend.ops.triton.compressor.compressor_triton import _cube_core_num

        self._ring_num_cores = _cube_core_num()

    def pool_projected(self, kv, scores, metadata):
        from vllm_ascend.ops.triton.compressor.compressor_triton import compressor_from_projected

        pooled = compressor_from_projected(
            kv,
            scores,
            self.state_cache.kv_cache[0].squeeze(-2),
            metadata.c2_ring_metadata,
            self._ring_pooled[: kv.shape[0]],
            max_query_len=metadata.max_query_len,
            num_cores=self._ring_num_cores,
        )
        return self.norm(pooled)

    def pool_projected_tree(
        self,
        kv,
        scores,
        parents,
        depths,
        req_ids,
        prefix_lens,
        ring_block_ids,
        query_start_loc,
    ):
        """Return normalized node rows and an emission mask. The ring stays read-only."""
        from vllm_ascend.ops.triton.compressor.compressor_triton import (
            _cube_core_num,
            compressor_from_projected_tree,
        )

        n = kv.shape[0]
        num_cores = getattr(self, "_ring_num_cores", None) or _cube_core_num()
        pooled, emit = compressor_from_projected_tree(
            kv,
            scores,
            self.state_cache.kv_cache[0],
            parents,
            depths,
            req_ids,
            prefix_lens,
            ring_block_ids,
            query_start_loc,
            self._tree_staged_proj[:n],
            self._ring_pooled[:n],
            self._tree_emit_mask[:n],
            num_cores=num_cores,
        )
        return self.norm(pooled), emit

    def commit_ring_tree(
        self,
        accepted_node_ids,
        accepted_lens,
        prefix_lens,
        ring_block_ids,
        query_start_loc,
    ):
        """Commit a root-inclusive path from this source's most recent verify."""
        from vllm_ascend.ops.triton.compressor.compressor_triton import (
            _cube_core_num,
            commit_c2_ring_tree,
        )

        num_cores = getattr(self, "_ring_num_cores", None) or _cube_core_num()
        commit_c2_ring_tree(
            self._tree_staged_proj,
            self.state_cache.kv_cache[0],
            accepted_node_ids,
            accepted_lens,
            prefix_lens,
            ring_block_ids,
            query_start_loc,
            num_cores=num_cores,
        )

    def forward(self, x):
        """Project an uncompressed source; ratio-2 uses ``pool_projected``."""
        return self.norm(self.wkv(x))
