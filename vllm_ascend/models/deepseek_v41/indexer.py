# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""V4.1 index projections, quantized QLI and cross-layer candidate selection."""

import torch
import torch_npu
from torch import nn
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import ReplicatedLinear

from vllm_ascend.attention.dsa_v41 import (
    DeepseekV41CacheLayer,
    _a5_table_rows,
    _op_b_enabled,
    scatter_cache_sk,
)
from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.models.deepseek_v41.cache_config import (
    make_folded_index_cache_spec,
    make_index_cache_spec,
    uses_a5_packed_cache,
)
from vllm_ascend.ops.triton.fold_indexer_cache import fold_indexer_cache_rows
from vllm_ascend.ops.triton.prepare_indexer_indices import prepare_indexer_indices
from vllm_ascend.ops.triton.quantize_indexer_query import quantize_indexer_query
from vllm_ascend.ops.triton.quantize_mxfp4_indexer import quantize_mxfp4_indexer
from vllm_ascend.worker.device_metadata import (
    DeviceMetadataStage,
    wait_for_device_metadata,
)


class DeepseekV41Indexer(nn.Module):
    """Small side attention that selects compressed KV positions.

    All index heads are replicated on each TP rank for the correctness path,
    so every rank produces identical sparse indices without an all-reduce.
    """

    def __init__(
        self,
        config,
        owns_k,
        vllm_config,
        prefix,
        compress_ratio,
        quant_config=None,
        is_candidate_source=False,
    ):
        super().__init__()
        self.owns_k = owns_k
        self.packed_cache_ops = DeviceOperator.get_dsv41_packed_cache_ops()
        self.compress_ratio = compress_ratio
        self.n_heads = int(config.index_n_heads)
        self.width = int(config.index_head_dim)
        self.rope_width = int(config.qk_rope_head_dim)
        self.index_topk = int(config.index_topk)
        self.softmax_scale = self.width**-0.5
        self.weights_scale = self.softmax_scale * self.n_heads**-0.5
        self.wq_b = ReplicatedLinear(
            config.q_lora_rank,
            self.n_heads * self.width,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.wq_b",
            return_bias=False,
        )
        self.weights_proj = ReplicatedLinear(
            config.hidden_size,
            self.n_heads,
            bias=False,
            quant_config=None,
            prefix=f"{prefix}.weights_proj",
            return_bias=False,
        )
        if owns_k:
            self.wk = nn.Linear(
                config.head_dim,
                self.width,
                bias=False,
                dtype=torch.bfloat16,
            )
            self.k_norm = RMSNorm(self.width, eps=config.rms_norm_eps, dtype=torch.bfloat16)
            self.k_cache = DeepseekV41CacheLayer(
                vllm_config,
                f"{prefix}.k_cache",
                make_index_cache_spec(
                    block_size=vllm_config.cache_config.block_size,
                    head_size=self.width,
                    compress_ratio=compress_ratio,
                ),
            )
            self.k_cache_folded = (
                DeepseekV41CacheLayer(
                    vllm_config,
                    f"{prefix}.k_cache_folded",
                    make_folded_index_cache_spec(block_size=vllm_config.cache_config.block_size),
                )
                if is_candidate_source and uses_a5_packed_cache()
                else None
            )

    @staticmethod
    def _output(linear, value):
        output = linear(value)
        return output[0] if isinstance(output, tuple) else output

    def update_keys(self, latent, slots, cos, sin):
        """Publish source-owned index K before latent is RoPE'd as long KV."""
        if not self.owns_k or latent.shape[0] == 0:
            return
        key = self.k_norm(self.wk(latent)).view(-1, 1, self.width)
        DeviceOperator.apply_partial_rotary_inplace(key, cos, sin, start=self.width - self.rope_width, end=self.width)
        key = key.squeeze(1)
        k_cache, scale_cache = self.k_cache.kv_cache[0]
        if self.packed_cache_ops is not None:
            self.packed_cache_ops.write_index_cache((k_cache, scale_cache), slots, key)
            if self.k_cache_folded is not None:
                fold_indexer_cache_rows((k_cache, scale_cache), self.k_cache_folded.kv_cache[0], slots)
            return
        quantized, scale = torch_npu.npu_dynamic_quant(key, dst_type=torch.int8)
        scatter_cache_sk(k_cache, slots, quantized)
        scatter_cache_sk(
            scale_cache,
            slots,
            scale.unsqueeze(-1).to(torch.float16),
        )

    def select(
        self,
        hidden_states,
        qr,
        positions,
        cos,
        sin,
        source_cache,
        source_metadata,
        *,
        is_candidate_source,
        uses_candidate_filter,
        candidate_topk_blocks,
        candidate_block_size,
        candidates,
        candidate_lengths=None,
        topk_lengths=None,
        indices_output=None,
    ):
        """Score index K, optionally filter blocks, then return position TopK."""
        query = self.project_query(qr)
        self.apply_query_rope(query, cos, sin)
        weights = self.project_weights(hidden_states)

        return self.select_projected(
            query,
            weights,
            positions,
            source_cache,
            source_metadata,
            is_candidate_source=is_candidate_source,
            uses_candidate_filter=uses_candidate_filter,
            candidate_topk_blocks=candidate_topk_blocks,
            candidate_block_size=candidate_block_size,
            candidates=candidates,
            candidate_lengths=candidate_lengths,
            topk_lengths=topk_lengths,
            indices_output=indices_output,
        )

    def project_query(self, qr):
        return self._output(self.wq_b, qr).unflatten(-1, (self.n_heads, self.width))

    def apply_query_rope(self, query, cos, sin):
        DeviceOperator.apply_partial_rotary_inplace(query, cos, sin, start=self.width - self.rope_width, end=self.width)

    def project_weights(self, hidden_states):
        return self._output(self.weights_proj, hidden_states).float() * self.weights_scale

    def quantize_query(self, query):
        if self.packed_cache_ops is not None:
            return quantize_mxfp4_indexer(query)
        return quantize_indexer_query(query)

    def project_tree_keys(self, latent, cos, sin):
        """Return dense private K/scale rows before long KV RoPE mutates latent."""
        key = self.k_norm(self.wk(latent)).view(-1, 1, self.width)
        DeviceOperator.apply_partial_rotary_inplace(key, cos, sin, start=self.width - self.rope_width, end=self.width)
        quantized, scale = torch_npu.npu_dynamic_quant(key.squeeze(1), dst_type=torch.int8)
        return quantized, scale.reshape(-1, 1).half()

    def select_tree(self, hidden, qr, cos, sin, history, nodes, table, role, topology, plan):
        """Index only committed K via QLI, then compete against visible node K."""
        from vllm_ascend.ops.triton.spec_decode.tree.dsa_v41_tree import (
            build_tree_cmp_short_indices_triton,
            merge_tree_indexer_topk,
        )
        from vllm_ascend.worker.v2.spec_decode.tree import chain_pack

        ratio = self.compress_ratio
        if self.index_topk != 512 or ratio not in (1, 2):
            raise ValueError("V4.1 tree verification requires C1/C2 and Top-512")
        # FULL gears use a capacity bound including the root and maximum depth.
        # Never specialize the graph on capture-time device values.
        if plan["max_kv"] // ratio <= self.index_topk:
            key = ("v41_short", ratio)
            if key not in plan["query_metadata"]:
                plan["query_metadata"][key] = build_tree_cmp_short_indices_triton(plan, ratio)
            return plan["query_metadata"][key]

        query = self.project_query(qr)
        self.apply_query_rope(query, cos, sin)
        weights = self.project_weights(hidden).half()
        query, scale = self.quantize_query(query)
        layout = chain_pack._LAYOUT
        cache = plan["query_metadata"]
        schedule = ("v41_qli", ratio)
        if schedule not in cache:
            cu = layout["qsl"][: plan["n_req"] + 1].int().contiguous()
            lengths = plan["start"].index_select(0, cu[:-1].long()) // ratio
            boundaries = plan["req_cu"]
            max_query = max(b - a for a, b in zip(boundaries, boundaries[1:]))
            common = dict(
                cu_seqlens_q=cu,
                seqused_k=lengths,
                max_seqlen_q=max_query,
                layout_q="TND",
                layout_k="PA_BBND",
                mask_mode=0,
                cmp_ratio=ratio,
            )
            # V2 scheduling does not accept V3 candidate arguments.
            metadata = torch.ops._C_ascend.npu_quant_lightning_indexer_v2_metadata(
                self.n_heads,
                1,
                self.width,
                self.index_topk,
                2,
                batch_size=plan["n_req"],
                max_seqlen_k=plan["max_kv"] // ratio,
                **common,
            )
            cache[schedule] = common, metadata
        common, metadata = cache[schedule]
        # Candidate block IDs are prefix-only, independent of the joint TopK.
        # For A3 builds without mode 2 + NoMask, the runner can explicitly
        # request unfiltered mode 3 before capture (never revert to causal).
        consume = role.uses_candidate_filter and layout.get("v41_candidate_mode2", True)
        candidate_key = ("v41_candidates", topology.candidate_source_layer_id)
        selected, _, blocks = torch.ops._C_ascend.npu_quant_lightning_indexer_v3(
            query,
            history[0],
            weights,
            scale,
            history[1].squeeze(-1),
            self.index_topk,
            2,
            block_table=table[: plan["n_req"]],
            metadata=metadata,
            candidate_topk_index=cache[candidate_key] if consume else None,
            candidate_mode=1 if role.is_candidate_source else 2 if consume else 3,
            candidate_topk_blocks=topology.candidate_topk_blocks,
            candidate_block_size=topology.candidate_block_size,
            **common,
        )
        if role.is_candidate_source:
            cache[candidate_key] = blocks
        return merge_tree_indexer_topk(plan, ratio, selected, query, scale, weights, history, nodes, table)

    def select_tree_a5(
        self,
        hidden,
        qr,
        cos,
        sin,
        idx_caches,
        table,
        alloc,
        cmp_table_width,
        role,
        topology,
        plan,
        *,
        num_nodes=None,
        attn_scale=None,
    ):
        """A5 MXFP4 prefix-only QLI/QSLI (mask_mode=0) + emitting private-ancestor Top-K."""
        from vllm_ascend.ops import packaged_attention as ops
        from vllm_ascend.ops.triton.spec_decode.tree.a5_joint_topk import merge_a5_tree_indexer_topk
        from vllm_ascend.ops.triton.spec_decode.tree.a5_packed_pages import (
            build_a5_tree_cmp_short_indices,
        )

        ratio = self.compress_ratio
        if self.index_topk != 512 or ratio not in (1, 2):
            raise ValueError("A5 V4.1 tree verification requires C1/C2 and Top-512")

        cache = plan["query_metadata"]
        if plan["max_kv"] // ratio <= self.index_topk:
            key = ("a5_short", ratio, cmp_table_width, alloc.lane_stride, alloc.storage_block_size)
            if key not in cache:
                cache[key] = build_a5_tree_cmp_short_indices(
                    plan,
                    cmp_table_width,
                    alloc.lane_stride,
                    alloc.storage_block_size,
                    ratio,
                    topk=self.index_topk,
                    num_nodes=num_nodes,
                    attn_scale=attn_scale,
                )
            return cache[key]

        k_cache, s_cache, folded_cache = idx_caches
        query = self.project_query(qr)
        self.apply_query_rope(query, cos, sin)
        weights = self.project_weights(hidden).float().contiguous()
        q_quant, q_scale = self.quantize_query(query)
        q_scale_22 = q_scale.unflatten(-1, (2, 2)).contiguous()

        n_req = plan["n_req"]
        enabled = _op_b_enabled()
        # Query boundaries and prefix lengths are plan inputs. The table is
        # independently keyed by the actual scheduler group/view.
        lengths_key = ("a5_index_lengths", ratio, n_req)
        if enabled and lengths_key in cache:
            cu_q, seqused_k = cache[lengths_key]
        else:
            cu_q = plan["query_start_loc"][: n_req + 1].int().contiguous()
            seqused_k = (plan["prefix_lens"][:n_req] // ratio).clamp_min(1).to(torch.int32).contiguous()
            if enabled:
                cache[lengths_key] = cu_q, seqused_k
        idx_bt = _a5_table_rows(cache, table, n_req) if enabled else table[:n_req].contiguous()

        candidate_key = ("a5_candidates", topology.candidate_source_layer_id)
        use_qsli = bool(role.uses_candidate_filter and folded_cache is not None and candidate_key in cache)
        cand_blocks = topology.candidate_topk_blocks if role.is_candidate_source else -1
        cand_bs = topology.candidate_block_size if role.is_candidate_source or use_qsli else -1
        cand_indices, cand_lengths = cache[candidate_key] if use_qsli else (None, None)
        if enabled:
            meta_key = (
                "a5_index_meta", ratio, n_req, self.n_heads, self.width, self.index_topk,
                role.is_candidate_source, use_qsli, cand_blocks, cand_bs,
                cand_lengths.data_ptr() if use_qsli else None,
            )
        if enabled and meta_key in cache:
            index_meta = cache[meta_key][0]
        else:
            common = dict(
                cu_seqlens_q=cu_q,
                seqused_k=seqused_k,
                cmp_residual_k=None,
                batch_size=n_req,
                max_seqlen_q=-1,
                max_seqlen_k=-1,
                num_heads_q=self.n_heads,
                num_heads_k=1,
                head_dim=self.width,
                topk=self.index_topk,
                candidate_block_size=cand_bs,
                mask_mode=0,
                cmp_ratio=ratio,
                layout_q="TND",
                layout_k="PA_BBND",
            )
            if use_qsli:
                index_meta = ops.quant_sparse_lightning_indexer_metadata(cand_lengths, quant_mode=1, **common)
            else:
                index_meta = ops.quant_lightning_indexer_metadata(candidate_topk_blocks=cand_blocks, **common)
            if enabled:
                # Retain the source so its address cannot be recycled within the plan.
                cache[meta_key] = index_meta, cand_lengths

        if use_qsli:
            prefix_indices, prefix_scores = ops.quant_sparse_lightning_indexer(
                q_quant,
                folded_cache.squeeze(2),
                weights,
                q_scale_22,
                cand_indices,
                cand_lengths,
                self.index_topk,
                1,
                topology.candidate_block_size,
                cu_seqlens_q=cu_q,
                seqused_k=seqused_k,
                cmp_residual_k=None,
                block_table=idx_bt,
                metadata=index_meta,
                max_seqlen_q=-1,
                mask_mode=0,
                cmp_ratio=ratio,
                layout_q="TND",
                layout_k="PA_BBND",
                return_value=True,
            )
        else:
            prefix_indices, prefix_scores, cand_out, cand_len = ops.quant_lightning_indexer(
                q_quant,
                k_cache,
                weights,
                q_scale_22,
                s_cache.unflatten(-1, (2, 2)),
                self.index_topk,
                1,
                candidate_topk_blocks=cand_blocks,
                candidate_block_size=cand_bs,
                cu_seqlens_q=cu_q,
                seqused_k=seqused_k,
                cmp_residual_k=None,
                block_table=idx_bt,
                metadata=index_meta,
                max_seqlen_q=-1,
                mask_mode=0,
                cmp_ratio=ratio,
                layout_q="TND",
                layout_k="PA_BBND",
                return_value=True,
            )
            if role.is_candidate_source:
                cache[candidate_key] = (cand_out, cand_len)

        return merge_a5_tree_indexer_topk(
            plan,
            ratio,
            cmp_table_width,
            alloc,
            prefix_indices,
            prefix_scores,
            q_quant,
            q_scale,
            weights,
            k_cache,
            s_cache,
            topk=self.index_topk,
            num_nodes=num_nodes,
            attn_scale=attn_scale,
        )

    def select_projected(
        self,
        query,
        weights,
        positions,
        source_cache,
        source_metadata,
        *,
        is_candidate_source,
        uses_candidate_filter,
        candidate_topk_blocks,
        candidate_block_size,
        candidates,
        candidate_lengths=None,
        topk_lengths=None,
        indices_output=None,
        quantized_query=None,
        query_scale=None,
    ):
        """Run QLI V2 on paged INT8 K; candidates are block IDs, not positions.

        Source and consumer share [tokens, 1, candidate_topk_blocks] INT32
        block IDs only within this forward. Query quantization and position
        ordering stay outside the native QLI/candidate operator.
        """
        candidate_shape = (query.shape[0], 1, candidate_topk_blocks)
        topk = self.index_topk
        if query.shape[0] == 0:
            selected = (
                torch.full((0, topk), -1, dtype=torch.int32, device=query.device)
                if indices_output is None
                else indices_output
            )
            if is_candidate_source:
                candidates = torch.full(candidate_shape, -1, dtype=torch.int32, device=query.device)
            return selected, candidates
        if source_metadata.max_cache_seq_len == 0:
            if indices_output is not None:
                indices_output.fill_(-1)
            if topk_lengths is not None:
                topk_lengths.zero_()
            if is_candidate_source and candidate_lengths is not None:
                candidate_lengths.zero_()
            selected = (
                torch.full((query.shape[0], 0), -1, dtype=torch.int32, device=query.device)
                if indices_output is None
                else indices_output
            )
            if is_candidate_source:
                candidates = torch.full(candidate_shape, -1, dtype=torch.int32, device=query.device)
            return selected, candidates

        if self.packed_cache_ops is not None:
            return self.packed_cache_ops.run_a5_indexer(
                query,
                weights,
                positions,
                source_cache,
                source_metadata,
                topk=topk,
                compress_ratio=self.compress_ratio,
                is_candidate_source=is_candidate_source,
                uses_candidate_filter=uses_candidate_filter,
                candidate_topk_blocks=candidate_topk_blocks,
                candidate_block_size=candidate_block_size,
                candidates=candidates,
                candidate_lengths=candidate_lengths,
                topk_lengths=topk_lengths,
                indices_output=indices_output,
                quantized_query=quantized_query,
                query_scale=query_scale,
            )

        if quantized_query is None:
            quantized_query, query_scale = self.quantize_query(query)
        weights = weights.to(torch.float16)
        key, key_scale = source_cache
        key_scale = key_scale.squeeze(-1)  # Preserve the Hybrid cache page stride.
        cu_seqlens_q = source_metadata.query_start_loc
        seqused_k = source_metadata.cache_seq_lens
        residual = source_metadata.cmp_residual
        common = dict(
            cu_seqlens_q=cu_seqlens_q,
            seqused_k=seqused_k,
            cmp_residual_k=residual,
            max_seqlen_q=source_metadata.max_query_len,
            layout_q="TND",
            layout_k="PA_BBND",
            mask_mode=3,
            cmp_ratio=self.compress_ratio,
        )
        op_metadata = source_metadata.qli_metadata
        wait_for_device_metadata(DeviceMetadataStage.INDEXER, id(op_metadata))
        mode = 1 if is_candidate_source else 2 if uses_candidate_filter else 3
        selected, _, candidate_out = torch.ops._C_ascend.npu_quant_lightning_indexer_v3(
            quantized_query,
            key,
            weights,
            query_scale,
            key_scale,
            topk,
            2,
            block_table=source_metadata.block_table,
            metadata=op_metadata,
            candidate_topk_index=candidates if uses_candidate_filter else None,
            candidate_mode=mode,
            candidate_topk_blocks=candidate_topk_blocks,
            candidate_block_size=candidate_block_size,
            **common,
        )
        selected = prepare_indexer_indices(
            selected.squeeze(1),
            positions,
            self.compress_ratio,
            indices_output=indices_output,
            lengths_output=topk_lengths,
        )
        return selected, candidate_out if is_candidate_source else candidates
