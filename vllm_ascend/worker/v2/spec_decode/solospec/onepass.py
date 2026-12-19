# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Synchronous one-request SoloSpec One-Pass adapter for an idle A3 TP4 worker."""

from collections.abc import Collection

import torch

from vllm_ascend.solospec.engine import BLOCK_SIZE, AscendSoloSpecEngine
from vllm_ascend.worker.v2.spec_decode.solospec.fa3 import FA3Prefix, prepare_fa3_prefix
from vllm_ascend.worker.v2.spec_decode.solospec.onepass_head import OnePassHead
from vllm_ascend.worker.v2.spec_decode.solospec.onepass_lora import (
    attach_synthetic_onepass_lora,
    restore_onepass_lora,
)
from vllm_ascend.worker.v2.spec_decode.solospec.onepass_state import (
    OnePassCommit,
    OnePassResult,
    OnePassTree,
    build_onepass_layout,
    greedy_verify,
)
from vllm_ascend.worker.v2.spec_decode.solospec.speculator import split_bidirectional_attention


class SyntheticOnePassRunner(AscendSoloSpecEngine):
    """Run Q64 on real target layers with private, request-local caches.

    Only the packed backbone is captured. The synchronous host tree builder
    and commit operate outside replay. Never share this runner across requests
    or install the experimental adapter on a worker serving concurrent traffic.
    """

    _attention_label = "fa3"

    def __init__(self, language_model, device: torch.device, max_seq_len: int = 4096):
        import flash_attn_npu_3 as fa3

        if max_seq_len < 64 or device.type != "npu":
            raise ValueError("Expected A3 and a capacity of at least 64 tokens")
        self.fa3 = fa3
        super().__init__(language_model, None, device, max_seq_len=max_seq_len)
        self.scratch = torch.arange(max_seq_len, max_seq_len + 64, device=device, dtype=torch.long)
        self.local_mask = torch.empty((1, 1, 64, 64), device=device, dtype=torch.bool)
        self.prefix: FA3Prefix | None = None
        self.graph = None
        self.graph_outputs = None
        self.replays = 0
        self.rounds = 0
        self.tree: OnePassTree | None = None
        self.carry = None
        self.handle = attach_synthetic_onepass_lora(self.model, self.lora_ctrl, device)

    def _init_adapters(self, pair_dir, device):
        self.head = OnePassHead(self.model.model.embed_tokens, device)

    def _init_timing_weights(self):
        # This runner uses its own seeded scorer instead of the timing proxy.
        pass

    def close(self):
        try:
            torch.npu.synchronize()
        finally:
            self.graph_outputs = None
            self.graph = None
            restore_onepass_lora(self.handle)
            self.tree = None
            self.carry = None

    def _prefill_mask(self, length, width):
        return None  # FA3 applies the causal mask in the kernel.

    def _attend(self, fi, q, k, v, table, kv_len, mask, *, prefill=False):
        rows = q.shape[0]
        query = q.view(1, rows, self.fa_num_q, self.fa_head_dim)
        keys, values = self.k_caches[fi], self.v_caches[fi]
        if prefill or rows == 1:
            if fi == 0:
                self.causal_lengths = torch.tensor([kv_len], dtype=torch.int32, device=self.device)
                self.causal_metadata = self.fa3.get_scheduler_metadata(
                    batch_size=1,
                    max_seqlen_q=rows,
                    max_seqlen_k=table.shape[1] * BLOCK_SIZE,
                    num_heads_q=self.fa_num_q,
                    num_heads_kv=self.fa_num_kv,
                    headdim=self.fa_head_dim,
                    cache_seqlens=self.causal_lengths,
                    qkv_dtype=query.dtype,
                    page_size=BLOCK_SIZE,
                    causal=True,
                    num_splits=1,
                )
            return self.fa3.flash_attn_with_kvcache(
                query.contiguous(),
                keys,
                values,
                cache_seqlens=self.causal_lengths,
                page_table=table,
                softmax_scale=self.fa_scale,
                causal=True,
                scheduler_metadata=self.causal_metadata,
                num_splits=1,
            )
        if rows != 64 or self.prefix is None or mask is None:
            raise RuntimeError("Missing packed FA3 inputs")
        # The suffix lives outside the committed prefix, even at page boundaries.
        # FA3 reads just [0:L). Local Q64 mask edges are combined via FP32 LSE.
        return split_bidirectional_attention(
            query,
            k.unsqueeze(0),
            v.unsqueeze(0),
            keys,
            values,
            table,
            [self.prefix_len],
            self.fa_scale,
            BLOCK_SIZE,
            prefix_attn_fn=self.prefix,
            local_mask=mask,
        )

    @torch.inference_mode()
    def start(self, input_ids: torch.Tensor) -> int:
        if not self.handle["originals"] or input_ids.ndim != 1 or not 0 < len(input_ids) < self.max_seq_len:
            raise ValueError("Expected a live runner and a non-empty prompt with capacity for decoding")
        self.tree = None
        self.carry = None
        pending = self.prefill(input_ids)
        self.tree = OnePassTree.cold_start(pending)
        self.rounds = 0
        return pending

    def _prepare(self, tree: OnePassTree):
        layout = build_onepass_layout(
            tree, self.prefix_len, self.device, kv_slots=self.scratch, local_only=True, private_draft=True
        )
        b = self._bufs[64]
        for name in ("positions", "kv_slots", "conv_taps", "gdn_seq_lens", "gdn_init_idx", "gdn_ssm_idx"):
            b[name].copy_(getattr(layout, name))
        b["inputs_embeds"].copy_(self.embed_ids(layout.input_ids))
        if self.carry is not None:
            b["inputs_embeds"][33:].copy_(self.head.embed_carry(*self.carry))
        self.local_mask.copy_(layout.local_mask)
        for arena in self.ssm_arenas:
            layout.prepare_gdn_(arena)
        prefix = prepare_fa3_prefix(
            b["positions"].view(1, 64),
            [self.prefix_len],
            self.max_blocks,
            BLOCK_SIZE,
            self.fa_num_q,
            self.fa_num_kv,
            self.fa_head_dim,
            self.k_caches[0].dtype,
        )
        if prefix is None:
            raise ValueError("Missing committed prefix")
        if self.prefix is None:
            self.prefix = prefix
        else:
            for dst, src in zip(self.prefix, prefix, strict=True):
                if dst.shape != src.shape or dst.dtype != src.dtype:
                    raise RuntimeError("FA3 tiling buffer geometry changed")
                dst.copy_(src)

    def _forward(self, adapted=True):
        b = self._bufs[64]
        self.lora_ctrl["mode"] = "slice" if adapted else "off"
        try:
            return self._forward_backbone_step(
                b["inputs_embeds"],
                b["positions"],
                b["kv_slots"],
                self.prefix_len,
                self.local_mask,
                b["conv_taps"],
                b["gdn_seq_lens"],
                b["gdn_init_idx"],
                b["gdn_ssm_idx"],
            )
        finally:
            self.lora_ctrl["mode"] = "off"

    @torch.inference_mode()
    def capture_packed(self):
        """Warm up and capture scratch-only work once before any measured rounds."""
        if self.tree is None or self.graph is not None:
            raise RuntimeError("Start one request before capturing once")
        self._prepare(self.tree)
        stream = torch.npu.Stream()
        stream.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(stream):
            for _ in range(2):
                expected = self._forward()
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            outputs = self._forward()
        graph.replay()
        if not all(torch.equal(x, y) for x, y in zip(outputs, expected, strict=True)):
            raise RuntimeError("One-Pass graph failed same-input eager parity")
        self.graph = graph
        self.graph_outputs = outputs
        self.graph_stream = stream

    @torch.inference_mode()
    def step(self, *, remaining: int, stop_token_ids: Collection[int] = ()) -> OnePassResult:
        """One packed forward, verifier commit and proposal using only its stashed draft rows."""
        if self.tree is None or remaining <= 0 or self.prefix_len + remaining + 31 > self.max_seq_len:
            raise ValueError("Start a request and supply its remaining output budget within capacity")
        self._prepare(self.tree)
        if self.graph is not None:
            self.graph.replay()
            self.replays += 1
            hidden, logits = self.graph_outputs
        else:
            hidden, logits = self._forward()
        result = greedy_verify(self.tree, logits[:32], max_tokens=remaining, stop_token_ids=stop_token_ids)
        proposal = self.head.propose(logits[33:], hidden[33:], result.committed, result.bonus)
        tree = OnePassTree(proposal.tokens, proposal.parents, proposal.depths, proposal.valid)
        dst = torch.arange(self.prefix_len, self.prefix_len + result.committed, device=self.device)
        commit = OnePassCommit.from_result(result, self.scratch, dst)
        self.tree = None  # A failed partial commit requires starting afresh.
        for k, v in zip(self.k_caches, self.v_caches, strict=True):
            commit.commit_kv_(k.flatten(0, 1), v.flatten(0, 1))
        for args in zip(self.ssm_arenas, self.conv_states, self.raw_qkv_bufs, strict=True):
            commit.commit_gdn_(*args)
        self.prefix_len += result.committed
        self.rounds += 1
        self.tree = tree
        self.carry = proposal.top8_ids, proposal.top8_probs
        return result
