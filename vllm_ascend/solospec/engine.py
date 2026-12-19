"""End-to-end Ascend NPU SoloSpec (AR / Two-Pass / One-Pass) engine on real vllm-ascend Qwen3.8-27B TP weights."""

import time
import torch
import torch_npu
import torch.nn.functional as F

from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_reduce,
)
from vllm.third_party.flash_linear_attention.ops.l2norm import l2norm_fwd
from vllm_ascend.solospec.fused_ops import (
    select_lm_head_hidden,
    solospec_kv_cache_write,
    solospec_prepare_qkv_triton,
    solospec_tree_conv1d_triton,
)


def _gdn_gating(A_log, a, b, dt_bias):
    g = -A_log.float().exp() * F.softplus(a.float() + dt_bias.float())
    beta = torch.sigmoid(b.float()).to(b.dtype)
    return g, beta

from vllm_ascend.solospec.gdn_tree_triton import npu_recurrent_gated_delta_rule_tree_triton
from vllm_ascend.solospec.litetree import AscendLiteTreeScorer, build_tree_best_first
from vllm_ascend.solospec.lora import attach_twopass_lora, swap_synthetic_lora_rank

MASK_ID = 248063
BLOCK_SIZE = 128


def build_conv_tap_indices(parents: list[int], width: int = 4, lane_offset: int = 0) -> list[list[int]]:
    """Build [len(parents), width] indices into concat([conv_state(width-1), x(T)]) where conv_state is [0..width-2]
    (oldest->newest) and x[i] is at index (width - 1 + lane_offset + i).
    """
    hist = width - 1
    out = []
    for i in range(len(parents)):
        taps = []
        cur = i
        hist_back = 0
        for _ in range(width):
            if cur >= 0:
                taps.append(hist + lane_offset + cur)
                cur = parents[cur]
            else:
                # hist-1 is most recent committed token, hist-2 is one before, etc.
                idx = max(0, hist - 1 - hist_back)
                taps.append(idx)
                hist_back += 1
        taps.reverse()  # oldest -> newest matching conv1d weight [t-3, t-2, t-1, t]
        out.append(taps)
    return out


class AscendSoloSpecEngine:
    """Runs AR (Q=1), Two-Pass SoloSpec (Draft 32 + LiteTree + Verify 32), and One-Pass SoloSpec (Packed 64)
    directly on a loaded vllm-ascend TP Qwen3.8-27B model with real paged BSND FIA, GDN Tree Triton,
    zero-collective RowParallel LoRA, and ACLGraph capture.
    """

    def __init__(
        self,
        language_model,
        pair_dir: str | None,
        device: torch.device,
        max_seq_len: int = 8704,
        use_fused_ops: bool = True,
        slice_lm_head: bool = False,
    ) -> None:
        self.use_fused_ops = use_fused_ops
        self.slice_lm_head = slice_lm_head
        self.model = language_model
        self.device = device
        self.tp_rank = get_tensor_model_parallel_rank()
        self.tp_size = get_tensor_model_parallel_world_size()
        self.max_seq_len = max_seq_len
        self.max_blocks = (max_seq_len + 128 + BLOCK_SIZE - 1) // BLOCK_SIZE
        self.aligned_max_kv = self.max_blocks * BLOCK_SIZE

        self.lora_ctrl = {"mode": "off", "slice_start": 33, "slice_end": 64}
        self._init_adapters(pair_dir, device)
        self._init_arenas(device)
        self._init_timing_weights()

    def _init_adapters(self, pair_dir, device):
        if pair_dir is None:
            raise ValueError("Two-Pass weights are required by the legacy engine")
        attached, rank, scale = attach_twopass_lora(self.model, pair_dir, self.lora_ctrl, device)
        if self.tp_rank == 0:
            print(f"[SoloSpec] Attached real Two-Pass LoRA: {attached} layers, r={rank}, scale={scale}", flush=True)

        # TP-aware LiteTreeScorer on VocabParallelEmbedding shard
        emb = self.model.model.embed_tokens
        self.scorer = AscendLiteTreeScorer(
            pair_dir,
            emb.weight,
            device,
            vocab_start_index=emb.shard_indices.org_vocab_start_index,
            vocab_end_index=emb.shard_indices.org_vocab_end_index,
            tp_all_reduce_fn=tensor_model_parallel_all_reduce if self.tp_size > 1 else None,
        )

    def _init_arenas(self, device):
        # Classify 64 layers and allocate persistent KV & GDN state buffers
        self.layers = list(self.model.model.layers)
        self.fa_indices = [i for i, l in enumerate(self.layers) if l.layer_type == "full_attention"]
        self.gdn_indices = [i for i, l in enumerate(self.layers) if l.layer_type == "linear_attention"]
        self.layer_to_fa = {idx: k for k, idx in enumerate(self.fa_indices)}
        self.layer_to_gdn = {idx: k for k, idx in enumerate(self.gdn_indices)}

        # Inspect shapes from first FA & GDN layers
        sa0 = self.layers[self.fa_indices[0]].self_attn
        la0 = self.layers[self.gdn_indices[0]].linear_attn
        self.fa_num_q = sa0.num_heads
        self.fa_num_kv = sa0.num_kv_heads
        self.fa_head_dim = sa0.head_dim
        self.fa_scale = sa0.scaling

        self.gdn_nk = la0.num_k_heads // self.tp_size
        self.gdn_nv = la0.num_v_heads // self.tp_size
        self.gdn_dk = la0.head_k_dim
        self.gdn_dv = la0.head_v_dim
        self.gdn_qkv_size = (la0.key_dim * 2 + la0.value_dim) // self.tp_size
        self.gdn_z_size = la0.value_dim // self.tp_size
        self.gdn_conv_w = 4  # W=4 -> 3 history slots

        # Paged KV cache for 16 FA layers: [max_blocks, 128, N_KV, D] bf16
        self.k_caches = [
            torch.zeros((self.max_blocks, BLOCK_SIZE, self.fa_num_kv, self.fa_head_dim), dtype=torch.bfloat16, device=device)
            for _ in self.fa_indices
        ]
        self.v_caches = [
            torch.zeros((self.max_blocks, BLOCK_SIZE, self.fa_num_kv, self.fa_head_dim), dtype=torch.bfloat16, device=device)
            for _ in self.fa_indices
        ]
        self.k_views = [k.view(self.max_blocks, BLOCK_SIZE, -1) for k in self.k_caches]
        self.v_views = [v.view(self.max_blocks, BLOCK_SIZE, -1) for v in self.v_caches]
        self.block_table = torch.arange(self.max_blocks, dtype=torch.int32, device=device).unsqueeze(0)

        # GDN state arenas for 48 GDN layers:
        #   ssm_arenas: 66 pages [0=committed, 1..32=lane0 V, 33=unused/copy, 34..65=lane1 D] FP32
        #   conv_states: [3, C] bf16 committed history
        #   raw_qkv_buf: [64, C] bf16 last step raw mixed_qkv for conv commit along accepted branch pi
        self.ssm_arenas = [
            torch.zeros((66, self.gdn_nv, self.gdn_dv, self.gdn_dk), dtype=torch.float32, device=device)
            for _ in self.gdn_indices
        ]
        self.conv_states = [
            torch.zeros((self.gdn_conv_w - 1, self.gdn_qkv_size), dtype=torch.bfloat16, device=device)
            for _ in self.gdn_indices
        ]
        self.raw_qkv_bufs = [
            torch.empty((64, self.gdn_qkv_size), dtype=torch.bfloat16, device=device)
            for _ in self.gdn_indices
        ]
        # Pre-transpose conv1d weights [1, 4, C] fp32 for fast vectorized tree conv
        self.conv_weights_t = [
            self.layers[idx].linear_attn.conv1d.weight.squeeze(1).T.unsqueeze(0).float().contiguous()
            for idx in self.gdn_indices
        ]

        self.conv_weights_2d = [w.squeeze(0) for w in self.conv_weights_t]
        self.prefix_len = 0
        self._graphs = {}

        # Persistent address-stable buffers for ACLGraph capture (Q=1, Q=32, Q=64)
        self._bufs = {}
        for q_len in (1, 32, 64):
            self._bufs[q_len] = {
                "inputs_embeds": torch.zeros((q_len, 5120), dtype=torch.bfloat16, device=device),
                "positions": torch.zeros((q_len,), dtype=torch.int64, device=device),
                "kv_slots_i32": torch.empty((q_len,), dtype=torch.int32, device=device),
                "kv_slots": torch.zeros((q_len,), dtype=torch.int64, device=device),
                "fa_mask": torch.ones((1, 1, q_len, self.aligned_max_kv), dtype=torch.bool, device=device),
                "conv_taps_i32": torch.empty((q_len, 4), dtype=torch.int32, device=device),
                "conv_taps": torch.zeros((q_len, 4), dtype=torch.int64, device=device),
                "gdn_seq_lens": torch.tensor([0, 32, 32] if q_len == 64 else [0, q_len], dtype=torch.int32, device=device),
                "gdn_init_idx": torch.zeros((q_len,), dtype=torch.int32, device=device),
                "gdn_ssm_idx": torch.zeros((q_len,), dtype=torch.int32, device=device),
                "out_hidden": torch.empty((q_len, 5120), dtype=torch.bfloat16, device=device),
                "out_logits": torch.empty((q_len, 248320), dtype=torch.bfloat16, device=device),
                "actual_kv_len": [128],
            }

    def _init_timing_weights(self):
        device = self.device
        # Synthetic One-Pass scorer weights (for Step 4 latency puncturing)
        in_mlp = 147
        self.onepass_w = {
            "Wh.weight": torch.randn(256, 5120, device=device) * 0.01,
            "ln_h.weight": torch.ones(256, device=device), "ln_h.bias": torch.zeros(256, device=device),
            "Wm.weight": torch.randn(32, 5120, device=device) * 0.01,
            "mlp1.weight": torch.randn(512, in_mlp, device=device) * 0.01, "mlp1.bias": torch.zeros(512, device=device),
            "mlp2.weight": torch.randn(22, 512, device=device) * 0.01, "mlp2.bias": torch.zeros(22, device=device),
            "Wv.weight": torch.randn(256, 5120, device=device) * 0.01,
            "Wu.weight": torch.randn(256, 5120, device=device) * 0.01,
            "ln_u.weight": torch.ones(256, device=device), "ln_u.bias": torch.zeros(256, device=device),
            "g": torch.ones(256, device=device), "M": torch.randn(256, 256, device=device) * 0.01,
            "gh": torch.ones(256, device=device),
            "w_tok.weight": torch.randn(1, 5120, device=device) * 0.01,
            "cross.weight": torch.randn(1, 42, device=device) * 0.01,
            "log_a": torch.zeros(31, device=device),
            "T": torch.zeros(31, 21, 20, device=device),
            "eq": torch.zeros(31, device=device),
            "bn": torch.zeros(31, device=device),
        }

    _attention_label = "fa_fia"

    def _attend(self, fi, q, k, v, table, kv_len, mask, *, prefill=False):
        """Legacy engine attention. Packed runners override this for all three phases."""
        rows = q.shape[0]
        out, _ = torch_npu.npu_fused_infer_attention_score(
            q.view(1, rows, self.fa_num_q, self.fa_head_dim),
            self.k_views[fi],
            self.v_views[fi],
            num_heads=self.fa_num_q,
            num_key_value_heads=self.fa_num_kv,
            input_layout="BSND",
            scale=self.fa_scale,
            atten_mask=mask,
            sparse_mode=0,
            block_table=table,
            block_size=BLOCK_SIZE,
            actual_seq_lengths=[rows],
            actual_seq_lengths_kv=[kv_len],
        )
        return out

    def _prefill_mask(self, length, width):
        mask = torch.ones((1, 1, length, width), dtype=torch.bool, device=self.device)
        mask[0, 0, :, :length] = torch.triu(mask[0, 0, :, :length], diagonal=1)
        return mask

    def reset_state(self):
        self.prefix_len = 0
        for s in self.ssm_arenas:
            s[0].zero_()
        for c in self.conv_states:
            c.zero_()

    @torch.inference_mode()
    def embed_ids(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.model.model.embed_tokens(token_ids)

    @torch.inference_mode()
    def embed_soft_top8(self, top8_ids: torch.Tensor, top8_probs: torch.Tensor) -> torch.Tensor:
        """TP-exact top-8 soft embedding carry: top8_ids [M, 8], top8_probs [M, 8] -> [M, 5120] bf16."""
        M, K = top8_ids.shape
        embs = self.model.model.embed_tokens(top8_ids.reshape(-1)).view(M, K, -1)
        return (embs.float() * top8_probs.float().unsqueeze(-1)).sum(dim=1).to(torch.bfloat16)

    @torch.inference_mode()
    def _forward_backbone_step(
        self,
        inputs_embeds: torch.Tensor,  # [T, 5120]
        positions: torch.Tensor,      # [T]
        kv_slots: torch.Tensor,       # [T] int64
        kv_len: int,
        fa_mask: torch.Tensor | None, # [1, 1, T, aligned_max_kv] bool (True=blocked) or None
        conv_taps: torch.Tensor,      # [T, 4] int64
        gdn_seq_lens: torch.Tensor,   # [2] or [3] int32
        gdn_init_idx: torch.Tensor,   # [T] int32
        gdn_ssm_idx: torch.Tensor,    # [T] int32
        save_raw_qkv: bool = True,
        lm_head_mode: str = "all",
        mark=None,
    ):
        T = inputs_embeds.shape[0]
        if self.use_fused_ops:
            # Cast once per step, inside capture so replay sees updated int64 metadata.
            buffers = self._bufs[T]
            taps32 = buffers["conv_taps_i32"].copy_(conv_taps)
            slots32 = buffers["kv_slots_i32"].copy_(kv_slots)
        hidden_states = inputs_embeds
        residual = None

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
                z = z.reshape(T, self.gdn_nv, self.gdn_dv)
                b, a = la._split_ba_for_tp(ba)

                if mark is not None:
                    mark("gdn_in_proj")
                if save_raw_qkv:
                    self.raw_qkv_bufs[gi][:T].copy_(mixed_qkv)

                g, beta = _gdn_gating(la.A_log, a.contiguous(), b.contiguous(), la.dt_bias)
                if self.use_fused_ops:
                    mixed_qkv_conv = solospec_tree_conv1d_triton(
                        mixed_qkv, self.conv_states[gi], taps32, self.conv_weights_2d[gi]
                    )
                    q, k, v = solospec_prepare_qkv_triton(
                        mixed_qkv_conv, self.gdn_nk, self.gdn_nv, self.gdn_dk, self.gdn_dv
                    )
                else:
                    # Vectorized tree/chain conv1d (W=4) + SiLU
                    src = torch.cat([self.conv_states[gi], mixed_qkv], dim=0)  # [3 + T, C]
                    win = F.embedding(conv_taps, src)                          # [T, 4, C]
                    mixed_qkv_conv = F.silu((win.float() * self.conv_weights_t[gi]).sum(dim=1)).to(torch.bfloat16)

                    q, k, v = mixed_qkv_conv.split([self.gdn_nk * self.gdn_dk, self.gdn_nk * self.gdn_dk, self.gdn_nv * self.gdn_dv], dim=-1)
                    q = l2norm_fwd(q.view(T, self.gdn_nk, self.gdn_dk).contiguous())
                    k = l2norm_fwd(k.view(T, self.gdn_nk, self.gdn_dk).contiguous())
                    v = v.view(T, self.gdn_nv, self.gdn_dv).contiguous()

                if mark is not None:
                    mark("gdn_conv_gate_qkv")
                core_out = npu_recurrent_gated_delta_rule_tree_triton(
                    q, k, v, self.ssm_arenas[gi],
                    beta=beta.contiguous(), g=g.contiguous(),
                    scale=self.gdn_dk ** -0.5,
                    actual_seq_lengths=gdn_seq_lens,
                    ssm_state_indices=gdn_ssm_idx,
                    init_state_indices=gdn_init_idx,
                )
                if mark is not None:
                    mark("gdn_tree_triton")
                core_out = la.norm(core_out, z)
                attn_out, _ = la.out_proj(core_out.flatten(-2))
            else:
                fi = self.layer_to_fa[idx]
                sa = layer.self_attn
                qkv, _ = sa.qkv_proj(hidden_states)
                q, k, v, gate = sa._project_qkv_gate(qkv, positions)
                k_3d = k.view(T, self.fa_num_kv, self.fa_head_dim)
                v_3d = v.view(T, self.fa_num_kv, self.fa_head_dim)
                if mark is not None:
                    mark("fa_qkv_rope")
                # Write K/V to paged cache at kv_slots
                if self.use_fused_ops:
                    solospec_kv_cache_write(k_3d, v_3d, self.k_caches[fi], self.v_caches[fi], slots32)
                else:
                    self.k_caches[fi].view(-1, self.fa_num_kv, self.fa_head_dim).index_copy_(0, kv_slots, k_3d)
                    self.v_caches[fi].view(-1, self.fa_num_kv, self.fa_head_dim).index_copy_(0, kv_slots, v_3d)

                if mark is not None:
                    mark("fa_kv_write")
                attn_out = self._attend(fi, q, k_3d, v_3d, self.block_table, kv_len, fa_mask)
                if mark is not None:
                    mark(self._attention_label)
                attn_out = attn_out.view(T, self.fa_num_q * self.fa_head_dim)
                if gate is not None:
                    attn_out = attn_out * torch.sigmoid(gate)
                attn_out, _ = sa.o_proj(attn_out)

            if mark is not None:
                mark("gdn_norm_out" if layer.layer_type == "linear_attention" else "fa_gate_out")
            hidden_states, residual = layer.post_attention_layernorm(attn_out, residual)
            hidden_states = layer.mlp(hidden_states)
            if mark is not None:
                mark("mlp_all64")

        hidden_states, _ = self.model.model.norm(hidden_states, residual)
        logits = self.model.compute_logits(select_lm_head_hidden(hidden_states, lm_head_mode))
        if mark is not None:
            mark("lm_head")
        return hidden_states, logits

    @torch.inference_mode()
    def prefill(self, input_ids: torch.Tensor) -> int:
        """Prefill prompt [L] -> commits KV, Conv, SSM states; returns first next token ID (greedy)."""
        self.reset_state()
        self.lora_ctrl["mode"] = "off"
        L = input_ids.shape[0]
        hidden_states = self.embed_ids(input_ids)
        positions = torch.arange(L, dtype=torch.int64, device=self.device)
        kv_slots = positions
        residual = None

        # Causal mask for prefill [1, 1, L, aligned_kv]
        num_blks = (L + BLOCK_SIZE - 1) // BLOCK_SIZE
        aligned_kv = num_blks * BLOCK_SIZE
        causal_mask = self._prefill_mask(L, aligned_kv)
        bt = self.block_table[:, :num_blks].contiguous()

        gdn_seq_lens = torch.tensor([0, L], dtype=torch.int32, device=self.device)
        gdn_zeros = torch.zeros((L,), dtype=torch.int32, device=self.device)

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
                z = z.reshape(L, self.gdn_nv, self.gdn_dv)
                b, a = la._split_ba_for_tp(ba)

                # Save last 3 raw mixed_qkv rows to conv_state
                if L >= 3:
                    self.conv_states[gi].copy_(mixed_qkv[-3:])
                else:
                    self.conv_states[gi].zero_()
                    self.conv_states[gi][-L:].copy_(mixed_qkv)

                # Causal depthwise conv1d (W=4) + SiLU
                x_c = F.pad(mixed_qkv.T.unsqueeze(0), (3, 0))  # [1, C, L+3]
                w_c = la.conv1d.weight  # [C, 1, 4]
                mixed_qkv_conv = F.silu(F.conv1d(x_c, w_c, groups=self.gdn_qkv_size)).squeeze(0).T.contiguous()

                g, beta = _gdn_gating(la.A_log, a.contiguous(), b.contiguous(), la.dt_bias)
                q, k, v = mixed_qkv_conv.split([self.gdn_nk * self.gdn_dk, self.gdn_nk * self.gdn_dk, self.gdn_nv * self.gdn_dv], dim=-1)
                q = l2norm_fwd(q.view(L, self.gdn_nk, self.gdn_dk).contiguous())
                k = l2norm_fwd(k.view(L, self.gdn_nk, self.gdn_dk).contiguous())
                v = v.view(L, self.gdn_nv, self.gdn_dv).contiguous()

                # In-place page 0 recurrence across all L prefill tokens
                core_out = npu_recurrent_gated_delta_rule_tree_triton(
                    q, k, v, self.ssm_arenas[gi],
                    beta=beta.contiguous(), g=g.contiguous(),
                    scale=self.gdn_dk ** -0.5,
                    actual_seq_lengths=gdn_seq_lens,
                    ssm_state_indices=gdn_zeros,
                    init_state_indices=gdn_zeros,
                )
                core_out = la.norm(core_out, z)
                attn_out, _ = la.out_proj(core_out.flatten(-2))
            else:
                fi = self.layer_to_fa[idx]
                sa = layer.self_attn
                qkv, _ = sa.qkv_proj(hidden_states)
                q, k, v, gate = sa._project_qkv_gate(qkv, positions)
                self.k_caches[fi].view(-1, self.fa_num_kv, self.fa_head_dim).index_copy_(0, kv_slots, k.view(L, self.fa_num_kv, self.fa_head_dim))
                self.v_caches[fi].view(-1, self.fa_num_kv, self.fa_head_dim).index_copy_(0, kv_slots, v.view(L, self.fa_num_kv, self.fa_head_dim))

                attn_out = self._attend(fi, q, k, v, bt, L, causal_mask, prefill=True)
                attn_out = attn_out.view(L, self.fa_num_q * self.fa_head_dim)
                if gate is not None:
                    attn_out = attn_out * torch.sigmoid(gate)
                attn_out, _ = sa.o_proj(attn_out)

            hidden_states, residual = layer.post_attention_layernorm(attn_out, residual)
            hidden_states = layer.mlp(hidden_states)

        hidden_states, _ = self.model.model.norm(hidden_states, residual)
        last_logits = self.model.compute_logits(hidden_states[-1:])
        self.prefix_len = L
        return int(last_logits[0].argmax().item())

    @torch.inference_mode()
    def commit_accepted_path(self, accepted_nodes: list[int]):
        """Commit accepted verifier branch pi = [0, n1, ..., nk] (c = len(pi)) to KV, Conv, and SSM states."""
        c = len(accepted_nodes)
        L = self.prefix_len
        src_slots = torch.tensor([L + n for n in accepted_nodes], dtype=torch.int64, device=self.device)
        dst_slots = torch.arange(L, L + c, dtype=torch.int64, device=self.device)

        # 1. KV cache compaction (stage to temp buffer first so overlapping slots never clobber)
        for fi in range(len(self.fa_indices)):
            k_flat = self.k_caches[fi].view(-1, self.fa_num_kv, self.fa_head_dim)
            v_flat = self.v_caches[fi].view(-1, self.fa_num_kv, self.fa_head_dim)
            k_tmp = k_flat.index_select(0, src_slots).clone()
            v_tmp = v_flat.index_select(0, src_slots).clone()
            k_flat.index_copy_(0, dst_slots, k_tmp)
            v_flat.index_copy_(0, dst_slots, v_tmp)

        # 2. GDN SSM & Conv commit along accepted path pi
        term_page = 1 + accepted_nodes[-1]
        node_idx = torch.tensor(accepted_nodes, dtype=torch.int64, device=self.device)
        for gi in range(len(self.gdn_indices)):
            self.ssm_arenas[gi][0].copy_(self.ssm_arenas[gi][term_page])
            acc_raw = self.raw_qkv_bufs[gi].index_select(0, node_idx)  # [c, C]
            if c >= 3:
                self.conv_states[gi].copy_(acc_raw[-3:])
            else:
                new_hist = torch.cat([self.conv_states[gi][c:], acc_raw], dim=0)
                self.conv_states[gi].copy_(new_hist)

        self.prefix_len = L + c

    @torch.inference_mode()
    def ar_step(self, token_id: int, return_margin: bool = False) -> int | tuple[int, float]:
        """Commit one AR step and optionally report the top-two logit gap."""
        self.lora_ctrl["mode"] = "off"
        L = self.prefix_len
        b = self._bufs[1]
        tid = torch.tensor([token_id], dtype=torch.int64, device=self.device)
        b["inputs_embeds"].copy_(self.embed_ids(tid))
        b["positions"].fill_(L)
        b["kv_slots"].fill_(L)
        b["conv_taps"].copy_(torch.tensor([[0, 1, 2, 3]], dtype=torch.int64, device=self.device))
        b["gdn_init_idx"].fill_(0)
        b["gdn_ssm_idx"].fill_(1)
        # No mask needed for Q=1 attending to [0..L]
        _, logits = self._forward_backbone_step(
            b["inputs_embeds"], b["positions"], b["kv_slots"], L + 1,
            None, b["conv_taps"], b["gdn_seq_lens"], b["gdn_init_idx"], b["gdn_ssm_idx"],
            save_raw_qkv=True,
        )
        self.commit_accepted_path([0])
        # Keep argmax tie-breaking independent of topk ordering.
        token = logits[0].argmax()
        if return_margin:
            top = logits[0].topk(2).values.float()
            return int(token.item()), (top[0] - top[1]).item()
        return int(token.item())

    @torch.inference_mode()
    def twopass_draft(self, pending_token: int):
        """Two-Pass Draft (Q=32, LoRA ON, bidirectional FA, causal read-only GDN) -> LiteTree 32-node tree."""
        self.lora_ctrl["mode"] = "all"
        L = self.prefix_len
        b = self._bufs[32]
        block = torch.full((32,), MASK_ID, dtype=torch.int64, device=self.device)
        block[0] = pending_token
        b["inputs_embeds"].copy_(self.embed_ids(block))
        b["positions"].copy_(torch.arange(L, L + 32, dtype=torch.int64, device=self.device))
        b["kv_slots"].copy_(torch.arange(L, L + 32, dtype=torch.int64, device=self.device))

        chain_parents = [-1] + list(range(31))
        b["conv_taps"].copy_(torch.tensor(build_conv_tap_indices(chain_parents, 4, 0), dtype=torch.int64, device=self.device))
        b["gdn_init_idx"].copy_(torch.tensor([0] + list(range(1, 32)), dtype=torch.int32, device=self.device))
        b["gdn_ssm_idx"].copy_(torch.arange(1, 33, dtype=torch.int32, device=self.device))

        t0 = time.perf_counter()
        hidden, logits = self._forward_backbone_step(
            b["inputs_embeds"], b["positions"], b["kv_slots"], L + 32,
            None,  # bidirectional over [0..L+31]!
            b["conv_taps"], b["gdn_seq_lens"], b["gdn_init_idx"], b["gdn_ssm_idx"],
            save_raw_qkv=False,
            lm_head_mode="draft_31" if self.slice_lm_head else "all",
        )
        torch.npu.synchronize()
        t_draft = time.perf_counter() - t0

        t1 = time.perf_counter()
        d_logits = (logits if logits.shape[0] == 31 else logits[1:]).float()
        d_logits[:, MASK_ID] = float("-inf")
        log_p, ids = d_logits.log_softmax(-1).topk(20, dim=-1)
        scores = self.scorer.scores(ids, log_p, block[0], hidden[1:])
        tokens, parents, depths, valid = build_tree_best_first(scores, ids, pending_token, budget=32, live_rows=31)
        torch.npu.synchronize()
        t_head = time.perf_counter() - t1
        return tokens, parents, depths, t_draft, t_head

    @torch.inference_mode()
    def twopass_verify(self, tokens: list[int], parents: list[int], depths: list[int]):
        """Two-Pass Verify (Q=32, LoRA OFF, tree-causal FA + tree GDN) -> predictions [32]."""
        self.lora_ctrl["mode"] = "off"
        L = self.prefix_len
        b = self._bufs[32]
        tok_t = torch.tensor(tokens, dtype=torch.int64, device=self.device)
        b["inputs_embeds"].copy_(self.embed_ids(tok_t))
        b["positions"].copy_(torch.tensor([L + d for d in depths], dtype=torch.int64, device=self.device))
        b["kv_slots"].copy_(torch.arange(L, L + 32, dtype=torch.int64, device=self.device))

        # Tree attention mask [1, 1, 32, aligned_max_kv] (True = blocked)
        mask = b["fa_mask"]
        mask.fill_(True)
        mask[0, 0, :, :L] = False
        for i in range(32):
            cur = i
            while cur >= 0:
                mask[0, 0, i, L + cur] = False
                cur = parents[cur]

        b["conv_taps"].copy_(torch.tensor(build_conv_tap_indices(parents, 4, 0), dtype=torch.int64, device=self.device))
        b["gdn_init_idx"].copy_(torch.tensor([0 if p < 0 else (1 + p) for p in parents], dtype=torch.int32, device=self.device))
        b["gdn_ssm_idx"].copy_(torch.arange(1, 33, dtype=torch.int32, device=self.device))

        t0 = time.perf_counter()
        _, logits = self._forward_backbone_step(
            b["inputs_embeds"], b["positions"], b["kv_slots"], L + 32,
            mask, b["conv_taps"], b["gdn_seq_lens"], b["gdn_init_idx"], b["gdn_ssm_idx"],
            save_raw_qkv=True,
        )
        torch.npu.synchronize()
        t_verify = time.perf_counter() - t0
        return logits, t_verify

    @torch.inference_mode()
    def onepass_prepare(self, tokens: list[int], parents: list[int], depths: list[int], soft_top8_ids=None, soft_top8_probs=None):
        """Prepare persistent Q=64 buffers for One-Pass packed forward (V[0:32] | P_prime[32] | D[33:64])."""
        L = self.prefix_len
        b = self._bufs[64]

        # 1. Embeddings: V[0:32], P_prime[32] = V[0], D[33:64] = soft top-8 carry or MASK_ID
        v_ids = torch.tensor(tokens + [tokens[0]], dtype=torch.int64, device=self.device)  # [33]
        b["inputs_embeds"][:33].copy_(self.embed_ids(v_ids))
        if soft_top8_ids is not None and soft_top8_probs is not None:
            b["inputs_embeds"][33:64].copy_(self.embed_soft_top8(soft_top8_ids, soft_top8_probs))
        else:
            d_ids = torch.full((31,), MASK_ID, dtype=torch.int64, device=self.device)
            b["inputs_embeds"][33:64].copy_(self.embed_ids(d_ids))

        # 2. Positions: V = L + depths, P_prime = L, D = L + 1 .. L + 31
        pos_list = [L + d for d in depths] + [L] + [L + 1 + i for i in range(31)]
        b["positions"].copy_(torch.tensor(pos_list, dtype=torch.int64, device=self.device))
        b["kv_slots"].copy_(torch.arange(L, L + 64, dtype=torch.int64, device=self.device))

        # 3. Mixed Full-Attention mask [1, 1, 64, aligned_max_kv] (True = blocked)
        mask = b["fa_mask"]
        mask.fill_(True)
        mask[0, 0, :, :L] = False
        for i in range(32):
            cur = i
            while cur >= 0:
                mask[0, 0, i, L + cur] = False
                cur = parents[cur]
        mask[0, 0, 32, L + 32] = False
        mask[0, 0, 33:64, L : L + 32] = False
        mask[0, 0, 33:64, L + 33 : L + 64] = False

        # 4. Dual-lane GDN conv taps & state indices (Lane 0: V[0:32] tree; Lane 1: P_prime+D[32:64] linear chain)
        chain_parents = [-1] + list(range(31))
        taps_v = build_conv_tap_indices(parents, 4, lane_offset=0)
        taps_d = build_conv_tap_indices(chain_parents, 4, lane_offset=32)
        b["conv_taps"].copy_(torch.tensor(taps_v + taps_d, dtype=torch.int64, device=self.device))
        init_v = [0 if p < 0 else (1 + p) for p in parents]
        init_d = [0 if p < 0 else (34 + p) for p in chain_parents]
        b["gdn_init_idx"].copy_(torch.tensor(init_v + init_d, dtype=torch.int32, device=self.device))
        b["gdn_ssm_idx"].copy_(torch.tensor(list(range(1, 33)) + list(range(34, 66)), dtype=torch.int32, device=self.device))
        b["actual_kv_len"][0] = L + 64
        return b

    @torch.inference_mode()
    def onepass_forward_eager(self):
        self.lora_ctrl["mode"] = "slice"
        b = self._bufs[64]
        return self._forward_backbone_step(
            b["inputs_embeds"], b["positions"], b["kv_slots"], b["actual_kv_len"][0],
            b["fa_mask"], b["conv_taps"], b["gdn_seq_lens"], b["gdn_init_idx"], b["gdn_ssm_idx"],
            save_raw_qkv=True,
        )

    @torch.inference_mode()
    def _buffered_step(self, q_len, lora_mode, kv_len, use_mask, lm_head_mode, mark=None):
        b = self._bufs[q_len]
        return self._forward_backbone_step(
            b["inputs_embeds"], b["positions"], b["kv_slots"], kv_len,
            b["fa_mask"] if use_mask else None, b["conv_taps"], b["gdn_seq_lens"],
            b["gdn_init_idx"], b["gdn_ssm_idx"], save_raw_qkv=lora_mode != "all",
            lm_head_mode=lm_head_mode, mark=mark,
        )

    @torch.inference_mode()
    def profile_step_breakdown(
        self, q_len: int, lora_mode: str, kv_len: int, use_mask: bool,
        lm_head_mode: str = "all", warmup: int = 3, iters: int = 10,
    ) -> dict:
        """Mean eager NPU event ms on prepared buffers. Input norm belongs to projection,
        post-attention norm to MLP, final norm to LM head. Includes stream idle time.
        """
        if warmup < 0 or iters < 1:
            raise ValueError("Expected warmup >= 0 and iters >= 1")
        previous = self.lora_ctrl["mode"]
        self.lora_ctrl["mode"] = lora_mode
        args = (q_len, lora_mode, kv_len, use_mask, lm_head_mode)
        totals = {}
        events = [torch.npu.Event(enable_timing=True) for _ in range(5 * len(self.layers) + 2)]
        names = []

        def mark(name):
            events[len(names) + 1].record()
            names.append(name)

        try:
            for _ in range(warmup):
                self._buffered_step(*args)
            torch.npu.synchronize()
            for _ in range(iters):
                names.clear()
                events[0].record()
                self._buffered_step(*args, mark=mark)
                torch.npu.synchronize()
                for i, name in enumerate(names):
                    ms = events[i].elapsed_time(events[i + 1])
                    totals[name] = totals.get(name, 0.0) + ms / iters
        finally:
            self.lora_ctrl["mode"] = previous
        totals["total_sum"] = sum(totals.values())
        return totals

    @torch.inference_mode()
    def capture_step_graph(
        self, mode_key: str, q_len: int, lora_mode: str, kv_len: int, use_mask: bool,
        lm_head_mode: str = "all",
    ):
        """Capture the current fused flag and row selection. Recapture after changing modes."""
        self.lora_ctrl["mode"] = lora_mode
        b = self._bufs[q_len]
        args = (q_len, lora_mode, kv_len, use_mask, lm_head_mode)
        s = torch.npu.Stream()
        s.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(s):
            for _ in range(3):
                self._buffered_step(*args)
        torch.npu.synchronize()
        g = torch.npu.NPUGraph()
        with torch.npu.graph(g, stream=s):
            h, lg = self._buffered_step(*args)
            b["out_hidden"].copy_(h)
            b["out_logits"][:lg.shape[0]].copy_(lg)
        torch.npu.synchronize()
        self._graphs[mode_key] = (g, b)
        return g, b

    @torch.inference_mode()
    def bench_graph_step(self, mode_key: str, iters: int = 30) -> float:
        g, _ = self._graphs[mode_key]
        for _ in range(5):
            g.replay()
        torch.npu.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            g.replay()
        torch.npu.synchronize()
        return (time.perf_counter() - t0) * 1000.0 / iters
