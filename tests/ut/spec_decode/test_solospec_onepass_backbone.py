# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise real Q64 and Q1 engine paths with a tiny shared CPU hybrid model."""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F
from torch import nn

from vllm_ascend.solospec import engine
from vllm_ascend.worker.v2.spec_decode.solospec.onepass import SyntheticOnePassRunner
from vllm_ascend.worker.v2.spec_decode.solospec.onepass_head import OnePassHead
from vllm_ascend.worker.v2.spec_decode.solospec.onepass_state import MASK_ID, OnePassTree

H, D = 32, 4


def _l2(x):
    return F.normalize(x.float(), dim=-1).to(x.dtype)


def _recur(q, k, v, arena, *, beta, g, scale, actual_seq_lengths, ssm_state_indices, init_state_indices):
    # One head, FP32 [value, key] state, including in-place page 0 during prefill.
    out = torch.empty_like(v)
    start, *lengths = actual_seq_lengths.tolist()
    src, dst = init_state_indices.tolist(), ssm_state_indices.tolist()
    for length in lengths:
        for i in range(start, start + length):
            state = arena[src[i], 0] * g[i].exp()
            key = k[i, 0].float()
            delta = (v[i, 0].float() - state @ key) * beta[i].float()
            state = state + torch.outer(delta, key)
            arena[dst[i], 0].copy_(state)
            out[i, 0] = state @ (q[i, 0].float() * scale)
        start += length
    return out


def _attention(q, keys, values, *, cache_seqlens, page_table, softmax_scale, causal, **kwargs):
    length = int(cache_seqlens[0])
    ids = page_table[0].long()
    k, v = (x.index_select(0, ids).flatten(0, 1)[:length, 0].float() for x in (keys, values))
    scores = (q[0, :, 0].float() @ k.T) * softmax_scale
    if causal:
        blocked = torch.ones_like(scores, dtype=torch.bool).triu(length - scores.shape[0] + 1)
        scores.masked_fill_(blocked, -torch.inf)
    out = (scores.softmax(-1) @ v).view_as(q).to(q.dtype)
    return (out, scores.logsumexp(-1)[None, None]) if kwargs.get("return_softmax_lse") else out


class _Projection(nn.Linear):
    def forward(self, x):
        return super().forward(x), None


class _Embedding(nn.Embedding):
    def forward(self, ids):
        # Reserve the last row for the production layout's out-of-vocabulary mask.
        return super().forward(ids.masked_fill(ids == MASK_ID, H - 1))


def _norm(x, residual=None):
    if residual is None:
        return F.layer_norm(x, (H,))
    total = x + residual
    return F.layer_norm(total, (H,)), total


def _rope(qkv, positions):
    phase = positions.float()[:, None] * torch.tensor([1.0, 0.01])

    def rotate(x):
        a, b = x.float().chunk(2, -1)
        return torch.cat((a * phase.cos() - b * phase.sin(), b * phase.cos() + a * phase.sin()), -1).to(x.dtype)

    q, k, v = qkv.chunk(3, -1)
    return rotate(q), rotate(k), v, None


@torch.no_grad()
def _model():
    gdn = SimpleNamespace(
        in_proj_qkvz=_Projection(H, 4 * D, bias=False).bfloat16(),
        in_proj_ba=_Projection(H, 2, bias=False).bfloat16(),
        _split_ba_for_tp=lambda ba: ba.chunk(2, -1),
        A_log=torch.tensor([-0.5]),
        dt_bias=torch.tensor([0.1]),
        conv1d=nn.Conv1d(3 * D, 3 * D, 4, groups=3 * D, bias=False).bfloat16(),
        norm=lambda x, z: F.layer_norm(x, (D,)) * F.silu(z),
        out_proj=_Projection(D, H, bias=False).bfloat16(),
    )
    fa = SimpleNamespace(
        qkv_proj=_Projection(H, 3 * D, bias=False).bfloat16(),
        _project_qkv_gate=_rope,
        o_proj=_Projection(D, H, bias=False).bfloat16(),
    )
    layers = [
        SimpleNamespace(layer_type="linear_attention", linear_attn=gdn),
        SimpleNamespace(layer_type="full_attention", self_attn=fa),
    ]
    for layer in layers:
        layer.input_layernorm = layer.post_attention_layernorm = _norm
        layer.mlp = nn.Linear(H, H, bias=False).bfloat16()
        layer.mlp.weight.mul_(0.15)
    # Strong residual signal keeps argmax stable across BF16 attention reductions.
    embedding = _Embedding.from_pretrained(torch.eye(H).bfloat16())
    lm = nn.Linear(H, H, bias=False).bfloat16()
    lm.weight.copy_(torch.eye(H).roll(1, dims=0))
    return SimpleNamespace(model=SimpleNamespace(layers=layers, norm=_norm, embed_tokens=embedding), compute_logits=lm)


def _runner(model, fa3):
    r = SyntheticOnePassRunner.__new__(SyntheticOnePassRunner)
    r.device = torch.device("cpu")
    r.model, r.layers, r.fa3 = model, model.model.layers, fa3
    r.handle = {"originals": [object()]}
    r.graph = r.prefix = None
    r.lora_ctrl = {"mode": "off"}
    r.use_fused_ops = False
    r.head = OnePassHead(model.model.embed_tokens, "cpu", hidden_size=H, mask_id=H - 1)
    r.max_seq_len, r.max_blocks = 192, 3
    r.fa_indices, r.gdn_indices = [1], [0]
    r.layer_to_fa, r.layer_to_gdn = {1: 0}, {0: 0}
    r.fa_num_q = r.fa_num_kv = r.gdn_nk = r.gdn_nv = 1
    r.fa_head_dim = r.gdn_dk = r.gdn_dv = r.gdn_z_size = D
    r.fa_scale = D**-0.5
    r.gdn_qkv_size = 3 * D
    r.conv_weights_t = [r.layers[0].linear_attn.conv1d.weight.squeeze(1).T[None].float()]
    r.conv_states = [torch.zeros(3, 3 * D, dtype=torch.bfloat16)]
    r.raw_qkv_bufs = [torch.empty(64, 3 * D, dtype=torch.bfloat16)]
    r.ssm_arenas = [torch.zeros(66, 1, D, D)]
    r.k_caches = [torch.zeros(3, 128, 1, D, dtype=torch.bfloat16)]
    r.v_caches = [torch.zeros_like(r.k_caches[0])]
    r.block_table = torch.arange(3, dtype=torch.int32)[None]
    r.scratch = torch.arange(192, 256)
    r.local_mask = torch.empty(1, 1, 64, 64, dtype=torch.bool)
    r._bufs = {}
    for n in (1, 64):
        r._bufs[n] = {
            "inputs_embeds": torch.empty(n, H, dtype=torch.bfloat16),
            "positions": torch.empty(n, dtype=torch.long),
            "kv_slots": torch.empty(n, dtype=torch.long),
            "conv_taps": torch.empty(n, 4, dtype=torch.long),
            "gdn_seq_lens": torch.tensor([0, 1] if n == 1 else [0, 32, 32], dtype=torch.int32),
            "gdn_init_idx": torch.empty(n, dtype=torch.int32),
            "gdn_ssm_idx": torch.empty(n, dtype=torch.int32),
        }
    return r


class TestOnePassBackbone(unittest.TestCase):
    def test_three_branch_commits_match_serial_ar(self):
        fa3 = SimpleNamespace(
            get_scheduler_metadata=lambda **kw: kw["cache_seqlens"].clone(), flash_attn_with_kvcache=_attention
        )
        with (
            torch.random.fork_rng(devices=[]),
            patch.dict(sys.modules, {"flash_attn_npu_3": fa3}),
            patch.object(engine, "l2norm_fwd", _l2),
            patch.object(engine, "npu_recurrent_gated_delta_rule_tree_triton", _recur),
        ):
            torch.default_generator.manual_seed(91)
            model = _model()
            ar, packed = _runner(model, fa3), _runner(model, fa3)
            prompt = torch.arange(125).remainder(17)
            pending = ar.prefill(prompt)
            self.assertEqual(packed.start(prompt), pending)
            logits = []
            hook = model.compute_logits.register_forward_hook(lambda _m, _x, y: logits.append(y.float().clone()))
            self.addCleanup(hook.remove)
            for _ in range(3):
                logits.clear()
                path = [pending]
                for _ in range(3):
                    path.append(ar.ar_step(path[-1]))
                # Force the serial continuation onto nonadjacent siblings. The
                # real proposal still supplies soft carry for the next round.
                x, y = (path[1] + 7) % H, (path[2] + 9) % H
                packed.tree = OnePassTree(
                    [pending, x, path[1], y, y, path[2]] + [31] * 26,
                    [-1, 0, 0, 1, 2, 2] + [0] * 26,
                    [0, 1, 1, 2, 2, 2] + [1] * 26,
                    6,
                )
                result = packed.step(remaining=3)
                self.assertEqual(result.accepted_nodes, (0, 2, 5))
                self.assertEqual(result.emitted_tokens, tuple(path[1:]))
                self.assertEqual([len(x) for x in logits], [1, 1, 1, 64])
                torch.testing.assert_close(logits[-1][[0, 2, 5]], torch.cat(logits[:3]), atol=0.04, rtol=0.01)
                self.assertEqual(packed.prefix_len, ar.prefix_len)
                for a, b in ((packed.k_caches, ar.k_caches), (packed.v_caches, ar.v_caches)):
                    torch.testing.assert_close(a[0].flatten(0, 1)[: ar.prefix_len], b[0].flatten(0, 1)[: ar.prefix_len])
                torch.testing.assert_close(packed.conv_states[0], ar.conv_states[0])
                torch.testing.assert_close(packed.ssm_arenas[0][0], ar.ssm_arenas[0][0])
                pending = result.bonus
