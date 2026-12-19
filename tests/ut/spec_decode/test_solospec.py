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

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from vllm_ascend.solospec.fused_ops import select_lm_head_hidden
from vllm_ascend.solospec.litetree import build_tree_best_first, select_best_chain
from vllm_ascend.solospec.lora import SoloSpecRowParallelLoRA
from vllm_ascend.worker.v2.spec_decode.solospec.config import (
    DEFAULT_SOLOSPEC_MASK_TOKEN_ID,
    DEFAULT_SOLOSPEC_NUM_TOKENS,
    SoloSpecSpeculatorConfig,
)
from vllm_ascend.worker.v2.spec_decode.solospec.speculator import (
    AscendSoloSpecSpeculator,
    _extract_conv_history,
    _masked_prefix,
    _normalize_fia_lse,
    _PrefixLengths,
    split_bidirectional_attention,
)


def _reference_concat_bidirectional_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_table: torch.Tensor,
    prefix_lens: list[int],
    scale: float,
    block_size: int,
) -> torch.Tensor:
    batch_size, q_len, num_q, head_dim = q.shape
    num_kv = k.shape[2]
    groups = num_q // num_kv
    outputs = []
    for b, p_len in enumerate(prefix_lens):
        if p_len > 0:
            num_blks = (p_len + block_size - 1) // block_size
            blk_ids = block_table[b, :num_blks].long()
            k_pre = k_cache.index_select(0, blk_ids).reshape(-1, num_kv, head_dim)[:p_len]
            v_pre = v_cache.index_select(0, blk_ids).reshape(-1, num_kv, head_dim)[:p_len]
            k_all = torch.cat([k_pre, k[b]], dim=0)
            v_all = torch.cat([v_pre, v[b]], dim=0)
        else:
            k_all = k[b]
            v_all = v[b]
        if groups > 1:
            k_all = k_all.repeat_interleave(groups, dim=1)
            v_all = v_all.repeat_interleave(groups, dim=1)
        scores = torch.einsum("qhd,khd->hqk", q[b].float(), k_all.float()) * scale
        probs = F.softmax(scores, dim=-1)
        out_b = torch.einsum("hqk,khd->qhd", probs, v_all.float())
        outputs.append(out_b)
    return torch.stack(outputs, dim=0).to(q.dtype)


def test_solospec_config_validation_and_defaults():
    opts = SoloSpecSpeculatorConfig.validate_options({"pair_dir": "/tmp/pair"}, num_speculative_tokens=15)
    assert opts["pair_dir"] == "/tmp/pair"
    assert opts["mask_token_id"] == DEFAULT_SOLOSPEC_MASK_TOKEN_ID
    assert opts["draft_block_size"] == 32
    assert opts["use_fused_ops"] is True
    assert opts["use_litetree_chain"] is True
    assert opts["slice_lm_head"] is True
    assert opts["use_draft_graph"] is False
    with pytest.raises(ValueError, match="use_draft_graph"):
        SoloSpecSpeculatorConfig.validate_options({"pair_dir": "/tmp/pair", "use_draft_graph": "0"}, 15)

    with pytest.raises(ValueError, match="pair_dir"):
        SoloSpecSpeculatorConfig.validate_options({}, num_speculative_tokens=15)

    with pytest.raises(ValueError, match="Unknown solospec speculator_options"):
        SoloSpecSpeculatorConfig.validate_options({"pair_dir": "/tmp/pair", "bad_opt": 1}, num_speculative_tokens=15)

    with pytest.raises(ValueError, match="draft_block_size"):
        SoloSpecSpeculatorConfig.validate_options(
            {"pair_dir": "/tmp/pair", "draft_block_size": 10}, num_speculative_tokens=15
        )

    with pytest.raises(ValueError, match="mask_token_id"):
        SoloSpecSpeculatorConfig.validate_options(
            {"pair_dir": "/tmp/pair", "mask_token_id": -1}, num_speculative_tokens=15
        )

    spec = SimpleNamespace(
        num_speculative_tokens=None,
        speculator_options={"pair_dir": "/tmp/pair"},
        target_model_config="target_cfg",
        target_parallel_config="tp_cfg",
    )
    SoloSpecSpeculatorConfig.configure(spec)
    with pytest.raises(ValueError, match="greedy"):
        SoloSpecSpeculatorConfig.configure(SimpleNamespace(draft_sample_method="probabilistic"))
    with pytest.raises(ValueError, match="adaptive"):
        SoloSpecSpeculatorConfig.configure(SimpleNamespace(enable_adaptive_verification=True))
    assert spec.num_speculative_tokens == DEFAULT_SOLOSPEC_NUM_TOKENS
    assert spec.draft_model_config == "target_cfg"
    assert spec.draft_parallel_config == "tp_cfg"


def test_solospec_method_registered():
    from vllm.v1.worker.gpu.spec_decode.speculator_config import (
        get_custom_speculator_config_class,
        registered_speculative_methods,
    )

    import vllm_ascend.patch.platform.patch_speculative_config  # noqa: F401

    assert "solospec" in registered_speculative_methods()
    assert get_custom_speculator_config_class("solospec") is SoloSpecSpeculatorConfig


def test_select_best_chain_and_tree_builder():
    torch.manual_seed(0)
    depth, top_k = 6, 4
    ids = torch.arange(100, 100 + depth * top_k, dtype=torch.int64).view(depth, top_k)
    scores = torch.full((depth, top_k + 1, top_k), -10.0, dtype=torch.float32)
    # Force path: root(slot=4)->rank 2 -> rank 1 -> rank 3 -> rank 0 -> rank 2 -> rank 1
    expected_ranks = [2, 1, 3, 0, 2, 1]
    prev_slot = top_k
    for d, r in enumerate(expected_ranks):
        scores[d, prev_slot, r] = -0.1
        prev_slot = r

    chain = select_best_chain(scores, ids, num_steps=depth)
    expected_tokens = torch.tensor([ids[d, r].item() for d, r in enumerate(expected_ranks)], dtype=torch.int64)
    assert torch.equal(chain, expected_tokens)

    tokens, parents, depths, valid = build_tree_best_first(scores, ids, root=42, budget=8, live_rows=depth)
    assert tokens[0] == 42
    assert parents[0] == -1
    assert depths[0] == 0
    assert valid == 8
    assert tokens[1] == expected_tokens[0].item()


@pytest.mark.parametrize("prefix_lens", [[0], [5], [17, 0, 9]])
def test_split_bidirectional_attention_matches_concat_exact(prefix_lens):
    torch.manual_seed(42)
    batch_size = len(prefix_lens)
    q_len = 8
    num_q = 8
    num_kv = 2
    head_dim = 16
    block_size = 4
    num_blocks = 24
    scale = head_dim**-0.5

    q = torch.randn(batch_size, q_len, num_q, head_dim, dtype=torch.float32)
    k = torch.randn(batch_size, q_len, num_kv, head_dim, dtype=torch.float32)
    v = torch.randn(batch_size, q_len, num_kv, head_dim, dtype=torch.float32)
    k_cache = torch.randn(num_blocks, block_size, num_kv, head_dim, dtype=torch.float32)
    v_cache = torch.randn(num_blocks, block_size, num_kv, head_dim, dtype=torch.float32)
    k_cache_before = k_cache.clone()
    v_cache_before = v_cache.clone()

    block_table = torch.tensor(
        [[(b * 6 + i) % num_blocks for i in range(6)] for b in range(batch_size)],
        dtype=torch.int32,
    )

    out_split = split_bidirectional_attention(q, k, v, k_cache, v_cache, block_table, prefix_lens, scale, block_size)
    out_ref = _reference_concat_bidirectional_attention(
        q, k, v, k_cache, v_cache, block_table, prefix_lens, scale, block_size
    )

    assert torch.allclose(out_split, out_ref, atol=1e-5, rtol=1e-5)
    # Zero-write invariant: target KV caches must remain completely untouched.
    assert torch.equal(k_cache, k_cache_before)
    assert torch.equal(v_cache, v_cache_before)


def test_normalize_fia_lse_layouts():
    lse_bhq1 = torch.randn(2, 8, 16, 1)
    assert torch.equal(_normalize_fia_lse(lse_bhq1, 2, 8, 16), lse_bhq1.squeeze(-1))

    lse_bqh1 = lse_bhq1.transpose(1, 2).contiguous()
    assert torch.equal(_normalize_fia_lse(lse_bqh1, 2, 8, 16), lse_bhq1.squeeze(-1))


def test_extract_conv_history_dim_last_and_dim_first():
    torch.manual_seed(7)
    conv_last = torch.randn(4, 18, 12)  # [num_blocks, state_len=3+15, C]
    h_last = _extract_conv_history(conv_last, slot=2, offset=5, conv_width=4, qkv_size=12)
    assert torch.equal(h_last, conv_last[2, 5:8, :])

    conv_first = conv_last.transpose(1, 2).contiguous()  # [num_blocks, C, state_len]
    h_first = _extract_conv_history(conv_first, slot=2, offset=5, conv_width=4, qkv_size=12)
    assert torch.equal(h_first, h_last)


def test_row_parallel_lora_and_lm_head_selection():
    class _DummyRow(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.eye(4))
            self.reduce_results = False

        def forward(self, x):
            return x @ self.w, None

    ctrl = {"mode": "off", "slice_start": 2, "slice_end": 4}
    lora_a = torch.ones(2, 4)
    lora_b = torch.ones(4, 2)
    wrapped = SoloSpecRowParallelLoRA(_DummyRow(), lora_a, lora_b, scale=0.5, ctrl=ctrl)
    x = torch.arange(16, dtype=torch.float32).view(4, 4)

    out_off, _ = wrapped(x)
    assert torch.equal(out_off, x)

    ctrl["mode"] = "all"
    out_all, _ = wrapped(x)
    expected_delta = ((x @ lora_a.T) @ lora_b.T) * 0.5
    assert torch.allclose(out_all, x + expected_delta)

    ctrl["mode"] = "slice"
    out_slice, _ = wrapped(x)
    assert torch.equal(out_slice[:2], x[:2])
    assert torch.allclose(out_slice[2:4], x[2:4] + expected_delta[2:4])

    hidden_32 = torch.arange(32 * 4).view(32, 4)
    assert select_lm_head_hidden(hidden_32, "all").shape == (32, 4)
    assert select_lm_head_hidden(hidden_32, "draft_31").shape == (31, 4)
    assert torch.equal(select_lm_head_hidden(hidden_32, "draft_31"), hidden_32[1:32])

    hidden_64 = torch.arange(64 * 4).view(64, 4)
    assert select_lm_head_hidden(hidden_64, "onepass_63").shape == (63, 4)
    assert torch.equal(select_lm_head_hidden(hidden_64, "onepass_63")[:32], hidden_64[:32])
    assert torch.equal(select_lm_head_hidden(hidden_64, "onepass_63")[32:], hidden_64[33:64])


def test_speculator_lora_guard_and_readonly_propose():
    """Verify AscendSoloSpecSpeculator resets lora_ctrl['mode']='off' and leaves target caches untouched."""
    speculator = AscendSoloSpecSpeculator.__new__(AscendSoloSpecSpeculator)
    speculator.device = torch.device("cpu")
    speculator.num_speculative_steps = 4
    speculator.draft_block_size = 5
    speculator.mask_token_id = 99
    speculator.use_fused_ops = False
    speculator.use_litetree_chain = False
    speculator.slice_lm_head = True
    speculator.scorer = None
    speculator.lora_ctrl = {"mode": "off", "slice_start": 0, "slice_end": 0}
    speculator.draft_tokens = torch.zeros((4, 4), dtype=torch.int64)

    # 1. Dummy/profile runs short-circuit cleanly without touching model or LoRA.
    dummy_batch = SimpleNamespace(num_reqs=2, idx_mapping=torch.tensor([0, 1], dtype=torch.int64))
    out = speculator.propose(
        dummy_batch,
        attn_metadata={},
        slot_mappings={},
        last_hidden_states=torch.empty(0),
        aux_hidden_states=None,
        num_sampled=torch.tensor([1, 1], dtype=torch.int32),
        num_rejected=torch.tensor([0, 0], dtype=torch.int32),
        last_sampled=torch.zeros((4, 1), dtype=torch.int64),
        next_prefill_tokens=torch.empty(0),
        temperature=torch.zeros(4),
        seeds=torch.zeros(4, dtype=torch.int64),
        dummy_run=True,
    )
    assert out.shape == (2, 4)
    assert torch.equal(out, torch.zeros((2, 4), dtype=torch.int64))
    assert speculator.lora_ctrl["mode"] == "off"

    # 2. Chunked prefill (num_sampled == 0) skips drafting cleanly.
    out_chunked = speculator.propose(
        dummy_batch,
        attn_metadata={},
        slot_mappings={},
        last_hidden_states=torch.empty(0),
        aux_hidden_states=None,
        num_sampled=torch.tensor([0, 0], dtype=torch.int32),
        num_rejected=torch.tensor([0, 0], dtype=torch.int32),
        last_sampled=torch.zeros((4, 1), dtype=torch.int64),
        next_prefill_tokens=torch.empty(0),
        temperature=torch.zeros(4),
        seeds=torch.zeros(4, dtype=torch.int64),
    )
    assert torch.equal(out_chunked, torch.zeros((2, 4), dtype=torch.int64))
    assert speculator.lora_ctrl["mode"] == "off"

    # 3. Exception inside _run_draft_forward still guarantees lora_ctrl["mode"] == "off".
    speculator.language_model = SimpleNamespace(
        model=SimpleNamespace(embed_tokens=lambda x: (_ for _ in ()).throw(RuntimeError("boom")))
    )
    speculator.layers = []
    speculator._ensure_scratch_ssm = lambda b, q: torch.zeros((1,))
    with pytest.raises(RuntimeError, match="boom"):
        speculator._run_draft_forward(
            token_ids=torch.zeros((1, 5), dtype=torch.int64),
            positions=torch.arange(5, dtype=torch.int64).unsqueeze(0),
            prefix_lens=[0],
            fa_block_table=torch.zeros((1, 1), dtype=torch.int32),
            gdn_slots=[],
        )
    assert speculator.lora_ctrl["mode"] == "off"


def test_graph_prefix_page_boundary_and_reordered_rows():
    blocks = torch.tensor([[13, -1], [4, 22]], dtype=torch.int32)
    lengths = torch.tensor([[128], [129]])
    table, mask = _masked_prefix(lengths, blocks, 32)
    assert table.tolist() == [[13, 13], [4, 22]]
    assert mask.shape == (2, 1, 32, 256)
    assert (~mask).sum(-1).squeeze(1).equal(lengths.expand(2, 32))
    assert mask[0, 0, :, 128].all() and not mask[1, 0, :, 128].any()
    assert blocks[0, 1] == -1
    table, mask = _masked_prefix(torch.tensor([[256], [1]]), torch.tensor([[4, 22], [13, -1]]), 32)
    assert table.tolist() == [[4, 22], [13, 13]]
    assert not mask[0].any() and mask[1, :, :, 1:].all()


@pytest.mark.parametrize("cols,lengths", [(2, [128, 256]), (8, [47, 1024]), (8, [257, 256])])
def test_draft_graph_resolves_live_lengths(cols, lengths):
    tokens = torch.zeros((2, 32), dtype=torch.long)
    positions = torch.tensor(lengths)[:, None] + torch.arange(32)
    blocks = torch.arange(2 * cols).view(2, cols)

    def forward(ids, pos, lens, table, slots, mask, dynamic):
        if cols == 2:
            assert lens == [256, 256] and not dynamic
            assert table.tolist() == [[0, 0], [2, 3]]
            assert mask.shape == (2, 1, 32, 256)
        else:
            assert lens == lengths and dynamic
            assert mask is None and table is blocks
            assert _PrefixLengths().resolve(lens) == {"actual_seq_lengths_kv": lengths}
        return ids, pos

    spec = SimpleNamespace(
        _run_draft_forward=forward,
        _select_draft_tokens=lambda hidden, logits, anchors, steps: logits[:, :steps],
        num_speculative_steps=15,
    )
    selected = AscendSoloSpecSpeculator._graph_body(
        spec, tokens, positions, blocks, None, lengths, capture_dynamic=cols == 8
    )
    assert torch.equal(selected, positions[:, :15])


def test_compact_prefix_reads_only_live_interleaved_kv():
    from vllm_ascend.worker.v2.spec_decode.solospec.kv import compact_prefix

    cache = torch.arange(4 * 2 * 128 * 2).view(4, 2, 128, 1, 2)
    before = cache.clone()
    table = torch.tensor([[2, -1], [3, 1], [1, 99]], dtype=torch.int32)
    lengths = torch.tensor([[1], [129], [256]])
    k, v, dense = compact_prefix(cache[:, 0], cache[:, 1], table, lengths)
    assert dense.tolist() == [[0, 1], [2, 3], [4, 5]]
    for component, packed in enumerate((k, v)):
        assert torch.equal(packed[0, 0], cache[2, component, 0])
        assert not packed[0, 1:].any() and not packed[1].any()
        assert torch.equal(packed[2], cache[3, component])
        assert torch.equal(packed[3, 0], cache[1, component, 0])
        assert not packed[3, 1:].any()
        assert torch.equal(packed[4], cache[1, component])
        assert not packed[5].any()
    assert torch.equal(cache, before)
