# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU integration of the packed runner, real proposal head and branch commit."""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from vllm_ascend.worker.v2.spec_decode.solospec.onepass import SyntheticOnePassRunner
from vllm_ascend.worker.v2.spec_decode.solospec.onepass_head import OnePassHead
from vllm_ascend.worker.v2.spec_decode.solospec.speculator import _paged_prefix_attention_fallback


def _lookup(ids):
    # The production MASK also maps to the local test vocabulary's last ID.
    return ids.remainder(64).bfloat16()[:, None]


def _runner():
    runner = SyntheticOnePassRunner.__new__(SyntheticOnePassRunner)
    runner.device = torch.device("cpu")
    runner.model = SimpleNamespace(model=SimpleNamespace(embed_tokens=_lookup))
    runner.max_seq_len = 192
    runner.max_blocks = 3
    runner.fa_num_q = runner.fa_num_kv = runner.fa_head_dim = 1
    runner.fa_scale = 1.0
    runner.scratch = torch.arange(192, 256)
    runner.block_table = torch.arange(3, dtype=torch.int32)[None, :]
    runner.k_caches = [torch.zeros(3, 128, 1, 1)]
    runner.v_caches = [torch.zeros_like(runner.k_caches[0])]
    runner.ssm_arenas = [torch.full((66, 1), -10.0)]
    runner.ssm_arenas[0][0] = -1
    runner.conv_states = [torch.tensor([[-3.0], [-2.0], [-1.0]])]
    runner.raw_qkv_bufs = [torch.empty(64, 1)]
    runner.local_mask = torch.empty(1, 1, 64, 64, dtype=torch.bool)
    runner._bufs = {
        64: {
            "positions": torch.empty(64, dtype=torch.long),
            "kv_slots": torch.empty(64, dtype=torch.long),
            "conv_taps": torch.empty(64, 4, dtype=torch.long),
            "gdn_seq_lens": torch.empty(3, dtype=torch.int32),
            "gdn_init_idx": torch.empty(64, dtype=torch.int32),
            "gdn_ssm_idx": torch.empty(64, dtype=torch.int32),
            "inputs_embeds": torch.empty(64, 1, dtype=torch.bfloat16),
        }
    }
    runner.graph = runner.prefix = None
    runner.replays = 0
    runner.handle = {"originals": [object()]}
    runner.lora_ctrl = {"mode": "off", "slice_start": 33, "slice_end": 64}
    runner.head = OnePassHead(_lookup, "cpu", hidden_size=1, mask_id=63)
    # Select a reproducible non-chain tree using the actual rank-256 scorer.
    # Root ranks 0,1 precede the three grandchildren at (0,0), (1,1), (1,2).
    for weight in runner.head.weights.values():
        weight.zero_()
    runner.head.weights["log_a"].fill_(-30)
    bias = runner.head.weights["T"].fill_(-60)
    bias[0, 20, :2] = torch.tensor([2.0, 1.9])
    bias[1, 0, 0] = 0
    bias[1, 1, 1:3] = torch.tensor([0.0, -0.2])

    def prefill(prompt):
        runner.prefix_len = len(prompt)
        return 9

    runner.prefill = prefill
    runner.start(torch.arange(126))
    return runner


def _schedule(**kwargs):
    return kwargs["cache_seqlens"] + 1000


def _prefix_attention(q, keys, values, **kwargs):
    return _paged_prefix_attention_fallback(
        q, keys, values, kwargs["page_table"], kwargs["cache_seqlens"].tolist(), kwargs["softmax_scale"], 128
    )


class TestOnePassRunner(unittest.TestCase):
    def setUp(self):
        fa3 = SimpleNamespace(get_scheduler_metadata=_schedule, flash_attn_with_kvcache=_prefix_attention)
        modules = patch.dict(sys.modules, {"flash_attn_npu_3": fa3})
        modules.start()
        self.addCleanup(modules.stop)
        self.runner = _runner()
        self.runner._forward_backbone_step = self._packed_forward
        self.calls = 0

    def _packed_forward(self, embeds, positions, slots, length, mask, taps, lengths, reads, writes):
        r = self.runner
        step = self.calls
        self.calls += 1
        self.assertEqual(r.lora_ctrl["mode"], "slice")
        self.assertEqual(length, (126, 127, 130)[step])
        self.assertEqual(r.prefix.cache_seqlens.tolist(), [length])
        self.assertEqual(r.prefix.scheduler_metadata.tolist(), [1000 + length])
        self.assertEqual(positions[[0, 32, 33]].tolist(), [length, length, length + 1])
        self.assertEqual(embeds[[0, 32], 0].tolist(), [(9, 10, 19)[step]] * 2)
        self.assertEqual(lengths.tolist(), [0, 32, 32])
        self.assertEqual(reads[[0, 32]].tolist(), [0, 33])
        self.assertTrue(torch.equal(slots, r.scratch))
        if step:
            self.assertEqual(taps[5].tolist(), [2, 3, 5, 8])
            self.assertTrue(torch.equal(embeds[33:], self.expected_carry))
        else:
            self.assertTrue((embeds[33:] == 63).all())

        # Give each physical row distinct KV, pre-convolution and SSM markers.
        # The duplicate root and draft rows must never reach the committed prefix.
        rows = torch.arange(64, dtype=torch.float32) + (step + 1) * 100
        arena = r.ssm_arenas[0]
        self.assertEqual(arena[[0, 33], 0].tolist(), [(-1, 100, 205)[step]] * 2)
        arena.index_copy_(0, writes.long(), rows[:, None])
        r.raw_qkv_bufs[0].copy_(rows[:, None])
        keys = rows.view(64, 1, 1)
        values = keys + 500
        r.k_caches[0].flatten(0, 1).index_copy_(0, slots, keys)
        r.v_caches[0].flatten(0, 1).index_copy_(0, slots, values)
        attended = r._attend(0, torch.zeros(64, 1), keys, values, r.block_table, length, mask)
        if step:
            # A zero query gives the uniform mean over the true prefix and ancestors.
            visible = torch.cat((r.v_caches[0].flatten()[:length], values[[0, 2, 5], 0, 0]))
            torch.testing.assert_close(attended[0, 5, 0, 0], visible.mean())

        logits = torch.zeros(64, 64)
        logits[0, 10 if step == 0 else 12] = logits[2, 15] = logits[5, 19] = 1
        # Each shifted tape starts at [11,12,...] followed by [13,14,15,...].
        c = (1, 3, 2)[step]
        start = 11 + (torch.arange(31) - c) * 2
        logits[33:, :63] = -(torch.arange(63)[None] - start[:, None]).remainder(63).float() / 100
        logits[33:, 63] = 99
        top = logits[33 + c :, :63].topk(8)
        self.expected_carry = torch.full((31, 1), 63, dtype=torch.bfloat16)
        self.expected_carry[:-c, 0] = (top.indices.bfloat16() * top.values.softmax(-1).bfloat16()).sum(1)
        return rows[:, None], logits

    def test_cold_branch_and_stop_across_page_boundary(self):
        r = self.runner
        first = r.step(remaining=12)
        addresses = [x.data_ptr() for x in r.prefix]
        self.assertEqual(first.emitted_tokens, (10,))
        self.assertEqual(r.tree.tokens[:6], (10, 11, 12, 13, 14, 15))
        self.assertEqual(r.conv_states[0][:, 0].tolist(), [-2, -1, 100])
        branch = r.step(remaining=11)
        self.assertEqual(branch.accepted_nodes, (0, 2, 5))
        self.assertEqual(branch.emitted_tokens, (12, 15, 19))
        self.assertEqual(r.conv_states[0][:, 0].tolist(), [200, 202, 205])
        stopped = r.step(remaining=8, stop_token_ids={15})
        self.assertEqual(stopped.accepted_nodes, (0, 2))
        self.assertEqual(stopped.emitted_tokens, (12, 15))
        self.assertEqual(r.conv_states[0][:, 0].tolist(), [205, 300, 302])
        self.assertEqual(r.ssm_arenas[0][0, 0], 302)
        self.assertEqual((self.calls, r.rounds, r.prefix_len), (3, 3, 132))
        self.assertEqual([x.data_ptr() for x in r.prefix], addresses)
        expected = torch.tensor([100, 200, 202, 205, 300, 302])
        for cache, offset in ((r.k_caches[0], 0), (r.v_caches[0], 500)):
            self.assertTrue(torch.equal(cache.flatten()[126:132], expected + offset))
            self.assertFalse(cache.flatten()[:126].any() or cache.flatten()[132:192].any())

    def test_failed_proposal_preserves_committed_state(self):
        r = self.runner
        original = r.tree
        with (
            patch.object(r.head, "propose", side_effect=RuntimeError("proposal failed")),
            self.assertRaisesRegex(RuntimeError, "proposal failed"),
        ):
            r.step(remaining=4)
        self.assertIs(r.tree, original)
        self.assertIsNone(r.carry)
        self.assertEqual((r.prefix_len, r.rounds, r.lora_ctrl["mode"]), (126, 0, "off"))
        self.assertFalse(r.k_caches[0].flatten()[:192].any())
        self.assertEqual(r.ssm_arenas[0][0, 0], -1)
        self.assertEqual(r.conv_states[0][:, 0].tolist(), [-3, -2, -1])
