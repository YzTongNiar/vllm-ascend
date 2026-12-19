# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import unittest

import torch

from vllm_ascend.worker.v2.spec_decode.solospec.onepass_state import (
    MASK_ID,
    OnePassCommit,
    OnePassTree,
    build_onepass_layout,
    greedy_verify,
)


def _branch():
    # 0 -> {1 -> 3, 2 -> {4, 5}}. Padded children must remain invisible
    # to acceptance even though they occupy real attention and GDN rows.
    return OnePassTree(
        [10, 11, 12, 13, 14, 15] + [MASK_ID] * 26,
        [-1, 0, 0, 1, 2, 2] + [0] * 26,
        [0, 1, 1, 2, 2, 2] + [1] * 26,
        6,
    )


class TestOnePassState(unittest.TestCase):
    def test_cold_start_duplicate_and_mask_suffix(self):
        tree = OnePassTree.cold_start(41)
        layout = build_onepass_layout(tree, 3, "cpu", mask_width=128)
        self.assertEqual(layout.input_ids.tolist(), ([41] + [MASK_ID] * 31) * 2)
        self.assertEqual(layout.positions.tolist(), list(range(3, 35)) * 2)
        self.assertEqual(layout.kv_slots.tolist(), list(range(3, 67)))
        mask = layout.fa_mask[0, 0]
        self.assertFalse(mask[:, :3].any())
        self.assertTrue(mask[:, 67:].all())
        self.assertTrue(torch.equal(mask[:, 3:67], layout.local_mask[0, 0]))
        self.assertTrue(torch.equal(mask[:32, 3:35], torch.ones(32, 32, dtype=torch.bool).triu(1)))
        result = greedy_verify(tree, torch.full((32,), MASK_ID))
        self.assertEqual(result.accepted_nodes, (0,))
        self.assertEqual(result.emitted_tokens, (MASK_ID,))

    def test_split_attention_and_recurrent_branches(self):
        layout = build_onepass_layout(_branch(), 32768, "cpu", local_only=True, private_draft=True)
        self.assertIsNone(layout.fa_mask)
        self.assertEqual(layout.positions[:6].tolist(), [32768, 32769, 32769, 32770, 32770, 32770])
        mask = layout.local_mask[0, 0]
        for row, visible in ((0, [0]), (3, [0, 1, 3]), (5, [0, 2, 5]), (32, [32])):
            with self.subTest(row=row):
                self.assertEqual(torch.where(~mask[row])[0].tolist(), visible)
        self.assertTrue(mask[33:, 32].all())
        self.assertEqual(mask[33:].sum(), 31)
        self.assertEqual(layout.conv_taps[5].tolist(), [2, 3, 5, 8])
        self.assertEqual(layout.conv_taps[32:34].tolist(), [[0, 1, 2, 35], [1, 2, 35, 36]])
        self.assertEqual(layout.gdn_seq_lens.tolist(), [0, 32, 32])
        self.assertEqual(layout.gdn_init_idx[:6].tolist(), [0, 1, 1, 2, 3, 3])
        self.assertEqual(layout.gdn_init_idx[32:].tolist(), list(range(33, 65)))
        self.assertEqual(layout.gdn_ssm_idx.tolist(), [*range(1, 33), *range(34, 66)])
        arena = torch.arange(66)
        layout.prepare_gdn_(arena)
        self.assertEqual(arena[33], 0)
        arena[0] = 111
        shared = build_onepass_layout(_branch(), 0, "cpu", local_only=True)
        shared.prepare_gdn_(arena)
        self.assertEqual(shared.gdn_init_idx[32], 0)
        self.assertEqual(arena[33], 0)

    def test_branch_commit_reorders_overlapping_slots_and_excludes_bonus(self):
        logits = torch.zeros(32, 32)
        logits[0, 12] = logits[2, 15] = logits[5, 19] = 1
        result = greedy_verify(_branch(), logits)
        self.assertEqual(result.accepted_nodes, (0, 2, 5))
        self.assertEqual(result.committed_tokens, (10, 12, 15))
        self.assertEqual(result.emitted_tokens, (12, 15, 19))
        self.assertEqual((result.committed, result.bonus), (3, 19))

        # The first destination overlaps the last source, forcing staging.
        slots = torch.arange(64, dtype=torch.int32) + 4
        commit = OnePassCommit.from_result(result, slots, torch.tensor([9, 4, 6]))
        keys = torch.arange(68).view(-1, 1, 1)
        values = keys + 100
        commit.commit_kv_(keys, values)
        expected = torch.arange(68)
        expected[[9, 4, 6]] = torch.tensor([4, 6, 9])
        self.assertTrue(torch.equal(keys.flatten(), expected))
        self.assertTrue(torch.equal(values.flatten(), expected + 100))

        arena = torch.arange(66).view(66, 1, 1, 1)
        raw = torch.arange(64).view(64, 1)
        history = torch.full((3, 1), -1)
        commit.commit_gdn_(arena, history, raw)
        self.assertEqual(arena[0].item(), 6)
        self.assertEqual(history.flatten().tolist(), [0, 2, 5])

    def test_budget_and_stop_keep_short_conv_history(self):
        predicted = torch.tensor([12, 0, 15, 0, 0, 19])
        for limit, stop, path, emitted, tail in (
            (1, (), (0,), (12,), [-2, -1, 0]),
            (3, (15,), (0, 2), (12, 15), [-1, 0, 2]),
        ):
            with self.subTest(limit=limit, stop=stop):
                result = greedy_verify(_branch(), predicted, max_tokens=limit, stop_token_ids=stop)
                self.assertEqual(result.accepted_nodes, path)
                self.assertEqual(result.emitted_tokens, emitted)
                history = torch.tensor([[-3], [-2], [-1]])
                commit = OnePassCommit.from_result(result, torch.arange(64))
                commit.commit_gdn_(torch.arange(66), history, torch.arange(64).view(64, 1))
                self.assertEqual(history.flatten().tolist(), tail)
                self.assertEqual(commit.dst_slots.tolist(), list(range(len(path))))

    def test_full_chain_and_malformed_tree(self):
        parents = list(range(-1, 31))
        tree = OnePassTree(range(32), parents, range(32))
        parents[2] = 3
        self.assertEqual(greedy_verify(tree, torch.arange(1, 33)).emitted_tokens, tuple(range(1, 33)))
        for bad_parents, bad_depths in ((parents, range(32)), (tree.parents, [0] * 32)):
            with self.subTest(parents=bad_parents), self.assertRaises(ValueError):
                OnePassTree(tree.tokens, bad_parents, bad_depths)
