# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU checks for alignment, scoring and tree construction in the one-pass head."""

import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from vllm_ascend.worker.v2.spec_decode.solospec.onepass_head import OnePassHead


class TestOnePassHead(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(58)
        self.table = torch.randn(48, 16, generator=rng).bfloat16()
        self.head = OnePassHead(self.table, "cpu", hidden_size=16, mask_id=47)
        self.hidden = torch.randn(31, 16, generator=rng).bfloat16()
        self.logits = (torch.arange(47)[None] + torch.arange(31)[:, None]).remainder(47).float() / 20
        self.logits = F.pad(self.logits, (0, 1), value=100.0)

    def test_shift_and_tail(self):
        before = self.logits.clone()
        scores = torch.full((31, 21, 20), -1.0)
        for committed, valid in ((0, 32), (7, 32), (30, 21), (31, 1), (32, 1)):
            with self.subTest(committed=committed), patch.object(self.head, "scores", return_value=scores) as scorer:
                result = self.head.propose(self.logits, self.hidden, committed, 17)
                ids, lp, none, aligned, live, root = scorer.call_args.args
                count = max(0, 31 - committed)
                self.assertEqual(int(root), 17)
                self.assertTrue(torch.equal(live, torch.arange(31) < count))
                self.assertTrue(torch.equal(aligned[:count], self.hidden[committed:]))
                self.assertFalse(aligned[count:].any())
                ranked = before[committed:, :47].log_softmax(-1).topk(20)
                self.assertTrue(torch.equal(ids[:count], ranked.indices))
                torch.testing.assert_close(lp[:count], ranked.values)
                torch.testing.assert_close(none[:count], torch.log1p(-ranked.values.exp().sum(-1)))
                self.assertTrue((ids[count:] == 47).all())
                self.assertTrue((lp[count:] == -60).all() and (none[count:] == -60).all())
                self.assertTrue(torch.equal(result.top8_ids[:count], ranked.indices[:, :8]))
                torch.testing.assert_close(result.top8_probs[:count], ranked.values[:, :8].softmax(-1))
                self.assertTrue((result.top8_ids[count:] == 47).all())
                self.assertTrue((result.top8_probs[count:, 0] == 1).all() and not result.top8_probs[count:, 1:].any())
                self.assertEqual(result.valid, valid)
                self.assertEqual(result.tokens, [17] + ids[0].tolist() + ids[1, :11].tolist())
                self.assertEqual(result.parents, [-1] + [0] * 20 + [1] * 11)
                self.assertEqual(result.depths, [0] + [1] * 20 + [2] * 11)
                self.assertTrue(torch.equal(before, self.logits))

    def test_two_residual_masses_and_parent_slots(self):
        # Isolate the top-8 missing mass in the MLP. The softmax denominator
        # still includes the mass outside all 20 children.
        for value in self.head.weights.values():
            value.zero_()
        self.head.weights["mlp1.weight"][0, 40] = 1
        self.head.weights["mlp2.weight"][0, 0] = 2
        lp, ids = self.logits[:, :47].log_softmax(-1).topk(20)
        none = torch.log1p(-lp.exp().sum(-1))
        scores = self.head.scores(ids, lp, none, self.hidden, torch.ones(31, dtype=torch.bool), torch.tensor(13))
        expected = torch.cat((lp, none[:, None]), dim=1)
        expected[:, 0] += 2 * F.silu(torch.log1p(-lp[:, :8].exp().sum(-1)))
        expected = expected.log_softmax(-1)[:, :20]
        torch.testing.assert_close(scores[0, 20], expected[0])
        torch.testing.assert_close(scores[1:, :20], expected[1:, None].expand(-1, 20, -1))
        self.assertTrue((scores[0, :20] == -1e9).all() and (scores[1:, 20] == -1e9).all())

    def test_tp_lookup_matches_global_embedding_and_does_not_change_rng(self):
        calls = []

        def lookup(flat_ids):
            calls.append(flat_ids.shape)
            return self.table.index_select(0, flat_ids)

        state = torch.get_rng_state()
        tp = OnePassHead(lookup, "cpu", hidden_size=16, mask_id=47)
        self.assertTrue(torch.equal(torch.get_rng_state(), state))
        reference = self.head.propose(self.logits, self.hidden, 3, 29)
        actual = tp.propose(self.logits, self.hidden, 3, torch.tensor(29))
        self.assertEqual(actual[:4], reference[:4])
        carry = tp.embed_carry(actual.top8_ids, actual.top8_probs)
        mixed = (self.table[reference.top8_ids] * reference.top8_probs.bfloat16().unsqueeze(-1)).sum(1)
        self.assertTrue(torch.equal(mixed, carry))
        self.assertTrue(torch.equal(carry[-3:], self.table[47].expand(3, -1)))
        self.assertEqual(calls, [(621,), (248,)])

    def test_hidden_gate_uses_only_first_sixteen_live_rows(self):
        lp, ids = self.logits[:, :47].log_softmax(-1).topk(20)
        none = torch.log1p(-lp.exp().sum(-1))
        live = torch.arange(31) != 9
        root = torch.tensor(15)
        expected = self.head.scores(ids, lp, none, self.hidden, live, root)
        actual = self.head.scores(ids, lp, none, -self.hidden, live, root)
        self.assertFalse(torch.equal(actual[15], expected[15]))
        self.assertTrue(torch.equal(actual[16:], expected[16:]))
        self.assertTrue(torch.equal(actual[9], expected[9]))
