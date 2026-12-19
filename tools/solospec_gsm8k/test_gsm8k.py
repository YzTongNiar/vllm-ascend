# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Offline checks. Run python -m unittest discover -s tools/solospec_gsm8k."""

import unittest
from decimal import Decimal

from compare_solospec_gsm8k import combine
from gsm8k_data import correct, final_number
from gsm8k_probe import _ReplayCounter
from solospec_metrics import FIELDS, acceptance


class TestGsm8k(unittest.TestCase):
    def test_score_strict_final_line(self):
        self.assertEqual(final_number("text\n#### -12,345.00\n"), Decimal(-12345))
        self.assertTrue(correct("#### +23.0", "math\n#### 23"))
        for text in ("#### 2\n3", "#### 2 USD", "#### 23,45", "#### nan", "#### 2e3", "23"):
            self.assertIsNone(final_number(text))

    @staticmethod
    def shard(start, times, drafted, accepted):
        counts = dict(zip(FIELDS, (drafted, 7 * drafted, accepted), strict=True))
        return {
            "config": {"start": start, "count": len(times), "limit": 512},
            "engine": {"speculative_config": {"num_speculative_tokens": 7}},
            "method": "dspark",
            "rows": [{"elapsed": t, "tokens": [2, 3]} for t in times],
            "answers": [1] * len(times),
            "correct": len(times),
            "parsed": len(times),
            "truncated": 0,
            "metrics": acceptance(dict.fromkeys(FIELDS, 0), counts, 7),
            "replays": (drafted, drafted),
        }

    def test_pool_raw_counts_and_times(self):
        a = self.shard(0, [1, 3], 1, 2)
        b = self.shard(2, [8], 3, 3)
        result = combine([a, b])
        self.assertEqual(result["metrics"]["tau"], 2.25)
        self.assertEqual(result["tokens_per_s"], 0.5)
        self.assertEqual(result["p95"], 8)
        self.assertEqual(result["median"], 3)
        for start in (1, 3):
            with self.assertRaises(ValueError):
                combine([a, self.shard(start, [1], 1, 2)])
        b["config"]["limit"] = 128
        with self.assertRaises(ValueError):
            combine([a, b])

    def test_replay_probe_counts_success_only_and_restores(self):
        class Manager:
            def run_fullgraph(self, desc):
                if desc is None:
                    raise RuntimeError("failed graph")
                return desc.num_tokens

        manager = Manager()
        probe = _ReplayCounter(manager)
        with self.assertRaises(RuntimeError):
            manager.run_fullgraph(None)
        self.assertEqual(manager.run_fullgraph(type("Desc", (), {"num_tokens": 7})), 7)
        self.assertEqual(probe.snapshot()["by_tokens"], {"7": 1})
        probe.close()
        self.assertNotIn("run_fullgraph", vars(manager))
