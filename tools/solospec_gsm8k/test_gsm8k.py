# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Offline checks. Run python -m unittest discover -s tools/solospec_gsm8k."""

import unittest
from decimal import Decimal
from pathlib import Path

from bench_solospec_gsm8k import configuration
from compare_solospec_gsm8k import combine, common_config, require_identical
from gsm8k_data import SHA256, correct, final_number
from gsm8k_probe import _ReplayCounter
from solospec_metrics import FIELDS, acceptance


class TestGsm8k(unittest.TestCase):
    def test_solospec_width(self):
        for k, expected in ((None, 7), (7, 7), (15, 15)):
            engine = configuration("solospec", Path("models"), solospec_k=k)
            spec = engine["speculative_config"]
            self.assertEqual(spec["num_speculative_tokens"], expected)
            self.assertEqual(spec["speculator_options"]["draft_block_size"], 32)
            engine.update(
                model="model",
                dtype="bfloat16",
                tensor_parallel_size=4,
                enable_prefix_caching=False,
                gpu_memory_utilization=0.72,
                enforce_eager=False,
                compilation_config={"cudagraph_mode": "FULL_DECODE_ONLY"},
            )
            header = dict(
                method="solospec",
                sha256=SHA256,
                batch=1,
                temperature=0,
                prefix_caching=False,
                enable_thinking=False,
                gpu_memory_utilization=0.72,
                engine=engine,
            )
            common_config(header)
            for bad in (7.0, "7", 8, 16):
                spec["num_speculative_tokens"] = bad
                with self.assertRaises(ValueError):
                    common_config(header)
        for method, k in (("ar", 7), ("dspark", 15), ("dflash", 7), ("solospec", 8), ("solospec", 7.0)):
            with self.assertRaises(ValueError):
                configuration(method, Path("models"), solospec_k=k)

    def test_token_parity(self):
        ar = {"rows": [{"index": 3, "tokens": [1, 2]}]}
        run = {"method": "solospec", "width": 7, "rows": [{"index": 3, "tokens": [1, 2]}]}
        require_identical([ar, run])
        for tokens in ([1], [1, 3], [1, 2, 3]):
            run["rows"][0]["tokens"] = tokens
            with self.assertRaisesRegex(ValueError, "solospec K7.*question 3"):
                require_identical([ar, run])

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
