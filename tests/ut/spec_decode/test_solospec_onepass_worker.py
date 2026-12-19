# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise the worker RPC with vLLM's regular control-plane codec on CPU."""

import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder

from vllm_ascend.solospec.routing import ONEPASS_WORKER_EXTENSION
from vllm_ascend.worker.v2.spec_decode.solospec import onepass_worker as worker
from vllm_ascend.worker.v2.spec_decode.solospec.onepass_state import OnePassResult


class TestOnePassWorker(unittest.TestCase):
    def test_rpc_roundtrip(self):
        extension = worker.SyntheticOnePassWorkerExtension()
        self.assertEqual(ONEPASS_WORKER_EXTENSION, f"{type(extension).__module__}.{type(extension).__name__}")
        runner = Mock(tp_rank=3, rounds=0, replays=0, prefix_len=2)
        runner.start.return_value = 7

        def step(**kwargs):
            self.assertEqual(kwargs, dict(remaining=3, stop_token_ids=[10]))
            runner.prefix_len += 2
            runner.rounds += 1
            runner.replays += 1
            runner.tree = SimpleNamespace(tokens=[10])
            return OnePassResult((0, 2), (7, 8), 10)

        runner.step.side_effect = step
        prompt = [1, 2]
        codec = MsgpackEncoder(), MsgpackDecoder()
        request = ["generate_synthetic_onepass", dict(prompt=prompt, limit=4, graph=True, stop_token_ids=[10])]
        method, options = codec[1].decode(codec[0].encode(request))
        with patch.object(worker, "_session", return_value=nullcontext((runner, prompt))):
            result = getattr(extension, method)(**options)
        self.assertEqual(
            codec[1].decode(codec[0].encode(result)), dict(rank=3, ids=[7, 8, 10], rounds=1, replays=1, synthetic=True)
        )
        runner.start.assert_called_once_with(prompt)
        runner.capture_packed.assert_called_once_with()

    def test_pending_stop_and_capacity(self):
        extension = worker.SyntheticOnePassWorkerExtension()
        runner = Mock(tp_rank=0, rounds=0, replays=0, prefix_len=1)
        runner.start.return_value = 9
        with patch.object(worker, "_session", return_value=nullcontext((runner, [1]))) as session:
            result = extension.generate_synthetic_onepass(prompt=[1], limit=4064, stop_token_ids=[9], graph=True)
            self.assertEqual(result["ids"], [9])
            runner.step.assert_not_called()
            runner.capture_packed.assert_not_called()
            with self.assertRaises(ValueError):
                extension.generate_synthetic_onepass(prompt=[1], limit=4065)
            with self.assertRaises(ValueError):
                extension.generate_synthetic_onepass(prompt=[248320], limit=1)
            session.assert_called_once()
