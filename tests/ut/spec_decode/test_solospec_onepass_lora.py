# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from vllm_ascend.solospec import lora
from vllm_ascend.worker.v2.spec_decode.solospec import onepass_lora as op


class _Projection(nn.Module):
    def __init__(self, out_dim, in_dim):
        super().__init__()
        self.weight = torch.empty((out_dim, in_dim), dtype=torch.bfloat16, device="meta")
        self.reduce_results = False

    def forward(self, x):
        return x.new_zeros((len(x), self.weight.shape[0])), None


def _model():
    layers = []
    for i in range(64):
        if i % 4 == 3:
            attn = SimpleNamespace(qkv_proj=_Projection(3584, 5120), o_proj=_Projection(5120, 1536))
            layers.append(SimpleNamespace(layer_type="full_attention", self_attn=attn))
        else:
            gdn = SimpleNamespace(
                in_proj_qkvz=_Projection(4096, 5120),
                in_proj_ba=_Projection(24, 5120),
                out_proj=_Projection(5120, 1536),
            )
            layers.append(SimpleNamespace(layer_type="linear_attention", linear_attn=gdn))
    return SimpleNamespace(model=SimpleNamespace(layers=layers))


def _install(model, ctrl, rank):
    # Only materialize layer zero. The other 63 layers still exercise allocation
    # shapes and parameter accounting without allocating a full 415 MiB adapter.
    randn = torch.randn
    calls = 0

    def first_layer(shape, **kwargs):
        nonlocal calls
        calls += 1
        if calls <= 6:
            return randn(shape, **kwargs)
        return torch.empty(shape, dtype=kwargs["dtype"], device="meta")

    with (
        patch.object(op, "get_tensor_model_parallel_world_size", return_value=4),
        patch.object(op, "get_tensor_model_parallel_rank", return_value=rank),
        patch.object(lora, "get_tensor_model_parallel_world_size", return_value=4),
        patch.object(lora, "get_tensor_model_parallel_rank", return_value=rank),
        patch.object(torch, "randn", side_effect=first_layer),
    ):
        return op.attach_synthetic_onepass_lora(model, ctrl, torch.device("cpu"))


class TestOnePassLoRA(unittest.TestCase):
    def test_tp_replication_and_repeatability(self):
        shards = []
        for rank in (0, 3, 0):
            model = _model()
            handle = _install(model, {"mode": "off"}, rank)
            self.assertEqual(handle["projections"], 176)
            self.assertEqual(handle["logical_params"], 401_629_184)
            local = sum(
                getattr(parent, name).lora_a.numel() + getattr(parent, name).lora_b.numel()
                for parent, name, _ in handle["originals"]
            )
            self.assertEqual(local, 217_389_056)
            self.assertEqual(handle["physical_params_tp"], 4 * local)
            gdn = model.model.layers[0].linear_attn
            col, row = gdn.in_proj_ba, gdn.out_proj
            shards.append((col.lora_a, row.lora_b, col.lora_b, row.lora_a))
            op.restore_onepass_lora(handle)
        for i, (first, other, repeat) in enumerate(zip(*shards, strict=True)):
            self.assertTrue(torch.equal(first, repeat))
            self.assertEqual(torch.equal(first, other), i < 2)

    def test_protected_rows_and_restore(self):
        model = _model()
        gdn = model.model.layers[0].linear_attn
        ctrl = {"mode": "off", "slice_start": 0, "slice_end": 0}
        real = lora.SoloSpecRowParallelLoRA(gdn.out_proj, torch.zeros(1, 1536), torch.zeros(5120, 1), 1.0, ctrl)
        gdn.out_proj = real
        handle = _install(model, ctrl, 1)
        try:
            for proj in (gdn.in_proj_ba, gdn.out_proj):
                x = torch.ones((64, proj.lora_a.shape[1]), dtype=torch.bfloat16)
                ctrl["mode"] = "off"
                baseline, _ = proj(x)
                ctrl["mode"] = "slice"
                out, _ = proj(x)
                self.assertTrue(torch.equal(out[:33], baseline[:33]))
                self.assertTrue((out[33:] != baseline[33:]).any(dim=1).all())
                self.assertTrue(op.check_onepass_lora_effect(baseline, out)["passed"])
                with self.assertRaisesRegex(ValueError, "one packed"):
                    proj(x[:32])
                ctrl["mode"] = "all"
                with self.assertRaisesRegex(ValueError, "33:64"):
                    proj(x)
        finally:
            op.restore_onepass_lora(handle)
        self.assertIs(gdn.out_proj, real)
        self.assertEqual(ctrl, {"mode": "off", "slice_start": 0, "slice_end": 0})

    def test_bad_last_projection_leaves_model_untouched(self):
        model = _model()
        first = model.model.layers[0].linear_attn.in_proj_qkvz
        model.model.layers[-1].self_attn.o_proj = _Projection(5120, 6144)
        with self.assertRaisesRegex(ValueError, "63.o_proj"):
            _install(model, {"mode": "off"}, 0)
        self.assertIs(model.model.layers[0].linear_attn.in_proj_qkvz, first)

    def test_effect_rejects_noop_corruption_and_nonfinite_deltas(self):
        baseline = torch.zeros((64, 4))
        for pos, value in ((33, 0.0), (32, -0.0), (0, 1.0), (63, float("nan"))):
            with self.subTest(pos=pos):
                out = baseline.clone()
                out[33] = 1
                out[pos] = value
                self.assertFalse(op.check_onepass_lora_effect(baseline, out)["passed"])
