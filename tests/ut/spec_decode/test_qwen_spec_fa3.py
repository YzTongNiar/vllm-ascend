# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU checks for the opt-in Qwen3.8 target and draft FA3 routes."""

from contextlib import ExitStack
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch

import torch
from vllm.compilation import backends
from vllm.v1.attention.backend import AttentionType

from vllm_ascend import platform
from vllm_ascend.device import device_config
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile

FA3 = "vllm_ascend.attention.flash_attention_v3.AscendFlashAttentionBackend"
FIA = "vllm_ascend.attention.attention_v1.AscendAttentionBackend"


class TestQwenSpecFA3(TestCase):
    def setUp(self):
        model = NS(
            hf_config=NS(architectures=["Qwen3_5ForConditionalGeneration"]),
            hf_text_config=NS(model_type="qwen3_5_text", num_attention_heads=24, num_key_value_heads=4),
            dtype=torch.bfloat16,
        )
        self.spec = NS(
            method="dspark",
            draft_model_config=NS(architectures=["Qwen3DSparkModel"]),
            target_model_config=model,
            num_speculative_tokens=7,
        )
        self.config = NS(
            additional_config={"qwen_spec_fa3": True},
            speculative_config=self.spec,
            model_config=model,
            parallel_config=NS(
                tensor_parallel_size=4,
                pipeline_parallel_size=1,
                prefill_context_parallel_size=1,
                decode_context_parallel_size=1,
            ),
            cache_config=NS(cache_dtype="auto"),
            quant_config=None,
        )
        self.selector = NS(
            use_mla=False,
            use_sparse=False,
            use_pcp=False,
            attn_type=AttentionType.DECODER,
            dtype=torch.bfloat16,
            kv_cache_dtype="auto",
        )
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch("vllm.config.get_current_vllm_config_or_none", return_value=self.config))
        stack.enter_context(patch.object(device_config, "get_ascend_device_type", return_value=AscendDeviceType.A3))
        profile = get_hardware_profile(AscendDeviceType.A3)
        stack.enter_context(patch.object(platform, "get_current_hardware_profile", return_value=profile))
        stack.enter_context(patch.object(platform, "_validate_fa3_backend", return_value=False))
        modules = {"flash_attn_npu_3": object()}
        stack.enter_context(patch.object(platform, "util", NS(find_spec=modules.get)))

    def select(self, tag, head_size):
        self.selector.head_size = head_size
        with patch.object(backends, "model_tag", tag):
            return platform.NPUPlatform._select_attn_backend_cls(self.selector)

    def test_opt_in_and_existing_defaults(self):
        # MRV2 keeps the target model_config while loading either draft.
        for method, arch, default in (("dspark", "Qwen3DSparkModel", FIA), ("dflash", "DFlash2DraftModel", FA3)):
            self.spec.method = method
            self.spec.draft_model_config.architectures = [arch]
            for tag, dim in (("backbone", 256), (f"{method}_head", 128)):
                with self.subTest(tag=tag, method=method):
                    self.config.additional_config = {"qwen_spec_fa3": True}
                    self.assertEqual(self.select(tag, dim), FA3)
                    self.config.additional_config = {}
                    self.assertEqual(self.select(tag, dim), default)
                    self.config.additional_config = {"qwen_spec_fa3": False}
                    self.assertEqual(self.select(tag, dim), default)
                    self.config.additional_config = {"qwen_spec_fa3": "false"}
                    self.assertEqual(self.select(tag, dim), default)

    def test_mismatched_layer_or_draft_is_rejected(self):
        for tag, dim in (("backbone", 128), ("dspark_head", 256), ("dflash_head", 128)):
            with self.subTest(tag=tag, dim=dim), self.assertRaisesRegex(ValueError, "qwen_spec_fa3"):
                self.select(tag, dim)
        self.spec.method = "dflash"
        with self.assertRaisesRegex(ValueError, "qwen_spec_fa3"):
            self.select("dflash_head", 128)

    def test_invalid_opt_in_never_falls_back(self):
        for obj, field, value in (
            (self.config, "speculative_config", None),
            (self.spec, "draft_model_config", None),
            (self.spec, "num_speculative_tokens", 15),
            (self.config.model_config.hf_text_config, "num_attention_heads", 16),
            (self.config.model_config.hf_text_config, "num_key_value_heads", 8),
            (self.config.model_config.hf_config, "architectures", ["Qwen3_5MoeForConditionalGeneration"]),
            (self.config.parallel_config, "tensor_parallel_size", 2),
            (self.config.parallel_config, "decode_context_parallel_size", 2),
            (self.config.cache_config, "cache_dtype", "float16"),
            (self.selector, "dtype", torch.float16),
            (self.selector, "use_pcp", True),
            (self.selector, "use_sparse", True),
        ):
            with (
                self.subTest(field=field),
                patch.object(obj, field, value),
                self.assertRaisesRegex(ValueError, "qwen_spec_fa3"),
            ):
                self.select("backbone", 256)

    def test_missing_fa3_or_wrong_device_rejects_draft(self):
        with (
            patch.object(device_config, "get_ascend_device_type", return_value=AscendDeviceType.A2),
            self.assertRaisesRegex(ValueError, "qwen_spec_fa3"),
        ):
            self.select("dspark_head", 128)
        with (
            patch.object(platform.util, "find_spec", return_value=None),
            self.assertRaisesRegex(ValueError, "qwen_spec_fa3"),
        ):
            self.select("dspark_head", 128)
