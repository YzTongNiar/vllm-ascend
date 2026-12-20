# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Target FA3 routing and MRV2 physical-page contracts, without NPU initialization."""

import sys
from importlib import util
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch
from vllm.compilation import backends
from vllm.config import CUDAGraphMode
from vllm.v1.attention.backend import AttentionType

from vllm_ascend import platform
from vllm_ascend.device import device_config
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.solospec.routing import ONEPASS_WORKER_EXTENSION

FA3 = "vllm_ascend.attention.flash_attention_v3.AscendFlashAttentionBackend"
FIA = "vllm_ascend.attention.attention_v1.AscendAttentionBackend"


@pytest.fixture
def target(monkeypatch):
    selector = NS(
        use_mla=False,
        use_sparse=False,
        use_pcp=False,
        attn_type=AttentionType.DECODER,
        head_size=256,
        dtype=torch.bfloat16,
        kv_cache_dtype="auto",
    )
    model = NS(
        hf_config=NS(architectures=["Qwen3_5ForConditionalGeneration"]),
        hf_text_config=NS(num_attention_heads=24, num_key_value_heads=4),
        dtype=torch.bfloat16,
    )
    config = NS(
        model_config=model,
        speculative_config=NS(
            method=None,
            custom_method="solospec",
            draft_model_config=model,
            target_model_config=model,
            num_speculative_tokens=15,
            speculator_options={"use_fa3_target": True},
        ),
        parallel_config=NS(
            tensor_parallel_size=4,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
        ),
        cache_config=NS(cache_dtype="auto", block_size=896),
        compilation_config=NS(cudagraph_capture_sizes=[16, 32], cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY),
        scheduler_config=NS(max_num_seqs=2),
        quant_config=None,
    )
    ops = NS(flash_attn_with_kvcache=Mock(), get_scheduler_metadata=Mock())
    monkeypatch.setattr("vllm.config.get_current_vllm_config_or_none", lambda: config)
    monkeypatch.setattr(backends, "model_tag", "backbone")
    monkeypatch.setattr(device_config, "get_ascend_device_type", lambda: AscendDeviceType.A3)
    monkeypatch.setattr(platform, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A3))
    monkeypatch.setattr(platform, "_validate_fa3_backend", lambda *_: False)
    monkeypatch.setattr(platform, "util", NS(find_spec=lambda _: object()))
    monkeypatch.setattr(platform, "import_module", lambda _: ops)
    return NS(
        config=config,
        selector=selector,
        ops=ops,
        select=lambda: platform.NPUPlatform._select_attn_backend_cls(selector),
    )


@pytest.mark.parametrize("draft", [False, True])
@pytest.mark.parametrize("num_spec", [7, 15])
def test_independent_fa3_routes(target, monkeypatch, draft, num_spec):
    target.config.speculative_config.num_speculative_tokens = num_spec
    opts = target.config.speculative_config.speculator_options
    opts["use_fa3"] = draft
    assert target.select() == FA3
    monkeypatch.setattr(backends, "model_tag", "dflash_head")
    assert target.select() == FIA
    monkeypatch.setattr(backends, "model_tag", "backbone")
    del opts["use_fa3_target"]
    assert target.select() == FIA


@pytest.mark.parametrize("num_spec", [6, 8, 14, 16, "7", 7.0])
def test_unsupported_solospec_width(target, num_spec):
    target.config.speculative_config.num_speculative_tokens = num_spec
    with pytest.raises(ValueError, match="K15 and Two-Pass K7"):
        target.select()


def test_only_explicit_onepass_ar_backbone_uses_fa3(target, monkeypatch):
    config = target.config
    spec = config.speculative_config
    config.speculative_config = None
    assert target.select() == FIA
    config.parallel_config.worker_extension_cls = ONEPASS_WORKER_EXTENSION + "Other"
    assert target.select() == FIA
    config.parallel_config.worker_extension_cls = ONEPASS_WORKER_EXTENSION
    assert target.select() == FA3
    monkeypatch.setattr(backends, "model_tag", "dflash_head")
    assert target.select() == FIA
    monkeypatch.setattr(backends, "model_tag", "backbone")
    config.speculative_config = spec
    spec.num_speculative_tokens = 7
    with pytest.raises(ValueError, match="K15"):
        target.select()
    spec.speculator_options = {}
    assert target.select() == FIA


@pytest.mark.parametrize(
    "section,field,value",
    [
        ("model_config", "dtype", torch.float16),
        ("parallel_config", "tensor_parallel_size", 2),
        ("parallel_config", "pipeline_parallel_size", 2),
        ("cache_config", "cache_dtype", "float16"),
        ("selector", "head_size", 128),
        ("selector", "dtype", torch.float16),
        ("selector", "use_pcp", True),
        ("selector", "use_sparse", True),
        ("selector", "use_adaptive_verification", True),
    ],
)
@pytest.mark.parametrize("ar_control", [False, True])
def test_unsupported_target_raises(target, section, field, value, ar_control):
    if ar_control:
        target.config.speculative_config = None
        target.config.parallel_config.worker_extension_cls = ONEPASS_WORKER_EXTENSION
    setattr(target.selector if section == "selector" else getattr(target.config, section), field, value)
    with pytest.raises(ValueError, match="use_fa3_target"):
        target.select()


def test_other_architecture_and_device(target, monkeypatch):
    target.config.model_config.hf_config.architectures = ["Qwen3_5MoeForConditionalGeneration"]
    with pytest.raises(ValueError, match="Qwen3_5ForConditionalGeneration"):
        target.select()
    monkeypatch.setattr(device_config, "get_ascend_device_type", lambda: AscendDeviceType.A2)
    with pytest.raises(ValueError, match="A3"):
        target.select()


def test_no_implicit_fallback_when_fa3_is_missing(target, monkeypatch):
    target.ops.get_scheduler_metadata = None
    with pytest.raises(RuntimeError, match="get_scheduler_metadata"):
        target.select()
    monkeypatch.setattr(platform, "import_module", Mock(side_effect=ImportError("missing DSO")))
    with pytest.raises(RuntimeError, match="flash_attn_npu_3"):
        target.select()


@pytest.mark.parametrize("num_spec", [None, 7, 15])
def test_target_physical_pages_and_layout(target, monkeypatch, num_spec):
    # Load the real builder with stub operator entrypoints even on CPU workers.
    monkeypatch.setitem(sys.modules, "flash_attn_npu_3", target.ops)
    spec = util.find_spec("vllm_ascend.attention.flash_attention_v3")
    module = util.module_from_spec(spec)
    spec.loader.exec_module(module)
    config = target.config
    if num_spec is None:
        config.speculative_config = None
        config.parallel_config.worker_extension_cls = ONEPASS_WORKER_EXTENSION
    else:
        config.speculative_config.num_speculative_tokens = num_spec
    cache = config.cache_config
    cache.kv_cache_layout = "LBNHC"
    cache.get_resolved_kv_cache_layout = lambda: NS(name=cache.kv_cache_layout)
    builder = module.AscendFlashAttentionMetadataBuilder
    for manager_size in (896, 128):
        obj = builder(NS(block_size=manager_size), [], config, torch.device("cpu"))
        assert obj.block_size == 128
        assert obj.capture_query_len == 1 + (num_spec or 0)
    # Warmup must register the same physical size that the builder uses,
    # even before the worker resolves its cache layout.
    scheduler = Mock()
    monkeypatch.setattr(module, "_initialize_fa3_scheduler", scheduler)
    monkeypatch.setattr(
        module, "torch", NS(npu=NS(is_available=lambda: True, current_device=lambda: 0), device=lambda *_: "cpu")
    )
    module.AscendFlashAttentionImpl(6, 256, 256**-0.5, num_kv_heads=1)
    assert scheduler.call_args.args[2] == 128
    cache.kv_cache_layout = "LBHNC"
    with pytest.raises(ValueError, match="BBND"):
        builder(NS(block_size=896), [], config, torch.device("cpu"))
    if num_spec is None:
        config.parallel_config.worker_extension_cls = ""
        assert builder(NS(block_size=896), [], config, torch.device("cpu")).block_size == 896
        module.AscendFlashAttentionImpl(6, 256, 256**-0.5, num_kv_heads=1)
        assert scheduler.call_args.args[2] == 896
