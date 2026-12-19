# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen3.8 TP4 synthetic One-Pass adapter for measuring packed forward cost.

Track A's column/row ranks approximate the published parameter count. These
weights have no learned drafting ability. Only install while the model is idle.
"""

from typing import Any

import torch
from torch import nn
from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size

from vllm_ascend.solospec.lora import (
    SoloSpecColumnParallelLoRA,
    SoloSpecRowParallelLoRA,
    attach_synthetic_onepass_402m_lora,
)
from vllm_ascend.solospec.lora import restore_onepass_lora as _restore_modules

_DRAFT_START = 33  # V[0:32] and the duplicate pending token at 32 use only base weights.
_PACKED_ROWS = 64
_TP = 4
_LOGICAL_PARAMS = 401_629_184
_LOCAL_PARAMS = 217_389_056

# Local [out, in] shapes. GDN packs Q,K,V,Z and B,A. Full attention packs
# the output gate with Q, then K,V. Row-parallel outputs share the B matrix.
_GDN = (("in_proj_qkvz", 4096, 5120), ("in_proj_ba", 24, 5120), ("out_proj", 5120, 1536))
_FULL = (("qkv_proj", 3584, 5120), ("o_proj", 5120, 1536))


def _validate_backbone(lm: nn.Module) -> None:
    layers = lm.model.layers
    if len(layers) != 64:
        raise ValueError("Expected all 64 Qwen3.8-27B layers on each TP rank")
    for i, layer in enumerate(layers):
        full = (i + 1) % 4 == 0
        expected_type = "full_attention" if full else "linear_attention"
        if layer.layer_type != expected_type:
            raise ValueError(f"Expected {expected_type} at layer {i}")
        parent = layer.self_attn if full else layer.linear_attn
        for name, out_dim, in_dim in _FULL if full else _GDN:
            proj = getattr(parent, name)
            if isinstance(proj, SoloSpecColumnParallelLoRA):
                raise ValueError(f"Layer {i}.{name} already has an adapter")
            base = proj.base if isinstance(proj, SoloSpecRowParallelLoRA) else proj
            if base.weight.shape != (out_dim, in_dim) or base.weight.dtype != torch.bfloat16:
                raise ValueError(f"Expected BF16 TP4 weight [{out_dim}, {in_dim}] for layer {i}.{name}")
            if getattr(base, "custom_op", None) is not None:
                raise ValueError(f"Cannot guarantee local LoRA before custom communication on layer {i}.{name}")


def _guard_packed_input(proj: nn.Module, args: tuple) -> None:
    """Check static metadata only, including during ACLGraph capture."""
    ctrl = proj.ctrl
    if ctrl["mode"] == "off":
        return
    if ctrl["mode"] != "slice" or (ctrl["slice_start"], ctrl["slice_end"]) != (_DRAFT_START, _PACKED_ROWS):
        raise ValueError("Synthetic One-Pass LoRA must update exactly rows [33:64]")
    if not args or args[0].ndim != 2 or args[0].shape[0] != _PACKED_ROWS:
        raise ValueError("Synthetic One-Pass LoRA requires one packed [64, hidden] input")


def attach_synthetic_onepass_lora(lm: nn.Module, lora_ctrl: dict[str, Any], device: torch.device) -> dict[str, Any]:
    """Install deterministic Track A shards. Set mode to 'slice' only for the packed forward.

    The caller owns lora_ctrl, resets mode to 'off' in a finally block and
    retains the returned handle until every graph using these weights is gone.
    """
    rank = get_tensor_model_parallel_rank()
    if get_tensor_model_parallel_world_size() != _TP or not 0 <= rank < _TP:
        raise ValueError("Synthetic Qwen3.8 One-Pass weights require TP4")
    if lora_ctrl.get("mode") != "off":
        raise ValueError("Disable LoRA before installing the One-Pass adapter")
    _validate_backbone(lm)
    handle = attach_synthetic_onepass_402m_lora(lm, lora_ctrl, device)
    try:
        originals = handle["originals"]
        if (
            len(originals) != 176
            or handle["logical_params"] != _LOGICAL_PARAMS
            or handle["local_params"] != _LOCAL_PARAMS
            or handle["physical_params_tp"] != _TP * _LOCAL_PARAMS
        ):
            raise ValueError("Incomplete synthetic One-Pass TP4 adapter")
        for parent, name, _ in originals:
            projection = getattr(parent, name)
            projection.register_forward_pre_hook(_guard_packed_input)
        handle.update(
            projections=len(originals),
            shared_seed=1234,
            shard_seed=5678 + rank,
            synthetic=True,
            previous_slice=(lora_ctrl.get("slice_start"), lora_ctrl.get("slice_end")),
        )
        lora_ctrl.update(slice_start=_DRAFT_START, slice_end=_PACKED_ROWS)
        return handle
    except Exception:
        _restore_modules(handle)
        raise


def restore_onepass_lora(handle: dict[str, Any]) -> None:
    """Restore all original modules (including any Two-Pass wrappers) after graph release."""
    if handle["originals"]:
        parent, name, _ = handle["originals"][0]
        ctrl = getattr(parent, name).ctrl
        ctrl["mode"] = "off"
        for key, value in zip(("slice_start", "slice_end"), handle["previous_slice"], strict=True):
            if value is None:
                ctrl.pop(key, None)
            else:
                ctrl[key] = value
        _restore_modules(handle)


def check_onepass_lora_effect(reference_hidden: torch.Tensor, adapted_hidden: torch.Tensor) -> dict[str, Any]:
    """Synchronizing audit outside capture. Compare equal-shaped LoRA-off/on packed outputs."""
    if (
        reference_hidden.ndim != 2
        or reference_hidden.shape[0] != _PACKED_ROWS
        or reference_hidden.shape[1] == 0
        or adapted_hidden.shape != reference_hidden.shape
        or adapted_hidden.dtype != reference_hidden.dtype
    ):
        raise ValueError("Expected matching [64, hidden] tensors")
    diff = (reference_hidden.float() - adapted_hidden.float()).abs()
    protected = reference_hidden[:_DRAFT_START].contiguous().view(torch.uint8)
    adapted = adapted_hidden[:_DRAFT_START].contiguous().view(torch.uint8)
    exact = torch.equal(protected, adapted)
    delta = torch.stack((diff[:_DRAFT_START].amax(), diff[_DRAFT_START:].amax())).cpu()
    finite = bool(torch.isfinite(delta).all())
    return {
        "protected_diff": float(delta[0]) if finite else None,
        "draft_diff": float(delta[1]) if finite else None,
        "passed": finite and exact and bool(delta[1] > 0),
    }
