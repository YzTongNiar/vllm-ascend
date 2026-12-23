# SPDX-License-Identifier: Apache-2.0
"""Horse B: scoped native Ascend Cube HF32 projections."""

from __future__ import annotations

import os
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F
import torch_npu  # noqa: F401
from torch import Tensor

__all__ = [
    "race_b_router_gate",
    "race_b_c2_proj",
    "race_b_dspark_linear",
    "race_b_prepare_linear",
    "race_b_prepare_c2",
    "race_b_refresh_weights",
    "race_b_clear_cache",
]

_HIDDEN = 5120
_ROUTER_OUT = 384
_C2_OUT = 512
_DSPARK_OUT = 128

_LAYOUT = os.environ.get("VLLM_ASCEND_A5_B_LAYOUT", "nk").strip().lower()
if _LAYOUT not in ("nk", "kn"):
    raise ValueError("VLLM_ASCEND_A5_B_LAYOUT must be 'nk' or 'kn'")

_LOCK = threading.RLock()


@dataclass
class _PackedWeight:
    w0: Tensor
    w1: Optional[Tensor]
    version0: Optional[int]
    version1: Optional[int]
    packed: Tensor


_CACHE: dict[tuple, _PackedWeight] = {}


def _version(w: Optional[Tensor]) -> Optional[int]:
    if w is None or torch.is_inference(w):
        return None
    return w._version


def _key(w0: Tensor, w1: Optional[Tensor]) -> tuple:
    return (
        w0.device,
        w0.data_ptr(),
        tuple(w0.shape),
        tuple(w0.stride()),
        None if w1 is None else w1.data_ptr(),
        None if w1 is None else tuple(w1.shape),
        None if w1 is None else tuple(w1.stride()),
        _LAYOUT,
    )


def _capturing() -> bool:
    return torch.npu.is_current_stream_capturing()


@contextmanager
def _scoped_hf32():
    with _LOCK:
        mm = torch.npu.matmul
        old_hf32 = mm.allow_hf32
        old_cube = getattr(mm, "cube_math_type", None)
        requested_cube = (
            torch.npu.CubeMathType.USE_HF32
            if old_cube is not None and hasattr(torch.npu, "CubeMathType")
            else None
        )
        change_hf32 = not old_hf32
        change_cube = old_cube is not None and requested_cube is not None and old_cube != requested_cube
        try:
            if change_hf32:
                mm.allow_hf32 = True
            if change_cube:
                mm.cube_math_type = requested_cube
            yield
        finally:
            try:
                if change_cube:
                    mm.cube_math_type = old_cube
            finally:
                if change_hf32:
                    mm.allow_hf32 = old_hf32


def _validate_weight(w: Tensor) -> None:
    if w.device.type != "npu" or w.dtype != torch.float32 or w.ndim != 2 or w.shape[1] != _HIDDEN:
        raise ValueError(f"Expected NPU FP32 [N, {_HIDDEN}], got {w.device}, {w.dtype}, {tuple(w.shape)}")


@torch.no_grad()
def _make_packed(w0: Tensor, w1: Optional[Tensor]) -> Tensor:
    weight = w0.detach() if w1 is None else torch.cat((w0.detach(), w1.detach()), dim=0)
    return weight.t().contiguous() if _LAYOUT == "kn" else weight.contiguous()


@torch.no_grad()
def _refresh_entry(entry: _PackedWeight) -> None:
    if _capturing():
        raise RuntimeError("Horse B weight refresh during ACLGraph capture")
    w0, w1 = entry.w0, entry.w1
    if w1 is None:
        source = w0.detach().t() if _LAYOUT == "kn" else w0.detach()
        if entry.packed.data_ptr() != source.data_ptr():
            entry.packed.copy_(source)
    else:
        n = w0.shape[0]
        if _LAYOUT == "kn":
            entry.packed[:, :n].copy_(w0.t())
            entry.packed[:, n:].copy_(w1.t())
        else:
            entry.packed[:n].copy_(w0)
            entry.packed[n:].copy_(w1)
    entry.version0 = _version(w0)
    entry.version1 = _version(w1)


def _packed_weight(w0: Tensor, w1: Optional[Tensor] = None) -> Tensor:
    key = _key(w0, w1)
    version0, version1 = _version(w0), _version(w1)
    with _LOCK:
        entry = _CACHE.get(key)
        if entry is None:
            if _capturing():
                raise RuntimeError("Horse B weight cache miss during ACLGraph capture")
            entry = _PackedWeight(w0=w0, w1=w1, version0=version0, version1=version1, packed=_make_packed(w0, w1))
            _CACHE[key] = entry
        elif entry.version0 != version0 or entry.version1 != version1:
            _refresh_entry(entry)
        return entry.packed


@torch.no_grad()
def race_b_prepare_linear(weight: Tensor) -> None:
    _validate_weight(weight)
    _packed_weight(weight)


@torch.no_grad()
def race_b_prepare_c2(wkv_weight: Tensor, wgate_weight: Tensor) -> None:
    _validate_weight(wkv_weight)
    _validate_weight(wgate_weight)
    _packed_weight(wkv_weight, wgate_weight)


@torch.no_grad()
def race_b_refresh_weights() -> None:
    with _LOCK:
        if _capturing():
            raise RuntimeError("Cannot refresh during capture")
        for entry in _CACHE.values():
            _refresh_entry(entry)
        torch.npu.synchronize()


def race_b_clear_cache() -> None:
    with _LOCK:
        if _capturing():
            raise RuntimeError("Cannot clear during capture")
        torch.npu.synchronize()
        _CACHE.clear()


def _hf32_projection(x: Tensor, w0: Tensor, w1: Optional[Tensor]) -> Tensor:
    if w1 is None and _LAYOUT == "nk" and w0.is_contiguous():
        with _scoped_hf32():
            return F.linear(x, w0)
    packed = _packed_weight(w0, w1)
    with _scoped_hf32():
        return torch.mm(x, packed) if _LAYOUT == "kn" else F.linear(x, packed)


@torch.library.custom_op("tree_race_b::hf32_projection", mutates_args=())
def _hf32_projection_op(x: Tensor, w0: Tensor, w1: Optional[Tensor]) -> Tensor:
    return _hf32_projection(x, w0, w1)


@_hf32_projection_op.register_fake
def _hf32_projection_fake(x: Tensor, w0: Tensor, w1: Optional[Tensor]) -> Tensor:
    n = w0.shape[0] + (0 if w1 is None else w1.shape[0])
    return x.new_empty((x.shape[0], n), dtype=torch.float32)


def _eligible(x: Tensor, weight: Tensor, n: int | tuple[int, ...]) -> bool:
    valid_n = (weight.shape[0] in n) if isinstance(n, tuple) else (weight.shape[0] == n)
    return (
        x.device.type == "npu"
        and x.device == weight.device
        and x.dtype == torch.float32
        and weight.dtype == torch.float32
        and x.ndim == 2
        and weight.ndim == 2
        and x.shape[1] == _HIDDEN
        and valid_n
        and weight.shape[1] == _HIDDEN
        and not torch.is_grad_enabled()
        and not torch.is_autocast_enabled("npu")
    )


def race_b_router_gate(router_input: Tensor, weight: Tensor, bias: Optional[Tensor] = None) -> Tensor:
    if bias is not None or not _eligible(router_input, weight, (_ROUTER_OUT, _DSPARK_OUT)):
        return F.linear(router_input, weight, bias)
    return _hf32_projection_op(router_input, weight, None)


def race_b_c2_proj(x: Tensor, wkv_weight: Tensor, wgate_weight: Tensor) -> tuple[Tensor, Tensor]:
    if not (_eligible(x, wkv_weight, _C2_OUT) and _eligible(x, wgate_weight, _C2_OUT)):
        return F.linear(x, wkv_weight), F.linear(x, wgate_weight)
    if _capturing() and _key(wkv_weight, wgate_weight) not in _CACHE:
        return _hf32_projection_op(x, wkv_weight, None), _hf32_projection_op(x, wgate_weight, None)
    fused = _hf32_projection_op(x, wkv_weight, wgate_weight)
    kv, gate = fused.chunk(2, dim=-1)
    return kv.contiguous(), gate.contiguous()


def race_b_dspark_linear(x: Tensor, weight: Tensor, bias: Optional[Tensor] = None) -> Tensor:
    if bias is not None or not _eligible(x, weight, _DSPARK_OUT):
        return F.linear(x, weight, bias)
    return _hf32_projection_op(x, weight, None)


# Aliases for Perf-QA oracle harness
gate = race_b_router_gate
c2 = race_b_c2_proj
dspark = race_b_dspark_linear
