"""Fused Ascend NPU Triton & CANN kernels for SoloSpec GDN & Full-Attention hot paths.

Production kernels:
1. solospec_tree_conv1d_triton: 1-launch parallel tree depthwise conv1d (W=4) + SiLU
2. solospec_prepare_qkv_triton: 1-launch fused Q/K L2Norm + V dense copy
3. solospec_kv_cache_write: 1-launch CANN native _npu_reshape_and_cache
"""

from threading import Lock

import torch
import torch_npu
from vllm.triton_utils import tl, triton
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton

_props_lock = Lock()
_props_ready = False


def _ensure_triton_device_props():
    """Initialize during warmup after choosing the rank's NPU."""
    global _props_ready
    if not _props_ready:
        with _props_lock:
            if not _props_ready:
                init_device_properties_triton()
                _props_ready = True


def select_lm_head_hidden(hidden_states: torch.Tensor, lm_head_mode: str) -> torch.Tensor:
    if lm_head_mode == "all":
        return hidden_states
    if lm_head_mode == "draft_31" and hidden_states.shape[0] == 32:
        return hidden_states[1:32]
    if lm_head_mode == "onepass_63" and hidden_states.shape[0] == 64:
        return torch.cat([hidden_states[:32], hidden_states[33:64]], dim=0)
    raise ValueError(f"Incompatible LM head mode {lm_head_mode!r} for {hidden_states.shape}")


@triton.jit
def _solospec_tree_conv1d_w4_kernel(
    x_ptr,          # [T, C] bf16
    state_ptr,      # [3, C] bf16
    taps_ptr,       # [T, 4] int32 (0..2 -> state[tap], >=3 -> x[tap - 3])
    weight_ptr,     # [4, C] fp32
    out_ptr,        # [T, C] bf16
    stride_x_t: tl.int64,
    stride_s_t: tl.int64,
    stride_w_t: tl.int64,
    stride_o_t: tl.int64,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    t = tl.program_id(0)
    c_off = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = c_off < C
    c64 = c_off.to(tl.int64)

    tap_base = taps_ptr + t * 4
    i0 = tl.load(tap_base + 0).to(tl.int64)
    i1 = tl.load(tap_base + 1).to(tl.int64)
    i2 = tl.load(tap_base + 2).to(tl.int64)
    i3 = tl.load(tap_base + 3).to(tl.int64)

    w0 = tl.load(weight_ptr + 0 * stride_w_t + c64, mask=mask, other=0.0)
    w1 = tl.load(weight_ptr + 1 * stride_w_t + c64, mask=mask, other=0.0)
    w2 = tl.load(weight_ptr + 2 * stride_w_t + c64, mask=mask, other=0.0)
    w3 = tl.load(weight_ptr + 3 * stride_w_t + c64, mask=mask, other=0.0)

    # Tap 0
    if i0 < 3:
        v0 = tl.load(state_ptr + i0 * stride_s_t + c64, mask=mask, other=0.0).to(tl.float32)
    else:
        v0 = tl.load(x_ptr + (i0 - 3) * stride_x_t + c64, mask=mask, other=0.0).to(tl.float32)

    # Tap 1
    if i1 < 3:
        v1 = tl.load(state_ptr + i1 * stride_s_t + c64, mask=mask, other=0.0).to(tl.float32)
    else:
        v1 = tl.load(x_ptr + (i1 - 3) * stride_x_t + c64, mask=mask, other=0.0).to(tl.float32)

    # Tap 2
    if i2 < 3:
        v2 = tl.load(state_ptr + i2 * stride_s_t + c64, mask=mask, other=0.0).to(tl.float32)
    else:
        v2 = tl.load(x_ptr + (i2 - 3) * stride_x_t + c64, mask=mask, other=0.0).to(tl.float32)

    # Tap 3
    if i3 < 3:
        v3 = tl.load(state_ptr + i3 * stride_s_t + c64, mask=mask, other=0.0).to(tl.float32)
    else:
        v3 = tl.load(x_ptr + (i3 - 3) * stride_x_t + c64, mask=mask, other=0.0).to(tl.float32)

    acc = v0 * w0 + v1 * w1 + v2 * w2 + v3 * w3
    acc = acc * tl.sigmoid(acc)  # SiLU in FP32
    tl.store(out_ptr + t * stride_o_t + c64, acc.to(out_ptr.dtype.element_ty), mask=mask)


def solospec_tree_conv1d_triton(
    mixed_qkv: torch.Tensor,   # [T, C] bf16
    conv_state: torch.Tensor,  # [3, C] bf16
    conv_taps: torch.Tensor,   # [T, 4] int32
    weight: torch.Tensor,      # [4, C] fp32
) -> torch.Tensor:
    T, C = mixed_qkv.shape
    if conv_state.shape != (3, C) or weight.shape != (4, C) or conv_taps.shape != (T, 4):
        raise ValueError("Expected [3,C] history, [4,C] weights and [T,4] taps")
    # The QKVZ split has padded rows. Kernel accepts row stride but requires dense channels.
    if mixed_qkv.stride(-1) != 1:
        mixed_qkv = mixed_qkv.contiguous()
    conv_state = conv_state.contiguous()
    weight = weight.contiguous()
    conv_taps = conv_taps.to(dtype=torch.int32).contiguous()
    out = torch.empty((T, C), dtype=mixed_qkv.dtype, device=mixed_qkv.device)
    BLOCK_C = 512 if C >= 2048 else 256
    grid = (T, triton.cdiv(C, BLOCK_C))
    _solospec_tree_conv1d_w4_kernel[grid](
        mixed_qkv,
        conv_state,
        conv_taps,
        weight,
        out,
        mixed_qkv.stride(0),
        conv_state.stride(0),
        weight.stride(0),
        out.stride(0),
        C=C,
        BLOCK_C=BLOCK_C,
    )
    return out


@triton.jit
def _solospec_prepare_qkv_kernel(
    mixed_ptr,
    q_ptr,
    k_ptr,
    v_ptr,
    eps,
    T,
    NK: tl.constexpr,
    NV: tl.constexpr,
    DK: tl.constexpr,
    DV: tl.constexpr,
    MIX_ROW_STRIDE,
    BLOCK_K: tl.constexpr,
    BLOCK_V: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    pid = tl.program_id(0)
    norm_programs = tl.cdiv(T * NK, BLOCK_M)
    qk_col = tl.arange(0, BLOCK_K)[None, :]
    if pid < 2 * norm_programs:
        which = pid // norm_programs
        qk_row = (pid % norm_programs) * BLOCK_M + tl.arange(0, BLOCK_M)[:, None]
        xmask = qk_row < T * NK
        qk_mask = xmask & (qk_col < DK)
        qk_src = (qk_row // NK) * MIX_ROW_STRIDE + which * (NK * DK) + (qk_row % NK) * DK + qk_col
        xs = tl.load(mixed_ptr + qk_src, qk_mask, other=0.0).to(tl.float32)
        square = tl.broadcast_to(xs * xs, [BLOCK_M, BLOCK_K])
        square_sum = tl.sum(tl.where(xmask, square, 0.0), 1)[:, None]
        rsqrt = tl.rsqrt(square_sum + eps)
        if which == 0:
            tl.store(q_ptr + qk_col + DK * qk_row, (xs * rsqrt).to(q_ptr.dtype.element_ty), qk_mask)
        else:
            tl.store(k_ptr + qk_col + DK * qk_row, (xs * rsqrt).to(k_ptr.dtype.element_ty), qk_mask)
    else:
        v_col = tl.arange(0, BLOCK_V)[None, :]
        v_row = (pid - 2 * norm_programs) * BLOCK_M + tl.arange(0, BLOCK_M)[:, None]
        v_mask = (v_row < T * NV) & (v_col < DV)
        v_src = (v_row // NV) * MIX_ROW_STRIDE + 2 * NK * DK + (v_row % NV) * DV + v_col
        value = tl.load(mixed_ptr + v_src, v_mask, other=0.0)
        tl.store(v_ptr + v_row * DV + v_col, value, v_mask)


def solospec_prepare_qkv_triton(
    mixed_qkv_conv: torch.Tensor,
    nk: int,
    nv: int,
    dk: int,
    dv: int,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    T = mixed_qkv_conv.shape[0]
    if mixed_qkv_conv.shape != (T, 2 * nk * dk + nv * dv):
        raise ValueError("Invalid packed QKV dimensions")
    if mixed_qkv_conv.stride(-1) != 1:
        mixed_qkv_conv = mixed_qkv_conv.contiguous()
    q = torch.empty((T, nk, dk), dtype=mixed_qkv_conv.dtype, device=mixed_qkv_conv.device)
    k = torch.empty((T, nk, dk), dtype=mixed_qkv_conv.dtype, device=mixed_qkv_conv.device)
    v = torch.empty((T, nv, dv), dtype=mixed_qkv_conv.dtype, device=mixed_qkv_conv.device)
    block_m = 16 if T * nk <= 64 else 32
    grid = (2 * triton.cdiv(T * nk, block_m) + triton.cdiv(T * nv, block_m),)
    _solospec_prepare_qkv_kernel[grid](
        mixed_qkv_conv,
        q,
        k,
        v,
        eps,
        T,
        NK=nk,
        NV=nv,
        DK=dk,
        DV=dv,
        MIX_ROW_STRIDE=mixed_qkv_conv.stride(0),
        BLOCK_K=triton.next_power_of_2(dk),
        BLOCK_V=triton.next_power_of_2(dv),
        BLOCK_M=block_m,
    )
    return q, k, v


def solospec_kv_cache_write(
    k_3d: torch.Tensor,        # [T, N_KV, D] bf16
    v_3d: torch.Tensor,        # [T, N_KV, D] bf16
    k_cache: torch.Tensor,     # [num_blocks, block_size, N_KV, D] bf16
    v_cache: torch.Tensor,     # [num_blocks, block_size, N_KV, D] bf16
    slot_indices_i32: torch.Tensor,  # [T] int32
) -> None:
    if not k_cache.is_contiguous() or not v_cache.is_contiguous():
        raise ValueError("Cache writes require contiguous destination storage")
    slot_indices_i32 = slot_indices_i32.to(dtype=torch.int32).contiguous()
    torch_npu._npu_reshape_and_cache(
        key=k_3d.contiguous(),
        value=v_3d.contiguous(),
        key_cache=k_cache,
        value_cache=v_cache,
        slot_indices=slot_indices_i32,
    )
