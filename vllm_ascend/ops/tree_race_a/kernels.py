# SPDX-License-Identifier: Apache-2.0
# vllm_ascend/ops/tree_race_a/kernels.py

"""
Horse A -- small-M projection and vector kernels for Ascend A5.

Intended workload:
    Router: M x 5120 @ (384 x 5120).T
    C2:     M x 5120 @ (1024 x 5120).T
    M in {8, 9, 11, 13, 16}

Inference only. Projection weights must remain immutable while cached.

Backends:
    "auto"      TileLang when eligible, otherwise Triton or native
    "tilelang"  Strict compensated BF16 Cube + FP32 Vector
    "triton"    Strict FP32 vector Split-K
    "native"    FP32 F.linear, concatenated weights for C2
    "stock"     Original FP32 projection semantics

Capture protocol:
    1. Load final model weights.
    2. Warm every shape/backend combination outside graph capture.
    3. Call race_a_freeze().
    4. Capture and replay.
    5. Retire all graphs before race_a_reset().

No host reads of accelerator tensor contents.
No process-wide changes to allow_hf32.
"""

import logging
import os
import threading
from functools import lru_cache
from typing import Any, Callable, Dict, Optional, Tuple

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
except (ImportError, OSError):
    triton = None
    tl = None


__all__ = [
    "race_a_router_gate",
    "race_a_c2_proj",
    "race_a_fused_residual_cast",
    "race_a_compact_ori_indices",
    "race_a_freeze",
    "race_a_reset",
    "race_a_backend_report",
]

_LOG = logging.getLogger(__name__)

Tensor = torch.Tensor

_K = 5120
_ROUTER_N = 384
_C2_N = 512

_DEFAULT_BACKEND = os.getenv(
    "VLLM_TREE_RACE_A_BACKEND", "auto"
).lower()

_DEFAULT_PARTS = int(os.getenv(
    "VLLM_TREE_RACE_A_PARTS", "3"
))

_DEFAULT_SPLIT_K = int(os.getenv(
    "VLLM_TREE_RACE_A_SPLIT_K", "4"
))

_VECTOR_CORES = int(os.getenv(
    "VLLM_TREE_RACE_A_VECTOR_CORES", "48"
))

_TILE_N = int(os.getenv(
    "VLLM_TREE_RACE_A_TILE_N", "32"
))

_TILE_K = int(os.getenv(
    "VLLM_TREE_RACE_A_TILE_K", "128"
))

if _VECTOR_CORES < 1:
    raise ValueError("VECTOR_CORES must be positive")

if _TILE_N not in (16, 32, 64, 128):
    raise ValueError("TILE_N must be 16, 32, 64 or 128")

if _TILE_K not in (64, 128, 256):
    raise ValueError("TILE_K must be 64, 128 or 256")


# ---------------------------------------------------------------------
# Process-local inference caches
# ---------------------------------------------------------------------

_LOCK = threading.RLock()
_FROZEN = False

# Keep strong references to the model weights while plans are live.
# This also prevents Python object-id reuse from aliasing a cached plan.
_PLANS: Dict[tuple, Tuple[str, Callable, tuple]] = {}
_PACKED: Dict[tuple, Tuple[Tensor, tuple]] = {}
_VECTOR_READY = set()


class _Unavailable(RuntimeError):
    """Requested backend cannot compile this specialization."""


def _weight_key(w: Tensor) -> tuple:
    # Inference tensors may have no version counter.
    # Their immutability is part of the module contract.
    version = None if torch.is_inference(w) else w._version
    return (
        id(w),
        version,
        w.device,
        w.dtype,
        tuple(w.shape),
        tuple(w.stride()),
        w.storage_offset(),
    )


def _check_cold_allowed() -> None:
    if _FROZEN:
        raise RuntimeError(
            "Horse A specialization was not warmed before freeze"
        )

    npu = getattr(torch, "npu", None)
    check = getattr(npu, "is_current_stream_capturing", None)

    if check is not None and check():
        raise RuntimeError(
            "Horse A cold specialization during graph capture"
        )


def race_a_freeze() -> None:
    """Forbid new projection and vector specializations."""
    global _FROZEN
    with _LOCK:
        _FROZEN = True


def race_a_reset() -> None:
    """
    Release caches after all graphs using these weights are retired.

    Required after weight replacement, checkpoint reload, or in-place
    mutation of inference-mode weights.
    """
    global _FROZEN
    with _LOCK:
        _FROZEN = False
        _PLANS.clear()
        _PACKED.clear()
        _VECTOR_READY.clear()
        _compile_tilelang.cache_clear()


def race_a_backend_report() -> Dict[str, int]:
    """Return projection plan counts without accelerator synchronization."""
    result: Dict[str, int] = {}
    with _LOCK:
        for name, _, _ in _PLANS.values():
            result[name] = result.get(name, 0) + 1
    return result


def _backend_name(backend: Optional[str]) -> str:
    name = _DEFAULT_BACKEND if backend is None else backend.lower()
    if name not in ("auto", "tilelang", "triton", "native", "stock"):
        raise ValueError(f"Unknown Horse A backend: {name}")
    return name


def _validate_projection(
    x: Tensor,
    weights: Tuple[Tensor, ...],
    n: int,
    bias: Optional[Tensor],
) -> None:
    if x.ndim != 2 or x.shape[1] != _K or x.shape[0] < 1:
        raise ValueError(f"Expected nonempty [M, {_K}] activation")

    if x.dtype not in (torch.bfloat16, torch.float32):
        raise TypeError("Activation must be BF16 or FP32")

    for w in weights:
        if w.shape != (n, _K):
            raise ValueError(f"Expected weight [{n}, {_K}]")
        if w.dtype != torch.float32:
            raise TypeError("Projection weights must be FP32")
        if w.device != x.device:
            raise ValueError("Activation and weights must share a device")

    if bias is not None:
        if bias.shape != (n,) or bias.dtype != torch.float32:
            raise ValueError(f"Expected FP32 bias [{n}]")
        if bias.device != x.device:
            raise ValueError("Bias must share the activation device")


# ---------------------------------------------------------------------
# Offline weight packing
# ---------------------------------------------------------------------

@torch.no_grad()
def _pack_weight(
    weights: Tuple[Tensor, ...],
    parts: int,
) -> Tensor:
    """
    parts=0: contiguous FP32 [G*N, K]
    parts=2: BF16 [2, G*N, K]
    parts=3: BF16 [3, G*N, K]

    G=1 for router, G=2 for C2.
    """
    key = (parts, tuple(_weight_key(w) for w in weights))

    hit = _PACKED.get(key)
    if hit is not None:
        return hit[0]

    _check_cold_allowed()

    if len(weights) == 1:
        w = weights[0].detach().contiguous()
    else:
        w = torch.cat(
            tuple(t.detach() for t in weights),
            dim=0,
        ).contiguous()

    if parts == 0:
        packed = w
    else:
        if parts not in (2, 3):
            raise ValueError("Compensated packing requires 2 or 3 parts")

        remaining = w
        components = []

        for i in range(parts):
            component = remaining.to(torch.bfloat16)
            components.append(component)
            if i + 1 < parts:
                remaining = remaining - component.float()

        packed = torch.stack(components, dim=0).contiguous()

    _PACKED[key] = (packed, weights)
    return packed


# ---------------------------------------------------------------------
# TileLang CV compensated projection
# ---------------------------------------------------------------------

@lru_cache(maxsize=None)
def _compile_tilelang(
    m: int,
    n: int,
    groups: int,
    parts: int,
    has_bias: bool,
    bn: int,
    bk: int,
    device_index: int,
) -> Callable:
    """
    Compile one static specialization.

    The kernel stores output as [groups*M, N].
    C2 therefore returns two contiguous M x N views.

    Cube products:
        C_hi = X @ W_hi.T
        C_lo = X @ W_lo.T
             + X @ W_tail.T     if parts == 3

    Vector epilogue:
        Y = C_hi + C_lo + optional_bias
    """
    del device_index  # Included in the compilation cache key.

    if not 8 <= m <= 16:
        raise _Unavailable("TileLang path supports M=8..16")

    if n % bn or _K % bk:
        raise _Unavailable("Tile sizes must divide N and K")

    if parts not in (2, 3):
        raise _Unavailable("Expected two or three BF16 components")

    try:
        import tilelang
        import tilelang.language as T
    except (ImportError, OSError) as exc:
        raise _Unavailable("TileLang Ascend is unavailable") from exc

    try:
        keys = tilelang.PassConfigKey

        required = (
            "TL_ASCEND_AUTO_SYNC",
            "TL_ASCEND_AUTO_CV_SYNC",
            "TL_ASCEND_AUTO_CV_COMBINE",
        )

        missing = [k for k in required if not hasattr(keys, k)]

        if missing:
            raise _Unavailable(
                "Missing TileLang Ascend passes: " + ", ".join(missing)
            )

        configs = {getattr(keys, k): True for k in required}

        if hasattr(keys, "TL_ASCEND_MEMORY_PLANNING"):
            configs[keys.TL_ASCEND_MEMORY_PLANNING] = True

        # Match Ascend developer-mode direct L0C -> UB examples.
        if hasattr(keys, "TL_ASCEND_PTO_USE_PIPE_IN_CV_COPY"):
            configs[keys.TL_ASCEND_PTO_USE_PIPE_IN_CV_COPY] = False

        if not hasattr(T, "gemm_v0"):
            raise _Unavailable("TileLang Ascend gemm_v0 is unavailable")

        @tilelang.jit(out_idx=[3], pass_configs=configs)
        def build(
            M,
            N,
            K,
            G,
            P,
            BN,
            BK,
            BIAS,
        ):
            BM = 16
            NT = N // BN
            KT = K // BK

            @T.prim_func
            def main(
                X: T.Tensor((M, K), "bfloat16"),
                W: T.Tensor((P, G * N, K), "bfloat16"),
                Bias: T.Tensor((N,), "float32"),
                Y: T.Tensor((G * M, N), "float32"),
            ):
                with T.Kernel(
                    G * NT,
                    threads=1,
                    is_npu=True,
                ) as cid:
                    group = cid // NT
                    col = (cid % NT) * BN
                    wn = group * N + col

                    x_l1 = T.alloc_shared((BM, BK), "bfloat16")
                    wh_l1 = T.alloc_shared((BN, BK), "bfloat16")
                    wl_l1 = T.alloc_shared((BN, BK), "bfloat16")

                    hi_l0 = T.alloc_fragment((BM, BN), "float32")
                    lo_l0 = T.alloc_fragment((BM, BN), "float32")

                    hi_ub = T.alloc_shared((BM, BN), "float32")
                    lo_ub = T.alloc_shared((BM, BN), "float32")

                    for k in T.serial(KT):
                        # Load BF16 activation directly.
                        # No global FP32 activation materialization.
                        T.copy(
                            X[0:M, k * BK:(k + 1) * BK],
                            x_l1[0:M, 0:BK],
                        )

                        # Duplicate valid rows into unused Cube lanes.
                        # These rows never reach the output.
                        if M < BM:
                            T.copy(
                                X[0:BM - M, k * BK:(k + 1) * BK],
                                x_l1[M:BM, 0:BK],
                            )

                        T.copy(
                            W[0, wn:wn + BN, k * BK:(k + 1) * BK],
                            wh_l1,
                        )
                        T.copy(
                            W[1, wn:wn + BN, k * BK:(k + 1) * BK],
                            wl_l1,
                        )

                        T.gemm_v0(
                            x_l1,
                            wh_l1,
                            hi_l0,
                            transpose_B=True,
                            init=(k == 0),
                        )

                        T.gemm_v0(
                            x_l1,
                            wl_l1,
                            lo_l0,
                            transpose_B=True,
                            init=(k == 0),
                        )

                        if P == 3:
                            T.copy(
                                W[
                                    2,
                                    wn:wn + BN,
                                    k * BK:(k + 1) * BK,
                                ],
                                wl_l1,
                            )
                            T.gemm_v0(
                                x_l1,
                                wl_l1,
                                lo_l0,
                                transpose_B=True,
                                init=False,
                            )

                    # Automatic Cube -> Vector transfer and synchronization.
                    T.copy(hi_l0, hi_ub)
                    T.copy(lo_l0, lo_ub)

                    T.tile.add(hi_ub, hi_ub, lo_ub)

                    if BIAS:
                        bias_ub = T.alloc_shared((BN,), "float32")
                        T.copy(Bias[col:col + BN], bias_ub)

                        for i, j in T.Parallel(BM, BN):
                            hi_ub[i, j] = hi_ub[i, j] + bias_ub[j]

                    T.copy(
                        hi_ub[0:M, 0:BN],
                        Y[group * M:group * M + M, col:col + BN],
                    )

            return main

        return build(m, n, _K, groups, parts, bn, bk, has_bias)

    except _Unavailable:
        raise
    except Exception as exc:
        if isinstance(exc, torch.OutOfMemoryError):
            raise
        raise _Unavailable(
            f"TileLang compilation failed for M={m}, N={n}, "
            f"G={groups}, P={parts}: {exc}"
        ) from exc


# ---------------------------------------------------------------------
# Triton FP32 vector kernels
# ---------------------------------------------------------------------

if triton is not None:

    @triton.jit
    def _projection_partial_kernel(
        X,
        W,
        Bias,
        Partial,
        M: tl.constexpr,
        N: tl.constexpr,
        K: tl.constexpr,
        GROUPS: tl.constexpr,
        SPLIT_K: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        NPROG: tl.constexpr,
    ):
        """
        Vector-only FP32 projection.

        Each task computes BN output columns for one activation row
        and one K partition. No atomic operations.

        Partial layout: [SPLIT_K, GROUPS, M, N].
        """
        pid = tl.program_id(0)

        nt: tl.constexpr = N // BN
        tasks: tl.constexpr = SPLIT_K * GROUPS * M * nt
        partition: tl.constexpr = K // SPLIT_K

        for task in range(pid, tasks, NPROG):
            tile_n = task % nt
            row = (task // nt) % M
            group = (task // (nt * M)) % GROUPS
            split = task // (nt * M * GROUPS)

            ns = tile_n * BN + tl.arange(0, BN)
            ks = tl.arange(0, BK)

            acc = tl.zeros((BN,), dtype=tl.float32)

            for k in range(0, partition, BK):
                kk = split * partition + k + ks

                x = tl.load(
                    X + row * K + kk
                ).to(tl.float32)

                w = tl.load(
                    W
                    + (group * N + ns[:, None]) * K
                    + kk[None, :]
                ).to(tl.float32)

                acc += tl.sum(w * x[None, :], axis=1)

            if SPLIT_K == 1:
                if HAS_BIAS:
                    acc += tl.load(Bias + ns).to(tl.float32)

            out = (
                ((split * GROUPS + group) * M + row) * N
                + ns
            )

            tl.store(Partial + out, acc)


    @triton.jit
    def _projection_reduce_kernel(
        Partial,
        Bias,
        Out,
        TOTAL: tl.constexpr,
        N: tl.constexpr,
        SPLIT_K: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        valid = offs < TOTAL

        acc = tl.zeros((BLOCK,), dtype=tl.float32)

        # Fixed reduction order across partitions.
        for s in tl.static_range(0, SPLIT_K):
            acc += tl.load(
                Partial + s * TOTAL + offs,
                mask=valid,
                other=0.0,
            )

        if HAS_BIAS:
            acc += tl.load(
                Bias + offs % N,
                mask=valid,
                other=0.0,
            )

        tl.store(Out + offs, acc, mask=valid)


    @triton.jit
    def _residual_cast_kernel(
        X,
        Residual,
        Out,
        SIZE: tl.constexpr,
        ROUND_BF16: tl.constexpr,
        BLOCK: tl.constexpr,
        NPROG: tl.constexpr,
    ):
        pid = tl.program_id(0)
        tiles: tl.constexpr = tl.cdiv(SIZE, BLOCK)

        for tile in range(pid, tiles, NPROG):
            offs = tile * BLOCK + tl.arange(0, BLOCK)
            valid = offs < SIZE

            x = tl.load(
                X + offs, mask=valid, other=0.0
            ).to(tl.float32)

            r = tl.load(
                Residual + offs, mask=valid, other=0.0
            ).to(tl.float32)

            value = x + r

            if ROUND_BF16:
                # Preserve (bf16 + bf16).float() rounding semantics.
                value = value.to(tl.bfloat16).to(tl.float32)

            tl.store(Out + offs, value, mask=valid)


    @triton.jit
    def _compact_indices_kernel(
        Indices,
        Keep,
        Out,
        Counts,
        WIDTH: tl.constexpr,
        BLOCK: tl.constexpr,
        PAD: tl.constexpr,
        HAS_KEEP: tl.constexpr,
    ):
        row = tl.program_id(0)
        col = tl.arange(0, BLOCK)

        base = row * WIDTH
        active = col < WIDTH

        value = tl.load(
            Indices + base + col,
            mask=active,
            other=PAD,
        )

        valid = active & (value >= 0)

        if HAS_KEEP:
            keep = tl.load(
                Keep + base + col,
                mask=active,
                other=0,
            )
            valid = valid & (keep != 0)

        flags = valid.to(tl.int32)
        prefix = tl.cumsum(flags, axis=0)
        count = tl.sum(flags, axis=0)

        # Valid entries occupy [0, count).
        # Invalid entries occupy [count, WIDTH).
        # Every destination is written exactly once.
        dst = tl.where(
            valid,
            prefix - 1,
            count + col - prefix,
        )

        result = tl.where(valid, value, PAD)

        tl.store(
            Out + base + dst,
            result,
            mask=active,
        )

        tl.store(Counts + row, count)


def _triton_projection(
    x: Tensor,
    packed: Tensor,
    bias: Optional[Tensor],
    groups: int,
    n: int,
    split_k: int,
) -> Tensor:
    m = x.shape[0]
    total = groups * m * n

    bn = 8
    bk = 128

    if split_k not in (1, 2, 4, 8):
        raise ValueError("split_k must be 1, 2, 4 or 8")

    if _K % (split_k * bk):
        raise ValueError("K partition must be divisible by BK")

    out = torch.empty(
        (groups * m, n),
        device=x.device,
        dtype=torch.float32,
    )

    if split_k == 1:
        partial = out
    else:
        partial = torch.empty(
            (split_k, groups * m, n),
            device=x.device,
            dtype=torch.float32,
        )

    tasks = split_k * groups * m * (n // bn)
    programs = min(_VECTOR_CORES, tasks)

    # Dummy pointer is never dereferenced when HAS_BIAS=False.
    bias_ptr = packed if bias is None else bias

    _projection_partial_kernel[(programs,)](
        x,
        packed,
        bias_ptr,
        partial,
        M=m,
        N=n,
        K=_K,
        GROUPS=groups,
        SPLIT_K=split_k,
        HAS_BIAS=bias is not None,
        BN=bn,
        BK=bk,
        NPROG=programs,
    )

    if split_k > 1:
        block = 256

        _projection_reduce_kernel[(triton.cdiv(total, block),)](
            partial,
            bias_ptr,
            out,
            TOTAL=total,
            N=n,
            SPLIT_K=split_k,
            HAS_BIAS=bias is not None,
            BLOCK=block,
        )

    return out


# ---------------------------------------------------------------------
# Projection dispatch
# ---------------------------------------------------------------------

def _build_projection(
    name: str,
    x: Tensor,
    weights: Tuple[Tensor, ...],
    bias: Optional[Tensor],
    n: int,
    parts: int,
    split_k: int,
) -> Callable:
    groups = len(weights)
    m = x.shape[0]

    if name == "stock":
        # Keep the original FP32 reduction shapes for the oracle.
        if groups == 1:
            w = weights[0]

            def stock_router(a, b):
                with torch.autocast(a.device.type, enabled=False):
                    return F.linear(a.float(), w, b)

            return stock_router

        w0, w1 = weights

        def stock_c2(a, b):
            with torch.autocast(a.device.type, enabled=False):
                af = a.float()
                return F.linear(af, w0), F.linear(af, w1)

        return stock_c2

    if name == "native":
        packed = _pack_weight(weights, 0)

        def native(a, b):
            with torch.autocast(a.device.type, enabled=False):
                y = F.linear(a.float(), packed, b)

            if groups == 1:
                return y

            # Two views of a single GEMM output.
            return y[:, :n], y[:, n:]

        return native

    if x.device.type != "npu":
        raise _Unavailable("Custom kernels require an NPU")

    if not x.is_contiguous():
        raise _Unavailable("Custom kernels require contiguous X")

    if bias is not None and not bias.is_contiguous():
        raise _Unavailable("Custom kernels require contiguous bias")

    if name == "tilelang":
        if x.dtype != torch.bfloat16:
            # Existing FP32 activation must not be silently rounded.
            raise _Unavailable("TileLang path requires BF16 input")

        kernel = _compile_tilelang(
            m,
            n,
            groups,
            parts,
            bias is not None,
            _TILE_N,
            _TILE_K,
            x.device.index if x.device.index is not None else -1,
        )

        packed = _pack_weight(weights, parts)

        # An allocated dummy makes the ABI identical with and without
        # bias. The no-bias specialization does not read its contents.
        dummy = torch.empty(
            (n,),
            device=x.device,
            dtype=torch.float32,
        )

        def tilelang_projection(a, b):
            y = kernel(a, packed, dummy if b is None else b)

            if groups == 1:
                return y

            return y[:m], y[m:]

        return tilelang_projection

    if name == "triton":
        if triton is None:
            raise _Unavailable("Triton is unavailable")

        packed = _pack_weight(weights, 0)

        def triton_projection(a, b):
            y = _triton_projection(
                a,
                packed,
                b,
                groups,
                n,
                split_k,
            )

            if groups == 1:
                return y

            return y[:m], y[m:]

        return triton_projection

    raise ValueError(f"Unsupported backend {name}")


def _project(
    x: Tensor,
    weights: Tuple[Tensor, ...],
    bias: Optional[Tensor],
    n: int,
    backend: Optional[str],
    parts: int,
    split_k: int,
) -> Any:
    _validate_projection(x, weights, n, bias)

    requested = _backend_name(backend)

    if parts not in (2, 3):
        raise ValueError("parts must be 2 or 3")

    if split_k not in (1, 2, 4, 8):
        raise ValueError("split_k must be 1, 2, 4 or 8")

    key = (
        requested,
        x.device,
        x.dtype,
        tuple(x.shape),
        tuple(x.stride()),
        tuple(_weight_key(w) for w in weights),
        bias is not None,
        None if bias is None else tuple(bias.stride()),
        parts,
        split_k,
    )

    hit = _PLANS.get(key)

    if hit is not None:
        return hit[1](x, bias)

    with _LOCK:
        hit = _PLANS.get(key)
        if hit is not None:
            return hit[1](x, bias)

        _check_cold_allowed()

        if requested != "auto":
            candidates = (requested,)
        elif x.device.type != "npu":
            candidates = ("stock",)
        elif x.dtype == torch.bfloat16 and 8 <= x.shape[0] <= 16:
            candidates = ("tilelang", "triton", "native")
        else:
            candidates = ("triton", "native")

        for name in candidates:
            try:
                fn = _build_projection(
                    name,
                    x,
                    weights,
                    bias,
                    n,
                    parts,
                    split_k,
                )
            except _Unavailable as exc:
                if requested != "auto":
                    raise

                _LOG.warning(
                    "Horse A %s unavailable for M=%d N=%d: %s",
                    name,
                    x.shape[0],
                    n,
                    exc,
                )
                continue

            try:
                # First invocation also warms lazily compiled Triton
                # specializations. No accelerator-to-host tensor reads.
                result = fn(x, bias)
            except Exception as exc:
                # Only recover recognized compiler failures.
                # Never swallow OOM or native device execution errors.
                compiler_error = (
                    type(exc).__module__.startswith("triton.compiler")
                    or type(exc).__module__.startswith("tilelang")
                )

                if (
                    requested != "auto"
                    or not compiler_error
                    or isinstance(exc, torch.OutOfMemoryError)
                ):
                    raise

                _LOG.warning(
                    "Horse A %s first compilation failed: %s",
                    name,
                    exc,
                )
                continue

            _PLANS[key] = (name, fn, weights)
            return result

    raise RuntimeError("No usable Horse A projection backend")


# ---------------------------------------------------------------------
# Public projection entry points
# ---------------------------------------------------------------------

@torch.no_grad()
def race_a_router_gate(
    hidden_states_bf16: Tensor,
    weight_fp32: Tensor,
    bias_fp32: Optional[Tensor] = None,
    *,
    backend: Optional[str] = None,
    parts: int = _DEFAULT_PARTS,
    split_k: int = _DEFAULT_SPLIT_K,
) -> Tensor:
    """
    Return FP32 [M, 384] router logits.

    BF16 input is consumed directly by both custom backends.

    FP32 input remains FP32 and is accepted by Triton/native/stock.
    Strict TileLang rejects FP32 input to prevent precision loss.
    """
    return _project(
        hidden_states_bf16,
        (weight_fp32,),
        bias_fp32,
        _ROUTER_N,
        backend,
        parts,
        split_k,
    )


@torch.no_grad()
def race_a_c2_proj(
    hidden_states_bf16: Tensor,
    wkv_fp32: Tensor,
    wgate_fp32: Tensor,
    *,
    backend: Optional[str] = None,
    parts: int = _DEFAULT_PARTS,
    split_k: int = 1,
) -> Tuple[Tensor, Tensor]:
    """
    Return (kv_proj, gate_proj), each FP32 [M, 512].

    TileLang: one combined CV launch.
    Triton split_k=1: one combined vector launch.
    Native: one concatenated F.linear, two strided views.
    Stock: two independent F.linear calls for the oracle.

    Custom backends return contiguous output views.
    """
    return _project(
        hidden_states_bf16,
        (wkv_fp32, wgate_fp32),
        None,
        _C2_N,
        backend,
        parts,
        split_k,
    )


# ---------------------------------------------------------------------
# Vector fusion: residual addition + cast
# ---------------------------------------------------------------------

@torch.no_grad()
def race_a_fused_residual_cast(
    x: Tensor,
    residual: Tensor,
    *,
    out_dtype: torch.dtype = torch.float32,
    preserve_bf16_rounding: bool = True,
) -> Tensor:
    """
    Fuse residual addition and output conversion.

    Default BF16 semantics:
        (x + residual).float()

    With preserve_bf16_rounding=False:
        x.float() + residual.float()

    Supports contiguous stacked residual tensors as well as individual
    tensors. Does not mutate either input.
    """
    if x.shape != residual.shape or x.device != residual.device:
        raise ValueError("Residual tensors must share shape and device")

    supported = (torch.bfloat16, torch.float32)

    if x.dtype not in supported or residual.dtype not in supported:
        raise TypeError("Residual inputs must be BF16 or FP32")

    if out_dtype not in supported:
        raise TypeError("Output must be BF16 or FP32")

    round_bf16 = (
        preserve_bf16_rounding
        and x.dtype == torch.bfloat16
        and residual.dtype == torch.bfloat16
    )

    size = x.numel()

    if (
        size == 0
        or triton is None
        or x.device.type != "npu"
        or not x.is_contiguous()
        or not residual.is_contiguous()
    ):
        if round_bf16:
            return (x + residual).to(out_dtype)
        return (x.float() + residual.float()).to(out_dtype)

    block = 1024
    programs = min(_VECTOR_CORES, triton.cdiv(size, block))

    key = (
        "residual",
        x.device,
        x.dtype,
        residual.dtype,
        out_dtype,
        size,
        round_bf16,
        programs,
    )

    cold = key not in _VECTOR_READY

    if cold:
        _check_cold_allowed()

    out = torch.empty_like(x, dtype=out_dtype)

    _residual_cast_kernel[(programs,)](
        x,
        residual,
        out,
        SIZE=size,
        ROUND_BF16=round_bf16,
        BLOCK=block,
        NPROG=programs,
    )

    if cold:
        _VECTOR_READY.add(key)

    return out


# ---------------------------------------------------------------------
# Vector fusion: stable sparse-index compaction
# ---------------------------------------------------------------------

def _compact_reference(
    indices: Tensor,
    keep: Optional[Tensor],
    pad: int,
) -> Tuple[Tensor, Tensor]:
    width = indices.shape[-1]

    valid = indices >= 0

    if keep is not None:
        valid = valid & (keep != 0)

    prefix = torch.cumsum(valid.to(torch.int64), dim=-1)
    counts = valid.sum(dim=-1, dtype=torch.int32)

    col = torch.arange(
        width,
        device=indices.device,
        dtype=torch.int64,
    )

    dst = torch.where(
        valid,
        prefix - 1,
        counts.unsqueeze(-1).to(torch.int64) + col - prefix,
    )

    values = torch.where(valid, indices, pad)

    out = torch.empty_like(indices)
    out.scatter_(-1, dst, values)

    return out, counts


@torch.no_grad()
def race_a_compact_ori_indices(
    ori_sparse_indices: Tensor,
    keep: Optional[Tensor] = None,
    *,
    pad: int = -1,
) -> Tuple[Tensor, Tensor]:
    """
    Stable, fixed-capacity sparse-index compaction.

    Input:
        indices [..., width], signed int32 or int64.
        keep    optional bool mask of identical shape.

    Output:
        indices [..., width], valid entries first, followed by pad.
        counts  [...], int32 number of valid entries per row.

    All negative input indices are invalid.
    Existing ordering and duplicate valid entries are preserved.

    The caller owns the attention-specific visibility mask.
    This kernel does not infer tree ancestry or sink semantics.
    """
    x = ori_sparse_indices

    if x.ndim < 1 or x.shape[-1] < 1:
        raise ValueError("Expected a nonempty last dimension")

    if x.dtype not in (torch.int32, torch.int64):
        raise TypeError("Sparse indices must be int32 or int64")

    if pad >= 0:
        raise ValueError("Padding sentinel must be negative")

    if pad < torch.iinfo(x.dtype).min:
        raise ValueError("Padding sentinel is outside index dtype range")

    if keep is not None:
        if keep.device != x.device or keep.shape != x.shape:
            raise ValueError("Keep mask must match sparse indices")

        if keep.dtype not in (torch.bool, torch.uint8):
            raise TypeError("Keep mask must be bool or uint8")

    width = x.shape[-1]
    rows = x.numel() // width

    if (
        rows == 0
        or triton is None
        or x.device.type != "npu"
        or not x.is_contiguous()
        or width > 2048
        or (keep is not None and not keep.is_contiguous())
    ):
        return _compact_reference(x, keep, pad)

    block = triton.next_power_of_2(width)

    key = (
        "compact",
        x.device,
        x.dtype,
        rows,
        width,
        pad,
        None if keep is None else keep.dtype,
    )

    cold = key not in _VECTOR_READY

    if cold:
        _check_cold_allowed()

    out = torch.empty_like(x)

    counts = torch.empty(
        x.shape[:-1],
        device=x.device,
        dtype=torch.int32,
    )

    keep_ptr = x if keep is None else keep

    _compact_indices_kernel[(rows,)](
        x,
        keep_ptr,
        out,
        counts,
        WIDTH=width,
        BLOCK=block,
        PAD=pad,
        HAS_KEEP=keep is not None,
    )

    if cold:
        _VECTOR_READY.add(key)

    return out, counts
