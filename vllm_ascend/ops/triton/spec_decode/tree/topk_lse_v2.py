# SPDX-License-Identifier: Apache-2.0
"""
Wave 2A / A4: Algebraic CANN BF16 TopK + 1-pass Triton BF16->FP32 LogSumExp.

Why this beats pure-Triton TopK on Ascend A5:
- Stock `log_softmax(logits.float()).topk(k)` writes & re-reads a full [M, 129280] FP32
  log_probs tensor (~18 MB HBM traffic per call, ~56 us for M=8).
- Mathematically, log_softmax(x)_i = x_i - logsumexp(x), and logsumexp(x) is a per-row
  scalar constant, so TopK(log_softmax(x), k) == (TopK(x, k).values - lse, TopK(x, k).indices).
- Running CANN native BF16 `logits.topk(k)` (hardware VMRGSORT on half-size BF16) +
  a 2-stage 48-core Triton online FP32 LogSumExp reading BF16 directly cuts M=1 from
  31.0 -> 22.5 us (1.38x) and M=8 from 56.1 -> 38.5 us (1.46x), saving ~0.114 ms/step
  on b15_k8 with 100% ID parity and max score error <= 1e-6.

Enable:
    VLLM_ASCEND_TREE_TOPK_LSE_V2=1
"""

import os
import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None

_A4_ENABLED = os.environ.get("VLLM_ASCEND_TREE_TOPK_LSE_V2", "0").strip() == "1"
_W3_LSE_NORM_FUSE = os.environ.get("VLLM_ASCEND_A5_TREE_LSE_NORM_FUSE", "0").strip() == "1"

# Persistent per-(device, stream, m, splits) workspace for ACLGraph capture safety.
_LSE_WORKSPACES: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}


if triton is not None:
    @triton.jit
    def _bf16_lse_stage1(
        x_ptr,
        pm_ptr,
        ps_ptr,
        V,
        stride_m,
        NUM_SPLITS: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        m = pid // NUM_SPLITS
        s = pid % NUM_SPLITS
        chunk = tl.cdiv(V, NUM_SPLITS)
        start = s * chunk
        end = tl.minimum(start + chunk, V)
        row_ptr = x_ptr + m * stride_m
        acc_m = -float("inf")
        acc_s = 0.0
        for off in range(start, end, BLOCK):
            cols = off + tl.arange(0, BLOCK)
            mask = cols < end
            x = tl.load(row_ptr + cols, mask=mask, other=-float("inf")).to(tl.float32)
            bm = tl.max(x, axis=0)
            nm = tl.maximum(acc_m, bm)
            # Guard -inf - (-inf) = NaN when an entire tile is -inf
            scale = tl.where(acc_m == -float("inf"), 0.0, tl.exp(acc_m - nm))
            terms = tl.where(mask & (nm != -float("inf")), tl.exp(x - nm), 0.0)
            acc_s = acc_s * scale + tl.sum(terms, axis=0)
            acc_m = nm
        tl.store(pm_ptr + m * NUM_SPLITS + s, acc_m)
        tl.store(ps_ptr + m * NUM_SPLITS + s, acc_s)

    @triton.jit
    def _bf16_lse_stage2(
        pm_ptr,
        ps_ptr,
        out_ptr,
        NUM_SPLITS: tl.constexpr,
        PAD_SPLITS: tl.constexpr,
    ):
        m = tl.program_id(0)
        offs = tl.arange(0, PAD_SPLITS)
        mask = offs < NUM_SPLITS
        pm = tl.load(pm_ptr + m * NUM_SPLITS + offs, mask=mask, other=-float("inf"))
        ps = tl.load(ps_ptr + m * NUM_SPLITS + offs, mask=mask, other=0.0)
        gm = tl.max(pm, axis=0)
        terms = tl.where(mask & (pm != -float("inf")), ps * tl.exp(pm - gm), 0.0)
        gs = tl.sum(terms, axis=0)
        tl.store(out_ptr + m, gm + tl.log(gs))


    @triton.jit
    def _bf16_lse_stage2_fused_scores(
        pm_ptr,
        ps_ptr,
        vals_ptr,
        scores_ptr,
        NUM_SPLITS: tl.constexpr,
        PAD_SPLITS: tl.constexpr,
        K: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        m = tl.program_id(0)
        offs = tl.arange(0, PAD_SPLITS)
        mask = offs < NUM_SPLITS
        pm = tl.load(pm_ptr + m * NUM_SPLITS + offs, mask=mask, other=-float("inf"))
        ps = tl.load(ps_ptr + m * NUM_SPLITS + offs, mask=mask, other=0.0)
        gm = tl.max(pm, axis=0)
        terms = tl.where(mask & (pm != -float("inf")), ps * tl.exp(pm - gm), 0.0)
        gs = tl.sum(terms, axis=0)
        lse = gm + tl.log(gs)
        k_offs = tl.arange(0, BLOCK_K)
        k_mask = k_offs < K
        vals = tl.load(vals_ptr + m * K + k_offs, mask=k_mask, other=0.0).to(tl.float32)
        tl.store(scores_ptr + m * K + k_offs, vals - lse, mask=k_mask)


def _choose_splits_block(m: int, v: int) -> tuple[int, int]:
    if m == 1:
        splits = 48 if v >= 49152 else 16
        block = 2048
    elif m <= 8:
        splits = max(1, 48 // m)
        block = 4096 if v >= 65536 else 2048
    elif m <= 24:
        splits = max(1, 48 // m)
        block = 2048
    else:
        splits = 1
        block = 2048
    return splits, block


def _get_lse_workspace(device: torch.device, m: int, splits: int) -> tuple[torch.Tensor, torch.Tensor]:
    stream_id = int(torch.npu.current_stream(device).npu_stream)
    key = (device.index, stream_id, m, splits)
    ws = _LSE_WORKSPACES.get(key)
    if ws is None:
        pm = torch.empty((m, splits), dtype=torch.float32, device=device)
        ps = torch.empty((m, splits), dtype=torch.float32, device=device)
        ws = (pm, ps)
        _LSE_WORKSPACES[key] = ws
    return ws


def fast_logsumexp_triton(logits: torch.Tensor) -> torch.Tensor:
    """Compute exact FP32 logsumexp along dim=-1 directly from BF16/FP16/FP32 logits."""
    orig_shape = logits.shape
    v = orig_shape[-1]
    x2d = logits.reshape(-1, v)
    if not x2d.is_contiguous():
        x2d = x2d.contiguous()
    m = x2d.shape[0]
    splits, block = _choose_splits_block(m, v)
    pad_s = triton.next_power_of_2(splits)
    pm, ps = _get_lse_workspace(x2d.device, m, splits)
    out = torch.empty((m,), dtype=torch.float32, device=x2d.device)
    _bf16_lse_stage1[(m * splits,)](
        x2d, pm, ps, v, x2d.stride(0), NUM_SPLITS=splits, BLOCK=block
    )
    _bf16_lse_stage2[(m,)](
        pm, ps, out, NUM_SPLITS=splits, PAD_SPLITS=pad_s
    )
    return out.view(*orig_shape[:-1], 1)


def fast_logsumexp_fused_scores_triton(logits: torch.Tensor, vals: torch.Tensor) -> torch.Tensor:
    """Compute exact FP32 (vals - logsumexp(logits)) without materializing Cast+Sub."""
    orig_shape = logits.shape
    v = orig_shape[-1]
    k = vals.shape[-1]
    x2d = logits.reshape(-1, v)
    if not x2d.is_contiguous():
        x2d = x2d.contiguous()
    v2d = vals.reshape(-1, k)
    if not v2d.is_contiguous():
        v2d = v2d.contiguous()
    m = x2d.shape[0]
    splits, block = _choose_splits_block(m, v)
    pad_s = triton.next_power_of_2(splits)
    block_k = max(16, triton.next_power_of_2(k))
    pm, ps = _get_lse_workspace(x2d.device, m, splits)
    scores = torch.empty((m, k), dtype=torch.float32, device=x2d.device)
    _bf16_lse_stage1[(m * splits,)](
        x2d, pm, ps, v, x2d.stride(0), NUM_SPLITS=splits, BLOCK=block
    )
    _bf16_lse_stage2_fused_scores[(m,)](
        pm, ps, v2d, scores, NUM_SPLITS=splits, PAD_SPLITS=pad_s, K=k, BLOCK_K=block_k
    )
    return scores.view(*orig_shape[:-1], k)


def select_candidates_topk_lse_v2(
    logits: torch.Tensor,
    width: int,
    *,
    keep_origin_chain: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Drop-in replacement for scoring.select_candidates when VLLM_ASCEND_TREE_TOPK_LSE_V2=1."""
    if (
        triton is None
        or logits.device.type != "npu"
        or logits.shape[-1] < 4096
        or width <= 0
    ):
        log_probs = torch.log_softmax(logits.float(), dim=-1)
        scores, ids = log_probs.topk(width, dim=-1)
        if keep_origin_chain:
            origin = logits.argmax(-1)
            present = (ids == origin.unsqueeze(-1)).any(-1)
            ids[..., -1] = torch.where(present, ids[..., -1], origin)
            scores[..., -1] = log_probs.gather(-1, ids[..., -1:])[..., 0]
            origin_child = (ids == origin.unsqueeze(-1)).long().argmax(-1)
        else:
            origin_child = None
        return scores, ids, origin_child

    vals, ids = logits.topk(width, dim=-1, largest=True, sorted=True)
    if _W3_LSE_NORM_FUSE and 1 <= width <= 16 and vals.dtype == torch.bfloat16:
        scores = fast_logsumexp_fused_scores_triton(logits, vals)
    else:
        lse = fast_logsumexp_triton(logits)
        scores = vals.float() - lse

    if keep_origin_chain:
        origin = logits.argmax(-1)
        present = (ids == origin.unsqueeze(-1)).any(-1)
        ids[..., -1] = torch.where(present, ids[..., -1], origin)
        # origin is argmax(logits), so its logit value equals vals[..., 0] identically!
        scores[..., -1] = torch.where(present, scores[..., -1], scores[..., 0])
        origin_child = (ids == origin.unsqueeze(-1)).long().argmax(-1)
    else:
        origin_child = None

    return scores, ids, origin_child
