# SPDX-License-Identifier: Apache-2.0
"""A3 tree inference kernels. Launch on the input device's current stream."""

import torch
try:
    from vllm.triton_utils import tl, triton
except ImportError:
    import triton
    import triton.language as tl


@triton.jit
def _blend(X, Y, offsets, valid, wa, wb):
    x = tl.load(X + offsets).to(tl.float32)
    y = tl.where(valid, tl.load(Y + offsets).to(tl.float32), 0.0)
    return tl.where(valid, (wa * x + wb * y) / (wa + wb), x)


@triton.jit
def _merge_rotate(X, A, Y, B, Lengths, Cos, Sin, Out, H: tl.constexpr,
                  ROUND_FIRST: tl.constexpr):
    row = tl.program_id(0)
    t = row // H
    valid = tl.load(Lengths + t) > 0
    a = tl.load(A + row)
    b = tl.where(valid, tl.load(B + row), -float("inf"))
    m = tl.maximum(a, b)
    wa = tl.exp(a - m)
    wb = tl.exp(b - m)

    # Dense transfers only. Split 448 into power-of-two vectors for Triton.
    base = row * 512
    i = base + tl.arange(0, 256)
    j = base + 256 + tl.arange(0, 128)
    k = base + 384 + tl.arange(0, 64)
    tl.store(Out + i, _blend(X, Y, i, valid, wa, wb))
    tl.store(Out + j, _blend(X, Y, j, valid, wa, wb))
    tl.store(Out + k, _blend(X, Y, k, valid, wa, wb))

    d = tl.arange(0, 64)
    c = tl.load(Cos + t * 64 + d).to(tl.float32)
    s = tl.load(Sin + t * 64 + d).to(tl.float32)
    tail = base + 448 + d
    z = _blend(X, Y, tail, valid, wa, wb)
    if ROUND_FIRST:
        z = z.to(tl.bfloat16).to(tl.float32)
    even, odd = tl.split(tl.reshape(z, (32, 2)))
    rotated = tl.reshape(tl.join(odd, -even), (64,))
    tl.store(Out + tail, z * c + rotated * s)


def lse_merge_and_inv_rope_triton(out1, lse1, out2, lse2, cmp_lengths,
                                  cos, sin, out, nope_dim=448, *, round_before_rope=False):
    """Merge two natural-log partitions and inverse-rotate the last 32 pairs."""
    n, heads, dim = out1.shape
    if (dim != 512 or nope_dim != 448 or out.shape != out1.shape
            or out2.shape != out1.shape or not out.is_contiguous()
            or any(x.dtype != torch.bfloat16 for x in (out1, out2, out))):
        raise ValueError("expected BF16 [T,H,512], dense output and a 448:512 slice")
    if any(x.shape != (1, n, heads) or x.dtype != torch.float32 for x in (lse1, lse2)):
        raise ValueError("expected two FP32 [1,T,H] LSE tensors")
    if cmp_lengths.numel() != n or cmp_lengths.dtype != torch.int32:
        raise ValueError("expected one int32 length per token")
    for table in (cos, sin):
        if (table.dtype not in (torch.bfloat16, torch.float32)
                or table.shape[-1:] != (64,)
                or [v for v in table.shape[:-1] if v != 1] != ([] if n == 1 else [n])):
            raise ValueError("expected [T,64] rotary tables with optional singleton axes")
    inputs = (out1, lse1, out2, lse2, cmp_lengths, cos, sin)
    if any(x.device != out.device for x in inputs):
        raise ValueError("all tensors must be on one device")
    if n and heads:
        _merge_rotate[(n * heads,)](*(x.contiguous() for x in inputs), out, heads,
                                    round_before_rope)
    return out


@triton.jit
def _pick(values, ids, V: tl.constexpr):
    best = tl.max(values, 0)
    token = tl.min(tl.where(values == best, ids, V), 0)
    used = ids == token
    return best, token, tl.where(used, -float("inf"), values), tl.where(used, V, ids)


@triton.jit
def _partials(X, Max, Sum, Values, Ids, V: tl.constexpr, P: tl.constexpr,
              BLOCK: tl.constexpr, K: tl.constexpr, OUT_BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    row = pid // P
    part = pid % P
    begin = (part * (V // 16) // P) * 16
    end = ((part + 1) * (V // 16) // P) * 16
    col = begin + tl.arange(0, BLOCK)
    valid = col < end
    safe = tl.where(valid, col, 0)
    x = tl.load(X + row * V + safe, valid, other=-float("inf")).to(tl.float32)
    m = tl.max(x, 0)
    shift = tl.where(m == -float("inf"), 0.0, m)
    total = tl.sum(tl.exp(x - shift), 0)
    tl.store(Max + pid, m)
    tl.store(Sum + pid, total)
    if K > 0:
        ids = tl.where(valid, col, V)
        lane = tl.arange(0, OUT_BLOCK)
        winners = tl.full((OUT_BLOCK,), 0, tl.int32)
        vals = tl.full((OUT_BLOCK,), 0.0, tl.float32)
        for rank in range(K):
            best, token, x, ids = _pick(x, ids, V)
            winners = tl.where(lane == rank, token, winners)
            vals = tl.where(lane == rank, best, vals)
        dst = pid * K + tl.where(lane < K, lane, 0)
        tl.store(Values + dst, vals, lane < K)
        tl.store(Ids + dst, winners, lane < K)


@triton.jit
def _finish(Max, Sum, Values, Ids, Scores, Tokens, V: tl.constexpr,
            P: tl.constexpr, K: tl.constexpr, FUSED: tl.constexpr,
            CAND: tl.constexpr, OUT_BLOCK: tl.constexpr):
    row = tl.program_id(0)
    p = tl.arange(0, 64)
    offset = row * P + tl.where(p < P, p, 0)
    maxima = tl.load(Max + offset, p < P, other=-float("inf"))
    sums = tl.load(Sum + offset, p < P, other=0.0)
    m = tl.max(maxima, 0)
    log_denom = tl.log(tl.sum(sums * tl.exp(maxima - m), 0))
    lane = tl.arange(0, OUT_BLOCK)
    dst = row * K + tl.where(lane < K, lane, 0)
    if FUSED:
        i = tl.arange(0, CAND)
        live = i < P * K
        src = row * P * K + tl.where(live, i, 0)
        x = tl.load(Values + src, live, other=-float("inf"))
        ids = tl.load(Ids + src, live, other=V)
        winners = tl.full((OUT_BLOCK,), 0, tl.int32)
        vals = tl.full((OUT_BLOCK,), 0.0, tl.float32)
        for rank in range(K):
            best, token, x, ids = _pick(x, ids, V)
            winners = tl.where(lane == rank, token, winners)
            vals = tl.where(lane == rank, best, vals)
        tl.store(Tokens + dst, tl.where(winners < V, winners, 0).to(tl.int64), lane < K)
    else:
        vals = tl.load(Values + dst, lane < K, other=0.0).to(tl.float32)
    tl.store(Scores + dst, (vals - m) - log_denom, lane < K)


def _origin(logits, scores, ids):
    origin = logits.argmax(-1)
    matches = ids == origin.unsqueeze(-1)
    present = matches.any(-1)
    ids[..., -1] = torch.where(present, ids[..., -1], origin)
    scores[..., -1] = torch.where(present, scores[..., -1], scores[..., 0])
    return scores, ids, (ids == origin.unsqueeze(-1)).long().argmax(-1)


def _select(logits, width, keep, fused):
    v = logits.shape[-1]
    if (logits.device.type != "npu" or logits.dtype not in (torch.bfloat16, torch.float32)
            or not logits.is_contiguous() or not 1 <= width <= 32
            or v % 16 or not 48 * 32 <= v <= 48 * 4096
            or logits.numel() == 0 or logits.numel() >= 2**31
            or (torch.is_grad_enabled() and logits.requires_grad)):
        probs = torch.log_softmax(logits.float(), -1)
        scores, ids = probs.topk(width, -1)
        if keep:
            origin = logits.argmax(-1)
            present = (ids == origin.unsqueeze(-1)).any(-1)
            ids[..., -1] = torch.where(present, ids[..., -1], origin)
            scores[..., -1] = probs.gather(-1, ids[..., -1:])[..., 0]
            return scores, ids, (ids == origin.unsqueeze(-1)).long().argmax(-1)
        return scores, ids, None

    rows, parts = logits.numel() // v, 48
    shape = (*logits.shape[:-1], width)
    block = triton.next_power_of_2(triton.cdiv(v, parts))
    stats = logits.new_empty((2, rows, parts), dtype=torch.float32)
    maxima, sums = stats.unbind(0)
    scores = logits.new_empty(shape, dtype=torch.float32)
    if fused:
        values = logits.new_empty((rows, parts, width), dtype=torch.float32)
        indices = torch.empty_like(values, dtype=torch.int32)
        tokens = logits.new_empty(shape, dtype=torch.long)
    else:
        values, tokens = torch.topk(logits, width, dim=-1)
        indices = None
    out_block = max(8, triton.next_power_of_2(width))
    _partials[(rows * parts,)](logits, maxima, sums, values, indices, v, parts,
                               block, width if fused else 0, out_block)
    _finish[(rows,)](maxima, sums, values, indices, scores, tokens, v, parts,
                     width, fused, triton.next_power_of_2(parts * width), out_block)
    return _origin(logits, scores, tokens) if keep else (scores, tokens, None)


def fast_topk_logsumexp_triton(logits, width, *, keep_origin_chain=False):
    """Native raw-logit topk and a split-vocabulary FP32 online normalizer."""
    return _select(logits, width, keep_origin_chain, False)


def fused_select_candidates(logits, width, *, keep_origin_chain=False):
    """Two launches for dense A3 inference. Equal logits favor lower token IDs."""
    return _select(logits, width, keep_origin_chain, True)
