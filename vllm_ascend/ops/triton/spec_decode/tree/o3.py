# SPDX-License-Identifier: Apache-2.0
"""A3 BF16 tree RoPE. Inputs and private stage storage must be disjoint."""
import torch
from vllm.triton_utils import triton, tl


@triton.jit
def _rotate(X, C, S, INVERSE: tl.constexpr):
    d = tl.arange(0, 64)
    z = tl.load(X + 448 + d).to(tl.float32)
    c = tl.load(C + d).to(tl.float32)
    s = tl.load(S + d).to(tl.float32)
    e, o = tl.split(tl.reshape(z, (32, 2)))
    if INVERSE:
        partner = tl.join(o, -e)
    else:
        partner = tl.join(-o, e)
    y = (z * c + tl.reshape(partner, (64,)) * s).to(tl.bfloat16)
    tl.store(X + 448 + d, y)
    return y


@triton.jit
def _joint(Q, K, C, S, Rows, N: tl.constexpr, QT: tl.constexpr, QH: tl.constexpr,
           KT: tl.constexpr, RT: tl.constexpr, CT: tl.constexpr, ST: tl.constexpr):
    # One KV program owns both destinations. No cross-program dependencies.
    i = tl.program_id(0)
    if i < N:
        src = K + i * KT
        dst = Rows + i * RT
        a = tl.arange(0, 256)
        b = 256 + tl.arange(0, 128)
        d = 384 + tl.arange(0, 64)
        tl.store(dst + a, tl.load(src + a))
        tl.store(dst + b, tl.load(src + b))
        tl.store(dst + d, tl.load(src + d))
        tail = _rotate(src, C + i * CT, S + i * ST, False)
        tl.store(dst + 448 + tl.arange(0, 64), tail)
    else:
        t = (i - N) // 8
        _rotate(Q + t * QT + ((i - N) % 8) * QH, C + t * CT, S + t * ST, False)


def can_fuse(q, kv, cos, sin, rows):
    n = q.shape[0]
    if n not in (16, 24) or q.shape != (n, 8, 512) or kv.shape != (n, 1, 512) or rows.shape != kv.shape:
        return False
    for x in (q, kv, rows, cos, sin):
        if x.dtype != torch.bfloat16 or x.device != q.device or not x.is_contiguous() or x.data_ptr() % 32:
            return False
    for x in (cos, sin):
        if x.shape[-1:] != (64,) or [i for i in x.shape[:-1] if i != 1] != [n]:
            return False
    spans = [(x.data_ptr(), x.data_ptr() + 2 * x.numel()) for x in (q, kv, rows, cos, sin)]
    return all(b <= c or d <= a for i, (a, b) in enumerate(spans[:3]) for c, d in spans[i+1:])


def joint(q, kv, cos, sin, rows):
    n = q.shape[0]
    _joint[(9 * n,)](q, kv, cos, sin, rows, n, 4096, 512, 512, 512, 64, 64)


@triton.jit
def _swa(Slots, Start, Table, History, Nodes, Out, BS: tl.constexpr,
         HS0: tl.constexpr, TOTAL: tl.constexpr):
    # O1 BS1 only. History is consecutive until the ancestor suffix.
    for tile in range(tl.program_id(0), TOTAL, 48):
        base = tile * 8
        prefix = tl.load(Start + tile // 16).to(tl.int32)
        first = tl.load(Slots + base).to(tl.int32)
        if (first >= 0) & (first + 7 < prefix) & (first % BS <= BS - 8):
            page = tl.load(Table + first // BS).to(tl.int32)
            src = page * HS0 + (first % BS) * 512
            vec = tl.arange(0, 4096)
            tl.store(Out + base * 512 + vec, tl.load(History + src + vec))
        else:
            # Page boundary or tree suffix. No physical page adjacency assumed.
            lane = tl.arange(0, 8)
            col = tl.arange(0, 512)
            ids = tl.load(Slots + base + lane).to(tl.int32)
            hist = (ids >= 0) & (ids < prefix)
            safe = tl.where(hist, ids, 0)
            pages = tl.load(Table + safe // BS, hist, other=0).to(tl.int32)
            old = pages * HS0 + (safe % BS) * 512
            tree = ids >= prefix
            node = tl.where(tree, ids - prefix, 0)
            x = tl.load(History + old[:, None] + col[None, :], hist[:, None], other=0)
            y = tl.load(Nodes + node[:, None] * 512 + col[None, :], tree[:, None], other=0)
            tl.store(Out + (base + lane[:, None]) * 512 + col[None, :], tl.where(tree[:, None], y, x))


def try_swa(plan, slots, table, history, nodes, out):
    n = plan["n"]
    indices = (slots, plan["start"], table)
    inputs = (*indices, history, nodes)
    if any(x.device != out.device for x in inputs):
        return False
    if any(x.dtype not in (torch.int32, torch.int64) for x in indices):
        return False
    # Views can share storage even when their first element addresses differ.
    storage = out.untyped_storage().data_ptr()
    if any(x.untyped_storage().data_ptr() == storage for x in inputs):
        return False
    if (plan["n_req"] != 1 or n not in (16, 24) or slots.shape != (n, 1, 128)
            or table.ndim != 2 or table.stride(1) != 1 or history.ndim != 4
            or history.shape[1] not in (64, 128) or history.shape[2:] != (1, 512)
            or history.stride(1) != 512 or history.stride(-1) != 1
            or plan["start"].numel() != n or table.numel() == 0
            or history.stride(0) < history.shape[1] * 512
            or history.stride(0) % 16 or history.stride(0) * history.shape[0] >= 2**31
            or nodes.numel() < n * 512 or out.numel() != n * 128 * 512
            or not all(x.is_contiguous() for x in (slots, plan["start"], nodes, out))
            or any(x.dtype != torch.bfloat16 or x.data_ptr() % 32 for x in (history, nodes, out))):
        return False
    _swa[(48,)](slots, plan["start"], table, history, nodes, out,
                history.shape[1], history.stride(0), n * 16)
    return True
