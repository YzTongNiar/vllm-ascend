# SPDX-License-Identifier: Apache-2.0
"""One-card A3 verification and stream-event timing for P1 kernels."""

import argparse
import statistics

import torch
import torch_npu  # noqa: F401
import triton
import triton.language as tl

from vllm_ascend.ops.triton.spec_decode.tree.fused_tree_ops import (
    fast_topk_logsumexp_triton,
    fused_select_candidates,
    lse_merge_and_inv_rope_triton,
)


@triton.jit
def _lse_merge(X, A, Y, B, Lengths, Out, H: tl.constexpr):
    row = tl.program_id(0)
    valid = tl.load(Lengths + row // H) > 0
    a = tl.load(A + row).to(tl.float32)
    b = tl.where(valid, tl.load(B + row).to(tl.float32), -float("inf"))
    m = tl.maximum(a, b)
    wa = tl.exp(a - m)
    wb = tl.exp(b - m)
    offsets = row * 512 + tl.arange(0, 512)
    x = tl.load(X + offsets).to(tl.float32)
    y = tl.where(valid, tl.load(Y + offsets).to(tl.float32), 0.0)
    value = (wa * x + wb * y) / (wa + wb)
    tl.store(Out + offsets, tl.where(valid, value, x))


def lse_merge_tree_triton(x, a, y, b, lengths, out):
    n, h, _ = x.shape
    _lse_merge[(n * h,)](x, a, y, b, lengths, out, h)
    return out


def baseline(logits, width, *, keep_origin_chain=False):
    probs = torch.log_softmax(logits.float(), -1)
    scores, ids = probs.topk(width, -1)
    if not keep_origin_chain:
        return scores, ids, None
    origin = logits.argmax(-1)
    present = (ids == origin.unsqueeze(-1)).any(-1)
    ids[..., -1] = torch.where(present, ids[..., -1], origin)
    scores[..., -1] = probs.gather(-1, ids[..., -1:])[..., 0]
    return scores, ids, (ids == origin.unsqueeze(-1)).long().argmax(-1)


def time_us(fn, args):
    for _ in range(args.warmup):
        fn()
    torch.npu.synchronize()
    samples = []
    for _ in range(args.rounds):
        start = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)
        start.record()
        for _ in range(args.iters):
            fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000 / args.iters)
    return statistics.median(samples)


def report(label, ref, variants, calls, args):
    base = time_us(ref, args)
    print(f"{label} baseline={base:.3f} us/call", flush=True)
    for name, fn in variants:
        us = time_us(fn, args)
        print(f"  {name}={us:.3f} us/call  projected saving={(base-us)*calls/1000:+.4f} ms/step"
              f" ({calls} calls)", flush=True)


def error(x, y):
    return (x.float() - y.float()).abs().max().item()


def rotate(x, c, s):
    tail = x[..., 448:].reshape(*x.shape[:-1], 32, 2)
    swap = torch.stack((tail[..., 1], -tail[..., 0]), -1).flatten(-2)
    shape = (x.shape[0], 1, 64)
    return torch.cat((x[..., :448], x[..., 448:] * c.float().reshape(shape)
                      + swap * s.float().reshape(shape)), -1).bfloat16()


def check_merge(args, device, failures):
    import vllm_ascend.vllm_ascend_C  # noqa: F401
    from vllm_ascend.device.device_op import DeviceOperator

    op = torch.ops._C_ascend.inplace_partial_rotary_mul
    schema = op.default._schema
    print(schema, flush=True)
    negate = any(arg.name == "negate_sin" for arg in schema.arguments)
    for n in (17, 65):
        def rand(*shape):
            return torch.randn(shape, device=device)

        x = (rand(n, 8, 512) * args.scale).bfloat16()
        y = (rand(n, 8, 512) * args.scale).bfloat16()
        a, b = rand(1, n, 8), rand(1, n, 8)
        lengths = torch.full((n, 1), 512, dtype=torch.int32, device=device)
        lengths[0], lengths[1] = 0, -1
        y[:2].fill_(float("nan"))
        b[:, :2].fill_(float("nan"))
        inputs = (x, a, y, b, lengths)
        ref, out = torch.empty_like(x), torch.empty_like(x)
        angle = rand(n, 32).repeat_interleave(2, -1)
        c = angle.cos().bfloat16().view(n, 1, 1, 64)
        s = angle.sin().bfloat16().view_as(c)

        def reference():
            lse_merge_tree_triton(*inputs, ref)
            DeviceOperator.apply_partial_rotary_inplace(ref, c, s, start=448, end=512, inverse=True)
            return ref

        probe = x.clone()
        op(probe.unsqueeze(1), c, s if negate else -s, rotary_mode="interleave",
           partial_slice=[448, 512], **({"negate_sin": True} if negate else {}))
        diff = error(probe, rotate(x.float(), c, s))
        print(f"direct interleave n={n} tables={tuple(c.shape)} max_abs_diff={diff:g}", flush=True)
        if not diff <= 1e-3:
            failures.append(f"direct RoPE n={n}")

        reference()
        valid = lengths.view(n, 1, 1) > 0
        wa = a[0].unsqueeze(-1)
        wb = torch.where(valid, b[0].unsqueeze(-1), -torch.inf)
        m = torch.maximum(wa, wb)
        u, v = (wa - m).exp(), (wb - m).exp()
        merged = (u * x.float() + v * torch.where(valid, y.float(), 0.0)) / (u + v)
        for shape, dtype in (((n, 1, 1, 64), torch.bfloat16), ((n, 64), torch.bfloat16),
                             ((1, n, 1, 64), torch.float32)):
            cc, ss = (c, s) if dtype == torch.bfloat16 else (angle.cos(), angle.sin())
            cc, ss = cc.reshape(shape), ss.reshape(shape)
            lse_merge_and_inv_rope_triton(*inputs, cc, ss, out)
            single = error(out, rotate(merged, cc, ss))
            diff = error(out, ref) if dtype == torch.bfloat16 else single
            empty = error(out[:2], rotate(x[:2].float(), cc.reshape(n, 64)[:2], ss.reshape(n, 64)[:2]))
            print(f"merge {shape} {dtype} max_abs_diff={diff:g} single_round={single:g} empty={empty:g}", flush=True)
            if not (empty <= 1e-3 and single <= 1e-3):
                failures.append(f"merge {shape} {dtype}")

        def compatible():
            return lse_merge_and_inv_rope_triton(*inputs, c, s, out, round_before_rope=True)

        legacy_diff = error(compatible(), ref)
        print(f"merge n={n} in-UB BF16 rounding max_abs_diff={legacy_diff:g}", flush=True)
        if not legacy_diff <= 1e-2:
            failures.append(f"legacy rounding n={n}")
        report(f"merge n={n}", reference,
               [("fused", lambda: lse_merge_and_inv_rope_triton(*inputs, c, s, out)),
                ("legacy rounding", compatible)], 38, args)


def check_scores(args, device, failures):
    variants = (fast_topk_logsumexp_triton, fused_select_candidates)
    for k in (8, 32):
        x = torch.randn((1, k, 129280), device=device)
        raw = x.bfloat16()
        tied = raw.clone()
        tied[..., :k + 3] = 10
        tied[..., -1] = 10
        unique = raw.clone()
        unique[..., ::4000][..., :k] = torch.arange(k, device=device).bfloat16() + 10
        for case, logits in (("random", raw), ("unique", unique), ("fp32", x)):
            for keep in (False, True):
                expected = baseline(logits, k, keep_origin_chain=keep)
                for fn in variants:
                    scores, ids, origin = fn(logits, k, keep_origin_chain=keep)
                    diff = error(scores, expected[0])
                    mismatch = (ids != expected[1]).sum().item()
                    origin_ok = (torch.equal(origin, expected[2]) if keep else origin is None)
                    label = f"{fn.__name__} k={k} {case} keep={keep}"
                    print(f"{label} ID_mismatches={mismatch} max_abs_diff={diff:g} origin_ok={origin_ok}", flush=True)
                    if (not diff <= 1e-4 or not origin_ok
                            or ids.dtype != torch.long or scores.dtype != torch.float32
                            or scores.shape != expected[0].shape or ids.shape != expected[1].shape):
                        failures.append(label)
        report(f"BF16 {tuple(raw.shape)} width={k}", lambda: baseline(raw, k),
               [(fn.__name__, lambda fn=fn: fn(raw, k)) for fn in variants], 7, args)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--iters", type=int, default=100)
    p.add_argument("--scale", type=float, default=1.0)
    p.add_argument("--only", choices=("merge", "scores", "both"), default="both")
    args = p.parse_args()
    device = torch.device(f"npu:{args.device}")
    torch.npu.set_device(device)
    torch.manual_seed(1234)
    torch.npu.manual_seed_all(1234)
    print(torch.npu.get_device_name(args.device), torch.__version__, triton.__version__, args, flush=True)
    failures = []
    if args.only != "scores":
        check_merge(args, device, failures)
    if args.only != "merge":
        check_scores(args, device, failures)
    if failures:
        raise SystemExit("Verification FAILED\n" + "\n".join(failures))
    print("ALL_P1_NPU_CHECKS_PASSED!", flush=True)


if __name__ == "__main__":
    main()
