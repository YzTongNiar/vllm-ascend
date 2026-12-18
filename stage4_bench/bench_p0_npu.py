# SPDX-License-Identifier: Apache-2.0
"""Run on one A3 rank with the vLLM-Ascend custom ops installed."""
import argparse
import importlib
import statistics
from types import SimpleNamespace

import torch
import torch_npu
import triton
import triton.language as tl

from vllm_ascend.ops.triton.spec_decode.tree import dsa_v41_tree_p0 as p0
from vllm_ascend.ops.triton.spec_decode.tree.dsa_v41_tree import (
    build_tree_cmp_short_indices_triton,
    build_tree_swa_indices_triton,
    gather_tree_rows,
)


def make_plan(n, start, device, fanout=2):
    paths = []
    for i in range(n):
        parent = paths[(i - 1) // fanout] if i else []
        paths.append(parent + [i])
    stride = len(paths[-1])
    as_int = lambda x: torch.tensor(x, dtype=torch.int32, device=device)
    return dict(n=n, n_req=1, start=as_int([start] * n), req_ids=as_int([0] * n),
                ancestors=as_int([p + [-1] * (stride - len(p)) for p in paths]),
                depths=as_int([len(p) - 1 for p in paths]), query_metadata={},
                query_cu=torch.arange(n + 1, dtype=torch.int32, device=device))


def plane(n, prefix, bs, dim, dtype, device):
    blocks = max(1, (prefix + bs - 1) // bs)
    table = torch.arange(blocks - 1, -1, -1, dtype=torch.int32, device=device)[None, :]

    def random(shape):
        if dtype == torch.int8:
            return torch.randint(-127, 128, shape, dtype=dtype, device=device)
        return torch.randn(shape, device=device).to(dtype)

    history = random((blocks, bs, 1, dim + 16))[..., :dim]
    return table, history, random((n, 1, dim))


def exact(label, a, b):
    a, b = a.cpu().contiguous(), b.cpu().contiguous()
    if a.shape != b.shape or a.dtype != b.dtype:
        raise AssertionError(f"{label} shape/dtype mismatch")
    diff = (a.float() - b.float()).abs().max().item()
    if diff != 0.0 or not torch.equal(a.view(torch.uint8), b.view(torch.uint8)):
        raise AssertionError(f"{label} max_diff={diff} or bit mismatch")


def original_inputs(q, plan, pages, lengths, width):
    n, h, d = q.shape
    lanes = torch.arange(width, device=q.device, dtype=torch.int32)
    common = dict(cu_seqlens_q=plan["query_cu"],
                  seqused_ori_kv=torch.full_like(lengths.view(-1), width),
                  ori_topk_length=lengths, cmp_ratio=0, ori_mask_mode=0,
                  cmp_mask_mode=0, ori_win_left=0, ori_win_right=0,
                  layout_q="TND", layout_kv="PA_BBND")
    meta = torch.ops._C_ascend.npu_sparse_flash_mla_metadata(
        h, 1, d, batch_size=n, max_seqlen_q=1, max_seqlen_ori_kv=width,
        max_seqlen_cmp_kv=0, ori_topk=width, cmp_topk=0,
        has_ori_kv=True, has_cmp_kv=False, **common)
    return dict(ori_kv=pages, metadata=meta, topk_value_mode=1, return_softmax_lse=True,
                ori_block_table=torch.arange(len(pages), dtype=torch.int32,
                                             device=q.device).view(n, -1),
                ori_sparse_indices=torch.where(lanes < lengths, lanes, -1).unsqueeze(1),
                **common)


def attention(q, sinks, inputs):
    return torch.ops._C_ascend.npu_sparse_flash_mla(
        q, sinks=sinks, softmax_scale=512 ** -0.5, **inputs)


def acquire(name, shape, dtype, device):
    return torch.full(shape, 13, dtype=dtype, device=device)


def latency(fn, args):
    for _ in range(5):
        fn()
    torch.npu.synchronize()
    run = fn
    repeats = 1
    if not args.eager:
        graph = torch.npu.NPUGraph()
        repeats = min(20, args.iters)
        with torch.npu.graph(graph):
            for _ in range(repeats):
                fn()
        run = graph.replay
        run()
    loops = (args.iters + repeats - 1) // repeats
    samples = []
    for _ in range(5):
        begin = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)
        begin.record()
        for _ in range(loops):
            run()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end) * 1000 / (loops * repeats))
    return statistics.median(samples)


def report(label, old, new, args):
    pair = latency(old, args), latency(new, args)
    print(f"{label} original={pair[0]:.3f} P0={pair[1]:.3f} us/call", flush=True)
    return pair


def verify_shared(n, start, ratio, bs, swa, args, timed):
    device = args.device
    width = 128 if swa else 512
    label = f"n={n} start={start} " + ("SWA" if swa else f"C{ratio} bs={bs}")
    plan = make_plan(n, start, device)
    data = plane(n, start // ratio, bs, 512, torch.bfloat16, device)
    q = torch.randn((n, 8, 512), device=device).bfloat16()
    sinks = torch.full((8,), 0.0 if swa else -1e9, device=device)
    if swa:
        slots, lengths = build_tree_swa_indices_triton(plan)
        idx, lens = p0.build_tree_swa_shared_indices_triton(plan)
    else:
        slots, lengths = build_tree_cmp_short_indices_triton(plan, ratio)
        idx, lens = p0.build_tree_cmp_short_shared_indices_triton(plan, ratio)
    exact(label + " lengths", lengths, lens)
    ref = q.new_empty((n * (width // 128), 128, 1, 512))
    old = lambda: gather_tree_rows(plan, slots, ratio, *data, ref)
    old()
    orig_in = original_inputs(q, plan, ref, lengths, width)
    output, lse = attention(q, sinks, orig_in)
    workspace = SimpleNamespace(buffers=SimpleNamespace(acquire=acquire))
    ids = idx.cpu().view(n, width).long()
    valid = torch.arange(width)[None, :] < lens.cpu()
    if not torch.equal(ids >= 0, valid) or (ids[~valid] != -1).any():
        raise AssertionError(label + " bad padding")
    saved_inputs = {}
    for packed in (False, True):
        inputs = p0.tree_mla_inputs(plan, workspace, q, idx, lens, ratio, *data,
                                    use_shared=True, single_sequence=packed)
        saved_inputs[packed] = inputs
        pages = inputs["ori_kv"]
        resolved = pages.cpu().view(-1, 512)[ids[valid]]
        if resolved.numel():
            exact(label + " resolved", ref.cpu().view(n, width, 512)[valid], resolved)
        result, actual_lse = attention(q, sinks, inputs)
        active = lens.cpu().view(-1) > 0
        if active.any():
            exact(label + " MLA", output.cpu()[active], result.cpu()[active])
            exact(label + " LSE", lse.cpu()[:, active], actual_lse.cpu()[:, active])
    print(label, "both layouts max_diff=0.0", flush=True)
    if timed:
        def new():
            if swa:
                p0.gather_tree_swa_shared_triton(plan, *data, pages)
            else:
                p0.gather_tree_cmp_short_shared_triton(plan, ratio, *data, pages)
        g_pair = report(label + " [gather]", old, new, args)
        t_mla_orig = latency(lambda: attention(q, sinks, orig_in), args)
        t_mla_b = latency(lambda: attention(q, sinks, saved_inputs[False]), args)
        t_mla_a = latency(lambda: attention(q, sinks, saved_inputs[True]), args)
        print(f"{label} [MLA] orig={t_mla_orig:.3f} schedB(bs=n)={t_mla_b:.3f} schedA(bs=1)={t_mla_a:.3f} us/call", flush=True)
        return g_pair


def verify_fast(n, valid, dim, dtype, args, width=512, start=8193, ratio=2, bs=64):
    device = args.device
    plan = make_plan(n, start, device)
    prefix = start // ratio
    data = plane(n, prefix, bs, dim, dtype, device)
    ids = torch.arange(width, device=device, dtype=torch.int32)
    slots = torch.where(ids < valid - 1, (ids * 173) % prefix, -1).repeat(n, 1)
    slots[:, valid - 1] = prefix
    slots = slots.view(n, 1, width)
    ref = data[1].new_empty((n * width // 128, 128, 1, dim) if width == 512
                            else (n, width, dim))
    dest = torch.full_like(ref, 11)
    old = lambda: gather_tree_rows(plan, slots, ratio, *data, ref)
    new = lambda: p0.gather_tree_rows_fast(plan, slots, ratio, *data, dest)
    old()
    new()
    label = f"fast n={n} C{ratio} start={start} width={width} valid={valid} {dtype} dim={dim}"
    exact(label, ref, dest)
    if dtype == torch.bfloat16:
        q = torch.randn((n, 8, 512), device=device).bfloat16()
        sinks = torch.full((8,), -1e9, device=device)
        lengths = slots.new_full((n, 1), valid)
        inputs = original_inputs(q, plan, ref, lengths, width)
        out, lse = attention(q, sinks, inputs)
        inputs["ori_kv"] = dest
        actual, actual_lse = attention(q, sinks, inputs)
        exact(label + " MLA", out, actual)
        exact(label + " LSE", lse, actual_lse)
    print(label, "max_diff=0.0", flush=True)
    return report(label, old, new, args)


def verify_replay(n, swa, packed, device):
    ratio, width = (1, 128) if swa else (2, 512)
    plan = make_plan(n, 128, device)
    data = plane(n, 4096 if swa else 512, 128 if swa else 64, 512,
                 torch.bfloat16, device)
    q = torch.randn((n, 8, 512), device=device).bfloat16()
    sinks = torch.full((8,), 0.0 if swa else -1e9, device=device)
    workspace = SimpleNamespace(buffers=SimpleNamespace(acquire=acquire))

    def forward():
        plan["query_metadata"] = {}
        ids, lens = (p0.build_tree_swa_shared_indices_triton(plan) if swa else
                     p0.build_tree_cmp_short_shared_indices_triton(plan, ratio))
        inputs = p0.tree_mla_inputs(plan, workspace, q, ids, lens, ratio, *data,
                                    use_shared=True, single_sequence=packed)
        return attention(q, sinks, inputs)

    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        for _ in range(3):
            forward()
    stream.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        out, lse = forward()
    for start in ((0, 4096) if swa else (2, 1017)):
        other = make_plan(n, start, device, fanout=3)
        plan["start"].copy_(other["start"])
        plan["depths"].copy_(other["depths"])
        plan["ancestors"].fill_(-1)
        plan["ancestors"][:, :other["ancestors"].shape[1]].copy_(other["ancestors"])
        graph.replay()
        slots, lens = (build_tree_swa_indices_triton(plan) if swa else
                       build_tree_cmp_short_indices_triton(plan, ratio))
        pages = q.new_empty((n * (width // 128), 128, 1, 512))
        gather_tree_rows(plan, slots, ratio, *data, pages)
        ref, ref_lse = attention(q, sinks, original_inputs(q, plan, pages, lens, width))
        label = f"replay n={n} width={width} packed={packed} start={start}"
        exact(label, ref, out)
        exact(label + " LSE", ref_lse, lse)
        print(label, "max_diff=0.0", flush=True)


def project(n, name, swa, long):
    before, after = [(40 * s + 8 * c) / 1000 for s, c in zip(swa, long)]
    print(f"n={n} projected gather only 40*SWA + 8*{name} "
          f"original={before:.4f} P0={after:.4f} saved={before-after:.4f} ms/step", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--eager", action="store_true")
    args = parser.parse_args()
    args.device = f"npu:{args.device}"
    torch.npu.set_device(args.device)
    try:
        importlib.import_module("vllm_ascend.vllm_ascend_C")
    except ImportError:
        importlib.import_module("vllm_ascend._C")
    torch.manual_seed(2026)
    print(args, torch.npu.get_device_name(torch.npu.current_device()), flush=True)
    for n in (17, 65):
        for start in (0, 1, 5, 125, 128, 300, 4096):
            swa = verify_shared(n, start, 1, 128, True, args, start == 4096)
        for ratio, bs in ((1, 128), (2, 64), (2, 128)):
            for start in (0, 1, 2, 127, 128, 505, 1017):
                if start == 1017 and ratio == 1:
                    verify_fast(n, 512, 512, torch.bfloat16, args,
                                start=start, ratio=ratio, bs=bs)
                    continue
                timed = start == (505 if ratio == 1 else 1017)
                short = verify_shared(n, start, ratio, bs, False, args, timed)
                if timed:
                    project(n, f"C{ratio}/bs{bs}", swa, short)
        for valid in (150, 512):
            long = verify_fast(n, valid, 512, torch.bfloat16, args)
            project(n, f"long valid={valid}", swa, long)
            verify_fast(n, valid, 128, torch.int8, args)
        verify_fast(n, 150, 1, torch.float16, args, width=528)
        if not args.eager:
            for is_swa in (True, False):
                for packed in (False, True):
                    verify_replay(n, is_swa, packed, args.device)
    print("ALL_P0_NPU_CHECKS_PASSED!", flush=True)


if __name__ == "__main__":
    main()
