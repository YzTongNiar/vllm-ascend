# SPDX-License-Identifier: Apache-2.0
"""Run from the candidate checkout with PYTHONPATH=. Width includes the root.

Without --flag-env run correctness only. With it, check both arms before
accepting any paired measurements. No production imports in the CPU oracle.
"""

import argparse
import itertools
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from statistics import median

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None

K, ROWS, COLS = 512, 128, 10
MARGIN = 0.015
BENCH = (12, 16, 2, 1200, 8)
FLAGS = tuple("VLLM_ASCEND_TREE_A5_" + key for key in ("OP_A", "OP_B", "ARCH"))
MAG = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
VALUES = MAG + tuple(-x for x in MAG)
# E8M0 has no zero. 0xff is reserved for NaN.
SCALES = tuple(2.0 ** (i - 127) for i in range(255)) + (float("nan"),)


def decode(data, scale, xp):
    """Low nibble first, one scale per 16 packed bytes."""
    pairs = xp.stack((data & 15, data >> 4), -1)
    lut = xp.asarray(VALUES, dtype=xp.float32)
    factors = xp.asarray(SCALES, dtype=xp.float32)[scale.to(xp.int64) if xp is torch else scale]
    codes = pairs.to(xp.int64) if xp is torch else pairs
    groups = lut[codes].reshape(*data.shape[:-1], 4, 32)
    return (groups * factors[..., None]).reshape(*data.shape[:-1], 128)


def score(q, keys, weights):
    return ((q @ keys.T).clip(0, None).T * weights).sum(-1)


def candidates(ids, scores, limit, private):
    clean = {i: value for i, value in zip(ids, scores) if 0 <= i < limit}
    clean.update(private)
    return clean


def check_top(row, length, pool):
    # torch.topk does not guarantee which equal-score indices survive a cutoff.
    size = min(K, len(pool))
    chosen = set(row[:size])
    if length != size or len(chosen) != size or not chosen <= pool.keys() or row[size:] != [-1] * (K - size):
        raise AssertionError(("invalid membership, padding or length", length, size, chosen - pool.keys()))
    if size:
        cutoff = sorted(pool.values(), reverse=True)[size - 1]
        if any(v > cutoff and i not in chosen or v < cutoff and i in chosen for i, v in pool.items()):
            raise AssertionError(("wrong top-512 set", cutoff))


def topology(shape, phase):
    batch, width, ratio, prefix, depth = shape
    parents, depths, counts, paths, winners, prefixes = [], [], [], [], [], []
    for req in range(batch):
        root = req * width
        count = width - 1 if phase == 0 or req != batch - 1 or batch == 1 else 0
        start = (prefix, 127 + req, 1023 + req)[phase]
        prefixes.append(start)
        branch = [[root]]
        for node in range(1, width):
            parent = node - 1 if node <= depth and phase == 0 else (node + phase + req) % min(node, depth)
            if phase and node == 2:
                parent = 0
            if len(branch[parent]) > depth:
                parent = 0
            branch.append(branch[parent] + [root + node])
        parents.append([path[-2] - root for path in branch[1:]])
        depths.append([len(path) - 1 for path in branch[1:]])
        counts.append(count)
        paths.extend(branch[: count + 1] + [[root]] * (width - count - 1))
        winners.append(root + min(count, depth if phase == 0 else phase))
    return parents, depths, counts, paths, winners, prefixes


def emit(path, start, ratio):
    return [(d, node, (start + d) // ratio) for d, node in enumerate(path) if (start + d + 1) % ratio == 0]


def fixture(shape, phase, heads):
    batch, width, ratio, prefix, depth = shape
    n = batch * width
    parents, depths, counts, paths, winners, prefixes = topology(shape, phase)
    base = batch * COLS + 1
    pages = [base + r // 8 for r in range(batch)]
    offsets = [r % 8 * 16 for r in range(batch)]
    gen = torch.Generator().manual_seed(301 + phase)
    i32 = torch.int32

    def rand(*dims, low=0, high=256):
        return torch.randint(low, high, dims, dtype=torch.uint8, generator=gen)

    ids = torch.arange(K, dtype=i32).repeat(n, 1)
    ids[::3, 3] = -1
    ids[1::3, 17] = 9999
    scores = rand(n, K).float() * 8 + (torch.arange(n)[:, None] % 7) * 1024
    scores[::4] = 0
    scores[ids < 0] = 1e8
    scores[ids == 9999] = 1e8
    table = torch.arange(1, base, dtype=i32).reshape(batch, COLS).roll(phase, 1)
    if phase == 2:
        table[0, prefixes[0] // ratio // ROWS] = 0
    cache = (pages[-1] + 1, ROWS, 1)
    data = dict(
        parents=torch.tensor(parents, dtype=i32),
        levels=torch.tensor(depths, dtype=i32),
        counts=torch.tensor(counts, dtype=i32),
        winners=torch.tensor(winners),
        active=torch.tensor([c > 0 for c in counts]),
        prefix_lens=torch.tensor(prefixes, dtype=i32),
        query_start_loc=torch.arange(0, n + 1, width, dtype=i32),
        req_ids=torch.arange(batch).repeat_interleave(width),
        pages=torch.tensor(pages, dtype=i32),
        offsets=torch.tensor(offsets, dtype=i32),
        table=table,
        q=rand(n, heads, 64),
        qs=rand(n, heads, 4, low=125, high=130),
        weights=rand(n, heads, high=5).float() - 1,
        key=rand(*cache, 64),
        scale=rand(*cache, 4, low=125, high=130),
        folded=torch.full((cache[0], ROWS // 8, 1, 544), 173, dtype=torch.uint8),
        ids=ids[:, None],
        scores=scores[:, None],
    )
    data["weights"][::4].zero_()
    # A single emitting child competes with a full prefix at a one-ULP
    # boundary. Four scale groups give a dot of 32*(1+2+4+8) = 480.
    if phase == 0 and prefix // ratio >= K and ratio == 2:
        data["q"][1].fill_(0x22)
        data["qs"][1] = torch.tensor([127, 128, 129, 130], dtype=torch.uint8)
        data["weights"][1].zero_()
        data["weights"][1, 0] = 1
        data["key"][pages[0], 1].fill_(0x22)
        data["scale"][pages[0], 1].fill_(127)
        ids[1] = torch.arange(K, dtype=i32)
        scores[1].fill_(481)
        scores[1, 0] = torch.nextafter(torch.tensor(480.0), torch.tensor(0.0))
    return data, paths


def reference(shape, x, paths):
    batch, width, ratio, _, depth = shape
    span = depth + 1
    tail = COLS * ROWS
    key, scale, folded = (x[k].clone() for k in ("key", "scale", "folded"))
    q = decode(x["q"], x["qs"], torch)
    slots, coords, ori, short, pools = [], [], [], [], []
    accepted = [[-1, -1] for _ in range(batch * span)]
    for i, path in enumerate(paths):
        req, local = divmod(i, width)
        root = req * width
        start, page, offset = (int(x[k][req]) for k in ("prefix_lens", "pages", "offsets"))
        row = offset + local
        valid = (start + len(path)) % ratio == 0
        slots.append(page * ROWS + row if valid else -1)
        coords.append([page, row] if valid else [-1, -1])
        ori.append((list(range(start)) + [tail + offset + u - root for u in path])[-ROWS:])
        emitted = emit(path, start, ratio)
        rows = [offset + u - root for _, u, _ in emitted]
        short.append((list(range(start // ratio)) + [tail + r for r in rows])[:K])
        private = {}
        if rows:
            keys = decode(key[page, rows, 0], scale[page, rows, 0], torch)
            private = dict(zip([tail + r for r in rows], score(q[i], keys, x["weights"][i]).tolist()))
        pools.append(candidates(x["ids"][i, 0].tolist(), x["scores"][i, 0].tolist(), start // ratio, private))
        if not x["active"][req] or i != x["winners"][req]:
            continue
        for d, u, pos in emitted:
            col, dst = divmod(pos, ROWS)
            history = int(x["table"][req, col])
            if history <= 0:
                continue
            accepted[req * span + d] = [history, dst]
            group, lane = divmod(dst, 8)
            for plane, begin in ((key, 0), (scale, 512)):
                plane[history, dst] = plane[page, offset + u - root]
                left = begin + lane * plane.size(-1)
                folded[history, group, 0, left : left + plane.size(-1)] = plane[history, dst, 0]

    def pair(values, size):
        return (
            torch.tensor([v + [-1] * (size - len(v)) for v in values], dtype=torch.int32)[:, None],
            torch.tensor([[len(v)] for v in values], dtype=torch.int32),
        )

    return dict(
        ancestors=(
            torch.tensor([p + [p[0]] * (span - len(p)) for p in paths]),
            torch.tensor([[j < len(p) for j in range(span)] for p in paths]),
            torch.tensor([len(p) - 1 for p in paths]),
            torch.tensor([p[-1] for p in paths]),
            torch.tensor([p[-2] if len(p) > 1 else p[0] for p in paths]),
        ),
        slots=(torch.tensor(slots), torch.tensor(coords, dtype=torch.int32)),
        table=(torch.cat((x["table"], x["pages"][:, None]), 1),),
        ori=pair(ori, ROWS),
        short=pair(short, K),
        commit=(key, scale),
        fold=(torch.tensor(accepted, dtype=torch.int32), folded),
    ), pools


def operations(shape, host, x, flag):
    # Lazy imports keep the referee independent of the NPU plugin on CPU.
    from vllm_ascend.ops.triton.fold_indexer_cache import fold_indexer_cache_rows
    from vllm_ascend.ops.triton.spec_decode.tree import a5_packed_pages as pages
    from vllm_ascend.ops.triton.spec_decode.tree import node_commit as commit
    from vllm_ascend.ops.triton.spec_decode.tree.a5_joint_topk import merge_a5_tree_indexer_topk
    from vllm_ascend.ops.triton.spec_decode.tree.node_pool import build_ancestors

    batch, width, ratio, _, depth = shape
    n, span = batch * width, depth + 1
    alloc = pages.A5PlaneScratch(
        x["pages"],
        x["offsets"],
        tuple(host["pages"].tolist()),
        tuple(host["offsets"].tolist()),
        16,
        ROWS,
        len(set(host["pages"].tolist())),
    )
    plan = dict(
        n=n,
        n_req=batch,
        max_q=span,
        req_ids=x["req_ids"],
        query_start_loc=x["query_start_loc"],
        prefix_lens=x["prefix_lens"],
        query_metadata={},
    )
    table = x["table"]
    device = table.device
    desc = torch.tensor(
        [
            [
                plane.data_ptr(),
                plane.stride(1),
                plane.size(-1),
                ROWS,
                table.data_ptr(),
                COLS,
                ratio,
                plane.stride(0),
                r,
                alloc.req_pages_cpu[r],
                alloc.req_lane_offsets_cpu[r],
                r * width,
            ]
            for plane in (x["key"], x["scale"])
            for r in range(batch)
        ],
        dtype=torch.long,
        device=device,
    )
    accepted = torch.empty((batch * span, 2), dtype=torch.int32, device=device)
    flat = torch.empty(n, dtype=torch.long, device=device)
    coords = torch.empty((n, 2), dtype=torch.int32, device=device)
    verified = torch.empty((batch, COLS + 1), dtype=torch.int32, device=device)

    def ancestors():
        return build_ancestors(x["parents"], x["levels"], x["counts"], x["req_ids"], x["query_start_loc"], depth)

    def merge():
        return merge_a5_tree_indexer_topk(
            plan, ratio, COLS, alloc, x["ids"], x["scores"], x["q"], x["qs"], x["weights"], x["key"], x["scale"]
        )

    def direct():
        commit.commit_packed_scratch_rows_direct[(2 * batch,)](
            desc, plan["ancestors"], plan["depths"], plan["start"], x["winners"], x["active"], span
        )
        return x["key"], x["scale"]

    def fold():
        commit.build_accepted_index_slots_kernel[(batch * span,)](
            plan["ancestors"],
            plan["depths"],
            plan["start"],
            x["winners"],
            x["active"],
            table,
            accepted,
            COLS,
            ROWS=ROWS,
            RATIO=ratio,
            MAX_Q=span,
        )
        fold_indexer_cache_rows((x["key"], x["scale"]), x["folded"], accepted)
        return accepted, x["folded"]

    ops = dict(
        slots=lambda: pages.build_a5_scratch_write_slots(plan, alloc, ratio, flat_out=flat, coords_out=coords),
        table=lambda: (pages.build_a5_verify_block_table(table, alloc, batch, out=verified),),
        ori=lambda: pages.build_a5_tree_ori_indices(plan, COLS, 16),
        short=lambda: pages.build_a5_tree_cmp_short_indices(plan, COLS, 16, ROWS, ratio),
        merge=merge,
        commit=direct,
        fold=fold,
    )
    if flag == FLAGS[0] and pages._op_a_enabled() != bool(int(os.environ[flag])):
        raise RuntimeError("OP_A flag mismatch")
    if flag == FLAGS[1]:
        from vllm_ascend.attention import dsa_v41 as dsa

        class Workspace:
            def __init__(self):
                self.buffers = self

            def acquire(self, name, shape, dtype, device):
                return torch.empty(shape, dtype=dtype, device=device)

        enabled = dsa._op_b_enabled()
        if enabled != bool(int(os.environ[flag])):
            raise RuntimeError("OP_B flag mismatch")

        def reuse():
            plan["query_metadata"] = {}
            workspace = Workspace()
            result = []
            for _ in range(2):
                result.extend(dsa._a5_write_slots(plan, workspace, alloc, ratio, enabled))
                result.append(dsa._a5_verify_table(plan, workspace, table, alloc, "a5_cmp_bt", enabled))
            return tuple(result)

        ops["reuse"] = reuse

    def run():
        tree = ancestors()
        plan.update(ancestors=tree[0], depths=tree[2], start=x["prefix_lens"].index_select(0, x["req_ids"]))
        return {"ancestors": tree, **{name: op() for name, op in ops.items()}}

    return run, dict(ancestors=ancestors, **ops)


def verify(shape, host, paths, result):
    expected, pools = reference(shape, host, paths)
    if "reuse" in result:
        expected["reuse"] = (expected["slots"] + expected["table"]) * 2
    for name, values in expected.items():
        torch.testing.assert_close(tuple(v.cpu() for v in result[name]), values, rtol=0, atol=0, msg=name)
    rows, lengths = (v.cpu() for v in result["merge"])
    if (
        rows.shape != (len(paths), 1, K)
        or lengths.shape != (len(paths), 1)
        or rows.dtype != torch.int32
        or lengths.dtype != torch.int32
    ):
        raise AssertionError("joint ABI")
    for row, length, pool in zip(rows[:, 0].tolist(), lengths[:, 0].tolist(), pools):
        check_top(row, length, pool)


def exercise(shape, args, stream):
    host, paths = fixture(shape, 0, args.heads)
    x = {k: v.npu() for k, v in host.items()}
    run, _ = operations(shape, host, x, args.flag_env)
    verify(shape, host, paths, run())
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        outputs = run()
    for phase in (1, 2):
        host, paths = fixture(shape, phase, args.heads)
        for k, v in host.items():
            x[k].copy_(v)
        graph.replay()
        torch.npu.synchronize()
        verify(shape, host, paths, outputs)


NAMES = dict(
    snapshot="set_tree_chain_layout",
    merge="merge_a5_tree_indexer_topk",
    slots="build_a5_scratch_write_slots",
    table="build_a5_verify_block_table",
    commit="commit_packed_scratch_rows_direct",
    ancestors="build_ancestors",
    ori="build_a5_tree_ori_indices",
    short="build_a5_tree_cmp_short_indices",
    fold="accepted_slots_and_fold",
    reuse="op_b_two_layer_reuse",
)


def measure(args):
    host, _ = fixture(BENCH, 0, args.heads)
    x = {k: v.npu() for k, v in host.items()}
    run, ops = operations(BENCH, host, x, args.flag_env)
    run()
    if args.flag_env == FLAGS[2]:
        from vllm_ascend.worker.v2.spec_decode.tree import chain_pack

        # Isolate the gear-hit layout snapshot cost, outside graph capture.
        inputs = x["parents"], x["counts"], x["levels"], x["query_start_loc"]
        kwargs = dict(
            query_start_loc_cpu=host["query_start_loc"].tolist(),
            start_pos_cpu=host["prefix_lens"].tolist(),
            max_depth=BENCH[-1],
            host_tables={},
            full_graph=object(),
        )

        def snapshot():
            return chain_pack.set_tree_chain_layout(*inputs, **kwargs)

        layout = snapshot()
        for name, src in zip(("parents", "num_nodes", "depths", "qsl"), inputs):
            torch.testing.assert_close(layout[name], src, rtol=0, atol=0)
            if (layout[name].data_ptr() == src.data_ptr()) != bool(int(os.environ[args.flag_env])):
                raise AssertionError("layout ownership mismatch")
        ops["snapshot"] = snapshot
    times = {}
    for key, op in ops.items():
        if args.mode == "joint_topk_race" and key != "merge":
            continue
        if args.mode == "op_b" and key == "merge":
            continue
        if args.mode == "op_a" and key == "reuse":
            continue
        for _ in range(10):
            op()
        torch.npu.synchronize()
        start = time.perf_counter_ns()
        for _ in range(args.iters):
            op()
        torch.npu.synchronize()
        times[NAMES[key]] = (time.perf_counter_ns() - start) / (1000 * args.iters)
    return times


def device_run(args, check):
    import torch_npu  # noqa: F401

    torch.npu.set_device(args.device)
    stream = torch.npu.Stream()
    cases = 0
    with torch.inference_mode(), torch.npu.stream(stream):
        if check:
            for shape in itertools.product((1, 12), (8, 9, 11, 16), (1, 2), (0, 64, 512, 1200), (4, 6, 8)):
                try:
                    exercise(shape, args, stream)
                except Exception as exc:
                    raise RuntimeError(f"shape={shape}: {exc}") from exc
                cases += 1
        times = measure(args) if not check else {}
    return dict(cases=cases, replays=cases * 2, us=times, device=torch.npu.get_device_name(args.device))


def summarize(samples):
    a, b = samples[::4] + samples[3::4], samples[1::4] + samples[2::4]
    ratios = [x / y for x, y in zip(a, b)]

    def stats(values):
        center = median(values)
        return dict(median_us=center, mad_us=median(abs(v - center) for v in values))

    speed = median(ratios)
    noise = median(abs(v - speed) for v in ratios)
    return dict(
        A=stats(a),
        B=stats(b),
        paired_speedup=speed,
        ratio_mad=noise,
        passed=speed - noise > 1 + MARGIN,
        samples_us=samples,
    )


def race(args, report):
    if not args.flag_env:
        report.update(device_run(args, True), passed=True)
        return
    # Fresh interpreters isolate cached environment decisions and graph pools.
    runs = report["runs"] = []
    checks = report["checks"] = []
    for index, arm in enumerate("01" + "0110" * args.rounds):
        env = dict(os.environ, **dict.fromkeys(FLAGS, "0"))
        env[args.flag_env] = arm
        cmd = [sys.executable, __file__, *sys.argv[1:], "--worker", "check" if index < 2 else "time"]
        child = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, text=True, check=True)
        line = next(s for s in reversed(child.stdout.splitlines()) if s.startswith("QA_RESULT="))
        (checks if index < 2 else runs).append(dict(arm=arm, **json.loads(line.split("=", 1)[1])))
    results = report["results"] = {k: summarize([run["us"][k] for run in runs]) for k in runs[0]["us"]}
    primary = dict(zip(FLAGS, (NAMES["merge"], NAMES["reuse"], NAMES["snapshot"])))[args.flag_env]
    report.update(primary=primary, passed=bool(results.get(primary, {}).get("passed")))
    if primary not in results:
        report["limitation"] = "No applicable primary operator. Architecture acceptance requires E2E evidence."


def self_test():
    if torch is None:
        import numpy as xp
    else:
        xp = torch
    data = xp.asarray([[0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE] * 8], dtype=xp.uint8)
    scales = xp.asarray([[127, 128, 126, 129]], dtype=xp.uint8)
    q = decode(data, scales, xp)
    assert q.tolist()[0] == [v * s for s in (1, 2, 0.5, 4) for v in VALUES * 2]
    heads = xp.stack((q[0], -q[0]))
    assert score(heads, heads, xp.asarray([2.0, -1.0], dtype=xp.float32)).tolist() == [11645.0, -5822.5]
    pool = candidates([-1, 0, 1, 2], [99, 3, 2, 99], 2, {1280: 4})
    assert pool == {0: 3, 1: 2, 1280: 4}
    check_top([1280, 0, 1] + [-1] * 509, 3, pool)
    tied = dict.fromkeys(range(K + 1), 1)
    tied[K] = 2
    check_top(list(range(1, K + 1)), K, tied)
    try:
        check_top(list(range(K)), K, tied)
    except AssertionError:
        pass
    else:
        raise AssertionError("missed mandatory winner")
    assert emit([8, 9, 11, 14], 127, 2) == [(0, 8, 63), (2, 11, 64)]
    assert summarize([101, 100, 100, 101] * 2)["passed"] is False
    assert summarize([110, 100, 100, 110] * 2)["passed"] is True
    for phase in range(3):
        parents, levels, counts, paths, winners, starts = topology(BENCH, phase)
        for i, path in enumerate(paths):
            r, node = divmod(i, BENCH[1])
            assert path[0] == i - node and len(path) <= BENCH[-1] + 1
            if 0 < node <= counts[r]:
                assert path[-2] - path[0] == parents[r][node - 1] and len(path) == levels[r][node - 1] + 1
        if torch is not None:
            host, paths = fixture(BENCH, phase, 4)
            expected, pools = reference(BENCH, host, paths)
            assert expected["fold"][0].shape == (108, 2)
            for pool in pools:
                best = sorted(pool, key=pool.get, reverse=True)[:K]
                check_top(best + [-1] * (K - len(best)), len(best), pool)
    print("CPU oracle PASS", xp.__name__, "full fixtures" if torch is not None else "shared math only")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-self-test", action="store_true")
    parser.add_argument("--flag-env", choices=FLAGS)
    parser.add_argument("--mode", choices=("all", "op_a", "op_b", "joint_topk_race"), default="all")
    parser.add_argument("--device", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--heads", type=int, default=64)
    parser.add_argument("--out", type=Path, default=Path("test_result.json"))
    parser.add_argument("--worker", choices=("check", "time"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.cpu_self_test:
        self_test()
        return
    if args.mode != "all":
        required = FLAGS[1] if args.mode == "op_b" else FLAGS[0]
        if args.flag_env is None:
            args.flag_env = required
        elif args.flag_env != required:
            parser.error("use --mode all for a cross-operator or ARCH flag run")
    if args.rounds < 2 or min(args.iters, args.heads) < 1:
        parser.error("need >=2 rounds and positive heads/iters")
    if args.worker:
        print("QA_RESULT=" + json.dumps(device_run(args, args.worker == "check")))
        return
    report = dict(
        schema="test_result/1",
        mode=args.mode,
        flag=args.flag_env,
        margin=MARGIN,
        shape=BENCH,
        heads=args.heads,
        rounds=args.rounds,
        iters=args.iters,
        device_id=args.device,
        passed=False,
    )
    try:
        race(args, report)
    except Exception as exc:
        report["error"] = repr(exc)
        raise
    finally:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(args.out, "PASS" if report["passed"] else "FAIL")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
