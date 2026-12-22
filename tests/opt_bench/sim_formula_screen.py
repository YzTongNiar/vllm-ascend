# SPDX-License-Identifier: Apache-2.0
"""Optimistic fused work ledgers for the harness timing fixture.

Int8 spans describe bytes, including metadata, independent of arithmetic dtype.
Count useful FP32 dots only. Exclude implementation-dependent spills, sorting
comparisons, redundant reads and launch overhead. Integer address math is not
FP32 work. 9579 is a screening proxy, not a device measurement on 958d.
"""

import argparse
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

SHAPE = (12, 16, 2, 1200, 8)
HARDWARE = "Ascend950PR_9579"


def ledger(name, equations, reads, writes, dots=0):
    def tensors(spans):
        return [dict(name=k, dtype="int8", shape=[v]) for k, v in spans.items()]

    return dict(
        name=name,
        equations=equations,
        inputs=tensors(reads),
        outputs=tensors(writes),
        matrix_flops=[["fp32", dots * 256]] if dots else [],
        vector_ops_fp32=3 * dots,
    )


def formulas(heads):
    b, width, ratio, start, depth = SHAPE
    n = b * width
    # Nodes 1..8 form a chain, 9..15 branch from (node + request) % 8.
    levels = [i if i <= depth else 1 + (i + r) % depth for r in range(b) for i in range(width)]
    pairs = sum((start + d + 1) // ratio - start // ratio for d in levels)
    unique = sum((start + d + 1) % ratio == 0 for d in levels)
    copied = b * ((start + depth + 1) // ratio - start // ratio)
    columns = 10
    return [
        ledger(
            "merge_a5_tree_indexer_topk",
            ["score = sum_h(relu(dot(q_h,k))*w_h)", "indices,length = top512(valid_prefix + emitting_ancestors)"],
            dict(
                query=n * heads * 68,
                weights=n * heads * 4,
                private_keys=unique * 68,
                prefix=n * 512 * 8,
                metadata=n * 20 + b * 12 + pairs * 8,
            ),
            dict(selection=n * 513 * 4),
            pairs * heads,
        ),
        ledger(
            "commit_packed_scratch_rows_direct",
            ["history[accepted] = scratch[winner_path]"],
            dict(
                descriptors=2 * b * 12 * 8,
                winners=b * 8,
                active=b,
                depths=b * 8,
                paths=b * (depth + 1) * 12,
                pages=b * 4,
                scratch=copied * 68,
            ),
            dict(history=copied * 68),
        ),
        ledger(
            "build_a5_scratch_write_slots",
            ["flat,coords = emit(page,lane+local,start,depth)"],
            dict(req=n * 8, starts=n * 4, levels=n * 8, layout=b * 12),
            dict(flat=n * 8, coords=n * 8),
        ),
        ledger(
            "build_a5_verify_block_table",
            ["verify = concat(history,scratch_page)"],
            dict(history=b * columns * 4, pages=b * 4),
            dict(verify=b * (columns + 1) * 4),
        ),
    ]


def validate(doc):
    # Strict subset of formula-score's explicit ledger grammar.
    if set(doc) != {"name", "equations", "inputs", "outputs", "matrix_flops", "vector_ops_fp32"}:
        raise ValueError("unexpected ledger fields")
    if not isinstance(doc["equations"], list) or not doc["equations"]:
        raise ValueError("missing equations")
    if not all(isinstance(v, str) and v.strip() for v in [doc["name"], *doc["equations"]]):
        raise ValueError("invalid name or equation")
    names = set()
    for key in ("inputs", "outputs"):
        if not isinstance(doc[key], list) or not doc[key]:
            raise ValueError(key)
        for item in doc[key]:
            if (
                set(item) != {"name", "dtype", "shape"}
                or item["dtype"] != "int8"
                or not isinstance(item["name"], str)
                or not item["name"]
                or item["name"] in names
                or not isinstance(item["shape"], list)
                or len(item["shape"]) != 1
                or type(item["shape"][0]) is not int
                or item["shape"][0] <= 0
            ):
                raise ValueError(item)
            names.add(item["name"])
    if type(doc["vector_ops_fp32"]) is not int or doc["vector_ops_fp32"] < 0:
        raise ValueError("vector_ops_fp32")
    if not isinstance(doc["matrix_flops"], list):
        raise ValueError("matrix_flops")
    for dtype, work in doc["matrix_flops"]:
        if dtype != "fp32" or type(work) is not int or work <= 0:
            raise ValueError("matrix_flops")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("formula_screen"))
    parser.add_argument("--arm", choices=["A", "B"], default="B")
    parser.add_argument("--dry-run", action="store_true")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--results", type=Path)
    source.add_argument("--measured-us", type=float, help="single measurement, requires --kernel")
    parser.add_argument("--kernel", choices=[f["name"] for f in formulas(64)])
    parser.add_argument("--heads", type=int, default=64)
    args = parser.parse_args()
    if args.measured_us is not None and not args.kernel:
        parser.error("select --kernel for a single measurement")
    if not args.dry_run and args.measured_us is None and not args.results:
        parser.error("provide --results or --kernel with --measured-us")
    runs = None
    if args.results:
        report = json.loads(args.results.read_text(encoding="utf-8"))
        if report["schema"] != "test_result/1" or tuple(report["shape"]) != SHAPE:
            parser.error("incompatible shape or result schema")
        args.heads, runs = report["heads"], report["results"]
    if args.heads < 1:
        parser.error("heads must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    cards = {}
    status = 0
    launcher = ["mindie-sim"]
    if not args.dry_run and not shutil.which("mindie-sim"):
        launcher = [sys.executable, "-m", "mindie_agent.sim"]
    for doc in formulas(args.heads):
        name = doc["name"]
        if args.kernel and name != args.kernel:
            continue
        path = args.out / (name + ".json")
        path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
        validate(json.loads(path.read_text(encoding="utf-8")))
        if runs is not None and name not in runs:
            print("unmeasured", name)
            continue
        us = args.measured_us if runs is None else runs[name][args.arm]["median_us"]
        if us is not None and (not math.isfinite(us) or us <= 0):
            parser.error("invalid measured duration")
        if args.dry_run:
            print("validated", name)
            continue
        cmd = [
            *launcher,
            "formula-score",
            "--hardware",
            HARDWARE,
            "--formula-json",
            str(path),
            "--measured-us",
            str(us),
            "--json",
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True)
        except FileNotFoundError:
            parser.error("mindie-sim missing from PATH. Use --dry-run for offline validation.")
        if proc.returncode and not proc.stdout.strip():
            parser.error(proc.stderr.strip() + " (use --dry-run for offline validation)")
        try:
            raw = json.loads(proc.stdout)
            card = raw.get("payload", raw)
            if not isinstance(card, dict) or not {"verdict", "mfu", "mbu", "hbm_floor_us"} <= card.keys():
                raise ValueError("missing scorecard")
        except (ValueError, AttributeError):
            card = dict(error=proc.stderr, stdout=proc.stdout)
            status = 1
        cards[name] = dict(exit_code=proc.returncode, measured_us=us, card=card)
        status = status or proc.returncode
        print(name, {k: card.get(k) for k in ("verdict", "mfu", "mbu", "hbm_floor_us", "physics_consistent")})
    if not args.dry_run:
        if not cards:
            parser.error("no matching timings")
        (args.out / "scorecards.json").write_text(json.dumps(cards, indent=2), encoding="utf-8")
    return status


if __name__ == "__main__":
    sys.exit(main())
