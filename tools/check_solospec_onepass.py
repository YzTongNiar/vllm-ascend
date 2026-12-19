# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Audit local B1 One-Pass .json/.log/.exit triplets. No accelerator imports.

python tools/check_solospec_onepass.py results --run eager graph127 --require-cross-page
"""

import argparse
import json
import math
import re
from pathlib import Path


def check(ok, where):
    if not ok:
        raise ValueError(where)


def tokens(ids, where, ref=None):
    check(isinstance(ids, list) and ids, f"{where} empty IDs")
    if ref is not None:
        check(len(ids) == len(ref), f"{where} length {len(ids)} expected {len(ref)}")
    for i, t in enumerate(ids):
        check(type(t) is int and 0 <= t < 248320, f"{where} token[{i}] invalid ID {t}")
        if ref is not None:
            check(t == ref[i], f"{where} token[{i}] {t} expected {ref[i]}")


def tree(row, committed, where):
    ids, parents, valid = row["next_tree"], row["parents"], row["next_valid"]
    tokens(ids, where + " next_tree")
    check(len(ids) == len(parents) == 32 and ids[0] == row["bonus"] and parents[0] == -1, where + " tree root/size")
    # A single live tape row has 20 root children. Two rows suffice to fill the budget.
    live = max(0, 31 - committed)
    check(type(valid) is int and valid == (32 if live >= 2 else 1 + 20 * live), where + " next_valid")
    depths, children = [0], [set() for _ in ids]
    for i, p in enumerate(parents[1:], 1):
        node = f"{where} node[{i}]"
        check(type(p) is int and 0 <= p < i, node + " parent")
        depths.append(depths[p] + 1)
        if i >= valid:
            check(ids[i] == 248063 and p == (i - 1) // 20, node + " padding")
        else:
            check(depths[i] <= live and ids[i] != 248063, node + " invalid proposal")
            check(ids[i] not in children[p] and len(children[p]) < 20, node + " duplicate or excess child")
            children[p].add(ids[i])


def trace(worker, key, prefix, ar, reference):
    where = f"rank={worker['rank']} {key}"
    tokens(worker[key]["ids"], where, ar)
    rows = worker[key]["trace"]
    check(rows and len(rows) == len(reference), where + " round count")
    offset = 0  # Output index of the pending root, already emitted.
    for n, row in enumerate(rows):
        loc = f"{where} round={n} token[{offset}]"
        missing = {"prefix", "accepted", "bonus", "next_valid", "next_tree", "parents", "carry"} - row.keys()
        check(not missing, f"{loc} missing {sorted(missing)}")
        check(row["prefix"] == prefix + offset, loc + " prefix")
        path = [0]
        if n == 0 and key == "branch":
            path = [0, 2, 5]
        elif n:
            prev = rows[n - 1]
            for i in range(1, prev["next_valid"]):
                j = offset + len(path)
                if j >= len(ar) - 1:  # Leave room for the bonus.
                    break
                if prev["parents"][i] == path[-1] and prev["next_tree"][i] == ar[j]:
                    path.append(i)
        check(row["accepted"] == path, f"{loc} accepted {row['accepted']} expected {path}")
        offset += len(path)
        check(offset < len(ar) and row["bonus"] == ar[offset], f"{loc} bonus token[{offset}]")
        tree(row, len(path), loc)
        digest = row["carry"]
        check(
            isinstance(digest, str) and re.fullmatch("[0-9a-f]{64}", digest) and int(digest, 16), loc + " carry SHA256"
        )
        for field in ("carry", "next_tree", "parents"):
            check(row[field] == reference[n][field], f"{loc} {field} differs from rank=0")
    check(offset == len(ar) - 1, f"{where} committed {offset} expected {len(ar) - 1}")
    # Only a prefix consumed by another forward proves replay on the next physical page.
    return (rows[-1]["prefix"] - 1) // 128 > (prefix - 1) // 128


def audit(path):
    status = path.with_suffix(".exit").read_text().strip()
    check(path.exists(), f"missing JSON, exit={status}")
    data = json.loads(path.read_text(encoding="utf-8"))
    log = path.with_suffix(".log").read_text(encoding="utf-8", errors="replace")
    log = re.sub(r"\x1b\[[0-9;]*m", "", log)
    check("workers" in data, f"no worker data, exit={status}")
    workers = sorted(data["workers"], key=lambda w: w["rank"])
    check([w["rank"] for w in workers] == list(range(4)), "expected exactly ranks 0..3")
    generate = "ranks_agree" in data and "ar" not in data
    crossed = set()
    if not generate:
        ar, prompt, graph = data["ar"], data["prompt_ids"], data["graph"]
        tokens(prompt, "prompt")
        tokens(ar, "AR")
        tokens(data["after"], "AR after restore", ar)
        check(len(ar) >= 5 and len(prompt) + len(ar) + 31 <= 4096 and type(graph) is bool, "budget or graph flag")
    for w in workers:
        loc = f"rank={w['rank']}"
        if generate:
            tokens(w["ids"], loc, workers[0]["ids"])
            rounds = w["rounds"]
            check(w["synthetic"] and rounds <= len(w["ids"]) - 1 <= rounds * 32, loc + " rounds")
            check(
                w["replays"] in (0, rounds) and (rounds, w["replays"]) == (workers[0]["rounds"], workers[0]["replays"]),
                loc + " replay count",
            )
            continue
        check(w["model_runner"] == "NPUModelRunner" and "flash_attn_npu_3" in w["fa3"], loc + " MRV2/FA3")
        check(w["full_attention"] == 16 and w["gdn"] == 48 and w["pending"] == ar[0], loc + " backbone/pending")
        a, iso = w["adapter"], w["isolation"]
        check(
            w["synthetic_head"] is True and a["synthetic"] is True and a["projections"] == 176,
            loc + " synthetic modules",
        )
        check(a["logical_params"] == 401629184 and a["local_params"] == 217389056, loc + " LoRA size")
        check(a["shared_seed"] == 1234 and a["shard_seed"] == 5678 + w["rank"], loc + " LoRA seed")
        check(
            iso["passed"] is True and iso["protected_diff"] == 0 and 0 < iso["draft_diff"] < math.inf,
            loc + " isolation",
        )
        rounds = 0
        for key in ("normal", "branch"):
            if trace(w, key, len(prompt), ar, workers[0][key]["trace"]):
                crossed.add(key)
            rounds += len(w[key]["trace"])
            if graph:
                check(w["graph_matches_eager"][key] is True, f"{loc} {key} graph/eager mismatch")
        check(w["replays"] == (rounds if graph else 0), loc + " replay count")
    check(status == "0", f"exit={status}")
    for marker in (
        "Qwen3.8-27B",
        "dtype=torch.bfloat16",
        "tensor_parallel_size=4",
        "Loading weights took",
        "synthetic LoRA logical=401,629,184",
    ):
        check(marker in log, "missing log evidence " + marker)
    for marker in ("Using Ascend FA3 attention backend", "Model loading took"):
        ranks = set(re.findall(r"Worker_TP([0-3])\b.*" + re.escape(marker), log))
        check(ranks == set("0123"), f"{marker} missing TP ranks {sorted(set('0123') - ranks)}")
    if "force killing remaining process" in log or "leaked shared_memory" in log:
        print(path.stem, "WARNING vLLM forced cleanup or resource tracker warning during shutdown")
    if generate:
        check(data["ranks_agree"] is True, "generate-only rank disagreement")
        print(path.stem, "GENERATE-ONLY diagnostic, excluded from acceptance", len(workers[0]["ids"]), "tokens")
        return False
    check(
        data["passed"] is True and re.search(r"One-Pass validation .*" + re.escape(path.name) + r" True\b", log),
        "missing successful validation for " + path.name,
    )
    print(
        path.stem,
        "PASS",
        "graph+eager" if graph else "eager",
        f"prefix={len(prompt)} AR={len(ar)}",
        f"rounds/rank={rounds} replays/rank={workers[0]['replays']} cross-page={sorted(crossed)}",
    )
    return graph and len(crossed) == 2


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Run directory or a single JSON")
    parser.add_argument("--run", nargs="+", action="extend", help="Run names without extensions")
    parser.add_argument("--require-cross-page", action="store_true", help="Require replay across pages on both paths")
    args = parser.parse_args()
    if args.run:
        paths = [args.root / (name.removesuffix(".json") + ".json") for name in args.run]
    elif args.root.is_dir():
        paths = sorted(p for p in args.root.glob("*.json") if p.stem != "ref" and not p.stem.startswith("ref_"))
    else:
        paths = [args.root]
    if not paths:
        parser.error("no One-Pass runs found")
    failed = crossed = False
    for path in paths:
        try:
            crossed |= audit(path)
        except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError) as exc:
            failed = True
            print(path.stem, "FAIL", exc)
    if args.require_cross_page and not crossed:
        print("FAIL no graph run replayed both normal and branch across a 128-token page boundary")
        failed = True
    raise SystemExit(int(failed))
