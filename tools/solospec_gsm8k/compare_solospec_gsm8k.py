# SPDX-License-Identifier: Apache-2.0
"""Audit B1 benchmark JSONL files and print paired GSM8K results as Markdown.

python compare_solospec_gsm8k.py --data test.jsonl ar.jsonl solospec.jsonl dspark.jsonl dflash.jsonl
"""

import argparse
import json
import math
import re
from pathlib import Path
from statistics import median

from gsm8k_data import SHA256, correct, final_number, load_rows
from solospec_metrics import FIELDS, acceptance


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_values(record, expected, label):
    for key, value in expected.items():
        actual = record[key]
        if type(value) is float:
            ok = type(actual) in (int, float) and math.isclose(actual, value, rel_tol=1e-9)
        else:
            ok = type(actual) is type(value) and actual == value
        require(ok, f"{label} {key} differs, expected {value!r}, got {actual!r}")


def common_config(header):
    """Compare every setting except the method-specific engine options."""
    shared = header.copy()
    method = shared.pop("method")
    engine = shared["engine"] = shared["engine"].copy()
    check_values(
        header,
        {
            "sha256": SHA256,
            "batch": 1,
            "temperature": 0,
            "prefix_caching": False,
            "enable_thinking": False,
        },
        "header",
    )
    check_values(
        engine,
        {
            "enable_prefix_caching": False,
            "gpu_memory_utilization": header["gpu_memory_utilization"],
            "enforce_eager": False,
        },
        "engine",
    )
    require(
        engine["model"] and engine["dtype"] and engine["tensor_parallel_size"] > 0,
        "invalid target",
    )
    require(
        engine["compilation_config"]["cudagraph_mode"] == "FULL_DECODE_ONLY",
        "unexpected graph mode",
    )
    require(method in ("ar", "solospec", "dspark", "dflash"), f"unknown method {method}")
    if method == "ar":
        require("speculative_config" not in engine, "AR cannot have a draft")
        require(
            engine.pop("worker_extension_cls").endswith(".SyntheticOnePassWorkerExtension"),
            "AR FA3 control missing",
        )
    else:
        spec = engine.pop("speculative_config")
        check_values(spec, {"method": method}, "draft")
        widths = (7, 15) if method == "solospec" else (7,)
        width = spec["num_speculative_tokens"]
        require(type(width) is int and width in widths, f"unsupported {method} verification width")
        if method == "solospec":
            opts = spec["speculator_options"]
            check_values(
                opts,
                {"use_fa3": True, "use_fa3_target": True, "use_draft_graph": True},
                "SoloSpec",
            )
            require(opts["pair_dir"], "missing SoloSpec adapter")
        else:
            require(spec["model"], "missing draft checkpoint")
            require(
                engine.pop("worker_extension_cls") == "gsm8k_probe.Gsm8kGraphProbe",
                "missing graph probe",
            )
            extra = engine["additional_config"] = engine["additional_config"].copy()
            require(extra.pop("qwen_spec_fa3") is True, "missing draft FA3 flag")
    return shared


def measured_replays(reports, tp, method):
    """Return the lowest measured replay count across ranks for each side."""
    require(isinstance(reports, list) and len(reports) == tp, "missing rank reports")
    require({r["rank"] for r in reports} == set(range(tp)), "unexpected TP ranks")
    for report in reports:
        require(report["phase"] == "measured", "unexpected graph probe phase")
        for side, dim, layers in (("target", 256, 16), ("draft", 128, 5)):
            info = report[side]
            count = info["replays"]
            width = 7 if side == "draft" and method == "dspark" else 8
            require(type(count) is int and count > 0, f"no {side} full graph replays")
            require(info["by_tokens"] == {str(width): count}, f"unexpected {side} replay widths")
            # The runner's target list also contains draft layers and GDN groups.
            groups = [
                g
                for g in info["groups"]
                if g["backend"] == "vllm_ascend.attention.flash_attention_v3.AscendFlashAttentionBackend"
                and g["cache_shape"][-1] == dim
            ]
            require(sum(g["layers"] for g in groups) == layers, f"unexpected {side} FA3 layer count")
            for g in groups:
                require(g["physical_block_size"] == 128, f"invalid {side} physical page")
                require(set(g["builder_block_sizes"]) == {128}, f"invalid {side} metadata page")
    return tuple(min(r[side]["replays"] for r in reports) for side in ("target", "draft"))


def read_run(path, data, baseline=None):
    status = path.with_suffix(".exit")
    if status.exists():
        require(status.read_text().strip() == "0", "unsuccessful process exit")
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").removesuffix("\n").split("\n")]
    require(
        len(records) >= 3 and all(isinstance(row, dict) for row in records),
        "incomplete JSONL",
    )
    header, *rows, summary = records
    config = common_config(header)
    start, count, limit = (header[k] for k in ("start", "count", "limit"))
    require(all(type(v) is int for v in (start, count, limit)), "invalid range type")
    require(
        0 <= start < start + count <= len(data) and limit > 0,
        "invalid data range or token budget",
    )
    require(len(rows) == count, f"expected {count} responses, got {len(rows)}")
    if baseline is None:
        require(header["method"] == "ar", "first file must be AR")
    else:
        reference = baseline["config"]
        for key in sorted(config.keys() | reference.keys()):
            require(
                key in config and key in reference and config[key] == reference[key],
                f"different {key}",
            )

    elapsed, lengths, hits, parsed, truncated = [], [], 0, 0, 0
    answers = []
    for i, row in enumerate(rows):
        index = start + i
        label = f"question {index}"
        check_values(row, {"index": index}, label)
        require(
            re.fullmatch("[a-f0-9]{64}", row["prompt_hash"]),
            f"{label} invalid prompt hash",
        )
        require(
            type(row["prompt_tokens"]) is int and row["prompt_tokens"] > 0,
            f"{label} invalid prompt length",
        )
        if baseline is not None:
            ref = baseline["rows"][i]
            check_values(row, {k: ref[k] for k in ("prompt_tokens", "prompt_hash")}, label)
        t, ids, text = row["elapsed"], row["tokens"], row["text"]
        require(
            type(t) in (int, float) and math.isfinite(t) and t > 0,
            f"{label} invalid elapsed time",
        )
        require(
            isinstance(ids, list) and 0 < len(ids) <= limit,
            f"{label} invalid token count",
        )
        require(
            all(type(tid) is int and tid >= 0 for tid in ids),
            f"{label} invalid token IDs",
        )
        require(
            row["finish"] in ("length", "stop") and isinstance(text, str),
            f"{label} invalid completion",
        )
        require(
            len(ids) + row["prompt_tokens"] <= config["engine"]["max_model_len"],
            f"{label} exceeds context",
        )
        answer = final_number(text)
        hit = correct(text, data[index]["answer"])
        check_values(row, {"correct": hit, "parsed": answer is not None}, label)
        answers.append(answer)
        hits += hit
        parsed += answer is not None
        truncated += row["finish"] == "length"
        elapsed.append(float(t))
        lengths.append(len(ids))

    seconds, total = sum(elapsed), sum(lengths)
    require(math.isfinite(seconds), "invalid elapsed sum")
    stats = {
        "completed": count,
        "correct": hits,
        "seconds": seconds,
        "tokens": total,
        "tokens_per_s": total / seconds,
        "median": median(elapsed),
        "truncated": truncated,
    }
    check_values(summary, stats, "summary")
    replays = None
    if header["method"] in ("dspark", "dflash"):
        replays = measured_replays(summary["graphs"], config["engine"]["tensor_parallel_size"], header["method"])
    metrics = summary["acceptance"]
    if header["method"] == "ar":
        require(metrics is None, "AR cannot have acceptance counters")
    else:
        require(all(type(metrics[k]) is int for k in FIELDS), "invalid acceptance counters")
        k = header["engine"]["speculative_config"]["num_speculative_tokens"]
        check_values(metrics, acceptance(dict.fromkeys(FIELDS, 0), metrics, k), "acceptance")
    return dict(
        method=header["method"],
        engine=header["engine"],
        config=config,
        rows=rows,
        answers=answers,
        parsed=parsed,
        p95=sorted(elapsed)[math.ceil(0.95 * count) - 1],
        metrics=metrics,
        replays=replays,
        **stats,
    )


def combine(shards):
    """Pool contiguous shards after validating every run against its local AR."""
    first = shards[0]
    start = first["config"]["start"]
    cursor = start
    for shard in shards:
        cfg = shard["config"]
        require(cfg["start"] == cursor, "gap, overlap or out-of-order shard")
        require(cfg == {**first["config"], "start": cursor, "count": cfg["count"]}, "shard settings changed")
        require(shard["engine"] == first["engine"], "engine settings changed between shards")
        cursor += cfg["count"]
    rows = [row for shard in shards for row in shard["rows"]]
    durations = sorted(r["elapsed"] for r in rows)
    seconds = sum(durations)
    tokens = sum(len(r["tokens"]) for r in rows)
    metrics = replays = None
    if first["metrics"] is not None:
        counters = {k: sum(s["metrics"][k] for s in shards) for k in FIELDS}
        k = first["engine"]["speculative_config"]["num_speculative_tokens"]
        metrics = acceptance(dict.fromkeys(FIELDS, 0), counters, k)
    if first["replays"] is not None:
        replays = tuple(sum(s["replays"][i] for s in shards) for i in range(2))
    return {
        "method": first["method"],
        "width": first["engine"].get("speculative_config", {}).get("num_speculative_tokens"),
        "config": {**first["config"], "count": len(rows)},
        "rows": rows,
        "answers": [a for s in shards for a in s["answers"]],
        "completed": len(rows),
        "correct": sum(s["correct"] for s in shards),
        "parsed": sum(s["parsed"] for s in shards),
        "truncated": sum(s["truncated"] for s in shards),
        "median": median(durations),
        "p95": durations[math.ceil(0.95 * len(rows)) - 1],
        "seconds": seconds,
        "tokens": tokens,
        "tokens_per_s": tokens / seconds,
        "metrics": metrics,
        "replays": replays,
    }


def label(run):
    return f"{run['method']} K{run['width']}" if run["width"] else run["method"]


def require_identical(runs):
    """Check complete greedy sequences, including early stops and length caps."""
    require(len(runs) > 1, "token comparison requires at least one run alongside AR")
    for run in runs[1:]:
        for ref, row in zip(runs[0]["rows"], run["rows"], strict=True):
            require(row["tokens"] == ref["tokens"], f"{label(run)} differs from AR on question {ref['index']}")


def markdown(runs):
    ar = runs[0]
    n, cfg = ar["completed"], ar["config"]
    print(f"GSM8K main test · B1 · n={n} · start={cfg['start']} · max_tokens={cfg['limit']}\n")
    print("| Method | E2E s | Speedup | P50 s | P95 s | Output tokens | Tokens/s | Identical IDs | Matched speedup |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for run in runs:
        same = [(a, b) for a, b in zip(ar["rows"], run["rows"], strict=True) if a["tokens"] == b["tokens"]]
        matched = "—"
        if same:
            ratio = sum(a["elapsed"] for a, _ in same) / sum(b["elapsed"] for _, b in same)
            matched = f"{ratio:.3f}×"
        print(
            f"| {label(run)} | {run['seconds']:.3f} | {ar['seconds'] / run['seconds']:.3f}× | "
            f"{run['median']:.3f} | {run['p95']:.3f} | {run['tokens']} | {run['tokens_per_s']:.2f} | "
            f"{len(same)}/{n} | {matched} |"
        )
    print("\n| Method | Strict accuracy | Parsed | Length stops | Same parsed answer as AR | Draft acceptance | τ |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for run in runs:
        same = sum(a is not None and a == b for a, b in zip(ar["answers"], run["answers"], strict=True))
        metrics = run["metrics"]
        extra = f"{metrics['draft_acceptance_rate']:.2%} | {metrics['tau']:.3f}" if metrics else "— | —"
        print(
            f"| {label(run)} | {run['correct']}/{n} ({run['correct'] / n:.2%}) | "
            f"{run['parsed']}/{n} | {run['truncated']}/{n} | {same}/{n} | {extra} |"
        )
    print(
        "\nSpeedup = sum of AR request times / sum of method request times. "
        "Matched speedup uses only pairs with identical output token IDs. P95 uses nearest rank."
    )
    if any(run["replays"] is not None for run in runs):
        print("\nMeasured full graph replays (sum of per-shard TP minima, target / draft):\n")
        for run in runs:
            counts = run["replays"]
            values = f"{counts[0]} / {counts[1]}" if counts is not None else "unprobed"
            print(f"- {run['method']} {values}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--full", action="store_true", help="Require all 1,319 test questions and exit files")
    parser.add_argument("--require-identical", action="store_true", help="Fail on any output token mismatch with AR")
    parser.add_argument(
        "results",
        type=Path,
        nargs="+",
        help="AR first, followed by the comparison runs",
    )
    args = parser.parse_args()
    groups = []
    path = args.data
    try:
        data = load_rows(path)
        for path in args.results:
            if args.full:
                require(path.with_suffix(".exit").is_file(), "missing process exit")
            with path.open(encoding="utf-8") as stream:
                if json.loads(stream.readline())["method"] == "ar":
                    groups.append([])
            require(groups, "first file must be AR")
            runs = groups[-1]
            run = read_run(path, data, runs[0] if runs else None)
            require(
                all(r["method"] != run["method"] for r in runs),
                f"duplicate method {run['method']}",
            )
            runs.append(run)
        order = [r["method"] for r in groups[0]]
        for group in groups:
            require([r["method"] for r in group] == order, "different methods or order across shards")
        runs = [combine(column) for column in zip(*groups, strict=True)]
        if args.full:
            require(runs[0]["config"]["start"] == 0 and runs[0]["completed"] == len(data), "incomplete test split")
        if args.require_identical:
            require_identical(runs)
    except (
        OSError,
        KeyError,
        TypeError,
        AttributeError,
        ValueError,
        OverflowError,
        IndexError,
    ) as exc:
        parser.error(f"{path} — {exc}")
    markdown(runs)


if __name__ == "__main__":
    main()
