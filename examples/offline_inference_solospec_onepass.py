# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Verify experimental B1 SoloSpec Q64 via a named worker RPC on idle TP4 A3 workers.

The adapter and scorer are synthetic. This is a correctness test, not a
throughput or model quality benchmark. No external adapter is required.
"""

import argparse
import json
from pathlib import Path

from vllm import LLM, SamplingParams

from vllm_ascend.solospec.routing import ONEPASS_WORKER_EXTENSION


def main(args):
    llm = LLM(
        model=args.model,
        tensor_parallel_size=4,
        worker_extension_cls=ONEPASS_WORKER_EXTENSION,
        language_model_only=True,
        dtype="bfloat16",
        trust_remote_code=True,
        enforce_eager=True,
        enable_prefix_caching=False,
        max_model_len=4096,
        max_num_seqs=2,
        max_num_batched_tokens=1024,
        gpu_memory_utilization=0.55,
        compilation_config={"mode": 0, "cudagraph_mode": "NONE"},
        additional_config={"ascend_compilation_config": {"fuse_qknorm_rope": False}},
    )
    try:
        _run(llm, args)
    finally:
        # Allow HCCL and compiler subprocesses to exit before the parent
        # process manager tears down shared-memory queues.
        llm.llm_engine.engine_core.shutdown(timeout=60)


def _run(llm, args):
    prompt = llm.get_tokenizer().encode(args.prompt)
    if not prompt or not 0 <= args.prefix <= 4096:
        raise ValueError("Expected a nonempty prompt and prefix length within 4096 tokens")
    if args.prefix:
        prompt = (prompt * (args.prefix // len(prompt) + 1))[: args.prefix]
    if args.generate_only:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        workers = llm.collective_rpc(
            "generate_synthetic_onepass",
            kwargs=dict(prompt=prompt, limit=args.limit, graph=args.graph, stop_token_ids=args.stop_id),
        )
        passed = sorted(w["rank"] for w in workers) == [0, 1, 2, 3] and all(
            w["ids"] == workers[0]["ids"] and w["replays"] == (w["rounds"] if args.graph else 0) for w in workers
        )
        args.out.write_text(json.dumps(dict(workers=workers, ranks_agree=passed), indent=2), encoding="utf-8")
        if not passed:
            raise RuntimeError("One-Pass rank disagreement or replay mismatch")
        print(llm.get_tokenizer().decode(workers[0]["ids"]))
        return
    if args.stop_id:
        raise ValueError("--stop-id requires --generate-only")
    if args.limit < 5 or len(prompt) + args.limit + 31 > 4096:
        raise ValueError("Use at least 5 outputs and reserve 31 positions for draft rows")
    params = SamplingParams(temperature=0.0, max_tokens=args.limit, ignore_eos=True)

    def ar():
        return list(llm.generate([{"prompt_token_ids": prompt}], params, use_tqdm=False)[0].outputs[0].token_ids)

    result = dict(passed=False, prompt_ids=prompt, graph=args.graph, ar=ar())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    try:
        workers = llm.collective_rpc(
            "verify_synthetic_onepass",
            kwargs=dict(prompt=prompt, limit=args.limit, graph=args.graph, branch=result["ar"]),
        )
        result.update(workers=workers, after=ar())
        passed = sorted(w["rank"] for w in workers) == [0, 1, 2, 3] and result["ar"] == result["after"]
        for w in workers:
            rounds = sum(len(w[key]["trace"]) for key in ("normal", "branch"))
            passed &= (
                w["isolation"]["passed"]
                and w["adapter"]["projections"] == 176
                and w["synthetic_head"]
                and w["pending"] == result["ar"][0]
                and (not args.graph or w["graph_matches_eager"] == {"normal": True, "branch": True})
                and w["full_attention"] == 16
                and w["gdn"] == 48
                and w["replays"] == (rounds if args.graph else 0)
                and w["normal"]["ids"] == w["branch"]["ids"] == result["ar"]
                and tuple(w["branch"]["trace"][0]["accepted"]) == (0, 2, 5)
                and w["normal"]["trace"][0]["next_valid"] == 32
                and w["normal"] == workers[0]["normal"]
                and w["branch"] == workers[0]["branch"]
            )
        result["passed"] = passed
    finally:
        args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("One-Pass validation", args.out, result["passed"], flush=True)
    if not result["passed"]:
        raise RuntimeError("One-Pass validation failed, inspect rank traces")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--prompt", default="Write a Python implementation of iterative quicksort.\n\n```python\n")
    parser.add_argument("--limit", type=int, default=12)
    parser.add_argument("--prefix", type=int, default=0)
    parser.add_argument("--graph", action="store_true")
    parser.add_argument("--generate-only", action="store_true", help="Skip AR and forced-branch checks")
    parser.add_argument("--stop-id", type=int, action="append", default=[], help="Stop after emitting this ID")
    main(parser.parse_args())
