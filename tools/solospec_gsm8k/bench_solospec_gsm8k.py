# SPDX-License-Identifier: Apache-2.0
"""B1 offline GSM8K benchmark. Use a fresh process per method and unique output stem."""

import argparse
import hashlib
import json
import time
from pathlib import Path
from statistics import median

from gsm8k_data import SHA256, correct, final_number, load_rows, prompt
from solospec_metrics import acceptance, llm_snapshot

METHODS = ("ar", "solospec", "dspark", "dflash")


def configuration(method, root, *, solospec_k=None):
    if solospec_k is not None and (method != "solospec" or type(solospec_k) is not int or solospec_k not in (7, 15)):
        raise ValueError("--solospec-k requires --method solospec and a width of 7 or 15")
    if method == "ar":
        # Only select target FA3. Neither synthetic RPC is called.
        from vllm_ascend.solospec.routing import ONEPASS_WORKER_EXTENSION

        return {"worker_extension_cls": ONEPASS_WORKER_EXTENSION}
    if method == "solospec":
        spec = {
            "method": method,
            "num_speculative_tokens": 7 if solospec_k is None else solospec_k,
            "speculator_options": {
                "pair_dir": str(root / "Qwen3.8-27B-SoloSpec"),
                "draft_block_size": 32,
                "use_fused_ops": True,
                "use_litetree_chain": True,
                "slice_lm_head": True,
                "use_fa3": True,
                "use_fa3_target": True,
                "use_draft_graph": True,
            },
        }
    elif method == "dspark":
        from gsm8k_dspark import spec_config

        spec = spec_config(str(root / "Qwen3.8-27B-DSpark"), 7)
    else:
        from gsm8k_dflash import spec_config

        spec = spec_config(str(root / "Qwen3.8-27B-DFlash2"), 7)
    return {"speculative_config": spec}


def run(args):
    rows = load_rows(args.data)
    if not 0 <= args.start < args.start + args.count <= len(rows):
        raise ValueError("Invalid sample range")
    from vllm import LLM, SamplingParams

    root = args.model_root.resolve(strict=True)
    opts = configuration(args.method, root, solospec_k=args.solospec_k)
    cfg = dict(
        model=str(root / "weight/Qwen3.8-27B"),
        tensor_parallel_size=4,
        dtype="bfloat16",
        trust_remote_code=True,
        language_model_only=True,
        enable_prefix_caching=False,
        max_num_seqs=4,
        max_model_len=4096,
        max_num_batched_tokens=1024,
        gpu_memory_utilization=0.72,
        enforce_eager=False,
        disable_log_stats=False,
        use_replayssm=False,
        compilation_config={
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "mode": 3,
            "pass_config": {"enable_qk_norm_rope_fusion": False},
        },
        additional_config={"ascend_compilation_config": {"fuse_qknorm_rope": False}},
        **opts,
    )
    spec = opts.get("speculative_config")
    probe = args.method in ("dspark", "dflash")
    if probe:
        cfg["additional_config"]["qwen_spec_fa3"] = True
        cfg["worker_extension_cls"] = "gsm8k_probe.Gsm8kGraphProbe"
    header = {
        "method": args.method,
        "sha256": SHA256,
        "count": args.count,
        "start": args.start,
        "batch": 1,
        "limit": args.limit,
        "enable_thinking": False,
        "temperature": 0,
        "prefix_caching": False,
        "gpu_memory_utilization": 0.72,
        "engine": cfg,
    }
    args.out.parent.mkdir(exist_ok=True, parents=True)

    def write(f, record):
        f.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        f.flush()

    with args.out.open("x", encoding="utf-8") as f:
        write(f, header)
        llm = LLM(**cfg)
        try:
            tok = llm.get_tokenizer()

            def inspect_graphs(phase):
                if probe:
                    reports = llm.collective_rpc("gsm8k_graph_probe", args=(phase,))
                    print("GSM8K_PROBE", phase, json.dumps(reports), flush=True)
                    return reports

            inspect_graphs("install")

            def render(q):
                return tok.apply_chat_template(
                    [{"role": "user", "content": prompt(q)}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )

            sp = SamplingParams(temperature=0, max_tokens=args.limit, ignore_eos=False)
            warm = SamplingParams(temperature=0, max_tokens=24, ignore_eos=True)
            for repeat in (1, 55):
                llm.generate(
                    [render("There are six blue pencils. " * repeat + "How many pencils?")], warm, use_tqdm=False
                )
            inspect_graphs("warmup")
            before = llm_snapshot(llm) if spec else None
            timings = []
            hits = total = truncated = 0
            for i in range(args.start, args.start + args.count):
                row = rows[i]
                question = render(row["question"])
                t = time.perf_counter()
                resp = llm.generate([question], sp, use_tqdm=False)[0]
                elapsed = time.perf_counter() - t
                out = resp.outputs[0]
                if not out.token_ids or out.finish_reason not in ("stop", "length"):
                    raise RuntimeError(f"Invalid request {i}, finish={out.finish_reason}")
                timings.append(elapsed)
                hit = correct(out.text, row["answer"])
                hits += int(hit)
                truncated += int(out.finish_reason == "length")
                total += len(out.token_ids)
                write(
                    f,
                    {
                        "index": i,
                        "elapsed": elapsed,
                        "correct": hit,
                        "parsed": final_number(out.text) is not None,
                        "finish": out.finish_reason,
                        "prompt_tokens": len(resp.prompt_token_ids),
                        "prompt_hash": hashlib.sha256(json.dumps(list(resp.prompt_token_ids)).encode()).hexdigest(),
                        "tokens": list(out.token_ids),
                        "text": out.text,
                    },
                )
                print("GSM8K", i, len(out.token_ids), out.finish_reason, round(elapsed, 3), hit, flush=True)
            delta = acceptance(before, llm_snapshot(llm), spec["num_speculative_tokens"]) if spec else None
            summary = {
                "graphs": inspect_graphs("measured"),
                "completed": len(timings),
                "correct": hits,
                "seconds": sum(timings),
                "median": median(timings),
                "tokens": total,
                "tokens_per_s": total / sum(timings),
                "truncated": truncated,
                "acceptance": delta,
            }
            write(f, summary)
            print("GSM8K COMPLETE", {k: v for k, v in summary.items() if k != "graphs"}, flush=True)
        finally:
            llm.llm_engine.engine_core.shutdown(timeout=60)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--method", choices=METHODS, required=True)
    p.add_argument("--solospec-k", type=int, choices=(7, 15), help="Two-Pass draft tokens per step (default 7)")
    p.add_argument("--model-root", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--count", type=int, default=32)
    p.add_argument("--limit", type=int, default=512)
    args = p.parse_args()
    if args.solospec_k is not None and args.method != "solospec":
        p.error("--solospec-k requires --method solospec")
    run(args)
