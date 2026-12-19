# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU differential check of the packed SoloSpec proposal against external Qwen reference files.

Use --head path/to/head.py --runtime path/to/qwen_onepass_runtime.py --repo path/to/vllm-ascend.
Only the checkpoint loader is replaced in PackedTree. The reference scorer,
alignment and heap execute directly. The separate carry oracle follows the
shared sglang-solospec.patch, which is outside the reference PackedTree API.
"""

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F

VOCAB = 248320
HIDDEN = 5120
DEPTH = 31
MASK = 248063


def load_source(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_modules(paths):
    head = load_source("reference_head", paths["head"])
    # The upstream runtime imports from a bare 'head' module. The candidate
    # imports only two heap/rank helpers. Loading them directly avoids NPU setup.
    with patch.dict(sys.modules, {"head": head}):
        runtime = load_source("reference_runtime", paths["runtime"])
    helpers = load_source("candidate_litetree", paths["litetree"])
    with patch.dict(sys.modules, {"vllm_ascend.solospec.litetree": helpers}):
        candidate = load_source("candidate_head", paths["candidate"])
    if runtime.OnePassScorer is not head.OnePassScorer or (head.DEPTH, head.K, head.MASK_ID) != (DEPTH, 20, MASK):
        raise ValueError("Unexpected Qwen one-pass reference")
    return runtime, candidate


def trace_call(scorer, run):
    """Observe aligned rows and the inputs and outputs of every linear projection."""
    trace = {}
    score = scorer.scores
    linear = F.linear
    names = {id(value): name for name, value in scorer.weights.items()}

    def record_linear(x, weight, bias=None):
        name = names[id(weight)]
        trace[name + ".input"] = x
        result = linear(x, weight, bias)
        trace[name + ".output"] = result
        return result

    def record_scores(*args):
        trace.update(zip(("ids", "lp", "none_lp", "hidden", "live", "root"), args, strict=True))
        with patch.object(F, "linear", record_linear):
            trace["scores"] = score(*args)
        return trace["scores"]

    with patch.object(scorer, "scores", record_scores):
        tree = run()
    if len(trace) != 25:
        raise AssertionError(f"Expected six scorer inputs, nine linear projections and scores, got {list(trace)}")
    return tree, trace


def carry_oracle(logits, embedding, committed):
    # draft_soft, out_k=8, temperature=1. Normalize before shifting and
    # pad the tail with a unit-mass MASK. Accumulate in the embedding dtype.
    rows = logits.float().clone()
    rows[:, MASK] = -torch.inf
    values, indices = torch.topk(rows, 8, dim=-1)
    weights = torch.softmax(values, dim=-1)
    ids = torch.full_like(indices, MASK)
    probs = torch.zeros_like(weights)
    probs[:, 0] = 1.0
    count = max(DEPTH - committed, 0)
    ids[:count] = indices[committed:]
    probs[:count] = weights[committed:]
    sparse = embedding[ids]
    return ids, probs, (sparse * probs.to(sparse.dtype).unsqueeze(-1)).sum(dim=-2)


def check_case(runtime, candidate, embedding, logits, hidden, committed, bonus, variant):
    # The real PackedTree constructor checks the full BF16 vocabulary geometry.
    with patch.object(runtime, "load_file", return_value=candidate.weights):
        reference = runtime.PackedTree(embedding, ".")
    expected, ref = trace_call(
        reference.scorer, lambda: reference.build(logits.clone(), hidden.clone(), committed, bonus)
    )
    original_logits, original_hidden = logits.clone(), hidden.clone()
    proposal, got = trace_call(candidate, lambda: candidate.propose(logits, hidden, committed, bonus))
    if not torch.equal(logits, original_logits) or not torch.equal(hidden, original_hidden):
        raise AssertionError("Candidate changed caller-owned draft outputs")
    ref["carry_ids"], ref["carry_probs"], ref["carry_embedding"] = carry_oracle(logits, embedding, committed)
    got["carry_ids"] = proposal.top8_ids
    got["carry_probs"] = proposal.top8_probs
    got["carry_embedding"] = candidate.embed_carry(proposal.top8_ids, proposal.top8_probs)
    if ref.keys() != got.keys():
        raise AssertionError(f"Different trace fields: {ref.keys() ^ got.keys()}")
    errors = {}
    for name, x in ref.items():
        y = got[name]
        if (x.shape, x.dtype) != (y.shape, y.dtype):
            raise AssertionError(f"{name} shape/dtype mismatch: {x.shape} {x.dtype} vs {y.shape} {y.dtype}")
        if x.is_floating_point() and not (torch.isfinite(x).all() and torch.isfinite(y).all()):
            raise ValueError(f"Non-finite values in {name}")
        if not torch.equal(x, y):
            errors[name] = {"different": int((x != y).sum()), "max_abs": float((x.float() - y.float()).abs().max())}
    tree_diff = [
        key
        for key, a, b in zip(("tokens", "parents", "depths", "valid"), expected, proposal[:4], strict=True)
        if a != b
    ]
    return {
        "variant": variant,
        "dtype": str(logits.dtype),
        "committed": committed,
        "bonus": bonus,
        "valid": proposal.valid,
        "tensors_checked": len(ref),
        "score_max_abs": float((ref["scores"] - got["scores"]).abs().max()),
        "tensor_differences": errors,
        "tree_differences": tree_diff,
        "passed": not errors and not tree_diff,
    }


@torch.inference_mode()
def run(args, report):
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("highest")
    paths = {
        "head": args.head,
        "runtime": args.runtime,
        "litetree": args.repo / "vllm_ascend/solospec/litetree.py",
        "candidate": args.repo / "vllm_ascend/worker/v2/spec_decode/solospec/onepass_head.py",
    }
    report["sha256"] = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths.items()}
    runtime, module = load_modules(paths)
    rng = torch.Generator().manual_seed(args.seed)
    # Overlapping sliding windows yield distinct full-width synthetic rows
    # without allocating the 2.54 GB dense target embedding checkpoint.
    embedding = torch.randn(VOCAB + HIDDEN - 1, generator=rng).bfloat16().unfold(0, HIDDEN, 1)
    hidden = torch.randn(DEPTH, HIDDEN, generator=rng).bfloat16()
    logits = torch.randn(DEPTH, VOCAB, generator=rng) * 1.7
    logits[:, MASK] = 100.0
    # Neighbor overlaps and repeated bonus exercise the rank and equality features.
    logits[:, 17] = 8.75
    logits[::2, 211] = 9.0
    logits[1::2, 211] = 7.75
    candidate = module.OnePassHead(embedding, "cpu", seed=args.seed)
    cases = range(33) if args.all_commits else (0, 1, 7, 15, 16, 29, 30, 31, 32)
    bf16 = logits.bfloat16()
    for c in cases:
        report["cases"].append(check_case(runtime, candidate, embedding, bf16, hidden, c, 17, "synthetic"))
    # Default initialization leaves several terms at zero or one. Perturb
    # every tensor, then also exercise the TP-style flat embedding callback.
    varied = {k: v + torch.randn(v.shape, generator=rng) * 0.015 for k, v in candidate.weights.items()}
    lookup = embedding.index_select
    active = module.OnePassHead(lambda ids: lookup(0, ids), "cpu", weights=varied)
    for c in (1, 14, 30):
        report["cases"].append(check_case(runtime, active, embedding, logits, hidden, c, 17, "all_terms"))
    zeros = {k: torch.zeros_like(v) for k, v in varied.items()}
    ties = module.OnePassHead(embedding, "cpu", weights=zeros)
    report["cases"].append(check_case(runtime, ties, embedding, torch.zeros_like(bf16), hidden, 0, 23, "ties"))
    report["passed"] = all(row["passed"] for row in report["cases"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--head", type=Path, required=True)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--out", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=137)
    parser.add_argument("--all-commits", action="store_true")
    args = parser.parse_args()
    report = {
        "torch": torch.__version__,
        "device": "cpu",
        "matmul_precision": "highest",
        "seed": args.seed,
        "synthetic_weights": True,
        "carry_oracle": "independent draft_soft calculation from sglang-solospec.patch",
        "cases": [],
        "passed": False,
    }
    try:
        run(args, report)
    except Exception as exc:
        report["error"] = repr(exc)
        raise
    finally:
        text = json.dumps(report, indent=2, allow_nan=False)
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(text + "\n", encoding="utf-8")
        print(text, flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
