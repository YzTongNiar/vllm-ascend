# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Named MRV2 worker RPCs for an idle TP4 model. All RPC payloads are plain data."""

import hashlib
from contextlib import contextmanager

import torch
from vllm.config import set_current_vllm_config

from vllm_ascend.worker.v2.spec_decode.solospec.onepass_state import OnePassTree


def _validate_request(prompt, limit, extra):
    if not prompt or type(limit) is not int or limit < 1 or len(prompt) + limit + 31 > 4096:
        raise ValueError("Invalid prompt or output budget for packed Q64")
    if any(type(t) is not int or not 0 <= t < 248320 for t in (*prompt, *extra)):
        raise ValueError("Invalid token ID")


@contextmanager
def _session(worker, prompt):
    from vllm_ascend.attention.flash_attention_v3 import AscendFlashAttentionImpl
    from vllm_ascend.worker.v2.model_runner import NPUModelRunner
    from vllm_ascend.worker.v2.spec_decode.solospec.onepass import SyntheticOnePassRunner

    if not isinstance(worker.model_runner, NPUModelRunner):
        raise RuntimeError("Synthetic One-Pass requires the Ascend V2 model runner")
    with set_current_vllm_config(worker.vllm_config), torch.inference_mode():
        model = worker.get_model()
        lm = getattr(model, "language_model", model)
        layers = [layer.self_attn.attn.impl for layer in lm.model.layers if layer.layer_type == "full_attention"]
        if len(layers) != 16 or not all(isinstance(impl, AscendFlashAttentionImpl) for impl in layers):
            raise RuntimeError("The AR control requires FA3 on all 16 target attention layers")
        device = lm.model.embed_tokens.weight.device
        ids = torch.tensor(prompt, device=device, dtype=torch.long)
        runner = SyntheticOnePassRunner(lm, device, max_seq_len=4096)
        try:
            yield runner, ids
        finally:
            runner.close()


def _branch(pending, control):
    # Exercise a noncontiguous path with correct and incorrect sibling candidates.
    parents = [-1, 0, 0, 1, 2, 2] + list(range(5, 31))
    depths = [0]
    for p in parents[1:]:
        depths.append(depths[p] + 1)
    tokens = [pending] + [0] * 31
    for i, j, k in [(1, 2, 1), (4, 5, 2)]:
        tokens[i], tokens[j] = (control[k] + 1) % 248320, control[k]
    return OnePassTree(tokens, parents, depths, valid=6)


def _generate(runner, ids, limit, *, stops=(), control=None, audit=False, capture=False):
    output = [runner.start(ids)]
    if capture and limit > 1 and output[0] not in stops:
        runner.capture_packed()
    if control is not None:
        runner.tree = _branch(output[0], control)
    trace = []
    while len(output) < limit and output[-1] not in stops:
        start = runner.prefix_len
        step = runner.step(remaining=limit - len(output), stop_token_ids=stops)
        output.extend(step.emitted_tokens)
        if runner.prefix_len != start + step.committed or runner.tree.tokens[0] != step.bonus:
            raise AssertionError("Invalid root-inclusive commit")
        if audit:
            # Compare the actual rolling tape across ranks and eager/replay.
            carry = hashlib.sha256()
            for tensor in runner.carry:
                carry.update(tensor.cpu().contiguous().numpy().tobytes())
            trace.append(
                dict(
                    prefix=start,
                    accepted=list(step.accepted_nodes),
                    bonus=step.bonus,
                    next_valid=runner.tree.valid,
                    next_tree=list(runner.tree.tokens),
                    parents=list(runner.tree.parents),
                    carry=carry.hexdigest(),
                )
            )
    if runner.prefix_len != len(ids) + len(output) - 1 or (audit and runner.rounds != len(trace)):
        raise AssertionError("Invalid logical prefix or round count")
    return dict(ids=output, trace=trace)


class SyntheticOnePassWorkerExtension:
    """Synchronous B1 generation and separate, more expensive verification."""

    def generate_synthetic_onepass(
        self, *, prompt: list[int], limit: int, graph: bool = False, stop_token_ids: list[int] | None = None
    ) -> dict:
        stops = stop_token_ids or []
        _validate_request(prompt, limit, stops)
        with _session(self, prompt) as (runner, ids):
            output = _generate(runner, ids, limit, stops=stops, capture=graph)
            return dict(
                rank=runner.tp_rank, ids=output["ids"], rounds=runner.rounds, replays=runner.replays, synthetic=True
            )

    def verify_synthetic_onepass(self, *, prompt: list[int], limit: int, graph: bool, branch: list[int]) -> dict:
        from vllm_ascend.worker.v2.spec_decode.solospec.onepass_lora import check_onepass_lora_effect

        _validate_request(prompt, limit, branch)
        if limit < 5 or len(branch) != limit:
            raise ValueError("Verification requires at least five independent AR tokens")
        with _session(self, prompt) as (runner, ids):
            result = dict(
                model_runner=type(self.model_runner).__qualname__,
                rank=runner.tp_rank,
                adapter={k: v for k, v in runner.handle.items() if k != "originals"},
                synthetic_head=runner.head.synthetic,
                fa3=runner.fa3.__file__,
                full_attention=len(runner.fa_indices),
                gdn=len(runner.gdn_indices),
            )
            pending = runner.start(ids)
            runner._prepare(runner.tree)
            ref = runner._forward(adapted=False)[0].clone()
            out = runner._forward()[0]
            result["isolation"] = check_onepass_lora_effect(ref, out)
            result["normal"] = _generate(runner, ids, limit, audit=True)
            result["branch"] = _generate(runner, ids, limit, control=branch, audit=True)
            if graph:
                runner.start(ids)
                runner.capture_packed()
                result["graph_matches_eager"] = {
                    "normal": _generate(runner, ids, limit, audit=True) == result["normal"],
                    "branch": _generate(runner, ids, limit, control=branch, audit=True) == result["branch"],
                }
            result.update(pending=pending, replays=runner.replays)
            return result
