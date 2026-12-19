# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One-pass LiteTree proposal from the 31 draft rows of a completed packed forward.

The scoring equations and row ordering follow SoloSpec's Qwen one-pass
reference (sglang_qwen38_onepass/head.py and qwen_onepass_runtime.py).
The default synthetic head is for integration and timing only.
"""

from collections.abc import Callable, Mapping
from typing import NamedTuple

import torch
import torch.nn.functional as F

from vllm_ascend.solospec.litetree import _ranks_of, build_tree_best_first

DEPTH = 31
K = 20
SLOTS = K + 1
CARRY = 8
RANK = 256
MASK_ID = 248063


class OnePassProposal(NamedTuple):
    """Root-inclusive physical tree and device-side soft inputs for the next draft lane."""

    tokens: list[int]
    parents: list[int]
    depths: list[int]
    valid: int
    top8_ids: torch.Tensor
    top8_probs: torch.Tensor


def _synthetic_weights(hidden_size: int, seed: int) -> dict[str, torch.Tensor]:
    # Explicit CPU RNG keeps every TP rank identical without changing model RNG state.
    generator = torch.Generator(device="cpu").manual_seed(seed)

    def matrix(out_features, in_features):
        return torch.randn(out_features, in_features, generator=generator, device="cpu", dtype=torch.float32) * 0.01

    features = 2 * K + 1 + DEPTH + 2 * SLOTS + 1 + 32
    with torch.device("cpu"):
        state = {
            "T": torch.zeros(DEPTH, SLOTS, K),
            "log_a": torch.zeros(DEPTH),
            "bn": torch.zeros(DEPTH),
            "eq": torch.zeros(DEPTH),
            "g": torch.ones(DEPTH, RANK),
            "gh": torch.ones(DEPTH, RANK),
            "M": matrix(RANK, RANK),
            "Wm.weight": matrix(32, hidden_size),
            "w_tok.weight": matrix(1, hidden_size),
            "cross.weight": matrix(1, 2 * SLOTS),
            "mlp1.weight": matrix(512, features),
            "mlp1.bias": torch.zeros(512),
            "mlp2.weight": matrix(K + 2, 512),
            "mlp2.bias": torch.zeros(K + 2),
        }
        for axis in ("u", "v", "h"):
            state[f"W{axis}.weight"] = matrix(RANK, hidden_size)
        for axis in ("u", "h"):
            state[f"ln_{axis}.weight"] = torch.ones(RANK)
            state[f"ln_{axis}.bias"] = torch.zeros(RANK)
    return state


def _rms(x: torch.Tensor) -> torch.Tensor:
    inv = torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)
    return (x.bfloat16() * inv.bfloat16()).float()


def _outside_mass(logp: torch.Tensor) -> torch.Tensor:
    return (1.0 - logp.exp().sum(-1)).clamp_min(1e-7).log()


class OnePassHead:
    """Score one request. For TP use the target's global-ID embedding lookup on every rank."""

    def __init__(
        self,
        embed_tokens: torch.Tensor | Callable[[torch.Tensor], torch.Tensor],
        device: torch.device | str,
        *,
        hidden_size: int = 5120,
        mask_id: int = MASK_ID,
        seed: int = 137,
        weights: Mapping[str, torch.Tensor] | None = None,
    ):
        self.embed_tokens = embed_tokens
        self.hidden_size = hidden_size
        self.mask_id = mask_id
        self.synthetic = weights is None
        state = _synthetic_weights(hidden_size, seed) if weights is None else weights
        self.weights = {name: value.to(device=device, dtype=torch.float32) for name, value in state.items()}
        self.depth = torch.arange(DEPTH, device=device)
        self.depth_eye = torch.eye(DEPTH, device=device, dtype=torch.float32)
        self.slot_eye = torch.eye(SLOTS, device=device, dtype=torch.float32)
        root_slot = torch.arange(SLOTS, device=device) == K
        self.valid_slots = (self.depth[:, None] == 0) == root_slot

    def _lookup(self, ids: torch.Tensor) -> torch.Tensor:
        flat = ids.reshape(-1)
        table = self.embed_tokens
        rows = table.index_select(0, flat) if isinstance(table, torch.Tensor) else table(flat)
        return rows.reshape(*ids.shape, self.hidden_size)

    @torch.inference_mode()
    def embed_carry(self, top8_ids: torch.Tensor, top8_probs: torch.Tensor) -> torch.Tensor:
        """Mix in the BF16 target embedding dtype, as in the Qwen packed lane."""
        if top8_ids.shape != (DEPTH, CARRY) or top8_probs.shape != top8_ids.shape:
            raise ValueError("Expected [31, 8] soft carry IDs and probabilities")
        rows = self._lookup(top8_ids).bfloat16()
        return (rows * top8_probs.bfloat16().unsqueeze(-1)).sum(dim=1)

    @torch.inference_mode()
    def scores(self, ids, lp, none_lp, hidden, live, root):
        """Return FP32 [31, 21, 20] log probabilities for each depth, parent slot and child rank."""
        w = self.weights
        previous = torch.full_like(ids, self.mask_id)
        previous[0, 0] = root
        previous[1:] = ids[:-1]
        following = F.pad(ids[1:], (0, 0, 0, 1), value=-1)
        parents = torch.cat((previous, root.expand(DEPTH, 1)), dim=1)
        parents[0] = root
        previous_lp = F.pad(lp[:-1], (0, 0, 1, 0))
        row_features = torch.cat((lp, previous_lp, _outside_mass(lp[:, :CARRY])[:, None], self.depth_eye), dim=1)

        # Only live rows in the first 16 aligned positions contribute hidden features.
        h = _rms(hidden) * ((self.depth < 16) & live)[:, None]
        projected = F.layer_norm(F.linear(h, w["Wh.weight"]), (RANK,), w["ln_h.weight"], w["ln_h.bias"])
        compressed = F.linear(h, w["Wm.weight"])
        features = torch.cat(
            (
                row_features[:, None].expand(-1, SLOTS, -1),
                self.slot_eye.expand(DEPTH, -1, -1),
                F.pad(previous_lp, (0, 1)).unsqueeze(-1),
                self.slot_eye[_ranks_of(parents, ids, K)],
                compressed[:, None].expand(-1, SLOTS, -1),
            ),
            dim=-1,
        )
        mlp = F.silu(F.linear(features, w["mlp1.weight"], w["mlp1.bias"]))
        offsets = F.linear(mlp, w["mlp2.weight"], w["mlp2.bias"])

        # All parent tokens are either the bonus or a child from the preceding
        # row. Resolve both with one TP embedding collective per proposal.
        embedding = _rms(self._lookup(torch.cat((ids.flatten(), root.reshape(1)))))
        child = embedding[:-1].view(DEPTH, K, self.hidden_size)
        roots = embedding[-1].expand(DEPTH, 1, -1)
        parent = torch.cat((torch.cat((roots[:1].expand(1, K, -1), child[:-1])), roots), dim=1)
        u = F.layer_norm(F.linear(parent, w["Wu.weight"]), (RANK,), w["ln_u.weight"], w["ln_u.bias"])
        query = u * (w["g"] + F.linear(projected, w["M"]))[:, None] + (w["gh"] * projected)[:, None]
        similarity = torch.bmm(query, F.linear(child, w["Wv.weight"]).transpose(1, 2)) * (RANK**-0.5)
        neighbors = torch.cat(
            (self.slot_eye[_ranks_of(ids, previous, K)], self.slot_eye[_ranks_of(ids, following, K)]), dim=-1
        )
        unary = F.linear(child, w["w_tok.weight"]).squeeze(-1) + F.linear(neighbors, w["cross.weight"]).squeeze(-1)
        temperature = (w["log_a"][:, None] + offsets[..., -1]).exp()
        logits = lp[:, None] * temperature[..., None] + offsets[..., :K] + w["T"]
        same = parents[..., None] == ids[:, None]
        logits = logits + unary[:, None] + w["eq"][:, None, None] * same + similarity
        residual = none_lp[:, None] + w["bn"][:, None] + offsets[..., K]
        scores = torch.cat((logits, residual[..., None]), dim=-1).log_softmax(-1)[..., :K]
        return torch.where(self.valid_slots[..., None], scores, -1e9).contiguous()

    @torch.inference_mode()
    def propose(
        self, draft_logits: torch.Tensor, draft_hidden: torch.Tensor, committed: int, bonus: int | torch.Tensor
    ):
        """Left-shift by the committed token count, then build a root-inclusive 32-node tree.

        The CPU best-first heap synchronizes the small candidate and score
        tensors for deterministic cumulative-cost, parent, then rank ordering.
        No target forward or LM-head projection runs here.
        """
        if draft_logits.ndim != 2 or draft_logits.shape[0] != DEPTH or draft_hidden.shape != (DEPTH, self.hidden_size):
            raise ValueError("Expected draft_logits [31, V] and draft_hidden [31, H]")
        if not 0 <= committed <= DEPTH + 1:
            raise ValueError("Expected committed count in [0, 32]")
        vocab = draft_logits.shape[1]
        if vocab <= K or not 0 <= self.mask_id < vocab:
            raise ValueError("Expected global logits covering MASK and at least 20 other tokens")
        count = max(0, DEPTH - committed)
        device = draft_logits.device
        ids = torch.full((DEPTH, K), self.mask_id, device=device, dtype=torch.long)
        lp = torch.full((DEPTH, K), -60.0, device=device, dtype=torch.float32)
        none_lp = lp[:, 0].clone()
        hidden = torch.zeros_like(draft_hidden)
        carry_ids = ids[:, :CARRY].clone()
        carry_probs = torch.zeros_like(lp[:, :CARRY])
        carry_probs[:, 0] = 1.0
        if count:
            rows = draft_logits[committed:].to(dtype=torch.float32, copy=True)
            rows[:, self.mask_id] = -torch.inf
            values, ids[:count] = rows.topk(K, dim=-1)
            lp[:count] = values - rows.logsumexp(-1, keepdim=True)
            none_lp[:count] = _outside_mass(lp[:count])
            hidden[:count] = draft_hidden[committed:]
            # The rolling draft-soft policy normalizes only its eight entries.
            # A separate topk preserves its own tie order on BF16 logits.
            carry_values, carry_ids[:count] = rows.topk(CARRY, dim=-1)
            carry_probs[:count] = carry_values.softmax(-1)
        root = torch.as_tensor(bonus, device=device, dtype=torch.long).reshape(())
        scores = self.scores(ids, lp, none_lp, hidden, self.depth < count, root)
        tree = build_tree_best_first(scores, ids, int(bonus), budget=DEPTH + 1, live_rows=count, mask_id=self.mask_id)
        return OnePassProposal(*tree, carry_ids, carry_probs)
