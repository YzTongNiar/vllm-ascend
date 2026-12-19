# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-request state for the packed Qwen SoloSpec verifier and draft lanes."""

from collections.abc import Collection, Sequence
from dataclasses import dataclass

import torch

MASK_ID = 248063
LANE = 32
PACKED = 2 * LANE
HISTORY = 3


@dataclass(frozen=True)
class OnePassTree:
    """Topologically ordered physical tree. Only the first valid nodes can be accepted."""

    tokens: Sequence[int]
    parents: Sequence[int]
    depths: Sequence[int]
    valid: int = LANE

    def __post_init__(self):
        # The host-side best-first builder returns mutable lists. Snapshot them
        # so the path we verify cannot diverge from the layout passed to GDN.
        for name in ("tokens", "parents", "depths"):
            values = tuple(getattr(self, name))
            if len(values) != LANE or any(type(x) is not int for x in values):
                raise ValueError(f"Expected {LANE} integer {name}")
            object.__setattr__(self, name, values)
        if type(self.valid) is not int or not 1 <= self.valid <= LANE or min(self.tokens) < 0:
            raise ValueError("Expected a root-inclusive node count and nonnegative token IDs")
        if self.parents[0] != -1 or self.depths[0] != 0:
            raise ValueError("The pending root must have parent -1 and depth 0")
        for i in range(1, LANE):
            parent = self.parents[i]
            if not 0 <= parent < i or self.depths[i] != self.depths[parent] + 1:
                raise ValueError(f"Invalid parent or depth at verifier row {i}")

    @classmethod
    def cold_start(cls, pending: int, mask_id: int = MASK_ID) -> "OnePassTree":
        """The first forward has no learned proposals and consumes just the pending root."""
        return cls([pending] + [mask_id] * (LANE - 1), range(-1, LANE - 1), range(LANE), 1)


@dataclass(frozen=True)
class OnePassLayout:
    """Device inputs for rows V[0:32], duplicated pending P'[32], and draft D[33:64]."""

    input_ids: torch.Tensor
    positions: torch.Tensor
    kv_slots: torch.Tensor
    local_mask: torch.Tensor
    fa_mask: torch.Tensor | None
    conv_taps: torch.Tensor
    gdn_seq_lens: torch.Tensor
    gdn_init_idx: torch.Tensor
    gdn_ssm_idx: torch.Tensor
    private_draft: bool

    def prepare_gdn_(self, ssm_arena: torch.Tensor) -> None:
        """Prepare one layer before recurrence. Page 0 stays read-only until commit."""
        if self.private_draft:
            ssm_arena[LANE + 1].copy_(ssm_arena[0])


def _topology(tree: OnePassTree) -> tuple[list[list[bool]], list[int]]:
    # Taps index [previous three raw QKV rows, V, P', D]. Both roots
    # start at the same read-only history, never at the other lane's tail.
    histories: list[list[int]] = []
    blocked = []
    for i, parent in enumerate((*tree.parents, -1, *range(LANE, PACKED - 1))):
        prior = list(range(HISTORY)) if parent < 0 else histories[parent][1:]
        histories.append([*prior, HISTORY + i])
        if i <= LANE:
            row = [True] * PACKED if parent < 0 else blocked[parent].copy()
            row[i] = False
        else:
            # The trained draft attends to all physical verifier and draft
            # rows (including MASK padding), excluding the duplicated root.
            row = [False] * PACKED
            row[LANE] = True
        blocked.append(row)
    return blocked, [tap for row in histories for tap in row]


def build_onepass_layout(
    tree: OnePassTree,
    prefix_len: int,
    device: torch.device | str,
    *,
    kv_slots: torch.Tensor | None = None,
    mask_width: int | None = None,
    local_only: bool = False,
    private_draft: bool = False,
    mask_id: int = MASK_ID,
) -> OnePassLayout:
    """Prepare packed inputs. Bool True blocks attention in both masks.

    Positions are logical RoPE indices. KV slots are physical scratch locations
    in the order of the last 64 logical KV columns. For split FA3, local_only
    avoids allocating a prefix-sized mask. Replace embeddings at rows 33:64
    with soft carry when available.
    """
    width = prefix_len + PACKED if mask_width is None else mask_width
    if prefix_len < 0 or (not local_only and width < prefix_len + PACKED):
        raise ValueError("Expected room for the prefix and both packed lanes")
    if kv_slots is None:
        kv_slots = torch.arange(prefix_len, prefix_len + PACKED, dtype=torch.long, device=device)
    elif kv_slots.shape != (PACKED,) or kv_slots.dtype not in (torch.int32, torch.int64):
        raise ValueError("Expected 64 integer physical KV slots")
    else:
        kv_slots = kv_slots.to(device=device, dtype=torch.long).contiguous()
    tokens = [*tree.tokens, tree.tokens[0], *([mask_id] * (LANE - 1))]
    positions = [prefix_len + depth for depth in (*tree.depths, *range(LANE))]
    ids, pos = torch.tensor([tokens, positions], device=device, dtype=torch.long).unbind(0)

    blocked, taps = _topology(tree)
    local = torch.tensor(blocked, device=device, dtype=torch.bool).view(1, 1, PACKED, PACKED)
    full = None
    if not local_only:
        full = torch.ones((1, 1, PACKED, width), device=device, dtype=torch.bool)
        full[..., :prefix_len].fill_(False)
        full[..., prefix_len : prefix_len + PACKED].copy_(local)

    # Batch small host metadata into one transfer. The GDN Triton ABI takes
    # [base, length0, length1], whereas cumulative offsets would be [0,32,64].
    writes = [*range(1, LANE + 1), *range(LANE + 2, PACKED + 2)]
    reads = [parent + 1 for parent in tree.parents]
    reads.extend([LANE + 1 if private_draft else 0, *writes[LANE:-1]])
    metadata = torch.tensor([*taps, *reads, *writes, 0, LANE, LANE], device=device, dtype=torch.int32)
    conv, initial, output, lengths = metadata.split([len(taps), PACKED, PACKED, 3])
    return OnePassLayout(
        ids, pos, kv_slots, local, full, conv.view(PACKED, HISTORY + 1), lengths, initial, output, private_draft
    )


@dataclass(frozen=True)
class OnePassResult:
    """The pending root was previously emitted. The new bonus has not entered the cache."""

    accepted_nodes: tuple[int, ...]
    committed_tokens: tuple[int, ...]
    bonus: int

    @property
    def committed(self) -> int:
        return len(self.accepted_nodes)

    @property
    def emitted_tokens(self) -> tuple[int, ...]:
        return (*self.committed_tokens[1:], self.bonus)


def greedy_verify(
    tree: OnePassTree,
    logits: torch.Tensor,
    *,
    max_tokens: int | None = None,
    stop_token_ids: Collection[int] = (),
) -> OnePassResult:
    """Verify global target logits or argmax IDs. Limits apply to newly emitted tokens."""
    if max_tokens is not None and max_tokens < 1:
        raise ValueError("Expected a positive output budget")
    if logits.ndim == 2 and logits.shape[1] > 0:
        ids = logits[: tree.valid].argmax(dim=-1)
    elif logits.ndim == 1 and logits.dtype in (torch.int32, torch.int64):
        ids = logits[: tree.valid]
    else:
        raise ValueError("Expected verifier logits [rows, vocab] or integer predictions [rows]")
    if ids.numel() != tree.valid:
        raise ValueError("Missing target predictions for live verifier nodes")
    # The eager host tree builder consumes c and bonus. Synchronize once for
    # all predictions instead of reading a device scalar at every depth.
    predicted = ids.tolist()
    path = [0]
    for child in range(1, tree.valid):
        node = path[-1]
        if tree.parents[child] != node:
            continue
        token = predicted[node]
        if len(path) == max_tokens or token in stop_token_ids:
            break
        if tree.tokens[child] == token:
            path.append(child)
    return OnePassResult(tuple(path), tuple(tree.tokens[i] for i in path), predicted[path[-1]])


@dataclass(frozen=True)
class OnePassCommit:
    """Prepared once per accepted branch and reused for every TP-local layer."""

    src_slots: torch.Tensor
    dst_slots: torch.Tensor
    history_nodes: torch.Tensor
    terminal_page: int

    @classmethod
    def from_result(
        cls, result: OnePassResult, kv_slots: torch.Tensor, dst_slots: torch.Tensor | None = None
    ) -> "OnePassCommit":
        """Map the verifier branch to compact prefix slots, optionally using a separate destination table."""
        path = result.accepted_nodes
        if not path or path[0] != 0 or path[-1] >= LANE or any(b <= a for a, b in zip(path, path[1:])):
            raise ValueError("Expected an increasing root-inclusive verifier path")
        if kv_slots.ndim != 1 or kv_slots.numel() < LANE or kv_slots.dtype not in (torch.int32, torch.int64):
            raise ValueError("Expected integer source slots for every verifier node")
        if dst_slots is None:
            dst_slots = kv_slots
        if dst_slots.ndim != 1 or dst_slots.numel() < len(path) or dst_slots.dtype not in (torch.int32, torch.int64):
            raise ValueError("Expected one integer destination slot per committed token")
        nodes = torch.tensor(path, dtype=torch.long, device=kv_slots.device)
        src = kv_slots.index_select(0, nodes).long()
        dst = dst_slots[: len(path)].to(device=kv_slots.device, dtype=torch.long).contiguous()
        return cls(src, dst, nodes[-HISTORY:], 1 + path[-1])

    def commit_kv_(self, k_flat: torch.Tensor, v_flat: torch.Tensor) -> None:
        """Compact one pair of [physical slot, ...] KV views, including overlapping slots."""
        for cache in (k_flat, v_flat):
            selected = cache.index_select(0, self.src_slots)
            cache.index_copy_(0, self.dst_slots, selected)

    def commit_gdn_(self, ssm_arena: torch.Tensor, conv_state: torch.Tensor, raw_qkv: torch.Tensor) -> None:
        """Update page zero and the last three pre-convolution rows in chronological order."""
        if raw_qkv.ndim != 2 or conv_state.shape != (HISTORY, raw_qkv.shape[1]):
            raise ValueError("Expected raw QKV [rows, channels] and committed history [3, channels]")
        tail = raw_qkv.index_select(0, self.history_nodes)
        if tail.shape[0] < HISTORY:
            tail = torch.cat((conv_state[tail.shape[0] :], tail))
        conv_state.copy_(tail)
        ssm_arena[0].copy_(ssm_arena[self.terminal_page])
