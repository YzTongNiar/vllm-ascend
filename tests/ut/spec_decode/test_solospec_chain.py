# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from unittest.mock import patch

import pytest
import torch

from vllm_ascend.solospec.litetree import select_best_chain


def _sequential_chain(scores: torch.Tensor, ids: torch.Tensor, steps: int) -> torch.Tensor:
    slot = ids.shape[-1]
    tokens = []
    for depth in range(steps):
        slot = scores[depth, slot].argmax().item()
        tokens.append(ids[depth, slot])
    return torch.stack(tokens).long()


@pytest.mark.parametrize("batch_size", [1, 2])
@pytest.mark.parametrize("steps", [1, 2, 3, 8, 15, 16, 31])
def test_chain_matches_sequential_without_item(batch_size, steps):
    generator = torch.Generator().manual_seed(31 + steps)
    # Many tied scores, unique token IDs and non-contiguous candidate views.
    scores = torch.randint(0, 4, (batch_size, 31, 21, 21), generator=generator).float()[..., :20]
    ids = torch.arange(batch_size * 31 * 40, dtype=torch.int32).view(batch_size, 31, 40)[..., ::2]
    expected = torch.stack([_sequential_chain(scores[b], ids[b], steps) for b in range(batch_size)])
    with patch.object(torch.Tensor, "item", side_effect=AssertionError("host synchronization")):
        actual = select_best_chain(scores, ids, steps)
        single = select_best_chain(scores[0], ids[0], steps)
    assert actual.dtype == torch.int64
    assert torch.equal(actual, expected)
    assert torch.equal(single, expected[0])


@pytest.mark.parametrize("steps", [0, 32])
def test_chain_rejects_invalid_steps(steps):
    with pytest.raises(ValueError, match="num_steps"):
        select_best_chain(torch.empty(31, 21, 20), torch.empty(31, 20, dtype=torch.long), steps)
