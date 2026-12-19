# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.worker.v2.spec_decode.solospec.state import build_gdn_groups, load_gdn_state, resolve_gdn_slots


def _groups(recover=False):
    layers = [
        SimpleNamespace(linear_attn=SimpleNamespace(prefix=name, use_gdn_recoverssm=recover))
        for name in ("a", "b", "c", "fa", "d")
    ]
    config = SimpleNamespace(
        kv_cache_groups=[SimpleNamespace(layer_names=names) for names in (["fa"], ["b"], ["a", "d"], ["c"])]
    )
    return build_gdn_groups(layers, [0, 1, 2, 4], config)


def test_group_specific_pages_and_current_acceptance():
    groups = _groups()
    assert groups.layer_groups == (0, 1, 2, 0)
    table = torch.tensor([[10, 11, 12], [20, 21, 22], [-1, -1, -1]], dtype=torch.int32)
    metadata = {
        name: SimpleNamespace(
            spec_state_indices_tensor=table + offset,
            non_spec_state_indices_tensor=None,
            num_accepted_tokens=torch.ones(3, dtype=torch.int32),  # previous round
        )
        for name, offset in zip("abc", (0, 30, 60), strict=True)
    }
    actual = resolve_gdn_slots(groups, metadata, None, torch.tensor([1, 0]), torch.tensor([7, 4]), torch.tensor([3, 1]))
    assert actual.tolist() == [
        [[20, 0, 20], [10, 2, 12]],
        [[50, 0, 50], [40, 2, 42]],
        [[80, 0, 80], [70, 2, 72]],
    ]


def test_mixed_prefill_decode_with_graph_padding_and_filtered_row():
    meta = SimpleNamespace(
        spec_state_indices_tensor=torch.tensor([[10, 11, 12], [20, 21, 22], [-1, -1, -1]]),
        non_spec_state_indices_tensor=torch.tensor([41, 51]),
        spec_sequence_indices=torch.tensor([0, 2, 4], dtype=torch.int32),
        non_spec_sequence_indices=torch.tensor([1, 3], dtype=torch.int32),
    )
    actual = resolve_gdn_slots(
        _groups(),
        dict.fromkeys("abc", meta),
        None,
        torch.tensor([2, 0, 3]),
        torch.tensor([17, 42, 9]),
        torch.tensor([3, 0, 2, 1], dtype=torch.int32),
    )
    assert actual.tolist() == [[[20, 1, 21], [10, 2, 12], [51, 0, 51]]] * 3


@pytest.mark.parametrize("recover", [False, True])
def test_prefill_and_recover_checkpoint_offsets(recover):
    meta = SimpleNamespace(
        spec_state_indices_tensor=torch.tensor([[9]]) if recover else None,
        non_spec_state_indices_tensor=None if recover else torch.tensor([9]),
    )
    actual = resolve_gdn_slots(
        _groups(recover), dict.fromkeys("abc", meta), None, torch.tensor([0]), torch.tensor([7]), torch.tensor([3])
    )
    assert actual.tolist() == [[[9, 0, 9]]] * 3


def test_none_mode_fallback_uses_request_and_group_ids():
    tables = SimpleNamespace(
        block_tables=[SimpleNamespace(gpu=torch.arange(12).reshape(4, 3) + 20 * gid) for gid in range(4)]
    )
    actual = resolve_gdn_slots(_groups(), {}, tables, torch.tensor([0]), torch.tensor([2]), torch.tensor([2]))
    assert actual.tolist() == [[[46, 1, 47]], [[26, 1, 27]], [[66, 1, 67]]]


@pytest.mark.parametrize("dim_first", [True, False])
def test_read_only_state_load_with_page_padding_and_invalid_indices(dim_first):
    conv = torch.arange(7 * 8 * 5, dtype=torch.float32).reshape(7, 8, 5)[:, :6, :]
    ssm = torch.arange(7 * 3 * 4 * 4, dtype=torch.float32).reshape(7, 3, 4, 4)[:, :2, :, :]
    ssm_before, conv_before = ssm.clone(), conv.clone()
    slots = torch.tensor([[2, 3, 4], [1, 0, 1], [-1, 0, 0], [7, 0, 9]])
    scratch = torch.full((24, 2, 4, 4), -1.0)
    history = load_gdn_state(conv.transpose(1, 2) if dim_first else conv, ssm, scratch, slots, 4, 4, 5)
    assert torch.equal(history[0], conv[2, 3:6])
    assert torch.equal(history[1], conv[1, :3])
    assert not torch.count_nonzero(history[2:])
    expected = torch.full_like(scratch, -1)
    expected[0], expected[5] = ssm[4], ssm[1]
    expected[10] = expected[15] = 0
    assert torch.equal(scratch, expected)
    assert torch.equal(ssm_before, ssm)
    assert torch.equal(conv_before, conv)
