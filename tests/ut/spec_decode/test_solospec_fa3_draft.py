# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU contract tests for the SoloSpec paged FA3 draft path."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.worker.v2.spec_decode.solospec.config import SoloSpecSpeculatorConfig
from vllm_ascend.worker.v2.spec_decode.solospec.fa3 import (
    FA3Prefix,
    fa3_graph_supported,
    fa3_pages,
    live_page_table,
    logical_kv,
    prepare_fa3_prefix,
)
from vllm_ascend.worker.v2.spec_decode.solospec.speculator import (
    AscendSoloSpecSpeculator,
    _paged_prefix_attention_fallback,
    split_bidirectional_attention,
)


@pytest.mark.parametrize("option", ["use_fa3", "use_fa3_target"])
def test_fa3_options_independent(option):
    validate = SoloSpecSpeculatorConfig.validate_options
    base = {"pair_dir": "pair"}
    defaults = validate(base, 15)
    assert not defaults["use_fa3"] and not defaults["use_fa3_target"]
    assert validate({**base, option: True}, 15) == {**defaults, option: True}
    with pytest.raises(ValueError, match=option):
        validate({**base, option: 1}, 15)


@pytest.mark.parametrize("length,pages", [(1, 2), (256, 2), (257, 8), (1024, 8), (1025, 32), (4096, 32)])
def test_fa3_graph_buckets(length, pages):
    assert fa3_pages(length, 128, 64, graph=True) == pages
    assert fa3_pages(length, 128, 64, graph=False) == (length + 127) // 128


@pytest.mark.parametrize("batch", range(1, 9))
def test_fa3_long_graph_limits(batch):
    for length in (32769, 118272, 131072, 131073, 132096, 135168):
        assert fa3_graph_supported(batch, length)
        assert fa3_pages(length, 128, 2048, graph=True) == 1056
    assert fa3_pages(132096, 128, 1032, graph=True) == 1032
    assert not fa3_graph_supported(batch, 135169)
    assert not fa3_graph_supported(batch, 0)
    assert not fa3_graph_supported(0, 131072)
    assert not fa3_graph_supported(9, 131072)
    with pytest.raises(ValueError, match="block table"):
        fa3_pages(131073, 128, 1024, graph=True)


def test_fa3_table_capacity():
    assert fa3_pages(4097, 128, 300, graph=True) == 256
    assert fa3_pages(32768, 128, 256, graph=True) == 256
    assert fa3_pages(32769, 128, 300, graph=False) == 257
    assert fa3_pages(4097, 128, 64, graph=False) == 33
    assert fa3_pages(257, 128, 4, graph=True) == 4
    with pytest.raises(ValueError, match="block table"):
        fa3_pages(257, 128, 2, graph=True)
    with pytest.raises(ValueError, match="head count"):
        logical_kv(torch.empty(3, 4, 2, 8), torch.empty(3, 4, 2, 8), 1)


@pytest.mark.parametrize("lengths", [[0], [3, 0], [0, 6], [1, 8]])
@pytest.mark.parametrize("hnd", [False, True])
def test_fa3_read_only_paged_attention(monkeypatch, lengths, hnd):
    batch, page, heads, dim, q_len = len(lengths), 4, 2, 8, 3
    positions = torch.tensor(lengths)[:, None] + torch.arange(q_len)
    table = torch.tensor([[2, -1, 999], [3, 0, -1]], dtype=torch.int32)[:batch]
    arena = torch.randn(4, 2, page, 1, dim)
    before = arena.clone()
    cache_k, cache_v = arena.unbind(1)
    if hnd:
        cache_k, cache_v = cache_k.transpose(1, 2), cache_v.transpose(1, 2)
    cache_k, cache_v = logical_kv(cache_k, cache_v, 1)
    assert cache_k.shape == (4, page, 1, dim)
    assert cache_k.data_ptr() == arena.data_ptr()
    q = torch.randn(batch, q_len, heads, dim)
    k, v = torch.randn(2, batch, q_len, 1, dim)
    scale = dim**-0.5
    expected = split_bidirectional_attention(q, k, v, cache_k, cache_v, table, lengths, scale, page)
    active = [x for x in lengths if x > 0]
    metadata = torch.tensor([42], dtype=torch.int32)
    scheduler = Mock(return_value=metadata)

    def fake_attention(query, keys, values, **kwargs):
        assert "k" not in kwargs and "v" not in kwargs
        assert kwargs["causal"] is False and kwargs["num_splits"] == 1
        assert kwargs["return_softmax_lse"] is True
        assert kwargs["scheduler_metadata"] is metadata
        assert kwargs["cache_seqlens"] is scheduler.call_args.kwargs["cache_seqlens"]
        assert kwargs["page_table"].dtype == torch.int32
        assert keys.data_ptr() == cache_k.data_ptr() and values.data_ptr() == cache_v.data_ptr()
        assert not keys.is_contiguous() and not values.is_contiguous()
        out, lse = _paged_prefix_attention_fallback(
            query, keys, values, kwargs["page_table"], kwargs["cache_seqlens"].tolist(), kwargs["softmax_scale"], page
        )
        return out, lse, None, None

    op = Mock(side_effect=fake_attention)
    monkeypatch.setitem(
        sys.modules,
        "flash_attn_npu_3",
        SimpleNamespace(get_scheduler_metadata=scheduler, flash_attn_with_kvcache=op),
    )
    provider = prepare_fa3_prefix(positions, lengths, table.shape[1], page, heads, 1, dim, q.dtype)
    if active:
        args = scheduler.call_args.kwargs
        assert args["batch_size"] == len(active) and args["max_seqlen_q"] == q_len
        assert args["max_seqlen_k"] == table.shape[1] * page
        assert args["causal"] is False and args["num_splits"] == 1
        assert args["cache_seqlens"].dtype == torch.int32 and args["cache_seqlens"].tolist() == active
        table = live_page_table(table, positions[:, :1], page)
        assert not table[:, -1].any()
    else:
        assert provider is None
    for _ in range(2):  # Reuse the same metadata across layers.
        actual = split_bidirectional_attention(
            q, k, v, cache_k, cache_v, table, lengths, scale, page, prefix_attn_fn=provider
        )
        torch.testing.assert_close(actual, expected)
    assert scheduler.call_count == int(bool(active))
    assert op.call_count == (2 if active else 0)
    assert torch.equal(arena, before)


@pytest.mark.parametrize("batch,pages", [(2, p) for p in (2, 8, 32, 256)] + [(b, 1056) for b in range(1, 9)])
def test_fa3_replay_refreshes_lengths_and_metadata(batch, pages):
    tokens = torch.arange(batch * 32).reshape(batch, 32)
    lengths = [pages * 128 - 13 - i * 17 for i in range(batch)]
    positions = torch.tensor(lengths)[:, None] + torch.arange(32)
    blocks = torch.arange(batch * pages, dtype=torch.int32).reshape(batch, pages)
    slots = torch.arange(2 * batch * 3, dtype=torch.int32).reshape(2, batch, 3)
    prefix = FA3Prefix(torch.tensor(lengths, dtype=torch.int32), torch.tensor([53, 1], dtype=torch.int32))
    inputs = tokens, positions, blocks, slots, *prefix
    buffers = tuple(torch.zeros_like(x) for x in inputs)
    addresses = [x.data_ptr() for x in buffers]
    graph = Mock()
    output = torch.zeros(batch, 15)
    cached = graph, buffers, output, None, None, None
    spec = SimpleNamespace(_draft_graphs={(batch, pages): cached}, _logged_fa3_replays=set())
    assert AscendSoloSpecSpeculator._graph_propose(spec, *inputs[:4], lengths, prefix) is output
    graph.replay.assert_called_once_with()
    assert [x.data_ptr() for x in cached[1]] == addresses
    for buffer, value in zip(buffers, inputs, strict=True):
        assert torch.equal(buffer, value)

    spec._run_draft_forward = Mock(return_value=(None, None))
    spec._select_draft_tokens = Mock(return_value=output)
    spec.num_speculative_steps = 15
    assert AscendSoloSpecSpeculator._graph_body(spec, *inputs[:4], lengths, *prefix) is output
    args = spec._run_draft_forward.call_args
    assert args.args[2] == lengths and args.args[3] is blocks
    assert args.kwargs["fa3"].cache_seqlens is prefix.cache_seqlens
    assert args.kwargs["fa3"].scheduler_metadata is prefix.scheduler_metadata

    # Reorder requests and change every graph input in-place on the next replay.
    new_lengths = [x + 1 for x in reversed(lengths)]
    new_prefix = FA3Prefix(prefix.cache_seqlens.flip(0) + 1, prefix.scheduler_metadata + 1)
    changed = tokens.flip(0) + 1, positions.flip(0) + 1, blocks.flip(0) + 1, slots.flip(1) + 1
    assert AscendSoloSpecSpeculator._graph_propose(spec, *changed, new_lengths, new_prefix) is output
    assert graph.replay.call_count == 2
    assert [x.data_ptr() for x in buffers] == addresses
    assert spec._logged_fa3_replays == {(batch, pages)}
    for buffer, value in zip(buffers, (*changed, *new_prefix), strict=True):
        assert torch.equal(buffer, value)
