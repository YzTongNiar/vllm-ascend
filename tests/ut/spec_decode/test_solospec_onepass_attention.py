# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check packed Q64 attention against a single dense FP32 softmax on CPU."""

import unittest

import torch

from vllm_ascend.worker.v2.spec_decode.solospec.onepass_state import OnePassTree, build_onepass_layout
from vllm_ascend.worker.v2.spec_decode.solospec.speculator import (
    _paged_prefix_attention_fallback,
    split_bidirectional_attention,
)


def _dense_attention(q, k, v, prefix, tree, scale):
    # Start from logical, unpaged KV and reconstruct allowed edges independently
    # of both the physical page table and the production blocked-edge mask.
    length = prefix.shape[0]
    allowed = torch.zeros(64, length + 64, dtype=torch.bool)
    allowed[:, :length] = True
    for row in range(32):
        node = row
        while node >= 0:
            allowed[row, length + node] = True
            node = tree.parents[node]
    allowed[32, length + 32] = True
    allowed[33:, length : length + 32] = True
    allowed[33:, length + 33 :] = True
    keys = torch.cat((prefix[:, 0], k[0, :, 0]))
    values = torch.cat((prefix[:, 1], v[0, :, 0]))
    scores = (q[0].transpose(0, 1) @ keys.T) * scale
    probs = scores.masked_fill(~allowed, -torch.inf).softmax(-1)
    return (probs @ values).transpose(0, 1).unsqueeze(0)


class TestOnePassAttention(unittest.TestCase):
    def test_masked_q64_across_physical_pages(self):
        rng = torch.Generator(device="cpu").manual_seed(625)
        page, dim = 128, 256
        scale = dim**-0.5
        q = torch.randn(1, 64, 6, dim, generator=rng, dtype=torch.float32)
        k, v = torch.randn(2, 1, 64, 1, dim, generator=rng, dtype=torch.float32)
        v[0, 32].fill_(8.0)  # Expose any leakage of P' into the 31 draft rows.
        logical = torch.randn(1025, 2, dim, generator=rng, dtype=torch.float32)
        physical = [9, 2, 10, 4, 7, 1, 6, 11, 3]
        branch = OnePassTree(
            range(32), [(i - 1) // 2 for i in range(32)], [(i + 1).bit_length() - 1 for i in range(32)]
        )

        for length in (127, 128, 129, 1025):
            with self.subTest(length=length):
                tree = OnePassTree.cold_start(17) if length == 127 else branch
                layout = build_onepass_layout(tree, length, "cpu", local_only=True)
                # Interleaved K/V gives strided page views. Leave stale entries
                # in the table and poison every unused slot of the final page.
                arena = torch.full((12, 2, page, 1, dim), 17.0, dtype=torch.float32)
                table = torch.full((1, 20), -1, dtype=torch.int32)[:, ::2]
                for i, start in enumerate(range(0, length, page)):
                    table[0, i] = physical[i]
                    block = logical[start : min(start + page, length)]
                    arena[physical[i], :, : len(block), 0] = block.transpose(0, 1)
                before = arena.clone()
                actual = split_bidirectional_attention(
                    q,
                    k,
                    v,
                    arena[:, 0],
                    arena[:, 1],
                    table,
                    [length],
                    scale,
                    page,
                    prefix_attn_fn=_paged_prefix_attention_fallback,
                    local_mask=layout.local_mask,
                )
                expected = _dense_attention(q, k, v, logical[:length], tree, scale)
                torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
                self.assertTrue(torch.equal(arena, before))
