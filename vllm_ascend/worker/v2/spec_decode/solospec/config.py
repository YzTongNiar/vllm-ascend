# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.

from typing import TYPE_CHECKING, Any, ClassVar

from vllm.v1.worker.gpu.spec_decode.speculator_config import SpeculatorConfig

if TYPE_CHECKING:
    from vllm.config import SpeculativeConfig

DEFAULT_SOLOSPEC_MASK_TOKEN_ID = 248063
DEFAULT_SOLOSPEC_NUM_TOKENS = 15
MAX_SOLOSPEC_NUM_TOKENS = 31


class SoloSpecSpeculatorConfig(SpeculatorConfig):
    """SpeculatorConfig for Ascend MRV2 SoloSpec self-drafting.

    SoloSpec reuses the loaded target model with a lightweight draft-only LoRA
    adapter and an optional LiteTree head, so no separate draft checkpoint or
    draft KV cache is allocated.

    Supported ``speculator_options`` keys:
      - ``pair_dir`` (str, required): Directory containing ``adapter_config.json``,
        ``adapter_model.safetensors``, and ``litetree/head.safetensors``.
      - ``mask_token_id`` (int, default 248063): Diffusion mask token ID.
      - ``draft_block_size`` (int, default 32): Total tokens per draft pass
        (1 anchor + mask tokens). Must be in ``[num_speculative_tokens + 1, 32]``.
      - ``use_fused_ops`` (bool, default True): Enable fused Ascend Triton
        GDN conv1d and QKV normalization kernels.
      - ``use_litetree_chain`` (bool, default True): Score and select the draft
        chain with ``AscendLiteTreeScorer``; falls back to diffusion argmax when
        False.
      - ``use_fa3`` (bool, default False): Use noncausal paged FA3 for the
        draft prefix, with device lengths and graph buckets through 135168.
      - ``use_fa3_target`` (bool, default False): Select FA3 on the target
        independently of the draft prefix backend.
      - ``use_draft_graph`` (bool, default False): Capture TP4 Q32 proposals
        on A3. FA3 supports active batches 1 through 8. FIA supports B1/B2
        and uses a masked graph for prefixes through 256 tokens. With fused
        operations, one local KV head and dimension 256, prefixes through
        1024 use updatable paged attention. Other lengths run eagerly.
      - ``slice_lm_head`` (bool, default True): Project LM head only on the mask
        rows during drafting.
    """

    speculator_class: ClassVar[str | None] = (
        "vllm_ascend.worker.v2.spec_decode.solospec.speculator.AscendSoloSpecSpeculator"
    )
    supported_options: ClassVar[frozenset[str]] = frozenset({"speculator_options"})
    parallel_drafting: ClassVar[bool] = True

    OPTIONS: ClassVar[frozenset[str]] = frozenset(
        {
            "pair_dir",
            "mask_token_id",
            "draft_block_size",
            "use_fused_ops",
            "use_litetree_chain",
            "slice_lm_head",
            "use_draft_graph",
            "use_fa3",
            "use_fa3_target",
        }
    )

    @classmethod
    def default_model(cls, spec: "SpeculativeConfig") -> str | None:
        return None

    @classmethod
    def validate_options(cls, options: dict[str, Any] | None, num_speculative_tokens: int) -> dict[str, Any]:
        opts = dict(options or {})
        unknown = set(opts) - cls.OPTIONS
        if unknown:
            raise ValueError(f"Unknown solospec speculator_options {sorted(unknown)}; supported: {sorted(cls.OPTIONS)}")
        pair_dir = opts.get("pair_dir")
        if not isinstance(pair_dir, str) or not pair_dir.strip():
            raise ValueError("solospec requires speculator_options['pair_dir'] to be a non-empty path string")
        mask_token_id = opts.get("mask_token_id", DEFAULT_SOLOSPEC_MASK_TOKEN_ID)
        if isinstance(mask_token_id, bool) or not isinstance(mask_token_id, int) or mask_token_id < 0:
            raise ValueError(f"solospec mask_token_id must be a non-negative int, got {mask_token_id!r}")
        draft_block_size = opts.get("draft_block_size", MAX_SOLOSPEC_NUM_TOKENS + 1)
        if (
            isinstance(draft_block_size, bool)
            or not isinstance(draft_block_size, int)
            or draft_block_size < num_speculative_tokens + 1
            or draft_block_size > MAX_SOLOSPEC_NUM_TOKENS + 1
        ):
            raise ValueError(
                f"solospec draft_block_size must be in [{num_speculative_tokens + 1}, "
                f"{MAX_SOLOSPEC_NUM_TOKENS + 1}], got {draft_block_size!r}"
            )
        for flag in (
            "use_fused_ops",
            "use_litetree_chain",
            "slice_lm_head",
            "use_draft_graph",
            "use_fa3",
            "use_fa3_target",
        ):
            if flag in opts and not isinstance(opts[flag], bool):
                raise ValueError(f"solospec {flag} must be a bool, got {opts[flag]!r}")
        return {
            "pair_dir": pair_dir,
            "mask_token_id": mask_token_id,
            "draft_block_size": draft_block_size,
            "use_fused_ops": opts.get("use_fused_ops", True),
            "use_litetree_chain": opts.get("use_litetree_chain", True),
            "use_draft_graph": opts.get("use_draft_graph", False),
            "use_fa3": opts.get("use_fa3", False),
            "use_fa3_target": opts.get("use_fa3_target", False),
            "slice_lm_head": opts.get("slice_lm_head", True),
        }

    @classmethod
    def configure(cls, spec: "SpeculativeConfig") -> None:
        if getattr(spec, "draft_sample_method", "greedy") != "greedy":
            raise ValueError("SoloSpec supports greedy drafts only, without proposal logits")
        if getattr(spec, "enable_adaptive_verification", False):
            raise ValueError("SoloSpec does not expose confidences for adaptive verification")
        super().configure(spec)
        if spec.num_speculative_tokens is None:
            spec.num_speculative_tokens = DEFAULT_SOLOSPEC_NUM_TOKENS
        num_spec = spec.num_speculative_tokens
        if not (1 <= num_spec <= MAX_SOLOSPEC_NUM_TOKENS):
            raise ValueError(
                f"solospec num_speculative_tokens must be in [1, {MAX_SOLOSPEC_NUM_TOKENS}], got {num_spec}"
            )
        cls.validate_options(spec.speculator_options, num_spec)
