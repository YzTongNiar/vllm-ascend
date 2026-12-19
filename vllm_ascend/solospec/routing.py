# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SoloSpec backend selection without loading the model, worker, or NPU operators."""

ONEPASS_WORKER_EXTENSION = "vllm_ascend.worker.v2.spec_decode.solospec.onepass_worker.SyntheticOnePassWorkerExtension"


def is_onepass_ar_control(config) -> bool:
    """Only the explicit One-Pass worker uses target FA3 without a speculator."""
    return (
        getattr(config, "speculative_config", False) is None
        and getattr(getattr(config, "parallel_config", None), "worker_extension_cls", None) == ONEPASS_WORKER_EXTENSION
    )


def uses_solospec_fa3_target(config) -> bool:
    """Share the selection gate between platform routing, tiling and page metadata."""
    spec = getattr(config, "speculative_config", None)
    if spec is None:
        return is_onepass_ar_control(config)
    # MRV2 stores registered out-of-tree names in custom_method. The built-in
    # method is None for a self-drafter like SoloSpec.
    return getattr(spec, "custom_method", None) == "solospec" and bool(
        (spec.speculator_options or {}).get("use_fa3_target")
    )
