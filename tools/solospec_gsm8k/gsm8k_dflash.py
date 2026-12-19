# SPDX-License-Identifier: Apache-2.0
"""Qwen3.8-27B DFlash2 linear-chain control for the GSM8K comparison."""

import json
from pathlib import Path


def spec_config(path: str, k: int) -> dict:
    """Validate the local checkpoint before spawning vLLM workers."""
    model = Path(path).expanduser().resolve(strict=True)
    config = json.loads((model / "config.json").read_text(encoding="utf-8"))
    draft = config.get("dflash_config", {})
    if (
        "DFlash2DraftModel" not in config.get("architectures", [])
        or config.get("hidden_size") != 5120
        or config.get("vocab_size") != 248320
        or config.get("num_target_layers") != 64
        or draft.get("block_size") != 8
        or draft.get("target_layer_ids") != [5, 19, 33, 47, 61]
    ):
        raise ValueError(f"Expected a matching Qwen3.8-27B DFlash2 checkpoint in {model}")
    if type(k) is not int or not 1 <= k < draft["block_size"]:
        raise ValueError("DFlash2 chain length must be 1..7, excluding the pending root")
    if not (model / "model.safetensors").is_file():
        raise FileNotFoundError(model / "model.safetensors")
    return {"method": "dflash", "model": str(model), "num_speculative_tokens": k}
