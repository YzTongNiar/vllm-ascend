# SPDX-License-Identifier: Apache-2.0
"""Fixed-width DSpark settings for the local Qwen3.8-27B GSM8K runs."""

import json
from pathlib import Path


def spec_config(path: str, k: int) -> dict:
    """Use the checkpoint's serving width, independent of its training width."""
    root = Path(path)
    config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    if config.get("model_type") != "qwen3" or config.get("architectures") not in (
        ["DSparkDraftModel"],
        ["Qwen3DSparkModel"],
    ):
        raise ValueError(f"Expected a Qwen3 DSpark draft in {root}")
    if type(k) is not int or k != 7 or config.get("block_size") != k:
        raise ValueError("Qwen3.8-27B DSpark uses K=7 draft tokens and 8 target verification rows")
    expected = {
        "hidden_size": 5120,
        "vocab_size": 248320,
        "head_dim": 128,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "num_hidden_layers": 5,
        "markov_rank": 256,
    }
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(f"Unexpected DSpark {key} in {root}, expected {value}")
    features = config.get("dflash_config", config)
    if features.get("target_layer_ids") != [5, 19, 33, 47, 61] or features.get("mask_token_id") != 248070:
        raise ValueError("Expected the Qwen3.8-27B auxiliary layers and mask ID")
    # MRV2 inherits the target TP size. Leave adaptive verification and
    # Markov top-k disabled so all methods use their full fixed budgets.
    return {"method": "dspark", "model": str(root), "num_speculative_tokens": k}
