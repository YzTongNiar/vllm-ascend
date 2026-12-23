# SPDX-License-Identifier: Apache-2.0
"""Static, per-process A5 race selection."""

import os
from importlib import import_module
import torch.nn.functional as F


def _read(name: str, default: str) -> str:
    value = os.environ.get(name, default).strip().lower()
    if value not in ("stock", "a", "b"):
        raise ValueError(f"{name}={value!r}, expected stock, a or b")
    return value


DEFAULT = _read("VLLM_ASCEND_A5_OP_RACE", "stock")
GATE_OPT = _read("VLLM_ASCEND_A5_GATE_OPT", DEFAULT)
C2_OPT = _read("VLLM_ASCEND_A5_C2_OPT", DEFAULT)
DSPARK_OPT = _read("VLLM_ASCEND_A5_DSPARK_OPT", DEFAULT)


def _resolve(mode: str, suffix: str, stock):
    if mode == "stock":
        return stock
    module = import_module(f"vllm_ascend.ops.tree_race_{mode}.kernels")
    return getattr(module, f"race_{mode}_{suffix}")


router_gate = _resolve(GATE_OPT, "router_gate", F.linear)
c2_proj = _resolve(C2_OPT, "c2_proj", None)
dspark_linear = _resolve(DSPARK_OPT, "dspark_linear", F.linear)
C2_ENABLED = c2_proj is not None
