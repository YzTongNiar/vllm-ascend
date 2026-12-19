"""Zero-collective TP-sharded RowParallel LoRA for SoloSpec Two-Pass and One-Pass."""

import re
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_reduce,
)


class SoloSpecRowParallelLoRA(nn.Module):
    """Wraps a vLLM RowParallelLinear (o_proj or out_proj) with static TP-sharded LoRA.

    Modes (controlled by shared `ctrl["mode"]`):
      - "off":   base linear only (Zero overhead)
      - "all":   Two-Pass draft — applies LoRA to all rows [0:T]
      - "slice": One-Pass packed — applies LoRA ONLY to rows [slice_start:slice_end] (e.g. [33:64]),
                 leaving verifier V[0:32] and P_prime[32] bitwise untouched.
    Adds local LoRA partial sum BEFORE the existing TP AllReduce -> 0 extra HCCL collectives.
    """

    def __init__(
        self,
        base_linear: nn.Module,
        lora_a_shard: torch.Tensor,  # [r, local_in] bf16
        lora_b: torch.Tensor,        # [out, r] bf16
        scale: float,
        ctrl: dict,
    ) -> None:
        super().__init__()
        self.base = base_linear
        self.register_buffer("lora_a", lora_a_shard.contiguous(), persistent=False)
        self.register_buffer("lora_b", lora_b.contiguous(), persistent=False)
        self.scale = float(scale)
        self.ctrl = ctrl
        # Mirror attributes callers might inspect
        self.reduce_results = getattr(base_linear, "reduce_results", True)

    def forward(self, input_: torch.Tensor):
        mode = self.ctrl["mode"]
        if mode == "off":
            return self.base(input_)

        # Run base local matmul WITHOUT TP all-reduce, add LoRA locally, then 1 single all-reduce
        orig_reduce = self.base.reduce_results
        self.base.reduce_results = False
        try:
            out, bias = self.base(input_)
        finally:
            self.base.reduce_results = orig_reduce

        if mode == "all":
            u = F.linear(input_, self.lora_a)
            delta = F.linear(u, self.lora_b)
            out = (out.float() + delta.float() * self.scale).to(out.dtype)
        elif mode == "slice":
            s0 = self.ctrl["slice_start"]
            s1 = self.ctrl["slice_end"]
            u = F.linear(input_[s0:s1], self.lora_a)
            delta = F.linear(u, self.lora_b)
            out = out.clone()
            out[s0:s1] = (out[s0:s1].float() + delta.float() * self.scale).to(out.dtype)
        else:
            raise ValueError(f"Unknown SoloSpec LoRA mode: {mode}")

        if orig_reduce and get_tensor_model_parallel_world_size() > 1:
            out = tensor_model_parallel_all_reduce(out)
        if bias is not None:
            out = out + bias
        return out, None


def attach_twopass_lora(language_model: nn.Module, pair_dir: str, ctrl: dict, device: torch.device):
    """Attach real nvidia/Qwen3.8-27B-SoloSpec (r=128, alpha=256) LoRA to o_proj & out_proj."""
    import json
    from pathlib import Path

    pair = Path(pair_dir)
    cfg = json.loads((pair / "adapter_config.json").read_text())
    r = int(cfg["r"])
    scale = float(cfg["lora_alpha"]) / r
    weights = load_file(str(pair / "adapter_model.safetensors"), device="cpu")

    tp_rank = get_tensor_model_parallel_rank()
    tp_size = get_tensor_model_parallel_world_size()

    attached = 0
    for idx, layer in enumerate(language_model.model.layers):
        if hasattr(layer, "linear_attn") and layer.linear_attn is not None:
            prefix = f"base_model.model.model.layers.{idx}.linear_attn.out_proj"
            a_full = weights[f"{prefix}.lora_A.weight"]  # [r, 6144]
            b_full = weights[f"{prefix}.lora_B.weight"]  # [5120, r]
            local_in = a_full.shape[1] // tp_size
            a_shard = a_full[:, tp_rank * local_in : (tp_rank + 1) * local_in].to(device=device, dtype=torch.bfloat16)
            b_dev = b_full.to(device=device, dtype=torch.bfloat16)
            layer.linear_attn.out_proj = SoloSpecRowParallelLoRA(
                layer.linear_attn.out_proj, a_shard, b_dev, scale, ctrl
            )
            attached += 1
        elif hasattr(layer, "self_attn") and layer.self_attn is not None:
            prefix = f"base_model.model.model.layers.{idx}.self_attn.o_proj"
            a_full = weights[f"{prefix}.lora_A.weight"]
            b_full = weights[f"{prefix}.lora_B.weight"]
            local_in = a_full.shape[1] // tp_size
            a_shard = a_full[:, tp_rank * local_in : (tp_rank + 1) * local_in].to(device=device, dtype=torch.bfloat16)
            b_dev = b_full.to(device=device, dtype=torch.bfloat16)
            layer.self_attn.o_proj = SoloSpecRowParallelLoRA(
                layer.self_attn.o_proj, a_shard, b_dev, scale, ctrl
            )
            attached += 1
    return attached, r, scale


def swap_synthetic_lora_rank(language_model: nn.Module, new_rank: int, device: torch.device):
    """Replace attached SoloSpecRowParallelLoRA weights with synthetic rank weights (e.g. r=256/512 for One-Pass 402M)."""
    torch.manual_seed(1234)
    for layer in language_model.model.layers:
        mod = None
        if hasattr(layer, "linear_attn") and layer.linear_attn is not None:
            mod = layer.linear_attn.out_proj
        elif hasattr(layer, "self_attn") and layer.self_attn is not None:
            mod = layer.self_attn.o_proj
        if isinstance(mod, SoloSpecRowParallelLoRA):
            local_in = mod.lora_a.shape[1]
            out_dim = mod.lora_b.shape[0]
            mod.lora_a = (torch.randn((new_rank, local_in), device=device, dtype=torch.bfloat16) * 1e-3).contiguous()
            mod.lora_b = (torch.randn((out_dim, new_rank), device=device, dtype=torch.bfloat16) * 1e-3).contiguous()


class SoloSpecColumnParallelLoRA(nn.Module):
    """Replicated A, local output rows of B. No reduction or gather."""

    def __init__(self, base_linear, lora_a, lora_b_local, scale, ctrl):
        super().__init__()
        self.base = base_linear
        self.register_buffer("lora_a", lora_a.contiguous(), persistent=False)
        self.register_buffer("lora_b", lora_b_local.contiguous(), persistent=False)
        self.scale = float(scale)
        self.ctrl = ctrl

    def forward(self, input_):
        out, bias = self.base(input_)
        mode = self.ctrl["mode"]
        if mode == "off":
            return out, bias
        if mode == "all":
            rows = slice(None)
        elif mode == "slice":
            rows = slice(self.ctrl["slice_start"], self.ctrl["slice_end"])
        else:
            raise ValueError(f"Unknown SoloSpec LoRA mode: {mode}")
        delta = F.linear(F.linear(input_[rows], self.lora_a), self.lora_b)
        result = out.clone()
        result[rows] = (out[rows].float() + delta.float() * self.scale).to(out.dtype)
        return result, bias


def restore_onepass_lora(handle):
    """Restore original modules after releasing graphs that reference synthetic weights."""
    for parent, name, original in reversed(handle["originals"]):
        setattr(parent, name, original)
    handle["originals"].clear()


def attach_synthetic_onepass_402m_lora(language_model, lora_ctrl, device):
    """Synthetic timing proxy. Ranks 176/168 give 401,629,184 logical parameters on Qwen3.8."""
    tp = get_tensor_model_parallel_world_size()
    rank = get_tensor_model_parallel_rank()
    shared = torch.Generator(device=device).manual_seed(1234)
    local = torch.Generator(device=device).manual_seed(5678 + rank)
    handle = {"originals": [], "logical_params": 0, "local_params": 0, "column_rank": 176, "row_rank": 168}

    def sample(shape, generator):
        return torch.randn(shape, generator=generator, device=device, dtype=torch.bfloat16) * 1e-3

    try:
        for layer in language_model.model.layers:
            if layer.layer_type == "linear_attention":
                parent = layer.linear_attn
                columns, row = ("in_proj_qkvz", "in_proj_ba"), "out_proj"
            else:
                parent = layer.self_attn
                columns, row = ("qkv_proj",), "o_proj"
            for name in (*columns, row):
                original = getattr(parent, name)
                base = original.base if isinstance(original, SoloSpecRowParallelLoRA) else original
                out_dim, in_dim = base.weight.shape
                if name == row:
                    r = handle["row_rank"]
                    a = sample((r, in_dim), local)
                    b = sample((out_dim, r), shared)
                    wrapper = SoloSpecRowParallelLoRA
                    handle["logical_params"] += r * (tp * in_dim + out_dim)
                else:
                    r = handle["column_rank"]
                    a = sample((r, in_dim), shared)
                    b = sample((out_dim, r), local)
                    wrapper = SoloSpecColumnParallelLoRA
                    handle["logical_params"] += r * (in_dim + tp * out_dim)
                handle["local_params"] += a.numel() + b.numel()
                handle["originals"].append((parent, name, original))
                setattr(parent, name, wrapper(base, a, b, 2.0, lora_ctrl))
    except Exception:
        restore_onepass_lora(handle)
        raise
    handle["physical_params_tp"] = tp * handle["local_params"]
    if rank == 0:
        print(f"[SoloSpec] synthetic LoRA logical={handle['logical_params']:,} "
              f"including replicas across TP={tp}: {handle['physical_params_tp']:,}", flush=True)
    return handle
