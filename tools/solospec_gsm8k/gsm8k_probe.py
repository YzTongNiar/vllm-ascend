# SPDX-License-Identifier: Apache-2.0
"""Per-rank MRV2 replay evidence for the offline DSpark and DFlash2 runs."""

from collections import Counter


def _groups(owner, context):
    records = []
    for groups in getattr(owner, "attn_groups", ()):
        for group in groups:
            backend = group.backend
            name = group.layer_names[0]
            record = {
                "id": group.kv_cache_group_id,
                "backend": f"{backend.__module__}.{backend.__qualname__}",
                "layers": len(group.layer_names),
                "sample_layer": name,
                "manager_block_size": group.kv_cache_spec.block_size,
                "kernel_block_size": group.kernel_block_size,
                "builder_block_sizes": [getattr(b, "block_size", None) for b in group.metadata_builders],
            }
            # FA3 consumes K as [blocks, page, heads, dim] or [blocks, heads, page, dim].
            # Read the layer view, which can differ from the runner's manager allocation.
            if backend.__module__ == "vllm_ascend.attention.flash_attention_v3":
                layer = context.get(name)
                cache = getattr(layer, "kv_cache", None)
                if isinstance(cache, (tuple, list)):
                    cache = cache[0] if cache else None
                shape = list(getattr(cache, "shape", ()))
                hnd = getattr(getattr(layer, "impl", None), "use_hnd_kv_cache", None)
                record["cache_shape"] = shape
                record["hnd"] = hnd
                if len(shape) in (4, 5) and hnd is not None:
                    record["physical_block_size"] = shape[-2 if hnd else -3]
            records.append(record)
    return records


class _ReplayCounter:
    def __init__(self, manager):
        self.manager = manager
        self.counts = Counter()
        if manager is None:
            return
        self.original = manager.run_fullgraph
        self.had_override = "run_fullgraph" in vars(manager)
        manager.run_fullgraph = self.run

    def run(self, desc):
        result = self.original(desc)
        self.counts[desc.num_tokens] += 1
        return result

    def snapshot(self):
        return {
            "manager": type(self.manager).__name__ if self.manager is not None else None,
            "captured_tokens": sorted({d.num_tokens for d in getattr(self.manager, "graphs", {})}),
            "replays": sum(self.counts.values()),
            "by_tokens": {str(k): v for k, v in self.counts.items()},
        }

    def close(self):
        if self.manager is None:
            return
        if self.had_override:
            self.manager.run_fullgraph = self.original
        else:
            del self.manager.run_fullgraph


class Gsm8kGraphProbe:
    """Call gsm8k_graph_probe at idle boundaries with install, warmup, then measured."""

    def gsm8k_graph_probe(self, phase: str) -> dict:
        runner = self.model_runner
        draft = runner.speculator
        owners = {"target": runner, "draft": draft}
        managers = {"target": runner.cudagraph_manager, "draft": draft.query_cudagraph_manager}
        expected, probes = getattr(self, "_gsm8k_probe_state", ("install", {}))
        if phase != expected:
            raise ValueError(f"Expected probe phase {expected}, got {phase}")
        context = self.vllm_config.compilation_config.static_forward_context
        report = {"rank": self.rank, "phase": phase, "speculator": type(draft).__name__}
        try:
            for side, manager in managers.items():
                if phase == "install":
                    probes[side] = _ReplayCounter(manager)
                counter = probes[side]
                if counter.manager is not manager:
                    raise RuntimeError(f"{side} graph manager changed during measurement")
                report[side] = {**counter.snapshot(), "groups": _groups(owners[side], context)}
                counter.counts.clear()
        except Exception:
            for counter in probes.values():
                counter.close()
            self._gsm8k_probe_state = ("install", {})
            raise
        if phase == "measured":
            for counter in probes.values():
                counter.close()
            self._gsm8k_probe_state = ("install", {})
        else:
            self._gsm8k_probe_state = ("warmup" if phase == "install" else "measured", probes)
        return report
