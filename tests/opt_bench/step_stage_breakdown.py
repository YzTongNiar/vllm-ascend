# SPDX-License-Identifier: Apache-2.0
"""Install inside each MRV2 worker after graph warmup, around steady decode.

    with profile("L15", warmup=5, every=10) as rows:
        run_decode_loop()

One execute_model through sample_tokens per step. Install once per worker
process on its execution thread. Synchronization serializes overlaps, so use
a separate uninstrumented run for throughput. other_host_ms includes any
unhooked device work and the gap between runner calls. Missing stages show
up in calls, including FULL misses. Files are per process, flushed on exit.
"""

import json
import os
from contextlib import ExitStack, contextmanager
from functools import wraps
from pathlib import Path
from threading import get_ident
from time import perf_counter_ns
from unittest.mock import patch

STAGES = (
    "draft_propose_ms",
    "stage_target_ms",
    "target_graph_replay_ms",
    "rejection_sample_ms",
    "post_commit_ms",
    "compact_queries_ms",
    "other_host_ms",
)


class Recorder:
    def __init__(self, synchronize, warmup, every, clock=perf_counter_ns):
        if every < 1 or warmup < 0:
            raise ValueError("require every >= 1 and warmup >= 0")
        self.sync, self.clock = synchronize, clock
        self.warmup, self.every = warmup, every
        self.owner = get_ident()
        self.rows = []
        self.step = 0
        self.active = False
        self.target = None

    def switch(self, name):
        self.sync()
        now = self.clock()
        self.row[self.current] += (now - self.last) / 1e6
        self.last, self.current = now, name

    def wrap(self, fn, name):
        @wraps(fn)
        def timed(obj, *args, **kwargs):
            if get_ident() != self.owner:
                return fn(obj, *args, **kwargs)
            if name == "begin":
                self.step += 1
                self.active = self.step > self.warmup and (self.step - self.warmup - 1) % self.every == 0
                if self.active:
                    self.row = dict.fromkeys(STAGES, 0.0)
                    self.row.update(step=self.step, calls={})
                    self.sync()
                    self.start = self.last = self.clock()
                    self.current = "other_host_ms"
                try:
                    return fn(obj, *args, **kwargs)
                except BaseException:
                    self.active = False
                    raise
            if not self.active:
                return fn(obj, *args, **kwargs)
            if name == "end":
                try:
                    result = fn(obj, *args, **kwargs)
                    self.switch(None)
                    self.row["total_ms"] = (self.last - self.start) / 1e6
                    self.rows.append(self.row)
                    return result
                finally:
                    self.active = False
            if name == "target_graph_replay_ms" and obj is not self.target:
                return fn(obj, *args, **kwargs)
            old, target = self.current, self.target
            if name == "stage_target_ms":
                self.target = obj.graph
            self.switch(name)
            calls = self.row["calls"]
            calls[name] = calls.get(name, 0) + 1
            try:
                return fn(obj, *args, **kwargs)
            finally:
                self.switch(old)
                self.target = target

        return timed


@contextmanager
def profile(prefix, *, warmup=5, every=1):
    import torch

    from vllm_ascend.worker.v2.model_runner import NPUModelRunner
    from vllm_ascend.worker.v2.spec_decode.tree.commit import TreeCommitCoordinator
    from vllm_ascend.worker.v2.spec_decode.tree.full_graph import TreeTargetGraph
    from vllm_ascend.worker.v2.spec_decode.tree.rejection_sampler import TreeRejectionSampler
    from vllm_ascend.worker.v2.spec_decode.tree.speculator import AscendTreeSpeculator

    hooks = [
        (NPUModelRunner, "execute_model", "begin"),
        (NPUModelRunner, "sample_tokens", "end"),
        (AscendTreeSpeculator, "propose", "draft_propose_ms"),
        (TreeTargetGraph, "replay", "stage_target_ms"),
        (torch.npu.NPUGraph, "replay", "target_graph_replay_ms"),
        (TreeRejectionSampler, "__call__", "rejection_sample_ms"),
        (TreeCommitCoordinator, "commit", "post_commit_ms"),
        (TreeCommitCoordinator, "compact_queries", "compact_queries_ms"),
    ]
    recorder = Recorder(torch.npu.synchronize, warmup, every)
    path = Path(f"{prefix}.{os.getpid()}.jsonl")
    path.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        for cls, method, name in hooks:
            stack.enter_context(patch.object(cls, method, recorder.wrap(getattr(cls, method), name)))
        try:
            yield recorder.rows
        finally:
            with path.open("a", encoding="utf-8") as output:
                for row in recorder.rows:
                    output.write(json.dumps(row) + "\n")


def self_test():
    ticks = iter(range(0, 100_000_000, 1_000_000))
    rec = Recorder(lambda: None, 1, 2, lambda: next(ticks))
    noop = lambda obj: None  # noqa: E731
    begin, end = (rec.wrap(noop, name) for name in ("begin", "end"))
    compact = rec.wrap(noop, "compact_queries_ms")
    propose = rec.wrap(compact, "draft_propose_ms")
    replay = rec.wrap(noop, "target_graph_replay_ms")
    stage = rec.wrap(lambda obj: replay(obj.graph), "stage_target_ms")
    rec.graph = object()
    for _ in range(5):
        begin(rec)
        stage(rec)
        propose(rec)
        end(rec)
    assert [row["step"] for row in rec.rows] == [2, 4]
    for row in rec.rows:
        assert sum(row[name] for name in STAGES) == row["total_ms"] == 9
        assert row["draft_propose_ms"] == row["stage_target_ms"] == 2
        assert row["compact_queries_ms"] == row["target_graph_replay_ms"] == 1
    print("exclusive timing PASS")


if __name__ == "__main__":
    self_test()
