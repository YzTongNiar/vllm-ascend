# SPDX-License-Identifier: Apache-2.0
"""Match vLLM's bonus-inclusive acceptance length, excluding earlier requests."""

from collections import Counter

PREFIX = "vllm:spec_decode_num_"
FIELDS = ("drafts", "draft_tokens", "accepted_tokens")


def _snapshot(samples) -> dict[str, int]:
    counts = Counter()
    for name, value in samples:
        field = name.removeprefix(PREFIX)
        if name.startswith(PREFIX) and field in FIELDS:
            if value < 0 or not float(value).is_integer():
                raise ValueError(f"Invalid {name} counter: {value}")
            counts[field] += int(value)
    missing = set(FIELDS) - counts.keys()
    if missing:
        raise ValueError(f"Missing speculative decoding counters: {sorted(missing)}")
    return dict(counts)


def llm_snapshot(llm) -> dict[str, int]:
    # get_metrics() also exposes per-position Vector objects without .value.
    return _snapshot((m.name, m.value) for m in llm.get_metrics() if hasattr(m, "value"))


def http_snapshot(metrics_text: str) -> dict[str, int]:
    from prometheus_client.parser import text_string_to_metric_families

    return _snapshot(
        (sample.name.removesuffix("_total"), sample.value)
        for family in text_string_to_metric_families(metrics_text)
        for sample in family.samples
        if sample.name.endswith("_total")
    )


def acceptance(before: dict[str, int], after: dict[str, int], num_spec: int) -> dict:
    """Aggregate over all engines of one isolated LLM or localhost server."""
    delta = {k: after[k] - before[k] for k in FIELDS}
    rounds, proposed, accepted = (delta[k] for k in FIELDS)
    if not (0 < rounds <= proposed <= rounds * num_spec and 0 <= accepted <= proposed):
        raise ValueError(f"Inconsistent or absent speculative decoding activity: {delta}, K={num_spec}")
    return {
        **delta,
        "tau": 1 + accepted / rounds,
        "draft_acceptance_rate": accepted / proposed,
    }
