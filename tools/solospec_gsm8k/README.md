# Offline Qwen3.8-27B GSM8K comparison on Ascend A3

Run from a paired MRV2 environment with four assigned, idle devices, a working
`flash_attn_npu_3` installation and BF16 checkpoints. The AR control selects
target FA3 using the existing worker extension. It never calls a synthetic RPC.
SoloSpec uses the real Two-Pass adapter. The synthetic One-Pass harness is
excluded. The other methods use linear K7 verification with the opt-in
`additional_config.qwen_spec_fa3` setting. Ineligible configurations raise an
error. The setting is off by default.

This benchmark defaults to SoloSpec K7 with a 32-row draft and eight target
verification rows (anchor plus seven proposals). For the original performance
configuration, pass `--solospec-k 15` only on the SoloSpec invocation. That
configuration produced different greedy token sequences from AR on 310 of
1,319 questions in the original evaluation. The serving default is unchanged.
Use separate output directories for each width. The comparison rejects
changes to the verification width between shards.

Set `MODEL_ROOT` to the directory containing `weight/Qwen3.8-27B`,
`Qwen3.8-27B-SoloSpec`, `Qwen3.8-27B-DSpark` and `Qwen3.8-27B-DFlash2`.
Use trusted local weights. Set `DATA` to the official OpenAI GSM8K main
[test split](https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl).
The reader validates the entire file against its SHA-256 before slicing.

```bash
set -eu
tools="$PWD/tools/solospec_gsm8k"
export PYTHONPATH="$tools:${PYTHONPATH:-}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn HF_HUB_OFFLINE=1
mkdir run
for m in ar solospec dspark dflash; do
    status=0
    python -u "$tools/bench_solospec_gsm8k.py" --method "$m" \
        --model-root "$MODEL_ROOT" --data "$DATA" --start 0 --count 32 \
        --out "run/$m.jsonl" >"run/$m.log" 2>&1 || status=$?
    echo "$status" >"run/$m.exit"
    test "$status" = 0
done
python "$tools/compare_solospec_gsm8k.py" --data "$DATA" --require-identical run/{ar,solospec,dspark,dflash}.jsonl
```

For a full evaluation, set `--count 1319` or partition the test split using
`--start` and `--count`. Keep all methods for one range on the same devices.
Pass each range in order, AR first followed by the same ordered methods.
Add `--full` to require zero exit codes and exact coverage. The report pools
request times, output counts and raw speculation counters across ranges.
The independent `--require-identical` check fails on the first question
whose output token IDs differ from AR. Omit it when auditing divergences.

The target uses FULL_DECODE_ONLY. Each measured B1 call includes tokenization,
prefill, greedy generation and output decoding. The chat template, engine
startup, two synthetic warmups, file I/O and networking are excluded.
Prefix caching and thinking are disabled. The 512-token limit and strict
last-line `#### number` grading affect accuracy. Compare truncation, generated
lengths and exact token matches alongside total wall time. Different K values
measure the configurations as deployed.

DSpark and DFlash2 workers count successful target and draft full-graph calls
in Python. Inspect the measured per-rank groups in the final JSONL record for
FA3 selection, physical page size and actual replay widths. The counters add
a small amount of work on those paths. Check AR and SoloSpec runtime logs
separately for target replay and the SoloSpec draft FA3 bucket messages.
