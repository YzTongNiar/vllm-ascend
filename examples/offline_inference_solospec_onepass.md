# SoloSpec One-Pass on Ascend A3

This experimental worker extension runs a single request on an idle Qwen3.8-27B BF16 TP4 model.
It creates deterministic synthetic LoRA shards and a rank-256 scorer in memory. Both are untrained.
Use it to check execution, cache state and replay. Acceptance rate, speedup and generation quality with trained weights remain unknown.

## Run

Use four idle A3 devices, an installed `flash_attn_npu_3` with scheduler metadata and paged LSE support, and a local model directory.
The example uses the V2 runner. It temporarily swaps 176 projections and restores them on exit.
Do not send concurrent requests to this worker. Keep prompt length plus output budget plus 31 positions within 4096.

```bash
# Allow vLLM workers enough time to close HCCL and compiler processes.
export VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS=40
python examples/offline_inference_solospec_onepass.py --model "$MODEL" --out eager.json
python examples/offline_inference_solospec_onepass.py --model "$MODEL" --out graph.json --graph --prefix 127
python examples/offline_inference_solospec_onepass.py --model "$MODEL" --out generate.json \
  --generate-only --graph --prompt 'Write a binary search in Python.' --limit 32
```

Generation calls `generate_synthetic_onepass` with token IDs and no AR answers. Add repeatable `--stop-id` arguments to stop after emitting a specified token. The default generates the requested number of tokens even after EOS. The JSON reports agreement across ranks.

Verification calls `verify_synthetic_onepass` between independent greedy vLLM generations. It checks the ordinary proposal loop and a separate controlled tree whose correct descendants occupy rows 2 and 5. The controlled path tests noncontiguous cache compaction. It supplies no candidates to the ordinary loop. Each rank checks that enabling LoRA preserves the first 33 hidden rows exactly and changes the draft rows. With `--graph`, compare every replayed tree, accepted path, bonus and soft carry fingerprint to eager execution.

## Execution boundary

The AR control uses FA3 through an explicit worker extension selection. One-Pass uses a private FA3 causal prefill, then one packed 64-row backbone forward per round. Rows 0–31 verify a tree, row 32 repeats the pending root and rows 33–63 draft. FA3 reads the committed prefix. A masked local attention uses FP32 log-sum-exp to combine the two contributions. Only accepted verifier rows advance KV, GDN and convolution state.

The outer vLLM engine runs eagerly. Only the fixed Q64 forward is captured on request. Metadata preparation, sampling, CPU tree construction and commit run outside the graph. Each RPC owns its private caches and graph. This example does not enable continuous batching, scheduler-managed speculative slots or OpenAI serving.

## Recheck artifacts

Save stdout and stderr in a sibling `.log` and the process return code in a sibling `.exit` with the same basename as each JSON. The audit verifies the per-rank trace, model and FA3 evidence and flags shutdown warnings. The reference check needs the original SoloSpec Qwen One-Pass serving directory in `REF`.

```bash
python tools/check_solospec_onepass.py . --run eager graph --require-cross-page
python tools/check_onepass_head_reference.py --head "$REF/head.py" \
  --runtime "$REF/qwen_onepass_runtime.py" --all-commits --out ref.json
```
