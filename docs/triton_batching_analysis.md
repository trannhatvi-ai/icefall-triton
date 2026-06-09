# Triton Batching Analysis

## Current Status

The repository now supports two distinct serving/benchmark modes:

| Mode | Model | Meaning |
| --- | --- | --- |
| Concurrent baseline | `transducer` | Multiple independent gRPC requests; `max_batch_size: 0`; no Triton dynamic batching. |
| Dynamic batching experiment | `transducer_dynamic` | Explicit batch dimension, `max_batch_size: 16`, Triton `dynamic_batching` enabled. |

The custom beam decoder now accepts `ORT_PROVIDERS`, but the safe default remains CPU:

```bash
ORT_PROVIDERS=CUDAExecutionProvider,CPUExecutionProvider
```

If CUDAExecutionProvider is unavailable in the Triton Python backend environment, the decoder falls back to CPUExecutionProvider. Do not claim GPU speedup unless the report shows the actual provider and a GPU-visible Triton run.

## Dynamic Batching Shape Rule

Triton dynamic batching can merge requests only when tensor shapes are compatible. For the current ASR input:

```text
AUDIO: [-1]
SAMPLE_RATE: [1]
```

Audio files with different durations produce different `AUDIO` shapes. A 2-second file and a 30-second file can be scheduled concurrently, but they cannot be merged into one dynamic batch unless the pipeline adds padding plus an audio-length input.

## Benchmark Policies

`scripts/triton_asr/benchmark_batching.py` now supports:

```bash
python scripts/triton_asr/benchmark_batching.py \
  --audio-dir models/hf_direct_test/test_wavs \
  --model-name transducer_dynamic \
  --mode dynamic \
  --batch-sizes 1,2,4,8,16 \
  --policy both \
  --duration-buckets 0-5,5-15,15-60 \
  --mixed-short-long \
  --short-p95-sla-ms 1000 \
  --long-latency-sla-ms 3000 \
  --rtf-target 1.0 \
  --output docs/archive/results/triton_asr_dynamic_batching_results.md \
  --json-output benchmark/outputs/triton_dynamic_batching_results.json
```

Policies:

| Policy | Queue delay recorded | Behavior |
| --- | ---: | --- |
| `latency_first` | 20000 us | Buckets by duration so short files are not blocked by long files. |
| `throughput_first` | 100000 us | Builds larger mixed workloads to measure throughput tradeoffs. |
| `all_buckets` | 20000 us per bucket | Processes every non-empty duration bucket and aggregates short/long metrics. |
| `both` | both values | Runs `latency_first` and `throughput_first`. |
| `all` | all values | Runs `latency_first`, `throughput_first`, and `all_buckets`. |

The report includes `short_file_p95_ms`, `long_file_latency_ms`, provider, GPU name, GPU memory, shape compatibility, SLA pass/fail fields, a `recommended` field, and an observation explaining whether Triton can actually merge the requests.

The production-facing policy logic lives in:

```text
scripts/triton_asr/batching_policy.py
```

The benchmark imports that module, so the measured policies and the reusable queue policy stay aligned.

## Existing Concurrent Baseline

Previously measured concurrent baseline:

| Concurrent requests | Audio files | Audio seconds | Wall latency ms | Avg latency ms | P95 latency ms | RTF | Throughput audio sec/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 6.625 | 6276.905 | 1122.47 | 1122.47 | 0.9475 | 1.0555 |
| 2 | 2 | 13.25 | 3373.133 | 508.1 | 593.599 | 0.2546 | 3.9281 |
| 4 | 4 | 26.5 | 3037.351 | 593.485 | 784.799 | 0.1146 | 8.7247 |
| 8 | 8 | 53.0 | 5195.898 | 1320.979 | 2373.03 | 0.098 | 10.2004 |
| 16 | 16 | 106.0 | 9889.583 | 2097.567 | 3459.253 | 0.0933 | 10.7183 |

These numbers came from real Triton requests, but the decoder path was CPU-bound. Treat them as CPU-path serving evidence, not GPU acceleration evidence.

## GPU Instance Scaling Rubric

Current local GPU visibility from Windows:

| GPU | VRAM MB | Used MB | Driver |
| --- | ---: | ---: | --- |
| NVIDIA GeForce RTX 3050 Laptop GPU | 4096 | 0 | 555.97 |

For any GPU target, choose instance count by benchmark rather than GPU name:

1. Start with `instance_count=1`.
2. Increase batch/concurrency inside that instance first.
3. Try `instance_count=2+` only when VRAM still has 20-30% headroom after the target batch.
4. Keep the higher instance count only if P95 latency stays within SLA, RTF stays below target, and throughput increases.
5. If GPU util is low but CPU util is high, optimize Python decode/backend before adding GPU instances.

The RTX 3050 result is one measured example, not the general rule: VRAM was close to full, so `instance_count=1` is the safe choice on that machine.

## Latest CPU-Path Measured Run

Triton server status:

- `transducer`: READY
- `transducer_dynamic`: READY
- Triton container log: NVIDIA driver was not detected, so GPU functionality is unavailable inside the container.

Dynamic batching was measured on a generated mixed workload under `benchmark/outputs/mixed_wavs`:

| Policy | Request count | Shape compatible | Short P95 ms | Long latency ms | RTF | Throughput audio sec/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| latency_first | 16 | true | 1284.223 | n/a | 0.1741 | 5.7427 |
| throughput_first | 16 | false | 3665.682 | 4668.44 | 0.079 | 12.6577 |

Conclusion: `throughput_first` gives higher throughput on the mixed workload, but it increases short-file tail latency. For interactive upload/API use, default to `latency_first`; for offline batch processing, `throughput_first` can be used when tail latency is acceptable.

## Latest GPU-Path Measured Run

GPU setup:

- Docker was started with `--gpus all`.
- Triton collected metrics for `NVIDIA GeForce RTX 3050 Laptop GPU`.
- ONNX Runtime in `.venv-icefall310` was upgraded to `onnxruntime-gpu==1.20.1`.
- Triton was started with `ORT_PROVIDERS=CUDAExecutionProvider,CPUExecutionProvider`.
- GPU memory reached about `3940 MiB / 4096 MiB` after benchmark, so this 4GB GPU is close to full.

Dynamic batching GPU results on the same generated mixed workload:

| Policy | Request count | Shape compatible | Short P95 ms | Long latency ms | RTF | Throughput audio sec/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| latency_first | 16 | true | 2674.1 | n/a | 0.1887 | 5.2996 |
| throughput_first | 16 | false | 8096.307 | 7638.056 | 0.1005 | 9.9466 |

Chunk-size GPU results on the synthetic 30s WAV:

| Chunk sec | Chunks | Total latency ms | RTF |
| ---: | ---: | ---: | ---: |
| 5 | 6 | 2917.205 | 0.0972 |
| 10 | 3 | 1939.588 | 0.0647 |
| 15 | 2 | 1910.602 | 0.0637 |
| 30 | 1 | 2329.242 | 0.0776 |

Conclusion: GPU execution is now enabled, but on this RTX 3050 Laptop 4GB setup it is slower than the previous CPU-path run for this small Python-backend beam-search workload. The likely causes are GPU transfer/session overhead, Python backend/beam-search control flow still running on CPU, and tight VRAM. For any larger GPU, rerun the same benchmark matrix and keep only configurations that improve throughput without breaking P95/RTF targets.

## Full Queue Policy: all_buckets

`latency_first` is intentionally narrow: it proves short files can stay in the short-duration bucket. That is why `Long latency ms` is `n/a` in those rows.

For a full queue containing both short and long audio, use `all_buckets`:

- Split all pending requests into duration buckets such as `0-5`, `5-15`, `15-60`.
- Run one compatible batch per non-empty bucket.
- Pad only inside that bucket and send `AUDIO_LENGTH`.
- Aggregate short-file P95 and long-file latency into one row.

Latest measured GPU result:

| Batch capacity | Buckets processed | Short P95 ms | Long latency ms | RTF | Throughput audio sec/s |
| ---: | --- | ---: | ---: | ---: | ---: |
| 4 | `0-5 + 15-60` | 3151.974 | 2880.81 | 0.2574 | 3.885 |
| 8 | `0-5 + 15-60` | 747.959 | 2272.084 | 0.1781 | 5.6158 |

This is the clearest policy for production-style mixed queues: short and long files are both processed, but they are not forced into the same batch.
