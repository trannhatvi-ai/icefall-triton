# Triton Offline Chunked ASR Report

This is offline chunking, not realtime streaming.

For chunk-size selection, use the sweep report path:

```bash
python scripts/triton_asr/client_offline_chunked.py \
  --audio models/hf_direct_test/test_wavs/1089-134686-0001.wav \
  --url localhost:8001 \
  --model-name transducer \
  --chunk-seconds-list 5,10,15,30 \
  --markdown-output docs/triton_chunk_size_evaluation.md \
  --json-output benchmark/outputs/triton_chunk_size_evaluation.json
```

Selection rule: use the smallest chunk size that keeps WER/CER stable, keeps RTF below 1.0, and does not create obvious boundary errors at chunk joins.

Production candidate command for audio with pauses:

```bash
python scripts/triton_asr/client_offline_chunked.py \
  --audio benchmark/outputs/long_real_reference/peoples_speech_long_60s.wav \
  --url localhost:8001 \
  --model-name transducer \
  --chunk-seconds-list 10,15,30 \
  --chunk-strategy silence \
  --boundary-search-seconds 1.0 \
  --silence-threshold 0.01 \
  --reference "REFERENCE TEXT HERE" \
  --markdown-output docs/triton_chunk_size_real_reference_silence_evaluation.md \
  --json-output benchmark/outputs/triton_chunk_size_real_reference_silence_evaluation.json
```

Current default remains `15s`, no overlap, fixed strategy. The measured `silence` strategy did not beat fixed on the current People's Speech long-reference benchmark.

| Strategy | Chunk sec | WER | CER | RTF | Decision |
| --- | ---: | ---: | ---: | ---: | --- |
| fixed | 15 | 0.363636 | 0.212846 | 0.0725 | Default |
| silence | 15 | 0.363636 | 0.216625 | 0.0737 | Keep as optional benchmark |

Chunk reports now include boundary metrics:

| Metric | Meaning |
| --- | --- |
| `empty_chunk_count` | Number of chunks with empty/low-speech transcript |
| `max_boundary_shift_sec` | Largest timestamp shift from the nominal fixed boundary |
| `boundary_risk` | `normal` or `review` |

Longer real-reference dataset has been prepared:

| Audio | Duration sec | Sources | Benchmark status |
| --- | ---: | ---: | --- |
| `benchmark/outputs/long_real_reference/peoples_speech_long_240s.wav` | 242.867 | 40 | Pending rerun; Triton gRPC returned connection refused during the 240s sweep |

Rerun command when Triton is ready:

```bash
python scripts/triton_asr/client_offline_chunked.py \
  --audio benchmark/outputs/long_real_reference/peoples_speech_long_240s.wav \
  --url localhost:8001 \
  --model-name transducer \
  --chunk-seconds-list 15,30 \
  --chunk-strategy fixed \
  --reference-file benchmark/outputs/long_real_reference/manifest_240s.jsonl \
  --markdown-output docs/triton_chunk_size_real_reference_240s_fixed_evaluation.md \
  --json-output benchmark/outputs/triton_chunk_size_real_reference_240s_fixed_evaluation.json
```

## Summary

| Metric | Value |
| --- | ---: |
| Audio | models/hf_direct_test/test_wavs/1089-134686-0001.wav |
| Duration sec | 6.62 |
| Chunks | 3 |
| Total latency ms | 391.57 |
| Realtime factor | 0.059 |

## Transcript

AFTER EARLY NIGHTFALL THE YELLOW LAMPS WOULD LIE UP HERE AND THERE THE SQUALID QUARTER OF THE BROTHEL

## Chunks

| Index | Start sec | End sec | Latency ms | RTF | Transcript |
| ---: | ---: | ---: | ---: | ---: | --- |
| 0 | 0.00 | 3.00 | 183.36 | 0.061 | AFTER EARLY NIGHTFALL THE YELLOW LAMPS WOULD LIE |
| 1 | 3.00 | 6.00 | 134.30 | 0.045 | UP HERE AND THERE THE SQUALID QUARTER OF THE BROTHEL |
| 2 | 6.00 | 6.62 | 41.26 | 0.066 |  |
