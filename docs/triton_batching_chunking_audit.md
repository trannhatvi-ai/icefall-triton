# Triton Batching + Chunking Artifact Audit

- Required artifacts ready: `True`

| Area | Artifact | Required | Status | Evidence |
| --- | --- | ---: | --- | --- |
| batching | `benchmark/outputs/triton_dynamic_batching_all_buckets_results.json` | True | ready | 1 recommended row(s) |
| long_audio | `benchmark/outputs/triton_chunk_size_real_reference_evaluation.json` | True | ready | best_chunk=15.0, wer=0.363636, cer=0.212846, risk=n/a |
| long_audio | `benchmark/outputs/triton_chunk_size_real_reference_silence_evaluation.json` | True | ready | best_chunk=15.0, wer=0.363636, cer=0.216625, risk=review |
| long_audio | `benchmark/outputs/long_real_reference/manifest_240s.jsonl` | True | ready | duration_sec=242.867, source_count=40 |
| long_audio | `benchmark/outputs/triton_chunk_size_real_reference_240s_fixed_evaluation.json` | False | pending | artifact not found |
| long_audio | `benchmark/outputs/triton_chunk_size_real_reference_240s_silence_evaluation.json` | False | pending | artifact not found |
