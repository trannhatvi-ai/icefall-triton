# Triton Hotword Biasing Results

These numbers compare an existing baseline JSON against real Triton re-inference using static-hotword model repo without HOTWORDS request input.

- Baseline JSON: `benchmark/outputs/domain_verify_baseline_wer.json`
- Negative baseline JSON: `benchmark/outputs/domain_verify_baseline_wer.json`
- Triton URL: `localhost:8001`
- Model: `transducer`
- Request hotwords sent: `False`
- Positive files: `10`
- Negative files: `0`

## Summary

| Metric | Value |
| --- | ---: |
| `baseline_hotword_recall` | 0.0 |
| `hotword_recall` | 0.095238 |
| `hotword_recall_delta` | 0.095238 |
| `baseline_wer` | 0.341014 |
| `hotword_wer` | 0.345622 |
| `wer_delta` | 0.004608 |
| `baseline_cer` | 0.201264 |
| `hotword_cer` | 0.19705 |
| `cer_delta` | -0.004215 |
| `baseline_false_insertions` | 0 |
| `hotword_false_insertions` | 0 |
| `average_latency_ms` | 571.94 |
| `p95_latency_ms` | 867.483 |
| `rtf` | 0.0759 |

## Positive Rows

| Audio | Hotwords | Baseline hits | Hotword hits | Baseline WER | Hotword WER |
| --- | --- | ---: | ---: | ---: | ---: |
| `Digital_Civic_Underground_Presented_by_Julia_Vallera_DOT_flac_00140.wav` | `WANNA, INTRODUCE, SHANGHAI, ABBY` | 0 | 0 | 1.0 | 1.0 |
| `Digital_Civic_Underground_Presented_by_Julia_Vallera_DOT_flac_00024.wav` | `HEAR` | 0 | 0 | 0.26087 | 0.26087 |
| `Digital_Civic_Underground_Presented_by_Julia_Vallera_DOT_flac_00388.wav` | `PERCENTAGE, COMPUTER, DESKTOP, SMARTPHONES` | 0 | 0 | 0.653846 | 0.653846 |
| `Digital_Civic_Underground_Presented_by_Julia_Vallera_DOT_flac_00533.wav` | `WEBSITE, DIGITAL, INTERNET` | 0 | 2 | 0.259259 | 0.222222 |
| `Digital_Civic_Underground_Presented_by_Julia_Vallera_DOT_flac_00457.wav` | `OKAY, WEREN'T` | 0 | 0 | 0.193548 | 0.193548 |
| `Digital_Civic_Underground_Presented_by_Julia_Vallera_DOT_flac_00904.wav` | `BUILDING, VERMONT` | 0 | 0 | 1.0 | 1.0 |
| `Digital_Civic_Underground_Presented_by_Julia_Vallera_DOT_flac_00578.wav` | `DIGITAL` | 0 | 0 | 0.24 | 0.24 |
| `Digital_Civic_Underground_Presented_by_Julia_Vallera_DOT_flac_00860.wav` | `LONG, SAYING` | 0 | 0 | 0.290323 | 0.354839 |
| `Digital_Civic_Underground_Presented_by_Julia_Vallera_DOT_flac_00759.wav` | `OKAY` | 0 | 0 | 0.5 | 0.5 |
| `Digital_Civic_Underground_Presented_by_Julia_Vallera_DOT_flac_00889.wav` | `INTO` | 0 | 0 | 0.2 | 0.2 |

## Negative Rows

| Audio | Hotwords | Baseline hits | Hotword hits | Baseline WER | Hotword WER |
| --- | --- | ---: | ---: | ---: | ---: |
