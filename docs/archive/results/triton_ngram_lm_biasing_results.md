# Triton Token N-Gram LM Biasing Results

These numbers compare an existing baseline JSON against real Triton re-inference using a token n-gram LM model repo without HOTWORDS request input.

- Baseline JSON: `benchmark/outputs/peoples_speech_triton_wer_results.json`
- Negative baseline JSON: `benchmark/outputs/librispeech_test_clean_triton_wer_results.json`
- Triton URL: `localhost:8001`
- Model: `transducer`
- Request hotwords sent: `False`
- N-gram LM corpus: `benchmark/outputs/civic_tech_domain_corpus.txt`
- N-gram LM artifact: `models/triton_domain_ngram_lm.json`
- N-gram order / weight: `3 / 0.10`
- Positive files: `20`
- Negative files: `10`

## Summary

| Metric | Value |
| --- | ---: |
| `baseline_hotword_recall` | 0.0 |
| `hotword_recall` | 0.023256 |
| `hotword_recall_delta` | 0.023256 |
| `baseline_wer` | 0.386905 |
| `hotword_wer` | 0.380952 |
| `wer_delta` | -0.005952 |
| `baseline_cer` | 0.22842 |
| `hotword_cer` | 0.220452 |
| `cer_delta` | -0.007968 |
| `baseline_false_insertions` | 0 |
| `hotword_false_insertions` | 0 |
| `average_latency_ms` | 406.668 |
| `p95_latency_ms` | 726.816 |
| `rtf` | 0.0727 |

## Positive Rows

| Audio | Hotwords | Baseline hits | Hotword hits | Baseline WER | Hotword WER |
| --- | --- | ---: | ---: | ---: | ---: |
| `Digital_Civic_Underground_Presented_by_Julia_Vallera_DOT_flac_00140.flac` | `WANNA, INTRODUCE, SHANGHAI, ABBY` | 0 | 0 | 1.0 | 1.0 |
| `Digital_Civic_Underground_Presented_by_Julia_Vallera_DOT_flac_00024.flac` | `HEAR` | 0 | 0 | 0.26087 | 0.26087 |
| `Digital_Civic_Underground_Presented_by_Julia_Vallera_DOT_flac_00388.flac` | `PERCENTAGE, COMPUTER, DESKTOP, SMARTPHONES` | 0 | 0 | 0.653846 | 0.576923 |
| `Digital_Civic_Underground_Presented_by_Julia_Vallera_DOT_flac_00533.flac` | `WEBSITE, DIGITAL, INTERNET` | 0 | 0 | 0.259259 | 0.296296 |
| `Digital_Civic_Underground_Presented_by_Julia_Vallera_DOT_flac_00457.flac` | `OKAY, WEREN'T` | 0 | 0 | 0.193548 | 0.193548 |
| `Digital_Civic_Underground_Presented_by_Julia_Vallera_DOT_flac_00904.flac` | `BUILDING, VERMONT` | 0 | 0 | 1.0 | 1.0 |
| `Digital_Civic_Underground_Presented_by_Julia_Vallera_DOT_flac_00578.flac` | `DIGITAL` | 0 | 0 | 0.24 | 0.24 |
| `Digital_Civic_Underground_Presented_by_Julia_Vallera_DOT_flac_00860.flac` | `LONG, SAYING` | 0 | 0 | 0.290323 | 0.290323 |
| `Digital_Civic_Underground_Presented_by_Julia_Vallera_DOT_flac_00759.flac` | `OKAY` | 0 | 0 | 0.5 | 0.5 |
| `Digital_Civic_Underground_Presented_by_Julia_Vallera_DOT_flac_00889.flac` | `INTO` | 0 | 0 | 0.2 | 0.2 |
| `Digital_Civic_Underground_Presented_by_Julia_Vallera_DOT_flac_00591.flac` | `KNOW, YEAH` | 0 | 0 | 0.4 | 0.4 |
| `Digital_Civic_Underground_Presented_by_Julia_Vallera_DOT_flac_00676.flac` | `THEY'RE, INCOMES` | 0 | 0 | 0.416667 | 0.416667 |
| `Digital_Civic_Underground_Presented_by_Julia_Vallera_DOT_flac_00712.flac` | `IT'S` | 0 | 0 | 0.136364 | 0.136364 |
| `Digital_Civic_Underground_Presented_by_Julia_Vallera_DOT_flac_00086.flac` | `IGNITES'S, BURLINGTON, 21ST, DIGITAL` | 0 | 0 | 0.652174 | 0.652174 |
| `Digital_Civic_Underground_Presented_by_Julia_Vallera_DOT_flac_00205.flac` | `ALSO, OPERATE, OPENSTACK, BURLINGTON` | 0 | 0 | 0.823529 | 0.823529 |
| `Digital_Civic_Underground_Presented_by_Julia_Vallera_DOT_flac_00723.flac` | `YEAH, THAT'S, GREAT` | 0 | 0 | 1.0 | 1.0 |
| `Digital_Civic_Underground_Presented_by_Julia_Vallera_DOT_flac_00647.flac` | `WE'RE, GETTING, THESE` | 0 | 1 | 0.571429 | 0.428571 |
| `Digital_Civic_Underground_Presented_by_Julia_Vallera_DOT_flac_00768.flac` | `ELLO` | 0 | 0 | 0.25 | 0.25 |
| `Digital_Civic_Underground_Presented_by_Julia_Vallera_DOT_flac_00350.flac` | `RIGHT` | 0 | 0 | 1.0 | 1.0 |
| `Digital_Civic_Underground_Presented_by_Julia_Vallera_DOT_flac_00234.flac` | `SORT` | 0 | 0 | 0.272727 | 0.272727 |

## Negative Rows

| Audio | Hotwords | Baseline hits | Hotword hits | Baseline WER | Hotword WER |
| --- | --- | ---: | ---: | ---: | ---: |
| `1089-134686-0000.flac` | `WANNA, INTRODUCE, SHANGHAI, ABBY` | 0 | 0 | 0.0 | 0.0 |
| `1089-134686-0001.flac` | `WANNA, INTRODUCE, SHANGHAI, ABBY` | 0 | 0 | 0.0 | 0.0 |
| `1089-134686-0002.flac` | `WANNA, INTRODUCE, SHANGHAI, ABBY` | 0 | 0 | 0.0 | 0.0 |
| `1089-134686-0004.flac` | `WANNA, INTRODUCE, SHANGHAI, ABBY` | 0 | 0 | 0.0 | 0.0 |
| `1089-134686-0005.flac` | `WANNA, INTRODUCE, SHANGHAI, ABBY` | 0 | 0 | 0.0 | 0.0 |
| `1089-134686-0006.flac` | `WANNA, INTRODUCE, SHANGHAI, ABBY` | 0 | 0 | 0.0 | 0.0 |
| `1089-134686-0007.flac` | `WANNA, INTRODUCE, SHANGHAI, ABBY` | 0 | 0 | 0.0 | 0.0 |
| `1089-134686-0008.flac` | `WANNA, INTRODUCE, SHANGHAI, ABBY` | 0 | 0 | 0.0 | 0.0 |
| `1089-134686-0009.flac` | `WANNA, INTRODUCE, SHANGHAI, ABBY` | 0 | 0 | 0.0 | 0.0 |
| `1089-134686-0010.flac` | `WANNA, INTRODUCE, SHANGHAI, ABBY` | 0 | 0 | 0.0 | 0.0 |
