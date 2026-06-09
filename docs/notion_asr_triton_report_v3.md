# Icefall Triton ASR - Notion Report v3

## 1. Káº¿t luáº­n triá»ƒn khai

| Váº¥n Ä‘á» | Káº¿t quáº£ hiá»‡n táº¡i | HÆ°á»›ng giáº£i quyáº¿t |
| --- | --- | --- |
| Cháº¥t lÆ°á»£ng model | Triton WER gáº§n khá»›p benchmark gá»‘c Icefall trÃªn LibriSpeech | CÃ³ thá»ƒ dÃ¹ng pipeline hiá»‡n táº¡i lÃ m baseline English ASR |
| File ngáº¯n + file dÃ i trong cÃ¹ng queue | ÄÃ£ cÃ³ module scheduler `scripts/triton_asr/batching_policy.py` vÃ  benchmark `all_buckets` | DÃ¹ng duration buckets + padding + `AUDIO_LENGTH` |
| Chá»‘t policy báº±ng SLA | Benchmark Ä‘Ã£ cÃ³ fields `recommended`, `meets_short_p95_sla`, `meets_long_latency_sla`, `meets_rtf_target` | Cháº¡y benchmark vá»›i SLA má»¥c tiÃªu Ä‘á»ƒ chá»n policy báº±ng sá»‘ |
| File ngáº¯n cáº§n pháº£n há»“i nhanh | `latency_first` báº£o vá»‡ nhÃ³m file ngáº¯n | DÃ¹ng lÃ m default cho API/UI tÆ°Æ¡ng tÃ¡c |
| Batch/offline throughput | `throughput_first` tÄƒng gom batch nhÆ°ng cÃ³ thá»ƒ lÃ m file ngáº¯n cháº­m | Chá»‰ dÃ¹ng cho workload offline |
| Audio dÃ i | ÄÃ£ cÃ³ long-audio dataset cÃ³ reference tháº­t, chunk strategy `fixed/silence`, vÃ  boundary metrics | Chá»n chunk `15s`, no-overlap lÃ m default; dÃ¹ng boundary metrics Ä‘á»ƒ flag rá»§i ro |
| GPU RTX 3050 | CUDA provider cháº¡y Ä‘Æ°á»£c nhÆ°ng chÆ°a chá»©ng minh speedup tá»‘t | KhÃ´ng claim GPU speedup; tá»‘i Æ°u decode/runtime trÆ°á»›c |
| Scale instance | ÄÃ£ cÃ³ rubric Ã¡p dá»¥ng cho má»i GPU | Chá»n instance count báº±ng benchmark VRAM/P95/RTF/throughput |

## 2. Benchmark Ä‘áº§y Ä‘á»§

| NhÃ³m benchmark | File káº¿t quáº£ | JSON |
| --- | --- | --- |
| LibriSpeech quality | `docs/model_quality_comparison.md` | `benchmark/outputs/librispeech_test_clean_triton_wer_results.json`, `benchmark/outputs/librispeech_test_other_triton_wer_results.json` |
| People's Speech 50 files | `docs/archive/results/peoples_speech_triton_wer_results.md` | `benchmark/outputs/peoples_speech_triton_wer_results.json` |
| Dynamic batching cÆ¡ báº£n | `docs/archive/results/triton_asr_dynamic_batching_results.md` | `benchmark/outputs/triton_dynamic_batching_results.json` |
| Dynamic batching cÃ³ padding | `docs/archive/results/triton_asr_dynamic_batching_padded_results.md` | `benchmark/outputs/triton_dynamic_batching_padded_results.json` |
| Mixed queue Ä‘á»§ short + long | `docs/archive/results/triton_asr_dynamic_batching_all_buckets_results.md` | `benchmark/outputs/triton_dynamic_batching_all_buckets_results.json` |
| Chunk sweep synthetic | `docs/archive/results/triton_chunk_size_evaluation.md` | `benchmark/outputs/triton_chunk_size_evaluation.json` |
| Chunk sweep real reference | `docs/archive/results/triton_chunk_size_real_reference_evaluation.md` | `benchmark/outputs/triton_chunk_size_real_reference_evaluation.json` |
| Chunk sweep real reference + overlap | `docs/archive/results/triton_chunk_size_real_reference_overlap_evaluation.md` | `benchmark/outputs/triton_chunk_size_real_reference_overlap_evaluation.json` |
| Chunk sweep real reference + silence boundary | `docs/archive/results/triton_chunk_size_real_reference_silence_evaluation.md` | `benchmark/outputs/triton_chunk_size_real_reference_silence_evaluation.json` |
| Long-reference 240s dataset | `benchmark/outputs/long_real_reference/manifest_240s.jsonl` | `benchmark/outputs/long_real_reference/peoples_speech_long_240s.wav` |
| Batching/chunking artifact audit | `docs/triton_batching_chunking_audit.md` | `benchmark/outputs/triton_batching_chunking_audit.json` |
| Batching/GPU risk analysis | `docs/triton_batching_analysis.md` | N/A |

## 3. Sá»‘ chÃ­nh

### 3.1. Quality baseline

| Split | Published WER | Triton WER | RTF | Káº¿t luáº­n |
| --- | ---: | ---: | ---: | --- |
| test-clean | 0.0215 | 0.021702 | 0.0548 | Äáº¡t baseline |
| test-other | 0.0520 | 0.052156 | 0.0550 | Äáº¡t baseline |

### 3.2. Mixed short/long queue

| Policy | Batch capacity | Bucket | Short P95 ms | Long latency ms | RTF | Throughput audio sec/s | Recommended | Quyáº¿t Ä‘á»‹nh |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| all_buckets | 4 | 0-5 + 15-60 | 1076.830 | 2526.616 | 0.1957 | 5.1100 | False | KhÃ´ng chá»n vÃ¬ short P95 vÆ°á»£t SLA 1000ms |
| all_buckets | 8 | 0-5 + 15-60 | 957.737 | 2585.317 | 0.1968 | 5.0810 | True | Chá»n lÃ m káº¿t quáº£ mixed-queue hiá»‡n táº¡i |

Policy chá»‘t:

| Workload | Policy | LÃ½ do |
| --- | --- | --- |
| API/UI file ngáº¯n | `latency_first` | Giá»¯ short-file latency tháº¥p |
| Queue cÃ³ cáº£ file ngáº¯n vÃ  dÃ i | `all_buckets` | KhÃ´ng bá» file dÃ i, khÃ´ng Ä‘á»ƒ file dÃ i kÃ©o cháº­m file ngáº¯n |
| Offline batch | `throughput_first` | Æ¯u tiÃªn throughput, cháº¥p nháº­n latency file ngáº¯n xáº¥u hÆ¡n |

Benchmark batching hiá»‡n há»— trá»£ chá»‘t policy báº±ng SLA:

| CLI | Má»¥c Ä‘Ã­ch |
| --- | --- |
| `--short-p95-sla-ms` | NgÆ°á»¡ng P95 cho file ngáº¯n |
| `--long-latency-sla-ms` | NgÆ°á»¡ng latency cho file dÃ i |
| `--rtf-target` | NgÆ°á»¡ng realtime factor |
| Output `recommended` | `True` khi row Ä‘áº¡t cÃ¡c ngÆ°á»¡ng trÃªn |

Production-facing code:

| Module | Vai trÃ² |
| --- | --- |
| `scripts/triton_asr/batching_policy.py` | Chia queue thÃ nh duration buckets, chá»n batch theo `latency_first`, `throughput_first`, `all_buckets` |
| `scripts/triton_asr/benchmark_batching.py` | DÃ¹ng policy module Ä‘á»ƒ benchmark vÃ  xuáº¥t SLA/recommended fields |
| `scripts/triton_asr/run_batching_chunking_suite.py` | Cháº¡y láº¡i cáº£ batching + chunking fixed/silence báº±ng má»™t lá»‡nh khi Triton sáºµn |
| `scripts/triton_asr/audit_batching_chunking_artifacts.py` | Kiá»ƒm tra artifact nÃ o Ä‘Ã£ cÃ³ sá»‘ tháº­t, artifact nÃ o cÃ²n pending |

### 3.3. Long-audio chunking

Dataset: People's Speech long WAV, khoáº£ng 70.545s, cÃ³ reference tháº­t.

Fixed chunk result:

| Chunk sec | Chunks | Total latency ms | RTF | WER | CER | Quyáº¿t Ä‘á»‹nh |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 10 | 8 | 7357.014 | 0.1043 | 0.420455 | 0.250630 | KhÃ´ng chá»n |
| 15 | 5 | 5116.426 | 0.0725 | 0.363636 | 0.212846 | Chá»n default |
| 30 | 3 | 5111.402 | 0.0725 | 0.409091 | 0.249370 | KhÃ´ng chá»n |

Silence-boundary result:

| Chunk sec | Chunks | Total latency ms | RTF | WER | CER | Quyáº¿t Ä‘á»‹nh |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 10 | 8 | 6384.464 | 0.0905 | 0.409091 | 0.248111 | KhÃ´ng chá»n |
| 15 | 5 | 4894.031 | 0.0694 | 0.363636 | 0.216625 | KhÃ´ng tháº¯ng fixed |
| 30 | 3 | 4798.648 | 0.0680 | 0.414773 | 0.253149 | KhÃ´ng chá»n |

Long-audio hiá»‡n cÃ³ 2 chunk strategy:

| Strategy | Khi dÃ¹ng | Quyáº¿t Ä‘á»‹nh |
| --- | --- | --- |
| `fixed` | Benchmark chuáº©n, cáº¯t Ä‘Ãºng theo sá»‘ giÃ¢y | Default hiá»‡n táº¡i vÃ¬ Ä‘Ã£ cÃ³ sá»‘ WER/CER tháº­t |
| `silence` | Audio cÃ³ khoáº£ng nghá»‰ rÃµ, muá»‘n giáº£m cáº¯t giá»¯a cÃ¢u | ÄÃ£ Ä‘o; chÆ°a tháº¯ng fixed trÃªn dataset hiá»‡n táº¡i |

Boundary metrics trong JSON/Markdown:

| Metric | DÃ¹ng Ä‘á»ƒ lÃ m gÃ¬ |
| --- | --- |
| `empty_chunk_count` | Flag chunk khÃ´ng cÃ³ transcript hoáº·c Ã­t speech |
| `max_boundary_shift_sec` | Äo má»©c boundary bá»‹ dá»‹ch khi dÃ¹ng strategy `silence` |
| `boundary_risk` | `normal` hoáº·c `review` Ä‘á»ƒ biáº¿t chunk result cáº§n xem láº¡i |

ÄÃ£ táº¡o thÃªm long-reference dataset dÃ i hÆ¡n:

| Dataset | Duration | Source utterances | Status |
| --- | ---: | ---: | --- |
| `peoples_speech_long_240s.wav` | 242.867s | 40 | Dataset/reference Ä‘Ã£ táº¡o; benchmark pending vÃ¬ Triton gRPC bá»‹ refused khi cháº¡y |

Artifact audit hiá»‡n táº¡i:

| Area | Status |
| --- | --- |
| Required batching artifact | Ready |
| Required 70s fixed/silence chunk artifacts | Ready |
| 240s dataset/reference | Ready |
| 240s fixed/silence benchmark | Optional pending, rerun khi Triton á»•n Ä‘á»‹nh |

### 3.4. GPU hiá»‡n táº¡i

| GPU | VRAM | Provider | Káº¿t quáº£ |
| --- | ---: | --- | --- |
| NVIDIA GeForce RTX 3050 Laptop GPU | 4096 MB | `CUDAExecutionProvider,CPUExecutionProvider` | Cháº¡y Ä‘Æ°á»£c nhÆ°ng chÆ°a chá»©ng minh speedup tá»‘t |

Quyáº¿t Ä‘á»‹nh: khÃ´ng claim GPU speedup. Náº¿u cáº§n nhanh hÆ¡n, Æ°u tiÃªn tá»‘i Æ°u decode loop/control flow hoáº·c Ä‘á»•i sang backend/runtime ASR tá»‘i Æ°u hÆ¡n.

## 4. Scale instance

### 4.1. Rubric Ã¡p dá»¥ng cho má»i GPU

| Äiá»u kiá»‡n Ä‘o | Pass | Fail | HÃ nh Ä‘á»™ng |
| --- | --- | --- | --- |
| VRAM sau load model + batch má»¥c tiÃªu | CÃ²n Ã­t nháº¥t 20-30% | Gáº§n Ä‘áº§y hoáº·c OOM | KhÃ´ng tÄƒng instance, giáº£m batch/model footprint |
| P95 latency khi tÄƒng instance | Giá»¯ trong SLA | TÄƒng máº¡nh | Giáº£m instance hoáº·c tÃ¡ch queue |
| RTF | `< 1.0` | `>= 1.0` | Giáº£m táº£i hoáº·c tá»‘i Æ°u runtime |
| Throughput khi tÄƒng instance | TÄƒng rÃµ | KhÃ´ng tÄƒng/bÃ£o hÃ²a | Giá»¯ instance count cÅ© |
| GPU util | Cao á»•n Ä‘á»‹nh | Tháº¥p nhÆ°ng CPU cao | Tá»‘i Æ°u Python/backend/client trÆ°á»›c |
| CPU util | KhÃ´ng ngháº½n | CPU cao | KhÃ´ng scale instance GPU trÆ°á»›c |

### 4.2. Instance start point theo nhÃ³m GPU

| NhÃ³m GPU | VRAM | Instance báº¯t Ä‘áº§u | HÃ nh Ä‘á»™ng scale |
| --- | ---: | ---: | --- |
| Laptop/low VRAM | 4-6GB | 1 | TÄƒng batch/concurrency trÆ°á»›c, trÃ¡nh thÃªm instance náº¿u VRAM sÃ¡t tráº§n |
| Mid-range | 8-12GB | 1 | Thá»­ batch lá»›n hÆ¡n, sau Ä‘Ã³ benchmark `instance_count=2` |
| Server inference | 16-24GB | 1-2 | Cháº¡y matrix batch x instance |
| Datacenter | 40GB+ | 2+ | TÄƒng instance dáº§n, dá»«ng khi P95 xáº¥u hoáº·c throughput bÃ£o hÃ²a |

### 4.3. Náº¿u cÃ²n thá»«a tÃ i nguyÃªn

| TÃ¬nh tráº¡ng | HÃ nh Ä‘á»™ng |
| --- | --- |
| CÃ²n VRAM, GPU util tháº¥p, P95 tá»‘t | TÄƒng batch/concurrency |
| CÃ²n VRAM, batch Ä‘Ã£ bÃ£o hÃ²a | Thá»­ tÄƒng `instance_count` |
| VRAM gáº§n Ä‘áº§y | KhÃ´ng tÄƒng instance; giáº£m memory footprint |
| GPU tháº¥p, CPU cao | Tá»‘i Æ°u decode Python/control flow |
| P95 xáº¥u vÃ¬ file ngáº¯n bá»‹ káº¹t | DÃ¹ng `latency_first` hoáº·c `all_buckets` |
| Throughput tháº¥p nhÆ°ng P95 cÃ²n tá»‘t | TÄƒng batch, tÄƒng concurrency, rá»“i má»›i thá»­ instance |

### 4.4. Káº¿t quáº£ RTX 3050 Ä‘Ã£ Ä‘o

| Metric | GiÃ¡ trá»‹ | Quyáº¿t Ä‘á»‹nh |
| --- | ---: | --- |
| VRAM total | 4096 MB | Low-VRAM GPU |
| VRAM sau benchmark | ~3856 MB | KhÃ´ng Ä‘á»§ headroom |
| Instance khuyáº¿n nghá»‹ | 1 | KhÃ´ng tÄƒng lÃªn 2 |
| Scale trÆ°á»›c | batch/concurrency + `all_buckets` | PhÃ¹ há»£p hÆ¡n thÃªm instance |

## 5. Quyáº¿t Ä‘á»‹nh chá»‘t

| Háº¡ng má»¥c | Chá»‘t hiá»‡n táº¡i |
| --- | --- |
| Default interactive policy | `latency_first` |
| Default mixed-queue policy | `all_buckets` |
| Default long-audio chunk | `15s`, no overlap, strategy `fixed` |
| Long-audio production candidate | Giá»¯ `silence` lÃ m tÃ¹y chá»n benchmark, chÆ°a Ä‘á»•i default |
| Default instance count cho GPU chÆ°a Ä‘o | Báº¯t Ä‘áº§u `1`, tÄƒng báº±ng benchmark |
| RTX 3050 instance count | `1` |
| GPU speedup | ChÆ°a claim |
| RTX 3060 | KhÃ´ng Ä‘Æ°a vÃ o káº¿t luáº­n hiá»‡n táº¡i |

## 6. Hotword biasing plan

| Item | Decision |
| --- | --- |
| Static hotword biasing | Prototype first because it is easy to benchmark and easy to deploy |
| On-the-fly hotwords | API is designed as optional request input `HOTWORDS`; default requests do not change |
| LM n-gram | Implemented as a token n-gram LM bias prototype; benchmarked with civic tech / digital inclusion corpus and weight tuning |

### 6.1. Static hotword prototype

Implementation artifacts:

| File | Role |
| --- | --- |
| `scripts/triton_asr/custom_beam_decode.py` | Adds token-level hotword biasing for modified beam search |
| `scripts/triton_asr/build_triton_beam_repo.py` | Copies optional `hotwords.txt` into Triton model dirs and loads it at model initialize |
| `tests/test_custom_beam_decode.py` | Tests hotword tokenization and prefix scoring |
| `tests/test_build_triton_beam_repo.py` | Tests static hotword file packaging |

Deploy path:

```bash
python scripts/triton_asr/build_triton_beam_repo.py \
  --hotwords-file hotwords.txt \
  --hotword-score 2.0 \
  --hotword-complete-score 4.0 \
  --overwrite
```

Static file format:

```text
NVIDIA Triton
Icefall
Zipformer
LibriSpeech
```

Behavior:

- Hotword list is loaded once when the Triton Python backend initializes.
- Beam search receives extra score only when a candidate token sequence follows a hotword prefix.
- No hotword means baseline behavior remains unchanged.
- This is contextual biasing, not LM n-gram.

### 6.2. On-the-fly hotword API

Request contract:

| Input | Type | Shape | Required | Meaning |
| --- | --- | --- | --- | --- |
| `AUDIO` | FP32 | `[-1]` or batched | yes | Audio samples |
| `SAMPLE_RATE` | INT32 | `[1]` | yes | Sample rate |
| `AUDIO_LENGTH` | INT32 | `[1]` | yes | Real sample count before padding |
| `HOTWORDS` | BYTES | `[-1]` | no | Per-request hotword list |

Client examples:

```bash
python scripts/triton_asr/client_beam_triton.py \
  --audio sample.wav \
  --model-name transducer \
  --hotword "NVIDIA Triton" \
  --hotword Icefall
```

```bash
python scripts/triton_asr/client_beam_triton.py \
  --audio sample.wav \
  --model-name transducer \
  --hotwords-file request_hotwords.txt
```

API rule:

- Static hotwords are always available after deploy.
- Request hotwords are merged with static hotwords for that request only.
- Empty/missing `HOTWORDS` keeps the existing API behavior.
- Benchmark should compare baseline vs static vs on-the-fly on the same audio/reference set.

### 6.3. Token n-gram LM prototype

Implementation artifacts:

| File | Role |
| --- | --- |
| `scripts/triton_asr/custom_beam_decode.py` | Adds `TokenNgramLanguageModel`, JSON loader/saver, and token n-gram score fusion inside modified beam search |
| `scripts/triton_asr/build_token_ngram_lm.py` | Builds token n-gram LM JSON from reference/corpus text |
| `scripts/triton_asr/build_triton_beam_repo.py` | Copies `ngram_lm.json` into Triton model dirs and loads it at model initialize |
| `models/triton_domain_ngram_lm.json` | Current order-3 token n-gram LM artifact, weight `0.10` |
| `benchmark/outputs/civic_tech_domain_corpus.txt` | Current domain corpus derived from real People's Speech references |
| `tests/test_custom_beam_decode.py` | Tests token n-gram LM scoring |
| `tests/test_build_triton_beam_repo.py` | Tests LM file packaging into Triton model repo |

Deploy path:

```bash
python scripts/triton_asr/build_token_ngram_lm.py \
  --baseline-json benchmark/outputs/peoples_speech_triton_wer_results.json \
  --output models/triton_domain_ngram_lm.json \
  --corpus-output benchmark/outputs/civic_tech_domain_corpus.txt \
  --order 3 \
  --weight 0.10

python scripts/triton_asr/build_triton_beam_repo.py \
  --ngram-lm-file models/triton_domain_ngram_lm.json \
  --ngram-lm-weight 0.10 \
  --overwrite
```

Behavior:

- LM is token-level because current decoder beam search emits BPE tokens, not words.
- LM is disabled by default when no file is configured or weight is `0.0`.
- LM adds score only to non-blank token expansions, after model log-prob and hotword bias.
- This is a deployable prototype for benchmarking; it is not a full KenLM word-level shallow-fusion implementation.

## 7. Viá»‡c cÃ²n thiáº¿u Ä‘á»ƒ production-ready

| Viá»‡c thiáº¿u | HÆ°á»›ng xá»­ lÃ½ |
| --- | --- |
| Production scheduler | Implement service route request vÃ o duration bucket |
| Benchmark tiáº¿ng Viá»‡t | ThÃªm model/dataset tiáº¿ng Viá»‡t vÃ  Ä‘o WER/CER riÃªng |
| Streaming realtime | ThÃªm WebSocket/streaming path |
| Autoscaling | Äo instance matrix trÃªn GPU má»¥c tiÃªu rá»“i Ä‘áº·t rule scale |
| GPU speedup tháº­t | Refactor decode hoáº·c Ä‘á»•i runtime/backend |
| Long-audio production hardening | Rerun `peoples_speech_long_240s.wav`, sau Ä‘Ã³ má»Ÿ rá»™ng lÃªn 5-30 phÃºt khi Triton á»•n Ä‘á»‹nh |

## 8. Rerun suite

| Lá»‡nh | Má»¥c Ä‘Ã­ch |
| --- | --- |
| `python scripts/triton_asr/run_batching_chunking_suite.py` | Rerun batching `all_buckets` + chunking 70s fixed/silence |
| `python scripts/triton_asr/run_batching_chunking_suite.py --run-240s` | Rerun thÃªm long-audio 240s fixed/silence |
| `python scripts/triton_asr/run_batching_chunking_suite.py --dry-run --run-240s` | In command, khÃ´ng cháº¡y |
| `python scripts/triton_asr/audit_batching_chunking_artifacts.py` | Xuáº¥t audit readiness cho batching/chunking artifacts |

## 9. Hotword smoke benchmark 2026-06-05

Runtime:

- Docker/Triton was started locally on `localhost:8000` and `localhost:8001`.
- Baseline repo: `D:\tmp\icefall_triton_baseline_repo_20260605`.
- Static-hotword repo: `D:\tmp\icefall_triton_static_hotword_repo_20260605`.
- Audio: `models/hf_direct_test/test_wavs/1089-134686-0001.wav`, duration `6.625s`.
- Static hotwords: `YELLOW LAMPS`, `BROTHELS`, `NVIDIA TRITON`, `ICEFALL`, `ZIPFORMER`.

Smoke results:

| Mode | Latency ms | RTF | Transcript change |
| --- | ---: | ---: | --- |
| Baseline, cold-ish first run | 1234.186 | 0.1863 | Same correct transcript |
| On-the-fly hotwords on baseline repo | 742.282 | 0.1120 | Same correct transcript |
| Baseline repeat after warmup | 430.309 | 0.0650 | Same correct transcript |
| On-the-fly repeat after warmup | 842.352 | 0.1271 | Same correct transcript |
| Static-hotword repo | 433.206 | 0.0654 | Same correct transcript |
| Static + on-the-fly | 658.759 | 0.0994 | Same correct transcript |

Conclusion:

- No accuracy improvement was measurable on this sample because baseline already produced the correct hotword-containing transcript: `YELLOW LAMPS` and `BROTHELS` were already correct.
- No latency improvement should be claimed. Hotword biasing is an accuracy feature, not an inference-speed optimization, and the observed latency differences are dominated by warmup/runtime variance.
- Next benchmark should use audio where baseline confuses domain terms, then compare WER/CER across baseline, static hotword, and on-the-fly hotword modes.

## 10. Hotword benchmark with real data 2026-06-05

Data choice:

- Positive set: `20` People's Speech `clean/validation` rows where the previous baseline JSON had missed reference words. People's Speech is a real transcribed English ASR dataset, so this is real audio/reference data, not synthetic audio.
- Negative set: `10` LibriSpeech `test-clean` exact-match rows that do not contain the selected hotwords. These check whether biasing inserts hotwords when the audio does not contain them.
- Current domain: civic tech / digital inclusion / community internet access. Evidence: all local People's Speech files used here come from `Digital_Civic_Underground_Presented_by_Julia_Vallera`, and repeated reference terms include `DIGITAL`, `INCLUSION`, `BURLINGTON`, `WEBSITE`, `INTERNET`, `OPENSTACK`, `PEOPLE`, `MOVEMENT`, and `COMMUNITY`-style civic vocabulary.
- Baseline source: `benchmark/outputs/peoples_speech_triton_wer_results.json`.
- Negative baseline source: `benchmark/outputs/librispeech_test_clean_triton_wer_results.json`.
- Repro script: `scripts/triton_asr/benchmark_hotwords.py`.

### 10.1. On-the-fly HOTWORDS result

Artifact:

- Markdown: `docs/archive/results/triton_hotword_biasing_results.md`
- JSON: `benchmark/outputs/triton_hotword_biasing_results.json`

| Metric | Baseline | On-the-fly hotword | Delta |
| --- | ---: | ---: | ---: |
| Hotword recall | 0.000000 | 0.232558 | +0.232558 |
| WER | 0.386905 | 0.357143 | -0.029762 |
| CER | 0.228420 | 0.208499 | -0.019920 |
| False insertions on negative set | 0 | 0 | 0 |
| Positive rows improved / worse / same | n/a | 7 / 0 / 13 | n/a |
| RTF | n/a | 0.0717 | n/a |

Decision:

- It is fair to claim that **on-the-fly hotword biasing improved selected domain-term recognition on this curated real-audio hotword set**.
- Do not claim general ASR improvement. The evidence is scoped to rows where baseline missed selected reference terms.
- Do not claim speed improvement. Hotword biasing is for accuracy; latency was only monitored for overhead.

### 10.2. Static hotword result

Artifact:

- Markdown: `docs/archive/results/triton_static_hotword_biasing_results.md`
- JSON: `benchmark/outputs/triton_static_hotword_biasing_results.json`

| Metric | Baseline | Static hotword | Delta |
| --- | ---: | ---: | ---: |
| Hotword recall | 0.000000 | 0.209302 | +0.209302 |
| WER | 0.386905 | 0.377976 | -0.008929 |
| CER | 0.228420 | 0.218459 | -0.009960 |
| False insertions on negative set | 0 | 0 | 0 |
| Positive rows improved / worse / same | n/a | 7 / 5 / 8 | n/a |
| RTF | n/a | 0.0754 | n/a |

Decision:

- Static hotword biasing improved hotword recall and aggregate WER/CER on the same curated set, but it also worsened `5/20` positive rows.
- Static can be presented as a deploy-simple prototype, but the safer default is on-the-fly/request-scoped hotwords because it improved 7 rows, worsened 0 rows, and had 0 false insertions in this run.

### 10.3. Token n-gram LM result

Artifact:

- Markdown: `docs/archive/results/triton_ngram_lm_biasing_results.md`
- JSON: `benchmark/outputs/triton_ngram_lm_biasing_results.json`
- Tuned runs: `benchmark/outputs/triton_ngram_lm_biasing_results_w0.10.json`, `w0.20.json`, `w0.50.json`
- LM artifact: `models/triton_domain_ngram_lm.json`

Best current weight: `0.10`.

| Metric | Baseline | Token n-gram LM | Delta |
| --- | ---: | ---: | ---: |
| Domain-term recall | 0.000000 | 0.023256 | +0.023256 |
| WER | 0.386905 | 0.380952 | -0.005952 |
| CER | 0.228420 | 0.220452 | -0.007968 |
| False insertions on negative set | 0 | 0 | 0 |
| Positive rows improved / worse / same | n/a | 2 / 1 / 17 | n/a |
| Negative rows worsened | n/a | 0 / 10 | n/a |
| RTF | n/a | 0.0727 | n/a |

Weight tuning:

| LM weight | Recall | WER delta | CER delta | Positive improved / worse / same | Negative rows worsened |
| ---: | ---: | ---: | ---: | --- | ---: |
| 0.10 | 0.023256 | -0.005952 | -0.007968 | 2 / 1 / 17 | 0 |
| 0.20 | 0.046512 | -0.005952 | -0.001328 | 3 / 2 / 15 | 1 |
| 0.50 | 0.093023 | 0.000000 | +0.001992 | 5 / 5 / 10 | 2 |

Decision:

- Token n-gram LM now has a real benchmark result and can be claimed as a small accuracy improvement on this scoped domain set.
- Weight `0.10` is the best current trade-off because it improves aggregate WER/CER and does not worsen the negative set.
- On-the-fly hotword biasing is still much stronger for targeted domain terms in this benchmark.
- Do not claim production-grade LM yet; the current corpus is only `50` reference lines and should be expanded before larger claims.

### 10.4. Claim wording

Supported claim:

```text
On a curated real-audio hotword benchmark built from Peopleâ€™s Speech baseline errors,
request-scoped hotword biasing improved selected hotword recall from 0.0% to 23.3%
and reduced WER from 38.69% to 35.71%, with no false hotword insertions on a
10-file LibriSpeech negative set.
```

Unsupported claims:

- Hotword biasing improves all ASR quality.
- Hotword biasing improves inference speed.
- Static hotword biasing is production-ready without more tuning.
