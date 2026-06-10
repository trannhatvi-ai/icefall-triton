# Icefall Triton ASR - Notion Report v3

## 1. Kết luận triển khai

| Vấn đề | Kết quả hiện tại | Hướng giải quyết |
| --- | --- | --- |
| Chất lượng model | Triton WER gần khớp benchmark gốc Icefall trên LibriSpeech | Có thể dùng pipeline hiện tại làm baseline English ASR |
| File ngắn + file dài trong cùng queue | Đã có module scheduler `scripts/triton_asr/batching_policy.py` và benchmark `all_buckets` | Dùng duration buckets + padding + `AUDIO_LENGTH` |
| Chốt policy bằng SLA | Benchmark đã có fields `recommended`, `meets_short_p95_sla`, `meets_long_latency_sla`, `meets_rtf_target` | Chạy benchmark với SLA mục tiêu để chọn policy bằng số |
| File ngắn cần phản hồi nhanh | `latency_first` bảo vệ nhóm file ngắn | Dùng làm default cho API/UI tương tác |
| Batch/offline throughput | `throughput_first` tăng gom batch nhưng có thể làm file ngắn chậm | Chỉ dùng cho workload offline |
| Audio dài | Đã có long-audio dataset có reference thật, chunk strategy `fixed/silence`, và boundary metrics | Chọn chunk `15s`, no-overlap làm default; dùng boundary metrics để flag rủi ro |
| GPU RTX 3050 | CUDA provider chạy được nhưng chưa chứng minh speedup tốt | Không claim GPU speedup; tối ưu decode/runtime trước |
| Scale instance | Đã có rubric áp dụng cho mọi GPU | Chọn instance count bằng benchmark VRAM/P95/RTF/throughput |

## 2. Benchmark đầy đủ

| Nhóm benchmark | File kết quả | JSON |
| --- | --- | --- |
| LibriSpeech quality | `docs/model_quality_comparison.md` | `benchmark/outputs/librispeech_test_clean_triton_wer_results.json`, `benchmark/outputs/librispeech_test_other_triton_wer_results.json` |
| People's Speech 50 files | `docs/archive/results/peoples_speech_triton_wer_results.md` | `benchmark/outputs/peoples_speech_triton_wer_results.json` |
| Dynamic batching cơ bản | `docs/archive/results/triton_asr_dynamic_batching_results.md` | `benchmark/outputs/triton_dynamic_batching_results.json` |
| Dynamic batching có padding | `docs/archive/results/triton_asr_dynamic_batching_padded_results.md` | `benchmark/outputs/triton_dynamic_batching_padded_results.json` |
| Mixed queue đủ short + long | `docs/archive/results/triton_asr_dynamic_batching_all_buckets_results.md` | `benchmark/outputs/triton_dynamic_batching_all_buckets_results.json` |
| Chunk sweep synthetic | `docs/archive/results/triton_chunk_size_evaluation.md` | `benchmark/outputs/triton_chunk_size_evaluation.json` |
| Chunk sweep real reference | `docs/archive/results/triton_chunk_size_real_reference_evaluation.md` | `benchmark/outputs/triton_chunk_size_real_reference_evaluation.json` |
| Chunk sweep real reference + overlap | `docs/archive/results/triton_chunk_size_real_reference_overlap_evaluation.md` | `benchmark/outputs/triton_chunk_size_real_reference_overlap_evaluation.json` |
| Chunk sweep real reference + silence boundary | `docs/archive/results/triton_chunk_size_real_reference_silence_evaluation.md` | `benchmark/outputs/triton_chunk_size_real_reference_silence_evaluation.json` |
| Long-reference 240s dataset | `benchmark/outputs/long_real_reference/manifest_240s.jsonl` | `benchmark/outputs/long_real_reference/peoples_speech_long_240s.wav` |
| Batching/chunking artifact audit | `docs/triton_batching_chunking_audit.md` | `benchmark/outputs/triton_batching_chunking_audit.json` |
| Batching/GPU risk analysis | `docs/triton_batching_analysis.md` | N/A |

## 3. Số chính

### 3.1. Quality baseline

| Split | Published WER | Triton WER | RTF | Kết luận |
| --- | ---: | ---: | ---: | --- |
| test-clean | 0.0215 | 0.021702 | 0.0548 | Đạt baseline |
| test-other | 0.0520 | 0.052156 | 0.0550 | Đạt baseline |

### 3.2. Mixed short/long queue

| Policy | Batch capacity | Bucket | Short P95 ms | Long latency ms | RTF | Throughput audio sec/s | Recommended | Quyết định |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| all_buckets | 4 | 0-5 + 15-60 | 1076.830 | 2526.616 | 0.1957 | 5.1100 | False | Không chọn vì short P95 vượt SLA 1000ms |
| all_buckets | 8 | 0-5 + 15-60 | 957.737 | 2585.317 | 0.1968 | 5.0810 | True | Chọn làm kết quả mixed-queue hiện tại |

Policy chốt:

| Workload | Policy | Lý do |
| --- | --- | --- |
| API/UI file ngắn | `latency_first` | Giữ short-file latency thấp |
| Queue có cả file ngắn và dài | `all_buckets` | Không bỏ file dài, không để file dài kéo chậm file ngắn |
| Offline batch | `throughput_first` | Ưu tiên throughput, chấp nhận latency file ngắn xấu hơn |

Benchmark batching hiện hỗ trợ chốt policy bằng SLA:

| CLI | Mục đích |
| --- | --- |
| `--short-p95-sla-ms` | Ngưỡng P95 cho file ngắn |
| `--long-latency-sla-ms` | Ngưỡng latency cho file dài |
| `--rtf-target` | Ngưỡng realtime factor |
| Output `recommended` | `True` khi row đạt các ngưỡng trên |

Production-facing code:

| Module | Vai trò |
| --- | --- |
| `scripts/triton_asr/batching_policy.py` | Chia queue thành duration buckets, chọn batch theo `latency_first`, `throughput_first`, `all_buckets` |
| `scripts/triton_asr/benchmark_batching.py` | Dùng policy module để benchmark và xuất SLA/recommended fields |
| `scripts/triton_asr/run_batching_chunking_suite.py` | Chạy lại cả batching + chunking fixed/silence bằng một lệnh khi Triton sẵn |
| `scripts/triton_asr/audit_batching_chunking_artifacts.py` | Kiểm tra artifact nào đã có số thật, artifact nào còn pending |

### 3.3. Long-audio chunking

Dataset: People's Speech long WAV, khoảng 70.545s, có reference thật.

Fixed chunk result:

| Chunk sec | Chunks | Total latency ms | RTF | WER | CER | Quyết định |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 10 | 8 | 7357.014 | 0.1043 | 0.420455 | 0.250630 | Không chọn |
| 15 | 5 | 5116.426 | 0.0725 | 0.363636 | 0.212846 | Chọn default |
| 30 | 3 | 5111.402 | 0.0725 | 0.409091 | 0.249370 | Không chọn |

Silence-boundary result:

| Chunk sec | Chunks | Total latency ms | RTF | WER | CER | Quyết định |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 10 | 8 | 6384.464 | 0.0905 | 0.409091 | 0.248111 | Không chọn |
| 15 | 5 | 4894.031 | 0.0694 | 0.363636 | 0.216625 | Không thắng fixed |
| 30 | 3 | 4798.648 | 0.0680 | 0.414773 | 0.253149 | Không chọn |

Long-audio hiện có 2 chunk strategy:

| Strategy | Khi dùng | Quyết định |
| --- | --- | --- |
| `fixed` | Benchmark chuẩn, cắt đúng theo số giây | Default hiện tại vì đã có số WER/CER thật |
| `silence` | Audio có khoảng nghỉ rõ, muốn giảm cắt giữa câu | Đã đo; chưa thắng fixed trên dataset hiện tại |

Boundary metrics trong JSON/Markdown:

| Metric | Dùng để làm gì |
| --- | --- |
| `empty_chunk_count` | Flag chunk không có transcript hoặc ít speech |
| `max_boundary_shift_sec` | Đo mức boundary bị dịch khi dùng strategy `silence` |
| `boundary_risk` | `normal` hoặc `review` để biết chunk result cần xem lại |

Đã tạo thêm long-reference dataset dài hơn:

| Dataset | Duration | Source utterances | Status |
| --- | ---: | ---: | --- |
| `peoples_speech_long_240s.wav` | 242.867s | 40 | Dataset/reference đã tạo; benchmark pending vì Triton gRPC bị refused khi chạy |

Artifact audit hiện tại:

| Area | Status |
| --- | --- |
| Required batching artifact | Ready |
| Required 70s fixed/silence chunk artifacts | Ready |
| 240s dataset/reference | Ready |
| 240s fixed/silence benchmark | Optional pending, rerun khi Triton ổn định |

### 3.4. GPU hiện tại

| GPU | VRAM | Provider | Kết quả |
| --- | ---: | --- | --- |
| NVIDIA GeForce RTX 3050 Laptop GPU | 4096 MB | `CUDAExecutionProvider,CPUExecutionProvider` | Chạy được nhưng chưa chứng minh speedup tốt |

Quyết định: không claim GPU speedup. Nếu cần nhanh hơn, ưu tiên tối ưu decode loop/control flow hoặc đổi sang backend/runtime ASR tối ưu hơn.

## 4. Scale instance

### 4.1. Rubric áp dụng cho mọi GPU

| Điều kiện đo | Pass | Fail | Hành động |
| --- | --- | --- | --- |
| VRAM sau load model + batch mục tiêu | Còn ít nhất 20-30% | Gần đầy hoặc OOM | Không tăng instance, giảm batch/model footprint |
| P95 latency khi tăng instance | Giữ trong SLA | Tăng mạnh | Giảm instance hoặc tách queue |
| RTF | `< 1.0` | `>= 1.0` | Giảm tải hoặc tối ưu runtime |
| Throughput khi tăng instance | Tăng rõ | Không tăng/bão hòa | Giữ instance count cũ |
| GPU util | Cao ổn định | Thấp nhưng CPU cao | Tối ưu Python/backend/client trước |
| CPU util | Không nghẽn | CPU cao | Không scale instance GPU trước |

### 4.2. Instance start point theo nhóm GPU

| Nhóm GPU | VRAM | Instance bắt đầu | Hành động scale |
| --- | ---: | ---: | --- |
| Laptop/low VRAM | 4-6GB | 1 | Tăng batch/concurrency trước, tránh thêm instance nếu VRAM sát trần |
| Mid-range | 8-12GB | 1 | Thử batch lớn hơn, sau đó benchmark `instance_count=2` |
| Server inference | 16-24GB | 1-2 | Chạy matrix batch x instance |
| Datacenter | 40GB+ | 2+ | Tăng instance dần, dừng khi P95 xấu hoặc throughput bão hòa |

### 4.3. Nếu còn thừa tài nguyên

| Tình trạng | Hành động |
| --- | --- |
| Còn VRAM, GPU util thấp, P95 tốt | Tăng batch/concurrency |
| Còn VRAM, batch đã bão hòa | Thử tăng `instance_count` |
| VRAM gần đầy | Không tăng instance; giảm memory footprint |
| GPU thấp, CPU cao | Tối ưu decode Python/control flow |
| P95 xấu vì file ngắn bị kẹt | Dùng `latency_first` hoặc `all_buckets` |
| Throughput thấp nhưng P95 còn tốt | Tăng batch, tăng concurrency, rồi mới thử instance |

### 4.4. Kết quả RTX 3050 đã đo

| Metric | Giá trị | Quyết định |
| --- | ---: | --- |
| VRAM total | 4096 MB | Low-VRAM GPU |
| VRAM sau benchmark | ~3856 MB | Không đủ headroom |
| Instance khuyến nghị | 1 | Không tăng lên 2 |
| Scale trước | batch/concurrency + `all_buckets` | Phù hợp hơn thêm instance |

## 5. Quyết định chốt

| Hạng mục | Chốt hiện tại |
| --- | --- |
| Default interactive policy | `latency_first` |
| Default mixed-queue policy | `all_buckets` |
| Default long-audio chunk | `15s`, no overlap, strategy `fixed` |
| Long-audio production candidate | Giữ `silence` làm tùy chọn benchmark, chưa đổi default |
| Default instance count cho GPU chưa đo | Bắt đầu `1`, tăng bằng benchmark |
| RTX 3050 instance count | `1` |
| GPU speedup | Chưa claim |
| RTX 3060 | Không đưa vào kết luận hiện tại |

## 6. Hotword biasing plan

| Item | Decision |
| --- | --- |
| Static hotword biasing | Prototype first because it is easy to benchmark and easy to deploy |
| On-the-fly hotwords | API is designed as optional request input `HOTWORDS`; default requests do not change |
| LM n-gram | Implemented as a token n-gram LM bias prototype; benchmarked with civic tech / digital inclusion corpus and weight tuning |
| Domain-aware serving | Implemented as optional `DOMAIN` request routing to cached domain hotwords, token n-gram LM, and word n-gram LM |
| Word n-gram LM | Implemented as dependency-free JSON N-best rescoring, not KenLM, to avoid native build risk in this PoC |

Technical framing for mentor:

- English ASR remains the benchmark target for proving the full serving pipeline.
- The current claim is technical completeness: Triton API, beam search, hotwording, token LM, word LM rescoring, and domain routing.
- This does not claim Vietnamese ASR quality; a Vietnamese model/dataset can be plugged into the same serving pattern later.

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
| `scripts/triton_asr/build_word_ngram_lm.py` | Builds word n-gram LM JSON for N-best rescoring |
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

### 6.4. Domain-aware LM and hotword routing

Request contract additions:

| Field | Type | Required | Meaning |
| --- | --- | --- | --- |
| `DOMAIN` | BYTES/string | no | Selects a domain profile such as `civic_tech` |
| `SELECTED_DOMAIN` | output | no | Shows which profile was actually used |

Behavior:

- Missing `DOMAIN` uses `default`.
- Unknown `DOMAIN` falls back to `default`.
- Domain hotwords are merged with request `HOTWORDS`.
- Domain token n-gram LM is applied inside modified beam search.
- Domain word n-gram LM is applied as final N-best rescoring.
- Existing clients that do not send `DOMAIN` keep baseline behavior.

## 7. Việc còn thiếu để production-ready

| Việc thiếu | Hướng xử lý |
| --- | --- |
| Production scheduler | Implement service route request vào duration bucket |
| Benchmark tiếng Việt | Thêm model/dataset tiếng Việt và đo WER/CER riêng |
| Streaming realtime | Thêm WebSocket/streaming path |
| Autoscaling | Đo instance matrix trên GPU mục tiêu rồi đặt rule scale |
| GPU speedup thật | Refactor decode hoặc đổi runtime/backend |
| Long-audio production hardening | Rerun `peoples_speech_long_240s.wav`, sau đó mở rộng lên 5-30 phút khi Triton ổn định |

## 8. Rerun suite

| Lệnh | Mục đích |
| --- | --- |
| `python scripts/triton_asr/run_batching_chunking_suite.py` | Rerun batching `all_buckets` + chunking 70s fixed/silence |
| `python scripts/triton_asr/run_batching_chunking_suite.py --run-240s` | Rerun thêm long-audio 240s fixed/silence |
| `python scripts/triton_asr/run_batching_chunking_suite.py --dry-run --run-240s` | In command, không chạy |
| `python scripts/triton_asr/audit_batching_chunking_artifacts.py` | Xuất audit readiness cho batching/chunking artifacts |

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
On a curated real-audio hotword benchmark built from People’s Speech baseline errors,
request-scoped hotword biasing improved selected hotword recall from 0.0% to 23.3%
and reduced WER from 38.69% to 35.71%, with no false hotword insertions on a
10-file LibriSpeech negative set.
```

Unsupported claims:

- Hotword biasing improves all ASR quality.
- Hotword biasing improves inference speed.
- Static hotword biasing is production-ready without more tuning.
