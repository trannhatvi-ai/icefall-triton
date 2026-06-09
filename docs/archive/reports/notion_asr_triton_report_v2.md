# Icefall Triton ASR - Mentor Report v2

## 1. Kết luận ngắn

PoC đã serve được model Icefall LibriSpeech qua NVIDIA Triton Python backend, có benchmark chất lượng, dynamic batching, chunking audio dài, và benchmark GPU thật trên RTX 3050 Laptop 4GB.

Kết luận hiện tại:

- Chất lượng ASR qua Triton khớp rất sát benchmark gốc của Icefall trên LibriSpeech.
- Dynamic batching đã bật và đo thật qua model `transducer_dynamic`.
- Với audio ngắn 2s trộn audio dài 30s, không nên gom bừa vào một batch. Cần bucket theo duration nếu muốn giữ latency cho file ngắn.
- Chunk size tốt nhất trong sweep hiện tại là khoảng `10-15s`.
- GPU path đã chạy thật bằng `CUDAExecutionProvider`, nhưng RTX 3050 Laptop 4GB không nhanh hơn CPU path trong workload này và VRAM gần đầy.
- RTX 3060 vẫn đáng test tiếp, nhưng chỉ nên chấp nhận nếu throughput vượt CPU path, không OOM, và P95 latency ổn.

## 1.1. Trạng thái readiness

| Hạng mục | Trạng thái | Bằng chứng | Cần làm tiếp |
| --- | --- | --- | --- |
| Demo mentor | Ready | UI local, Triton serving, WER/CER/SER, batching/chunk/GPU reports | Giữ report v2 làm entrypoint |
| Quality benchmark | Ready | LibriSpeech WER sát baseline Icefall | Nếu đổi model/dataset thì benchmark lại |
| Dynamic batching cùng duration | Ready | `transducer_dynamic`, `max_batch_size: 16`, latency-first bucket `0-5s` shape-compatible | Dùng `latency_first` làm default UI/API |
| Dynamic batching mixed duration | Improved | Đã thêm padding + `AUDIO_LENGTH`; padded report shape-compatible | Cần benchmark thêm trên nhiều audio thật |
| Long audio chunking | Improved | Đã thêm overlap + dedupe transcript | Cần long-audio reference thật để đo WER/CER |
| GPU RTX 3050 | Measured, not recommended | CUDA provider chạy thật nhưng chậm hơn CPU path, VRAM gần đầy | Test RTX 3060 hoặc tối ưu decode |
| Production deployment | Not ready | Chưa có SLA, autoscaling, monitoring, packaging | Làm sau khi chọn model/runtime cuối |
| Tiếng Việt | Not ready | Model hiện là English LibriSpeech | Thử model/dataset tiếng Việt |

## 2. Artifact quan trọng

| Nội dung | File |
| --- | --- |
| Report v2 này | `docs/notion_asr_triton_report_v2.md` |
| So sánh chất lượng model | `docs/model_quality_comparison.md` |
| Dynamic batching benchmark mới nhất | `docs/triton_asr_dynamic_batching_results.md` |
| Dynamic batching có padding + AUDIO_LENGTH | `docs/triton_asr_dynamic_batching_padded_results.md` |
| Dynamic batching xử lý đủ mọi bucket | `docs/triton_asr_dynamic_batching_all_buckets_results.md` |
| Phân tích batching + GPU scaling | `docs/triton_batching_analysis.md` |
| Chunk-size sweep | `docs/triton_chunk_size_evaluation.md` |
| Chunk-size sweep có overlap | `docs/triton_chunk_size_overlap_evaluation.md` |
| Chunk-size sweep có reference dài | `docs/triton_chunk_size_reference_evaluation.md` |
| Chunk-size sweep từ People's Speech thật | `docs/triton_chunk_size_real_reference_evaluation.md` |
| Chunk-size sweep từ People's Speech thật có overlap | `docs/triton_chunk_size_real_reference_overlap_evaluation.md` |
| JSON dynamic benchmark | `benchmark/outputs/triton_dynamic_batching_results.json` |
| JSON padded dynamic benchmark | `benchmark/outputs/triton_dynamic_batching_padded_results.json` |
| JSON chunk sweep | `benchmark/outputs/triton_chunk_size_evaluation.json` |

## 3. Model và serving path

Model:

- Hugging Face repo: `csukuangfj/icefall-asr-librispeech-pruned-transducer-stateless7-2022-11-11`
- Architecture: Icefall Zipformer transducer
- Runtime: ONNX `encoder.onnx`, `decoder.onnx`, `joiner.onnx`
- Serving: Triton Python backend
- Decode: custom beam-style transducer decode, `BEAM_SIZE=4`

Triton models:

| Model | Purpose |
| --- | --- |
| `transducer` | Baseline serving, no Triton dynamic batching |
| `transducer_dynamic` | Dynamic batching experiment, `max_batch_size: 16` |

## 4. Chất lượng ASR

Benchmark đúng domain: LibriSpeech.

| Split | Published WER | Triton WER | Chênh lệch | CER | SER | RTF |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| test-clean | 0.0215 | 0.021702 | +0.000202 | 0.007311 | 0.275573 | 0.0548 |
| test-other | 0.0520 | 0.052156 | +0.000156 | 0.02312 | 0.456278 | 0.055 |

Diễn giải: pipeline Triton ONNX/custom beam gần như không làm giảm chất lượng so với benchmark gốc của Icefall.

Benchmark khác domain: People's Speech subset 50 files.

| Dataset | Files | Audio sec | WER | CER | SER | Word accuracy | RTF |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| People's Speech clean/validation | 50 | 274.932 | 0.357625 | 0.217822 | 1.0 | 0.708502 | 0.0376 |

Diễn giải: WER cao hơn vì khác domain, không so trực tiếp với LibriSpeech.

## 5. Dynamic batching

Dynamic batching đã chạy thật với:

```text
model: transducer_dynamic
provider: CUDAExecutionProvider,CPUExecutionProvider
GPU: NVIDIA GeForce RTX 3050 Laptop GPU, 4096 MB
workload: nhiều file ngắn 2s + một file dài 30s
batch sizes: 1,2,4,8,16
```

Kết quả batch 16:

| Policy | Shape compatible | Short P95 ms | Long latency ms | RTF | Throughput audio sec/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| `latency_first` | true | 2674.1 | n/a | 0.1887 | 5.2996 |
| `throughput_first` | false | 8096.307 | 7638.056 | 0.1005 | 9.9466 |

Kết luận:

- `latency_first` phù hợp UI/API vì bảo vệ file ngắn.
- `throughput_first` phù hợp batch offline vì throughput cao hơn, nhưng short-file tail latency xấu hơn nhiều.
- Với audio dài/ngắn khác nhau, Triton không thể merge thành một dynamic batch thật nếu shape khác nhau. Muốn batch production tốt hơn cần padding + audio length.

### 5.0. Policy dùng để làm gì?

Ba policy hiện tại có ý nghĩa khác nhau:

| Policy | Dùng khi nào | Cách xử lý file 2s + 30s | Điểm mạnh | Điểm yếu |
| --- | --- | --- | --- | --- |
| `latency_first` | UI/API, muốn file ngắn trả nhanh | Chỉ lấy bucket ngắn `0-5s` trong batch đang đo | Bảo vệ short latency | Không đo long latency trong cùng row vì long bị tách ra |
| `throughput_first` | Offline batch, ưu tiên tổng throughput | Trộn file ngắn và dài vào cùng workload | Throughput cao hơn | Short-file P95 xấu |
| `all_buckets` | Hàng đợi thực tế có cả ngắn và dài | Chạy từng duration bucket riêng rồi tổng hợp | Đo cả short và long, không trộn shape xấu | Tổng wall latency gồm nhiều bucket |

Vì vậy câu “bucket theo duration để giữ latency file ngắn” đã được implement ở hai mức:

- `latency_first`: đo riêng bucket ngắn để chứng minh file ngắn không bị kéo bởi file dài.
- `all_buckets`: xử lý toàn bộ queue bằng nhiều bucket, nên vẫn có long latency nhưng file ngắn và dài không bị trộn vào cùng batch.

### 5.1. Cải thiện mới: padding + AUDIO_LENGTH

Đã thêm input `AUDIO_LENGTH` vào cả `transducer` và `transducer_dynamic`. Client có thể pad audio lên cùng shape bằng `--pad-to-samples` hoặc `--pad-to-seconds`; backend dùng `AUDIO_LENGTH` để trim phần padding trước khi decode.

Kết quả padded dynamic batching:

```text
artifact: docs/triton_asr_dynamic_batching_padded_results.md
command: benchmark_batching.py --pad-dynamic-inputs
```

Kết quả batch 8:

| Policy | Shape compatible | Pad samples | Short P95 ms | Long latency ms | RTF | Throughput audio sec/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `latency_first` | true | 32000 | 1264.857 | n/a | 0.2104 | 4.7522 |
| `throughput_first` | true | 480000 | 3192.636 | 2902.905 | 0.1206 | 8.2925 |

Diễn giải:

- Trước đây mixed-duration `throughput_first` là `shape_compatible=false`.
- Sau padding + `AUDIO_LENGTH`, mixed-duration workload đã thành `shape_compatible=true`.
- Tradeoff vẫn còn: padding file 2s lên 30s làm tăng chi phí cho file ngắn, nên UI/API vẫn nên dùng `latency_first`.

### 5.2. Cải thiện mới: all_buckets xử lý cả ngắn và dài

Artifact: `docs/triton_asr_dynamic_batching_all_buckets_results.md`

`all_buckets` xử lý tất cả file trong queue bằng các batch riêng theo duration bucket. Nhờ vậy không còn tình trạng `Long latency ms = n/a` như row `latency_first` riêng lẻ.

| Batch capacity | Buckets | Short P95 ms | Long latency ms | RTF | Throughput audio sec/s |
| ---: | --- | ---: | ---: | ---: | ---: |
| 4 | `0-5 + 15-60` | 3151.974 | 2880.81 | 0.2574 | 3.885 |
| 8 | `0-5 + 15-60` | 747.959 | 2272.084 | 0.1781 | 5.6158 |

Kết luận: nếu muốn “giải quyết hết hàng đợi”, dùng `all_buckets`: file ngắn và file dài đều được xử lý, nhưng không bị ép chung một shape/batch gây tail latency khó giải thích.

## 6. Chunk size cho audio dài

Đã tạo file 30s synthetic và sweep chunk size `5,10,15,30s`.

| Chunk sec | Chunks | Total latency ms | RTF | Ghi chú |
| ---: | ---: | ---: | ---: | --- |
| 5 | 6 | 2917.205 | 0.0972 | Có dấu hiệu lỗi ở boundary |
| 10 | 3 | 1939.588 | 0.0647 | Tốt |
| 15 | 2 | 1910.602 | 0.0637 | Tốt nhất trong run này |
| 30 | 1 | 2329.242 | 0.0776 | Không có boundary nội bộ nhưng chậm hơn |

Kết luận:

- Default đề xuất: `10-15s`.
- `5s` có latency/RTF ổn nhưng transcript có lỗi quanh ranh giới chunk.
- File 30s này là synthetic repeated WAV, không có reference transcript đúng, nên WER/CER để `n/a`.
- Muốn đánh giá accuracy chunking nghiêm túc cần long-audio manifest có reference thật.

### 6.0.1. Long-audio reference synthetic nguyên câu

Để có WER/CER tốt hơn `n/a`, đã tạo thêm WAV dài bằng cách nối nguyên vẹn 4 lần audio mẫu và reference lặp 4 lần.

Artifact: `docs/triton_chunk_size_reference_evaluation.md`

| Chunk sec | Chunks | Total latency ms | RTF | WER | CER |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 6 | 2471.197 | 0.0933 | 0.138889 | 0.065476 |
| 10 | 3 | 1948.967 | 0.0735 | 0.111111 | 0.047619 |
| 15 | 2 | 2002.52 | 0.0756 | 0.111111 | 0.047619 |
| 30 | 1 | 1705.449 | 0.0644 | 0.111111 | 0.047619 |

Diễn giải: `10-15s` vẫn là lựa chọn cân bằng tốt; `5s` làm WER/CER xấu hơn do boundary.

### 6.0.2. Long-audio reference thật từ People's Speech

Đã thêm script tạo long-audio từ manifest có reference thật:

```text
script: scripts/triton_asr/build_long_audio_manifest.py
source manifest: models/peoples_speech_eval/clean_validation_50/manifest_wav.jsonl
output wav: benchmark/outputs/long_real_reference/peoples_speech_long_60s.wav
output manifest: benchmark/outputs/long_real_reference/manifest.jsonl
duration: 70.545s
source utterances: 8
```

Kết quả không overlap:

| Chunk sec | Chunks | Total latency ms | RTF | WER | CER |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 8 | 7357.014 | 0.1043 | 0.420455 | 0.25063 |
| 15 | 5 | 5116.426 | 0.0725 | 0.363636 | 0.212846 |
| 30 | 3 | 5111.402 | 0.0725 | 0.409091 | 0.24937 |

Kết quả overlap `1s`:

| Chunk sec | Chunks | Total latency ms | RTF | WER | CER |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 8 | 6087.094 | 0.0863 | 0.443182 | 0.261965 |
| 15 | 5 | 5806.931 | 0.0823 | 0.414773 | 0.255668 |
| 30 | 3 | 5360.52 | 0.076 | 0.420455 | 0.25063 |

Diễn giải: trên long-audio thật hiện có, chunk `15s` không overlap tốt nhất về WER/CER. Overlap `1s` chưa cải thiện accuracy, nên chưa nên bật mặc định.

### 6.1. Cải thiện mới: overlap + dedupe

Đã thêm:

- `--overlap-seconds`
- Dedupe transcript ở ranh giới chunk bằng word overlap
- Artifact: `docs/triton_chunk_size_overlap_evaluation.md`

Kết quả overlap `1s` trên synthetic 30s WAV:

| Chunk sec | Chunks | Total latency ms | RTF | Nhận xét |
| ---: | ---: | ---: | ---: | --- |
| 5 | 8 | 3655.818 | 0.1219 | Chậm hơn, transcript vẫn lỗi boundary |
| 10 | 4 | 2172.611 | 0.0724 | Chậm hơn no-overlap |
| 15 | 3 | 2135.899 | 0.0712 | Chậm hơn no-overlap |
| 30 | 1 | 2384.791 | 0.0795 | Không có overlap thực tế |

Diễn giải: overlap capability đã có, nhưng synthetic repeated WAV không phải dữ liệu tốt để chọn accuracy policy. Cần long-audio reference thật để quyết định overlap bao nhiêu là tối ưu.

## 7. GPU benchmark

Thiết lập GPU:

```text
docker run --gpus all
onnxruntime-gpu==1.20.1
ORT_PROVIDERS=CUDAExecutionProvider,CPUExecutionProvider
GPU: RTX 3050 Laptop GPU, 4096 MB
Peak observed VRAM: ~3940 / 4096 MiB
```

Kết luận GPU:

- GPU path đã chạy thật.
- RTX 3050 Laptop 4GB gần đầy VRAM.
- Với workload hiện tại, GPU path chậm hơn CPU path đã đo trước đó.
- Nguyên nhân khả dĩ: Python backend và beam-search control flow vẫn có nhiều phần CPU, overhead chuyển dữ liệu GPU, và VRAM quá sát giới hạn.

So sánh nhanh batch 16:

| Run | Policy | RTF | Throughput audio sec/s | Short P95 ms |
| --- | --- | ---: | ---: | ---: |
| CPU path trước đó | latency_first | 0.1741 | 5.7427 | 1284.223 |
| GPU path RTX 3050 | latency_first | 0.1887 | 5.2996 | 2674.1 |
| CPU path trước đó | throughput_first | 0.079 | 12.6577 | 3665.682 |
| GPU path RTX 3050 | throughput_first | 0.1005 | 9.9466 | 8096.307 |

### 7.1. Cải thiện decode để giảm Python loop

Đã thêm fast greedy decode path trong `scripts/triton_asr/custom_beam_decode.py`:

- Khi `beam_size <= 1`, decoder bỏ `HypothesisList`, log-softmax/top-k và modified beam search.
- Có thể bật nhanh bằng biến môi trường `TRITON_ASR_BEAM_SIZE=1` khi start Triton.
- Beam mặc định vẫn là `4` để giữ chất lượng report chính.

Benchmark fast greedy qua Triton chưa hoàn tất trong lượt này vì Docker đang treo khi stop/kill container hiện tại. Không dùng số đo chưa verify trong kết luận.

## 8. Trả lời câu hỏi 3050 -> 3060

Trả lời ngắn: có thể test 3060 và khả năng tốt hơn 3050, nhưng chưa được kết luận trước.

Điều kiện chấp nhận RTX 3060:

1. Triton container thấy GPU qua `nvidia-smi`.
2. ONNX Runtime chạy được `CUDAExecutionProvider`, không fallback CPU.
3. Batch `1,2,4,8,16` không OOM.
4. RTF < 1.0.
5. Throughput phải cao hơn CPU path.
6. P95 latency không xấu hơn mức chấp nhận của UI/API.

Nếu 3060 vẫn không thắng CPU path, hướng tối ưu tiếp theo không phải chỉ đổi GPU, mà là giảm Python control flow, tối ưu decode, hoặc chuyển sang runtime ASR optimized hơn.

## 9. Lệnh reproduce chính

Start Triton GPU:

```bash
docker run --rm --gpus all \
  --name icefall-triton-beam \
  -p 8000:8000 -p 8001:8001 -p 8002:8002 \
  -v /mnt/d/AI_thucchien/VSF/icefall-triton/models/triton_beam_asr_model_repository:/models:ro \
  -v /mnt/d/AI_thucchien/VSF/icefall-triton/.venv-icefall310:/python-env:ro \
  -e TRITON_ASR_EXTRA_SITE=/python-env/lib/python3.10/site-packages \
  -e LD_PRELOAD=/python-env/lib/libstdc++.so.6 \
  -e LD_LIBRARY_PATH=/python-env/lib/python3.10/site-packages/torch/lib \
  -e ORT_PROVIDERS=CUDAExecutionProvider,CPUExecutionProvider \
  nvcr.io/nvidia/tritonserver:24.07-py3 \
  tritonserver --model-repository=/models
```

Run dynamic batching:

```bash
ORT_PROVIDERS=CUDAExecutionProvider,CPUExecutionProvider \
.cache/micromamba/bin/micromamba run -p ./.venv-icefall310 python \
  scripts/triton_asr/benchmark_batching.py \
  --audio-dir benchmark/outputs/mixed_wavs \
  --url localhost:8001 \
  --model-name transducer_dynamic \
  --mode dynamic \
  --batch-sizes 1,2,4,8,16 \
  --policy both \
  --duration-buckets 0-5,5-15,15-60 \
  --mixed-short-long \
  --output docs/triton_asr_dynamic_batching_results.md \
  --json-output benchmark/outputs/triton_dynamic_batching_results.json
```

Run padded dynamic batching:

```bash
ORT_PROVIDERS=CUDAExecutionProvider,CPUExecutionProvider \
.cache/micromamba/bin/micromamba run -p ./.venv-icefall310 python \
  scripts/triton_asr/benchmark_batching.py \
  --audio-dir benchmark/outputs/mixed_wavs \
  --url localhost:8001 \
  --model-name transducer_dynamic \
  --mode dynamic \
  --batch-sizes 1,2,4,8 \
  --policy both \
  --duration-buckets 0-5,5-15,15-60 \
  --mixed-short-long \
  --pad-dynamic-inputs \
  --output docs/triton_asr_dynamic_batching_padded_results.md \
  --json-output benchmark/outputs/triton_dynamic_batching_padded_results.json
```

Run all-buckets dynamic batching:

```bash
ORT_PROVIDERS=CUDAExecutionProvider,CPUExecutionProvider \
.cache/micromamba/bin/micromamba run -p ./.venv-icefall310 python \
  scripts/triton_asr/benchmark_batching.py \
  --audio-dir benchmark/outputs/mixed_wavs \
  --url localhost:8001 \
  --model-name transducer_dynamic \
  --mode dynamic \
  --batch-sizes 4,8 \
  --policy all_buckets \
  --duration-buckets 0-5,5-15,15-60 \
  --mixed-short-long \
  --pad-dynamic-inputs \
  --output docs/triton_asr_dynamic_batching_all_buckets_results.md \
  --json-output benchmark/outputs/triton_dynamic_batching_all_buckets_results.json
```

Run chunk sweep:

```bash
ORT_PROVIDERS=CUDAExecutionProvider,CPUExecutionProvider \
.cache/micromamba/bin/micromamba run -p ./.venv-icefall310 python \
  scripts/triton_asr/client_offline_chunked.py \
  --audio benchmark/outputs/mixed_wavs/long_30s.wav \
  --url localhost:8001 \
  --model-name transducer \
  --chunk-seconds-list 5,10,15,30 \
  --markdown-output docs/triton_chunk_size_evaluation.md \
  --json-output benchmark/outputs/triton_chunk_size_evaluation.json
```

Run chunk sweep with overlap:

```bash
ORT_PROVIDERS=CUDAExecutionProvider,CPUExecutionProvider \
.cache/micromamba/bin/micromamba run -p ./.venv-icefall310 python \
  scripts/triton_asr/client_offline_chunked.py \
  --audio benchmark/outputs/mixed_wavs/long_30s.wav \
  --url localhost:8001 \
  --model-name transducer \
  --chunk-seconds-list 5,10,15,30 \
  --overlap-seconds 1 \
  --markdown-output docs/triton_chunk_size_overlap_evaluation.md \
  --json-output benchmark/outputs/triton_chunk_size_overlap_evaluation.json
```

## 10. Next steps

1. Chạy cùng padded dynamic benchmark trên RTX 3060.
2. Benchmark `TRITON_ASR_BEAM_SIZE=1` khi Docker container dừng/restart được, rồi so với beam `4`.
3. Nếu cần GPU speedup hơn nữa, tiếp tục refactor decode để giảm Python loop/control flow hoặc dùng backend/runtime tối ưu ASR hơn.
4. Nếu mục tiêu là demo mentor, dùng `latency_first` làm policy mặc định vì dễ giải thích và bảo vệ file ngắn.
5. Nếu mục tiêu là tiếng Việt, đổi sang model/dataset tiếng Việt rồi chạy lại quality benchmark.
