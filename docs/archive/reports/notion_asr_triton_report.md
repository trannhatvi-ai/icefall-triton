# Báo cáo Icefall Triton ASR cho mentor

## Mục tiêu

Xây dựng và đánh giá PoC phục vụ ASR offline bằng NVIDIA Triton với model Icefall LibriSpeech pretrained transducer.

## Đã xây dựng

- Triton Python backend cho Icefall ASR.
- Custom beam search nằm trong `TritonPythonModel.execute()`.
- Runtime ONNX cho `encoder.onnx`, `decoder.onnx`, `joiner.onnx`.
- Local upload UI có:
  - upload WAV
  - nghe lại audio trong browser
  - transcript
  - reference transcript nếu có ground truth
  - WER/CER/SER
  - word-level diff: từ sai/extra gạch chân đỏ, từ thiếu đóng khung đỏ
  - latency, RTF, speedup

## Model

- Model repo: `csukuangfj/icefall-asr-librispeech-pruned-transducer-stateless7-2022-11-11`
- Training data: LibriSpeech
- Kiến trúc: Zipformer transducer
- Baseline Icefall công bố:
  - modified beam search test-clean WER: `2.15`
  - modified beam search test-other WER: `5.20`

Nguồn trong repo: `icefall/egs/librispeech/ASR/RESULTS.md`.

## Benchmark chất lượng hiện tại

### Đúng domain: LibriSpeech

Backend Triton đã được đánh giá trên 2 split chuẩn của LibriSpeech.

Giải thích split:

- `test-clean`: tập test sạch hơn, audio rõ hơn, điều kiện thu âm dễ hơn. Đây là split dùng để đo chất lượng trong điều kiện tương đối thuận lợi.
- `test-other`: tập test khó hơn, audio/giọng đọc/điều kiện thu âm phức tạp hơn. Đây là split dùng để kiểm tra độ bền của model trong điều kiện khó hơn.

Vì model gốc Icefall công bố WER trên cả `test-clean` và `test-other`, chạy Triton trên đúng 2 split này để so công bằng.

Giải thích cột WER:

- `Published WER`: WER gốc do Icefall công bố trong `RESULTS.md` cho model pretrained. Đây là mốc tham chiếu để biết model gốc đạt chất lượng bao nhiêu khi chạy theo pipeline benchmark của Icefall.
- `Triton WER`: WER đo lại khi serve cùng model qua Triton, dùng ONNX `encoder/decoder/joiner` và custom beam search trong Triton Python backend. Đây là kết quả thực tế của pipeline serving hiện tại.
- Nếu `Triton WER` gần `Published WER`, nghĩa là quá trình export/serve qua Triton gần như không làm giảm chất lượng nhận dạng so với benchmark gốc.

| Split | Số file | Audio sec | Published WER | Triton WER | CER | SER | RTF |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| test-clean | 2620 | 19452.48 | 0.0215 | 0.021702 | 0.007311 | 0.275573 | 0.0548 |
| test-other | 2939 | 19229.57 | 0.0520 | 0.052156 | 0.02312 | 0.456278 | 0.055 |

Kết luận: chất lượng Triton ONNX/custom beam search khớp rất sát với baseline `modified beam search` đã công bố của Icefall trên LibriSpeech.

### Khác domain: People's Speech

Dataset: `MLCommons/peoples_speech`, config `clean`, split `validation`, lấy 50 mẫu.

| Metric | Value |
| --- | ---: |
| Files | 50 |
| Audio seconds | 274.932 |
| Reference words | 741 |
| Hypothesis words | 724 |
| WER | 0.357625 |
| CER | 0.217822 |
| SER | 1.0 |
| Word accuracy | 0.708502 |
| Char accuracy | 0.828899 |
| MER | 0.335443 |
| WIL | 0.486238 |
| WIP | 0.513762 |

Diễn giải: kết quả này dùng để đánh giá độ bền ngoài domain. Không so trực tiếp với WER LibriSpeech vì data khác domain.

## Data benchmark LibriSpeech

Đã tải data chuẩn LibriSpeech về local:

| Split | Utterances | Manifest |
| --- | ---: | --- |
| test-clean | 2620 | `models/librispeech_eval/test-clean.jsonl` |
| test-other | 2939 | `models/librispeech_eval/test-other.jsonl` |

Archive cache:

```text
models/librispeech_eval/cache/test-clean.tar.gz
models/librispeech_eval/cache/test-other.tar.gz
```

Các manifest này chứa audio path và reference transcript dùng để tính WER/CER/SER.

## Benchmark serving

Đã tách 2 loại benchmark để đánh giá hướng tối ưu serving:

- `Concurrent requests`: client gửi nhiều gRPC request song song vào model `transducer`.
- `Dynamic batching`: Triton gom nhiều request cùng shape vào model `transducer_dynamic`.

Với bài toán hiện tại là ASR offline theo file audio, hướng chính nên dùng là `concurrent requests`. Lý do: mỗi user/request thường gửi một file WAV độc lập, độ dài audio khác nhau, nên workload thực tế phù hợp với việc xử lý nhiều request song song hơn là ép nhiều audio khác độ dài vào cùng một batch.

Kết quả concurrent requests đã chạy thật:

| Concurrent requests | Audio sec | Wall latency ms | Avg latency ms | P95 latency ms | RTF | Throughput audio sec/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 6.625 | 6276.905 | 1122.47 | 1122.47 | 0.9475 | 1.0555 |
| 2 | 13.25 | 3373.133 | 508.1 | 593.599 | 0.2546 | 3.9281 |
| 4 | 26.5 | 3037.351 | 593.485 | 784.799 | 0.1146 | 8.7247 |
| 8 | 53.0 | 5195.898 | 1320.979 | 2373.03 | 0.098 | 10.2004 |
| 16 | 106.0 | 9889.583 | 2097.567 | 3459.253 | 0.0933 | 10.7183 |

## Định hướng batching cho ASR offline

`models/triton_beam_asr_model_repository/transducer/config.pbtxt` hiện có:

```text
max_batch_size: 0
```

Vì vậy:

- Hướng chính: dùng concurrent requests để phục vụ nhiều file audio offline song song.
- Đã benchmark thật concurrent requests từ client.
- Dynamic batching đã được thêm code/config để thử nghiệm, nhưng chưa nên xem là hướng chính cho workload offline hiện tại.
- Lý do: audio offline có độ dài khác nhau, tensor shape khác nhau; Triton dynamic batching chỉ gom tốt các request có shape tương thích.

Kết luận kỹ thuật: với ASR offline hiện tại, concurrent requests/scaling instance là hướng thực tế hơn. Dynamic batching chỉ nên làm tiếp nếu muốn tối ưu sâu hơn bằng padding + audio length hoặc bucketing theo duration.

## Xử lý audio dài

Đã thêm `scripts/triton_asr/client_offline_chunked.py`.

Mode hiện tại:

```text
long WAV -> fixed chunks -> Triton request per chunk -> concatenate transcript
```

Kết quả sample:

- Audio: `models/hf_direct_test/test_wavs/1089-134686-0001.wav`
- Chunk size: `3s`
- Chunks: `3`
- Total latency: `391.57 ms`
- RTF: `0.0591`

Đây là offline chunking.

## Artifacts

- So sánh chất lượng: `docs/model_quality_comparison.md`
- LibriSpeech test-clean accuracy: `docs/librispeech_test_clean_triton_wer_results.md`
- LibriSpeech test-other accuracy: `docs/librispeech_test_other_triton_wer_results.md`
- People's Speech accuracy: `docs/peoples_speech_triton_wer_results.md`
- Phân tích batching: `docs/triton_batching_analysis.md`
- Benchmark Triton: `docs/triton_asr_benchmark_results.md`
- Dynamic batching benchmark: `docs/triton_asr_dynamic_batching_results.md`
- Report chunked offline Triton: `docs/triton_chunked_offline_report.md`
- UI server: `scripts/triton_asr/local_demo_server.py`

## Giới hạn hiện tại

- Model là English LibriSpeech, chưa phải tiếng Việt.
- People's Speech là benchmark khác domain; LibriSpeech mới là so sánh công bằng với model card.
- Vì bài toán hiện tại là ASR offline theo file, đang ưu tiên concurrent requests thay vì dynamic batching.
- Audio dài hiện là offline chunking.
- Triton container chưa thấy NVIDIA driver, nên benchmark latency hiện là CPU path.
- Chưa đóng gói deploy lên Hugging Face Space.

## Câu hỏi cần góp ý

- Với ASR offline, hướng concurrent requests/scaling instance đã hợp lý chưa, hay vẫn muốn em đầu tư dynamic batching với padding/bucketing?
- Có cần chuyển sang model ASR tiếng Việt không?
- UI demo hiện tại đã đủ để handoff chưa, hay cần deploy public?

## Next steps

1. Chạy lại runtime có GPU để đo latency/throughput đúng hơn.
2. Tối ưu concurrent requests/scaling instance cho workload ASR offline.
3. Cải thiện xử lý audio dài bằng overlap giữa chunks và cleanup transcript.
## Dynamic batching, chunk size, and GPU scaling update

New implementation artifacts:

- `scripts/triton_asr/benchmark_batching.py` supports `--policy latency_first|throughput_first|both`, `--duration-buckets`, and `--mixed-short-long`.
- `scripts/triton_asr/client_offline_chunked.py` supports `--chunk-seconds-list 5,10,15,30` and optional `--reference` for WER/CER during chunk-size sweep.
- `scripts/triton_asr/custom_beam_decode.py` supports `ORT_PROVIDERS`, with CPU fallback if CUDAExecutionProvider is unavailable.
- `docs/triton_chunk_size_evaluation.md` documents the balanced chunk-size selection workflow.

Measured dynamic batching summary:

- `latency_first` protects short 2s files by staying in the `0-5s` bucket. At request count 16, short-file P95 was `1284.223 ms`, RTF was `0.1741`, throughput was `5.7427 audio sec/s`.
- `throughput_first` mixes the 2s and 30s files. At request count 16, RTF improved to `0.079`, throughput reached `12.6577 audio sec/s`, but short-file P95 increased to `3665.682 ms` and long-file latency reached `4668.44 ms`.
- Interpretation: use `latency_first` for UI/API workloads where short files must return quickly; use `throughput_first` only for offline batch jobs where throughput matters more than tail latency.

Measured chunk-size summary on synthetic 30s WAV:

- `5s`: 6 chunks, `949.299 ms`, RTF `0.0316`; transcript shows boundary degradation around joins.
- `10s`: 3 chunks, `893.531 ms`, RTF `0.0298`; best latency/RTF in this run.
- `15s`: 2 chunks, `974.598 ms`, RTF `0.0325`.
- `30s`: 1 chunk, `1489.408 ms`, RTF `0.0496`.
- This synthetic repeated WAV has no correct long reference transcript, so WER/CER are intentionally `n/a`; use a real long-audio manifest to judge accuracy.

Dynamic batching rule:

- Short 2s files and one 30s file should not be blindly batched together.
- `latency_first` buckets similar durations so short-file P95 is protected.
- `throughput_first` intentionally mixes durations to quantify throughput gain versus latency cost.
- Triton can only merge compatible tensor shapes. Mixed-duration audio still needs padding plus audio length before it can become one true dynamic batch.

GPU scaling rule:

- Local Windows sees `NVIDIA GeForce RTX 3050 Laptop GPU`, `4096 MB` VRAM, driver `555.97`.
- GPU passthrough works with `docker run --gpus all`; Triton collects metrics for the RTX 3050 Laptop GPU.
- ONNX Runtime GPU was enabled by installing `onnxruntime-gpu==1.20.1` and starting Triton with `ORT_PROVIDERS=CUDAExecutionProvider,CPUExecutionProvider`.
- GPU benchmark on RTX 3050 Laptop 4GB did not beat the CPU-path run for this workload. At batch 16, `latency_first` reached RTF `0.1887`, throughput `5.2996 audio sec/s`, short P95 `2674.1 ms`; `throughput_first` reached RTF `0.1005`, throughput `9.9466 audio sec/s`, short P95 `8096.307 ms`.
- VRAM reached about `3940 MiB / 4096 MiB`, so 3050 4GB is close to full. RTX 3060 remains a better candidate, but acceptance requires no OOM, RTF below `1.0`, acceptable P95 latency, and throughput higher than CPU path.
