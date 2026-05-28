# Icefall Triton ASR

Repo này là PoC phục vụ ASR offline bằng model Icefall LibriSpeech pretrained
`pruned_transducer_stateless7`. Mục tiêu hiện tại là chuyển model PyTorch sang
ONNX, chạy beam search không phụ thuộc `sherpa-onnx`, rồi bọc logic đó trong
Triton Python backend.

## Trạng thái hiện tại

| Trạng thái | Hạng mục | Bằng chứng / ghi chú |
| --- | --- | --- |
| ✅ Xong | Tải checkpoint thật | `models/hf_direct_test/exp/pretrained.pt` |
| ✅ Xong | Export ONNX | `encoder.onnx`, `decoder.onnx`, `joiner.onnx` |
| ✅ Xong | Kiểm tra ONNX | Đã chạy `onnx.checker.check_model()` cho cả 3 file |
| ✅ Xong | Custom beam search | `scripts/triton_asr/custom_beam_decode.py`, không gọi `sherpa-onnx` trong runtime |
| ✅ Xong | Test accuracy local | Audio mẫu ra đúng transcript LibriSpeech |
| ✅ Xong | Decode audio lớn không cần Triton | `scripts/triton_asr/decode_large_audio.py` |
| ✅ Xong | Benchmark local không cần Triton | `scripts/triton_asr/benchmark_local_decode.py` |
| ✅ Xong | Triton model repository | `models/triton_beam_asr_model_repository` |
| ✅ Xong | Client gRPC cho Triton backend | `scripts/triton_asr/client_beam_triton.py` |
| ✅ Xong | Script chạy Triton server | `scripts/triton_asr/run_triton_beam_server.sh` |
| ✅ Xong | Pull Triton Docker image | Đã pull `nvcr.io/nvidia/tritonserver:24.07-py3` |
| ✅ Xong | Verify Triton container thật | Health ready, model `transducer` READY |
| ✅ Xong | Benchmark Triton | `docs/triton_asr_benchmark_results.md`, `benchmark/outputs/triton_beam_benchmark.json` |
| ✅ Xong | Batching/concurrency benchmark | Batch size 1/2/4/8 bằng concurrent gRPC requests |
| ⏳ Chờ | Streaming/WebSocket | Chưa nằm trong scope hiện tại |
| ⏳ Chờ | Model tiếng Việt | Hiện đang dùng English LibriSpeech pretrained |

## Bảng theo dõi chi tiết

| Nhóm việc | Đã làm | Chưa làm / chờ |
| --- | --- | --- |
| Model artifact | ✅ Checkpoint thật, tokenizer, WAV mẫu |  |
| ONNX | ✅ Export và check `encoder/decoder/joiner` |  |
| Decode | ✅ Beam search Python, local decode đúng transcript |  |
| Audio lớn | ✅ Chunking tuần tự, report JSON/Markdown | Streaming/WebSocket chưa thuộc scope |
| Benchmark | ✅ Benchmark local và Triton, có RTF/throughput |  |
| Triton repo | ✅ `config.pbtxt`, `model.py`, model files |  |
| Triton runtime | ✅ Container thật đã chạy, model READY |  |
| Docker/network | ✅ Docker Desktop đã khởi động, pull image thành công |  |

Triton container thật đã được verify ngày 2026-05-28. Docker Desktop ban đầu
chưa chạy daemon `desktop-linux`, nhưng sau khi khởi động Docker Desktop đã pull
được cả `alpine:3.20` và `nvcr.io/nvidia/tritonserver:24.07-py3`.

```text
transducer | 1 | READY
curl http://localhost:8000/v2/health/ready -> HTTP 200
```

Runtime fix quan trọng: không đặt toàn bộ `.venv-icefall310/site-packages` vào
`PYTHONPATH` của Triton Python backend, vì như vậy Triton import nhầm native
package trong venv. Script server dùng `TRITON_ASR_EXTRA_SITE` để append venv sau
path gốc của container, `LD_PRELOAD=/python-env/lib/libstdc++.so.6` cho
`kaldifeat`, và chỉ thêm torch lib vào `LD_LIBRARY_PATH`.

## Cấu trúc chính

```text
models/hf_direct_test/
  exp/pretrained.pt
  onnx/
    encoder.onnx
    decoder.onnx
    joiner.onnx
    tokens.txt
    bpe.model
  test_wavs/
    1089-134686-0001.wav

models/triton_beam_asr_model_repository/
  transducer/
    config.pbtxt
    1/
      model.py
      custom_beam_decode.py
      encoder.onnx
      decoder.onnx
      joiner.onnx
      tokens.txt

scripts/triton_asr/
  export_onnx.sh
  custom_beam_decode.py
  build_triton_beam_repo.py
  run_triton_beam_server.sh
  client_beam_triton.py
  benchmark_batching.py

tests/
  test_custom_beam_decode.py
  test_build_triton_beam_repo.py
  test_client_beam_triton.py
  test_benchmark_local_decode.py
  test_decode_large_audio.py
```

## Nguyên lý hoạt động

Luồng chạy khi đưa vào Triton:

```text
WAV 16 kHz mono
  -> client_beam_triton.py
  -> Triton gRPC input AUDIO + SAMPLE_RATE
  -> TritonPythonModel.execute()
  -> kaldifeat fbank 80 chiều
  -> encoder.onnx
  -> Python modified beam search
  -> decoder.onnx + joiner.onnx theo từng frame
  -> token ids
  -> tokens.txt
  -> transcript
```

Điểm quan trọng là beam search nằm trong `TritonPythonModel.execute()`. Triton
không tự sinh beam search cho transducer; Triton chỉ quản lý request/response,
model lifecycle, HTTP/gRPC endpoint và model repository. Phần decode RNNT phải
do mình tự viết hoặc dùng thư viện khác. Repo này chọn tự viết Python beam
search để không phụ thuộc `sherpa-onnx` trong runtime phục vụ.

Beam search đang dùng `beam_size=4`. Nó giữ nhiều hypothesis tốt nhất ở mỗi
encoder frame, dùng 2 token context cuối để chạy `decoder.onnx`, sau đó dùng
`joiner.onnx` để chấm điểm vocab. Cách này chính xác hơn greedy search nhưng
chậm hơn vì mỗi frame phải xét nhiều nhánh.

## Export ONNX

Chạy trong WSL Ubuntu, từ root repo:

```bash
cd /mnt/d/AI_thucchien/VSF/icefall-triton
export LD_LIBRARY_PATH=/mnt/d/AI_thucchien/VSF/icefall-triton/.venv-icefall310/lib:$LD_LIBRARY_PATH

bash scripts/triton_asr/export_onnx.sh
```

Output cần có:

```text
models/hf_direct_test/onnx/encoder.onnx
models/hf_direct_test/onnx/decoder.onnx
models/hf_direct_test/onnx/joiner.onnx
models/hf_direct_test/onnx/tokens.txt
models/hf_direct_test/onnx/bpe.model
```

Kiểm tra ONNX:

```bash
.cache/micromamba/bin/micromamba run -p .venv-icefall310 python - <<'PY'
from pathlib import Path
import onnx

for name in ["encoder.onnx", "decoder.onnx", "joiner.onnx"]:
    path = Path("models/hf_direct_test/onnx") / name
    onnx.checker.check_model(str(path))
    print(f"{path} OK {path.stat().st_size} bytes")
PY
```

Kết quả đã verify trên máy này:

```text
models/hf_direct_test/onnx/encoder.onnx OK 293012373 bytes
models/hf_direct_test/onnx/decoder.onnx OK 2093080 bytes
models/hf_direct_test/onnx/joiner.onnx OK 1026462 bytes
```

## Test beam search không dùng Sherpa

```bash
export LD_LIBRARY_PATH=/mnt/d/AI_thucchien/VSF/icefall-triton/.venv-icefall310/lib:$LD_LIBRARY_PATH

.cache/micromamba/bin/micromamba run -p .venv-icefall310 python -m pytest \
  tests/test_custom_beam_decode.py \
  tests/test_build_triton_beam_repo.py \
  tests/test_client_beam_triton.py \
  -q
```

Kết quả đã verify:

```text
3 passed in 15.32s
```

Transcript local với audio thật:

```bash
.cache/micromamba/bin/micromamba run -p .venv-icefall310 python - <<'PY'
from scripts.triton_asr.custom_beam_decode import decode_wav

text = decode_wav(
    "models/hf_direct_test/onnx/encoder.onnx",
    "models/hf_direct_test/onnx/decoder.onnx",
    "models/hf_direct_test/onnx/joiner.onnx",
    "models/hf_direct_test/onnx/tokens.txt",
    "models/hf_direct_test/test_wavs/1089-134686-0001.wav",
    beam_size=4,
)
print(text)
PY
```

Kết quả đã verify:

```text
AFTER EARLY NIGHTFALL THE YELLOW LAMPS WOULD LIGHT UP HERE AND THERE THE SQUALID QUARTER OF THE BROTHELS
```

## Decode audio lớn không cần Triton

Khi chưa pull được Triton image, vẫn có thể chạy cùng ONNX + beam search bằng
Python local. Script này đọc một WAV lớn, chia thành chunk cố định, decode từng
chunk theo thứ tự, rồi ghi transcript và latency ra JSON/Markdown.

```bash
export LD_LIBRARY_PATH=/mnt/d/AI_thucchien/VSF/icefall-triton/.venv-icefall310/lib:$LD_LIBRARY_PATH

.cache/micromamba/bin/micromamba run -p .venv-icefall310 python \
  scripts/triton_asr/decode_large_audio.py \
  --audio models/hf_direct_test/test_wavs/1089-134686-0001.wav \
  --chunk-seconds 30 \
  --beam-size 4 \
  --json-output benchmark/outputs/local_decode/large_audio_sample.json \
  --markdown-output docs/local_offline_asr_report.md
```

Artifact đã sinh:

```text
benchmark/outputs/local_decode/large_audio_sample.json
docs/local_offline_asr_report.md
```

Kết quả đã verify với audio mẫu:

```text
duration_sec: 6.625
chunk_count: 1
total_latency_ms: 323.68
realtime_factor: 0.049
transcript: AFTER EARLY NIGHTFALL THE YELLOW LAMPS WOULD LIGHT UP HERE AND THERE THE SQUALID QUARTER OF THE BROTHELS
```

Lưu ý: đây là chunking tuần tự, chưa phải batching. Nếu file dài và chunk bị cắt
giữa câu, transcript quanh ranh giới chunk có thể kém hơn so với decode cả đoạn.

## Benchmark local không cần Triton

Script này benchmark một WAV hoặc cả thư mục WAV bằng ONNX Runtime + custom beam
search. Nó dùng để có baseline local trước khi so sánh với Triton sau này.

```bash
export LD_LIBRARY_PATH=/mnt/d/AI_thucchien/VSF/icefall-triton/.venv-icefall310/lib:$LD_LIBRARY_PATH

.cache/micromamba/bin/micromamba run -p .venv-icefall310 python \
  scripts/triton_asr/benchmark_local_decode.py \
  --audio models/hf_direct_test/test_wavs \
  --beam-size 4 \
  --json-output benchmark/outputs/local_decode/benchmark_sample.json \
  --markdown-output docs/local_decode_benchmark_results.md
```

Artifact đã sinh:

```text
benchmark/outputs/local_decode/benchmark_sample.json
docs/local_decode_benchmark_results.md
```

Kết quả đã verify với thư mục test hiện tại:

```text
file_count: 1
total_audio_sec: 6.625
total_latency_ms: 270.95
average_latency_ms: 270.95
realtime_factor: 0.041
```

## Build Triton model repository

```bash
export LD_LIBRARY_PATH=/mnt/d/AI_thucchien/VSF/icefall-triton/.venv-icefall310/lib:$LD_LIBRARY_PATH

.cache/micromamba/bin/micromamba run -p .venv-icefall310 python \
  scripts/triton_asr/build_triton_beam_repo.py \
  --onnx-dir models/hf_direct_test/onnx \
  --output-dir models/triton_beam_asr_model_repository \
  --beam-size 4 \
  --num-threads 2 \
  --overwrite
```

Triton contract:

- Model name: `transducer`
- Backend: `python`
- Input `AUDIO`: `TYPE_FP32`, shape `[-1]`
- Input `SAMPLE_RATE`: `TYPE_INT32`, shape `[1]`
- Output `TRANSCRIPT`: `TYPE_STRING`, shape `[1]`

## Serve bằng Triton

Khi Docker pull hoạt động, chạy:

```bash
scripts/triton_asr/run_triton_beam_server.sh
```

Script này chạy:

- image `nvcr.io/nvidia/tritonserver:24.07-py3`
- model repository `models/triton_beam_asr_model_repository`
- Python dependency từ `.venv-icefall310`
- cổng `8000` HTTP, `8001` gRPC, `8002` metrics

Kiểm tra health:

```bash
curl http://localhost:8000/v2/health/ready
```

Gọi inference qua gRPC:

```bash
export LD_LIBRARY_PATH=/mnt/d/AI_thucchien/VSF/icefall-triton/.venv-icefall310/lib:$LD_LIBRARY_PATH

.cache/micromamba/bin/micromamba run -p .venv-icefall310 python \
  scripts/triton_asr/client_beam_triton.py \
  --audio models/hf_direct_test/test_wavs/1089-134686-0001.wav \
  --url localhost:8001
```

Expected JSON shape:

```json
{
  "audio_path": "models/hf_direct_test/test_wavs/1089-134686-0001.wav",
  "model_name": "transducer",
  "sample_rate": 16000,
  "duration_sec": 0.0,
  "latency_ms": 0.0,
  "realtime_factor": 0.0,
  "transcript": "AFTER EARLY NIGHTFALL THE YELLOW LAMPS WOULD LIGHT UP HERE AND THERE THE SQUALID QUARTER OF THE BROTHELS"
}
```

Kết quả thật đã verify:

```text
duration_sec: 6.625
latency_ms: 217.82
realtime_factor: 0.033
transcript: AFTER EARLY NIGHTFALL THE YELLOW LAMPS WOULD LIGHT UP HERE AND THERE THE SQUALID QUARTER OF THE BROTHELS
```

Artifact:

```text
benchmark/outputs/triton_beam_sample.json
```

## Benchmark Triton thật

Chạy benchmark concurrent requests qua Triton gRPC:

```bash
export LD_LIBRARY_PATH=/mnt/d/AI_thucchien/VSF/icefall-triton/.venv-icefall310/lib:$LD_LIBRARY_PATH

.cache/micromamba/bin/micromamba run -p .venv-icefall310 python \
  scripts/triton_asr/benchmark_batching.py \
  --audio-dir models/hf_direct_test/test_wavs \
  --batch-sizes 1,2,4,8 \
  --url localhost:8001 \
  --output docs/triton_asr_benchmark_results.md \
  --json-output benchmark/outputs/triton_beam_benchmark.json
```

Kết quả thật đã verify:

```text
batch_size=1, wall_latency_ms=2495.416, rtf=0.3767, throughput=2.6549 audio sec/s
batch_size=2, wall_latency_ms=2392.412, rtf=0.1806, throughput=5.5383 audio sec/s
batch_size=4, wall_latency_ms=2641.484, rtf=0.0997, throughput=10.0322 audio sec/s
batch_size=8, wall_latency_ms=4007.982, rtf=0.0756, throughput=13.2236 audio sec/s
```

Artifact:

```text
docs/triton_asr_benchmark_results.md
benchmark/outputs/triton_beam_benchmark.json
```

Lưu ý: đây là client-side concurrent request benchmark cho offline Triton gRPC,
không phải streaming và không phải dynamic batching trong một tensor batch.

## Local upload UI cho mentor

Khi Triton đang chạy ở `localhost:8001`, có thể mở server demo local để upload
WAV và xem transcript/metrics trong browser:

```bash
export LD_LIBRARY_PATH=/mnt/d/AI_thucchien/VSF/icefall-triton/.venv-icefall310/lib:$LD_LIBRARY_PATH

.cache/micromamba/bin/micromamba run -p .venv-icefall310 python \
  scripts/triton_asr/local_demo_server.py \
  --host 0.0.0.0 \
  --port 7860 \
  --triton-url localhost:8001
```

Mở:

```text
http://localhost:7860
```

UI nhận WAV, gọi Triton gRPC thật, rồi hiển thị:

- transcript
- audio duration
- Triton latency
- browser/server round-trip
- realtime factor
- speedup so với realtime

Nếu WAV không đúng format model cần, dùng nút `Convert to 16 kHz + Run`. Server
sẽ chuyển WAV về mono 16 kHz 16-bit PCM trước khi gọi Triton. Phần này không cần
`ffmpeg`; demo server tự resample WAV bằng Python.

API test nhanh:

```bash
curl -X POST \
  -F "audio=@models/hf_direct_test/test_wavs/1089-134686-0001.wav" \
  http://localhost:7860/api/transcribe
```

Kết quả thật đã verify với audio mẫu:

```text
latency_ms: 232.336
round_trip_ms: 269.424
realtime_factor: 0.0351
speedup: 28.51x
```

Kết quả thật đã verify với WAV 24 kHz và nút convert:

```text
sample_rate: 16000
converted: true
latency_ms: 237.021
realtime_factor: 0.0358
speedup: 27.95x
```

## Giới hạn hiện tại

- Model là English LibriSpeech, chưa phải model tiếng Việt.
- Decode là offline một file WAV, chưa phải streaming WebSocket.
- Local large-audio decode hiện là chunking tuần tự; benchmark Triton hiện là concurrent requests.
- Beam search hiện chạy CPU qua ONNX Runtime trong Python backend.
- Chưa có external language model.
- Container log có cảnh báo không thấy NVIDIA driver trong container, nên benchmark hiện là CPU path.
