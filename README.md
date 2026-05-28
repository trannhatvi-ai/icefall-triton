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
| ⏳ Chờ | Pull Triton Docker image | Chờ mạng/CA nội bộ hoặc pull ở nhà |
| ⏳ Chờ | Verify Triton container thật | Cần image `nvcr.io/nvidia/tritonserver:24.07-py3` |
| ⏳ Chờ | Batching | Để làm sau theo scope hiện tại |
| ⏳ Chờ | Streaming/WebSocket | Chưa nằm trong scope hiện tại |
| ⏳ Chờ | Model tiếng Việt | Hiện đang dùng English LibriSpeech pretrained |

## Bảng theo dõi chi tiết

| Nhóm việc | Đã làm | Chưa làm / chờ |
| --- | --- | --- |
| Model artifact | ✅ Checkpoint thật, tokenizer, WAV mẫu |  |
| ONNX | ✅ Export và check `encoder/decoder/joiner` |  |
| Decode | ✅ Beam search Python, local decode đúng transcript |  |
| Audio lớn | ✅ Chunking tuần tự, report JSON/Markdown | ⏳ Chưa làm batching |
| Benchmark | ✅ Benchmark local tuần tự, có RTF | ⏳ Chưa benchmark Triton |
| Triton repo | ✅ `config.pbtxt`, `model.py`, model files |  |
| Triton runtime | ✅ Script serve đã chuẩn bị | ⏳ Chưa chạy container thật do chưa pull image |
| Docker/network |  | ⏳ Đang bị CA nội bộ khi pull image mới |

Phần chưa verify được bằng Triton container thật là do Docker daemon trên máy
hiện tại không pull được image mới vì lỗi CA nội bộ:

```text
tls: failed to verify certificate: x509: certificate signed by unknown authority
```

Lỗi này xảy ra cả với `docker pull alpine:3.20`, nên đây là blocker Docker/CA,
không phải blocker của model ONNX hay code decode.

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

tests/
  test_custom_beam_decode.py
  test_build_triton_beam_repo.py
  test_client_beam_triton.py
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

## Docker blocker hiện tại

Docker Desktop WSL integration đã từng chạy được `hello-world`, nhưng hiện tại
Docker daemon không pull được image mới vì certificate chain nội bộ thiếu root:

```bash
docker pull alpine:3.20
```

Kết quả hiện tại:

```text
Error response from daemon: failed to resolve reference "docker.io/library/alpine:3.20":
failed to do request: Head "https://registry-1.docker.io/v2/library/alpine/manifests/3.20":
tls: failed to verify certificate: x509: certificate signed by unknown authority
```

Đã xác định proxy trả chain có:

```text
CN=Vingroup Web Gateway
issuer=CN=Vingroup-Enterprise-CA, DC=Vingroup, DC=local
```

Cần cài root CA `Vingroup-Enterprise-CA` vào Windows/Docker Desktop trust store,
hoặc cấu hình proxy/certificate đúng cho Docker Desktop. Sau khi Docker pull
lại được, chạy lại phần "Serve bằng Triton" ở trên để verify endpoint thật.

## Giới hạn hiện tại

- Model là English LibriSpeech, chưa phải model tiếng Việt.
- Decode là offline một file WAV, chưa phải streaming WebSocket.
- Local large-audio decode hiện là chunking tuần tự, chưa làm batching.
- Beam search hiện chạy CPU qua ONNX Runtime trong Python backend.
- Chưa có external language model.
- Triton container chưa được verify trên máy này vì Docker pull đang bị chặn bởi CA.
