# Icefall ASR Triton Serving

This is an offline ASR serving PoC for the real Icefall LibriSpeech `pruned_transducer_stateless7` pretrained model.

Scope:

- Offline file inference through NVIDIA Triton.
- English LibriSpeech pretrained model first.
- ONNX export with the local `icefall/` clone.
- Triton model repository based on Sherpa's offline transducer template.
- Batching/concurrency benchmark with real audio and real Triton inference.

Out of scope:

- WebSocket serving.
- Real-time streaming state.
- Vietnamese ASR fine-tuning or replacement.
- Mock transcripts, fake WAV files, synthetic benchmark numbers, or simulated model results.

## Environment

Target runtime is Linux with Docker, NVIDIA GPU, and CUDA-compatible Triton.

```bash
bash scripts/triton_asr/setup_icefall.sh
python3 -m pip install -r requirements.txt
```

The setup script expects your existing Icefall clone at:

```text
icefall/
```

It does not edit files inside `icefall/`. It clones Sherpa and Triton-ASR-Client into ignored cache paths:

```text
.cache/sherpa
.cache/Triton-ASR-Client
```

## Download The Pretrained Model

```bash
python3 scripts/triton_asr/download_pretrained.py \
  --output-dir models/icefall_librispeech_pruned_transducer_stateless7
```

Source model:

```text
csukuangfj/icefall-asr-librispeech-pruned-transducer-stateless7-2022-11-11
```

Expected real artifacts:

```text
exp/pretrained.pt
data/lang_bpe_500/bpe.model
data/lang_bpe_500/tokens.txt
test_wavs/*.wav
```

## Export ONNX

```bash
bash scripts/triton_asr/export_onnx.sh
```

The script runs a pre-export smoke decode on a real test WAV, then exports:

```text
models/icefall_librispeech_pruned_transducer_stateless7/onnx/encoder.onnx
models/icefall_librispeech_pruned_transducer_stateless7/onnx/decoder.onnx
models/icefall_librispeech_pruned_transducer_stateless7/onnx/joiner.onnx
models/icefall_librispeech_pruned_transducer_stateless7/onnx/bpe.model
models/icefall_librispeech_pruned_transducer_stateless7/onnx/tokens.txt
```

Smoke output:

```text
benchmark/outputs/triton_asr_smoke/pre_export_decode.log
```

## Build Triton Model Repository

```bash
python3 scripts/triton_asr/build_model_repo.py \
  --onnx-dir models/icefall_librispeech_pruned_transducer_stateless7/onnx \
  --output-dir models/triton_asr_model_repository \
  --overwrite
```

## Start Triton

```bash
docker run --gpus all --rm \
  -p 8000:8000 -p 8001:8001 -p 8002:8002 \
  -v "$PWD/models/triton_asr_model_repository:/models" \
  nvcr.io/nvidia/tritonserver:24.07-py3 \
  tritonserver --model-repository=/models
```

## Run One Offline Audio File

Input WAV must be mono 16 kHz 16-bit PCM.

```bash
python3 scripts/triton_asr/client_offline.py \
  --audio models/icefall_librispeech_pruned_transducer_stateless7/test_wavs/1089-134686-0001.wav \
  --url localhost:8001
```

Expected output shape:

```json
{
  "audio_path": "...",
  "duration_sec": 0.0,
  "transcript": "...",
  "latency_ms": 0.0,
  "realtime_factor": 0.0,
  "chunk_count": 1,
  "mode": "offline"
}
```

For large audio files, use offline chunking:

```bash
python3 scripts/triton_asr/client_offline.py \
  --audio long_16k_mono.wav \
  --url localhost:8001 \
  --chunk-seconds 30
```

This is not streaming. It splits a complete file into fixed offline segments, runs Triton inference per segment, then concatenates transcripts in order.

## Benchmark Batching

```bash
python3 scripts/triton_asr/benchmark_batching.py \
  --audio-dir models/icefall_librispeech_pruned_transducer_stateless7/test_wavs \
  --batch-sizes 1,2,4,8 \
  --url localhost:8001 \
  --output docs/triton_asr_benchmark_results.md
```

## Mentor Handoff

Send:

- this folder/repo link
- this document
- `docs/triton_asr_benchmark_results.md`
- one real sample JSON output from `client_offline.py`
- known limitations

Known limitations:

- Model is English LibriSpeech, not Vietnamese.
- Scope is offline Triton inference; WebSocket and streaming are separate work.
- Large audio is handled by offline chunking, not realtime partial decoding.
- Benchmark numbers are valid only after running scripts against real Triton and real audio.
