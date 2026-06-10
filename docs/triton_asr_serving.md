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
scripts/triton_asr/run_triton_beam_server.sh
```

The current verified runtime mounts `models/triton_beam_asr_model_repository`
and `.venv-icefall310`. The script uses `TRITON_ASR_EXTRA_SITE` instead of
overriding `PYTHONPATH`, and preloads `.venv-icefall310/lib/libstdc++.so.6` so
`kaldifeat` can load inside the Triton container.

## Run One Offline Audio File

Input WAV must be mono 16 kHz 16-bit PCM.

```bash
.cache/micromamba/bin/micromamba run -p .venv-icefall310 python \
  scripts/triton_asr/client_beam_triton.py \
  --audio models/hf_direct_test/test_wavs/1089-134686-0001.wav \
  --url localhost:8001
```

Expected output shape:

```json
{
  "audio_path": "...",
  "model_name": "transducer",
  "domain": null,
  "selected_domain": null,
  "sample_rate": 16000,
  "duration_sec": 0.0,
  "latency_ms": 0.0,
  "realtime_factor": 0.0,
  "transcript": "..."
}
```

## Domain-Aware LM And Hotword API

The backend can optionally route a request to domain-specific hotwords and LM
artifacts. This keeps the English LibriSpeech model as the technical serving
baseline while allowing the client to select a domain profile.

Optional request fields:

| Input | Type | Shape | Required | Meaning |
| --- | --- | --- | --- | --- |
| `DOMAIN` | BYTES / string | `[1]` or `[1, 1]` | no | Domain key, for example `civic_tech` |
| `HOTWORDS` | BYTES / string | `[-1]` or `[1, -1]` | no | Request-scoped hotword list |

Optional output:

| Output | Type | Meaning |
| --- | --- | --- |
| `SELECTED_DOMAIN` | BYTES / string | Domain profile actually used; unknown domains fall back to `default` |

Client example:

```bash
python scripts/triton_asr/client_beam_triton.py \
  --audio models/hf_direct_test/test_wavs/1089-134686-0001.wav \
  --url localhost:8001 \
  --domain civic_tech \
  --hotword "digital inclusion"
```

Domain config example:

```json
{
  "default": {
    "hotwords_file": "",
    "token_ngram_lm_file": "",
    "token_ngram_lm_weight": 0.0,
    "word_ngram_lm_file": "",
    "word_ngram_lm_weight": 0.0
  },
  "civic_tech": {
    "hotwords_file": "domains/civic_tech/hotwords.txt",
    "token_ngram_lm_file": "domains/civic_tech/token_ngram.json",
    "token_ngram_lm_weight": 0.0,
    "word_ngram_lm_file": "domains/civic_tech/word_ngram.json",
    "word_ngram_lm_weight": 0.0
  }
}
```

The current quick verification keeps both LM weights at `0.0`. On the 10-file
civic-tech slice, domain bias increased targeted term hits, but positive LM
weights slightly worsened aggregate WER, so keep the artifacts packaged and tune
weights per evaluation set before enabling them.

Build with a domain config:

```bash
python scripts/triton_asr/build_triton_beam_repo.py \
  --domain-config-file domain_config.json \
  --overwrite
```

Word n-gram LM artifacts are dependency-free JSON and can be built with:

```bash
python scripts/triton_asr/build_word_ngram_lm.py \
  --text benchmark/outputs/civic_tech_domain_corpus.txt \
  --output models/triton_domain_word_ngram_lm.json \
  --order 3 \
  --weight 0.0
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
  --audio-dir models/hf_direct_test/test_wavs \
  --batch-sizes 1,2,4,8 \
  --url localhost:8001 \
  --output docs/archive/results/triton_asr_benchmark_results.md \
  --json-output benchmark/outputs/triton_beam_benchmark.json
```

## Local Upload Demo

Start this after Triton is ready on gRPC port `8001`:

```bash
.cache/micromamba/bin/micromamba run -p .venv-icefall310 python \
  scripts/triton_asr/local_demo_server.py \
  --host 0.0.0.0 \
  --port 7860 \
  --triton-url localhost:8001
```

Open:

```text
http://localhost:7860
```

The page accepts one WAV file, calls the Triton gRPC backend, and displays:

- transcript
- audio duration
- Triton inference latency
- end-to-end round-trip latency
- realtime factor
- speedup versus realtime

Use `Convert to 16 kHz + Run` for 24 kHz, stereo, or non-16-bit PCM WAV files.
The server converts WAV uploads to mono 16 kHz 16-bit PCM before inference. This
path is implemented in Python and does not require `ffmpeg`.

API smoke test:

```bash
curl -X POST \
  -F "audio=@models/hf_direct_test/test_wavs/1089-134686-0001.wav" \
  http://localhost:7860/api/transcribe
```

## Mentor Handoff

Send:

- this folder/repo link
- this document
- `docs/archive/results/triton_asr_benchmark_results.md`
- one real sample JSON output from `client_beam_triton.py`
- local upload UI command from the "Local Upload Demo" section
- known limitations

Known limitations:

- Model is English LibriSpeech, not Vietnamese.
- Scope is offline Triton inference; WebSocket and streaming are separate work.
- Large audio is handled by offline chunking, not realtime partial decoding.
- Benchmark numbers are valid only after running scripts against real Triton and real audio.
