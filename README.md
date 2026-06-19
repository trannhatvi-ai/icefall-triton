# Icefall Sherpa Triton Offline ASR

This repository is scoped to customizing Sherpa's offline Triton model repository:

```text
https://github.com/k2-fsa/sherpa/tree/master/triton/model_repo_offline
```

The main job here is to export or collect Icefall ONNX artifacts, copy Sherpa's
`triton/model_repo_offline` template, render its Triton config templates, and run
offline ASR through Triton.

## Current Scope

| Area | Status |
| --- | --- |
| Source template | Sherpa `triton/model_repo_offline` |
| Model family | Icefall LibriSpeech `pruned_transducer_stateless7` |
| Runtime shape | Sherpa Triton offline pipeline: `feature_extractor`, `encoder`, `decoder`, `joiner`, `scorer`, `transducer` |
| Client path | Official Triton-ASR-Client wrapper |
| Out of scope | Custom Python beam backend, dynamic batching production package, hotword/domain LM experiments |

## Repository Layout

| Path | Purpose |
| --- | --- |
| `scripts/triton_asr/build_model_repo.py` | Clone Sherpa if needed and generate a local `model_repo_offline`-style Triton repo |
| `scripts/triton_asr/client_offline.py` | Run one 16 kHz mono WAV through the Sherpa Triton client |
| `scripts/triton_asr/client_offline_chunked.py` | Split long offline WAVs into chunks and call the same Triton client |
| `scripts/triton_asr/benchmark_wer.py` | Measure WER/CER from a JSONL manifest against real Triton inference |
| `scripts/triton_asr/download_pretrained.py` | Download the Icefall pretrained checkpoint assets |
| `scripts/triton_asr/export_onnx.sh` | Export encoder/decoder/joiner ONNX artifacts |
| `scripts/triton_asr/prepare_librispeech_eval.py` | Build LibriSpeech evaluation manifests |
| `scripts/triton_asr/prepare_peoples_speech_eval.py` | Build People's Speech evaluation manifests |

Generated model directories, caches, audio, ONNX files, and benchmark outputs are
ignored by Git.

## Build Sherpa Model Repository

First prepare ONNX artifacts containing:

```text
encoder.onnx
decoder.onnx
joiner.onnx
bpe.model
tokens.txt
```

Then generate the Triton model repository:

```bash
python scripts/triton_asr/build_model_repo.py \
  --onnx-dir models/icefall_librispeech_pruned_transducer_stateless7/onnx \
  --output-dir models/triton_asr_model_repository \
  --max-batch 512 \
  --overwrite
```

The script clones Sherpa into `.cache/sherpa` when that checkout is missing, then
copies `.cache/sherpa/triton/model_repo_offline` into the output directory.

## Run One WAV

Start Triton separately with the generated repository, then call:

```bash
python scripts/triton_asr/client_offline.py \
  --audio models/hf_direct_test/test_wavs/1089-134686-0001.wav \
  --url localhost:8001 \
  --model-name transducer
```

Input WAV requirements:

- mono
- 16 kHz
- 16-bit PCM

## Measure WER

Use a JSONL manifest with `audio_path` and `reference`:

```bash
python scripts/triton_asr/benchmark_wer.py \
  --manifest benchmark/outputs/eval_manifest.jsonl \
  --url localhost:8001 \
  --model-name transducer \
  --output docs/triton_asr_wer_results.md \
  --json-output benchmark/outputs/triton_asr_wer_results.json
```

## Limits

- Offline file ASR only.
- Current model target is English LibriSpeech.
- This cleanup intentionally removed the previous custom Python beam-search
  backend and production packaging path so the repo matches the Sherpa template
  customization task.
