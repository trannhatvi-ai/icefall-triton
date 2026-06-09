# Icefall Triton ASR

Offline ASR proof of concept using the Icefall LibriSpeech
`pruned_transducer_stateless7` transducer exported to ONNX and served through a
Triton Python backend. The runtime path uses a custom Python beam search, not
`sherpa-onnx`.

## Read First

| Need | File |
| --- | --- |
| Current status and mentor handoff | `docs/notion_asr_triton_report_v3.md` |
| Documentation index | `docs/README.md` |
| Triton setup and runbook | `docs/triton_asr_serving.md` |
| Backend architecture | `docs/triton_python_beam_backend.md` |
| Batching and GPU analysis | `docs/triton_batching_analysis.md` |
| Model quality summary | `docs/model_quality_comparison.md` |
| Artifact readiness audit | `docs/triton_batching_chunking_audit.md` |

Detailed benchmark snapshots and older report versions are kept under
`docs/archive/`. Machine-readable benchmark outputs are local artifacts under
`benchmark/outputs/` and are ignored by Git.

## Current Status

| Area | Status | Evidence |
| --- | --- | --- |
| Model checkpoint | Done | `models/hf_direct_test/exp/pretrained.pt` |
| ONNX export | Done | `encoder.onnx`, `decoder.onnx`, `joiner.onnx` |
| Custom beam search | Done | `scripts/triton_asr/custom_beam_decode.py` |
| Triton Python backend | Done | `models/triton_beam_asr_model_repository` |
| Live Triton serving | Verified | Health endpoint and model `transducer` READY |
| LibriSpeech quality | Verified | `docs/model_quality_comparison.md` |
| Dynamic batching analysis | Measured | `docs/triton_batching_analysis.md` |
| Long-audio chunking | Measured | `docs/notion_asr_triton_report_v3.md` |
| Local upload UI | Available | `scripts/triton_asr/local_demo_server.py` |
| Streaming/WebSocket | Out of current scope | Offline ASR only |
| Vietnamese ASR model | Out of current scope | Current model is English LibriSpeech |

## Main Flow

```text
WAV 16 kHz mono
  -> client_beam_triton.py
  -> Triton gRPC input AUDIO + SAMPLE_RATE
  -> TritonPythonModel.execute()
  -> kaldifeat fbank
  -> encoder.onnx
  -> custom modified beam search
  -> decoder.onnx + joiner.onnx
  -> tokens.txt
  -> transcript
```

## Key Commands

Export ONNX from WSL:

```bash
cd /mnt/d/AI_thucchien/VSF/icefall-triton
export LD_LIBRARY_PATH=/mnt/d/AI_thucchien/VSF/icefall-triton/.venv-icefall310/lib:$LD_LIBRARY_PATH
bash scripts/triton_asr/export_onnx.sh
```

Build the Triton model repository:

```bash
.cache/micromamba/bin/micromamba run -p .venv-icefall310 python \
  scripts/triton_asr/build_triton_beam_repo.py \
  --onnx-dir models/hf_direct_test/onnx \
  --output-dir models/triton_beam_asr_model_repository \
  --beam-size 4 \
  --num-threads 2 \
  --overwrite
```

Start Triton:

```powershell
bash scripts/triton_asr/run_triton_beam_server.sh
```

Run one inference:

```bash
.cache/micromamba/bin/micromamba run -p .venv-icefall310 python \
  scripts/triton_asr/client_beam_triton.py \
  --audio models/hf_direct_test/test_wavs/1089-134686-0001.wav \
  --url localhost:8001
```

Start the local upload UI:

```bash
.cache/micromamba/bin/micromamba run -p ./.venv-icefall310 python \
  scripts/triton_asr/local_demo_server.py \
  --host 0.0.0.0 \
  --port 7860 \
  --triton-url localhost:8001
```

Open:

```text
http://localhost:7860
```

## Limits

- Offline file ASR only; no streaming/WebSocket path yet.
- English LibriSpeech pretrained model only; not a Vietnamese ASR model.
- Python beam search is CPU-heavy; RTX 3050 CUDA execution was measured but did
  not justify a GPU speedup claim.
- `benchmark/outputs/` is intentionally ignored; rerun scripts to regenerate
  local JSON artifacts.
