#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MODEL_REPO="${MODEL_REPO:-$ROOT_DIR/models/triton_beam_asr_model_repository}"
PY_ENV="${PY_ENV:-$ROOT_DIR/.venv-icefall310}"
IMAGE="${TRITON_IMAGE:-nvcr.io/nvidia/tritonserver:24.07-py3}"
CONTAINER_NAME="${CONTAINER_NAME:-icefall-triton-beam}"

if [[ ! -f "$MODEL_REPO/transducer/config.pbtxt" ]]; then
  echo "Missing Triton model repo: $MODEL_REPO/transducer/config.pbtxt" >&2
  echo "Run scripts/triton_asr/build_triton_beam_repo.py first." >&2
  exit 1
fi

if [[ ! -d "$PY_ENV/lib/python3.10/site-packages" ]]; then
  echo "Missing Python 3.10 environment: $PY_ENV" >&2
  echo "Expected packages: numpy, onnxruntime, kaldifeat, torch." >&2
  exit 1
fi

exec docker run --rm \
  --name "$CONTAINER_NAME" \
  -p 8000:8000 \
  -p 8001:8001 \
  -p 8002:8002 \
  -v "$MODEL_REPO:/models:ro" \
  -v "$PY_ENV:/python-env:ro" \
  -e TRITON_ASR_EXTRA_SITE=/python-env/lib/python3.10/site-packages \
  -e LD_PRELOAD=/python-env/lib/libstdc++.so.6 \
  -e LD_LIBRARY_PATH=/python-env/lib/python3.10/site-packages/torch/lib \
  "$IMAGE" \
  tritonserver --model-repository=/models
