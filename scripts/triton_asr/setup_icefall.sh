#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ICEFALL_DIR="${ROOT_DIR}/icefall"
CACHE_DIR="${ROOT_DIR}/.cache"
SHERPA_DIR="${CACHE_DIR}/sherpa"
TRITON_CLIENT_DIR="${CACHE_DIR}/Triton-ASR-Client"

require_cmd() {
  local name="$1"
  if ! command -v "${name}" >/dev/null 2>&1; then
    echo "ERROR: '${name}' is required but was not found on PATH." >&2
    exit 1
  fi
}

echo "Checking Linux Docker GPU ASR serving prerequisites..."
require_cmd python3
require_cmd git
require_cmd docker
require_cmd nvidia-smi

if ! docker info >/dev/null 2>&1; then
  echo "ERROR: Docker is installed but the daemon is not reachable." >&2
  exit 1
fi

if ! nvidia-smi >/dev/null 2>&1; then
  echo "ERROR: nvidia-smi is installed but no NVIDIA GPU is available to this shell." >&2
  exit 1
fi

if [[ ! -d "${ICEFALL_DIR}/.git" ]]; then
  echo "ERROR: Expected existing Icefall clone at ${ICEFALL_DIR}." >&2
  echo "This script does not modify the Icefall clone; clone it first if missing." >&2
  exit 1
fi

mkdir -p "${CACHE_DIR}"

clone_or_keep() {
  local url="$1"
  local dir="$2"
  local name="$3"
  if [[ -d "${dir}/.git" ]]; then
    echo "${name} already exists at ${dir}; leaving it unchanged."
  else
    echo "Cloning ${name} into ${dir}..."
    git clone --depth 1 "${url}" "${dir}"
  fi
}

clone_or_keep "https://github.com/k2-fsa/sherpa.git" "${SHERPA_DIR}" "Sherpa"
clone_or_keep "https://github.com/yuekaizhang/Triton-ASR-Client.git" "${TRITON_CLIENT_DIR}" "Triton-ASR-Client"

cat <<EOF

Setup check completed.

Important next steps:
  1. Install Icefall dependencies following the official Icefall docs for your CUDA/PyTorch stack.
  2. Install Triton client dependencies in the Python env used for client scripts:
       python3 -m pip install -r requirements.txt
  3. Continue with:
       python3 scripts/triton_asr/download_pretrained.py
       bash scripts/triton_asr/export_onnx.sh

Local paths:
  Icefall:           ${ICEFALL_DIR}
  Sherpa:            ${SHERPA_DIR}
  Triton-ASR-Client: ${TRITON_CLIENT_DIR}
EOF
