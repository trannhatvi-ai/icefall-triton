#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MODEL_DIR="${MODEL_DIR:-${ROOT_DIR}/models/icefall_librispeech_pruned_transducer_stateless7}"
ICEFALL_DIR="${ICEFALL_DIR:-${ROOT_DIR}/icefall}"
RECIPE_DIR="${ICEFALL_DIR}/egs/librispeech/ASR/pruned_transducer_stateless7"
EXP_DIR="${MODEL_DIR}/exp"
BPE_MODEL="${MODEL_DIR}/data/lang_bpe_500/bpe.model"
TOKENS_FILE="${MODEL_DIR}/data/lang_bpe_500/tokens.txt"
ONNX_DIR="${MODEL_DIR}/onnx"
SMOKE_DIR="${ROOT_DIR}/benchmark/outputs/triton_asr_smoke"
PRETRAINED_PT="${PRETRAINED_PT:-${EXP_DIR}/pretrained.pt}"
if [[ ! -s "${PRETRAINED_PT}" && -s "${EXP_DIR}/pretrained-epoch-30-avg-9.pt" ]]; then
  PRETRAINED_PT="${EXP_DIR}/pretrained-epoch-30-avg-9.pt"
fi
EPOCH_PT="${EXP_DIR}/epoch-999.pt"

fail() {
  echo "ERROR: $*" >&2
  exit 1
}

require_file() {
  local path="$1"
  [[ -s "${path}" ]] || fail "Required file is missing or empty: ${path}"
}

[[ -d "${ICEFALL_DIR}" ]] || fail "Icefall checkout not found at ${ICEFALL_DIR}."
[[ -d "${RECIPE_DIR}" ]] || fail "Icefall recipe not found: ${RECIPE_DIR}"
require_file "${PRETRAINED_PT}"
require_file "${BPE_MODEL}"
require_file "${TOKENS_FILE}"

mkdir -p "${SMOKE_DIR}" "${ONNX_DIR}"
ln -sf "$(basename "${PRETRAINED_PT}")" "${EPOCH_PT}"

export PYTHONPATH="${ICEFALL_DIR}:${PYTHONPATH:-}"

SMOKE_WAV="$(find "${MODEL_DIR}/test_wavs" -maxdepth 1 -name '*.wav' | sort | head -n 1 || true)"
[[ -n "${SMOKE_WAV}" ]] || fail "No real test WAV found in ${MODEL_DIR}/test_wavs"

echo "Running pre-export smoke decode with real audio: ${SMOKE_WAV}"
pushd "${RECIPE_DIR}" >/dev/null
if [[ -f "./pretrained.py" ]]; then
  set +e
  python3 ./pretrained.py \
    --checkpoint "${PRETRAINED_PT}" \
    --tokens "${TOKENS_FILE}" \
    "${SMOKE_WAV}" >"${SMOKE_DIR}/pre_export_decode.log" 2>&1
  status=$?
  set -e
  if [[ ${status} -ne 0 ]]; then
    cat "${SMOKE_DIR}/pre_export_decode.log" >&2
    fail "Icefall pre-export smoke decode failed."
  fi
  if ! grep -Eiq '[a-z]' "${SMOKE_DIR}/pre_export_decode.log"; then
    cat "${SMOKE_DIR}/pre_export_decode.log" >&2
    fail "Smoke decode completed but did not produce a non-empty English transcript."
  fi
else
  fail "Expected ${RECIPE_DIR}/pretrained.py for pre-export smoke verification."
fi

echo "Exporting ONNX with Icefall recipe export-onnx.py..."
python3 ./export-onnx.py \
  --exp-dir "${EXP_DIR}" \
  --tokens "${TOKENS_FILE}" \
  --epoch 999 \
  --avg 1 \
  --use-averaged-model 0
popd >/dev/null

ENCODER_SRC="${EXP_DIR}/encoder-epoch-999-avg-1.onnx"
DECODER_SRC="${EXP_DIR}/decoder-epoch-999-avg-1.onnx"
JOINER_SRC="${EXP_DIR}/joiner-epoch-999-avg-1.onnx"
require_file "${ENCODER_SRC}"
require_file "${DECODER_SRC}"
require_file "${JOINER_SRC}"

cp "${ENCODER_SRC}" "${ONNX_DIR}/encoder.onnx"
cp "${DECODER_SRC}" "${ONNX_DIR}/decoder.onnx"
cp "${JOINER_SRC}" "${ONNX_DIR}/joiner.onnx"
cp "${BPE_MODEL}" "${ONNX_DIR}/bpe.model"
cp "${TOKENS_FILE}" "${ONNX_DIR}/tokens.txt"

echo "ONNX export completed at ${ONNX_DIR}"
