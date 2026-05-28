from __future__ import annotations

import argparse
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ONNX_DIR = ROOT / "models" / "hf_direct_test" / "onnx"
DEFAULT_OUTPUT_DIR = ROOT / "models" / "triton_beam_asr_model_repository"


CONFIG_TEMPLATE = """name: "transducer"
backend: "python"
max_batch_size: 0

input [
  {{
    name: "AUDIO"
    data_type: TYPE_FP32
    dims: [ -1 ]
  }},
  {{
    name: "SAMPLE_RATE"
    data_type: TYPE_INT32
    dims: [ 1 ]
  }}
]

output [
  {{
    name: "TRANSCRIPT"
    data_type: TYPE_STRING
    dims: [ 1 ]
  }}
]

parameters [
  {{
    key: "BEAM_SIZE"
    value: {{ string_value: "{beam_size}" }}
  }},
  {{
    key: "NUM_THREADS"
    value: {{ string_value: "{num_threads}" }}
  }}
]

instance_group [
  {{
    kind: KIND_CPU
  }}
]
"""


MODEL_TEMPLATE = '''from __future__ import annotations

import json
import os
import sys

import numpy as np
import triton_python_backend_utils as pb_utils

extra_site = os.environ.get("TRITON_ASR_EXTRA_SITE")
if extra_site and extra_site not in sys.path:
    sys.path.append(extra_site)

from custom_beam_decode import CustomBeamTransducer


class TritonPythonModel:
    def initialize(self, args):
        self.model_config = json.loads(args["model_config"])
        params = self.model_config.get("parameters", {})
        self.beam_size = int(params.get("BEAM_SIZE", {}).get("string_value", "4"))
        self.num_threads = int(params.get("NUM_THREADS", {}).get("string_value", "2"))

        model_dir = os.path.dirname(__file__)
        self.recognizer = CustomBeamTransducer(
            encoder_path=os.path.join(model_dir, "encoder.onnx"),
            decoder_path=os.path.join(model_dir, "decoder.onnx"),
            joiner_path=os.path.join(model_dir, "joiner.onnx"),
            tokens_path=os.path.join(model_dir, "tokens.txt"),
            num_threads=self.num_threads,
        )

    def execute(self, requests):
        responses = []
        for request in requests:
            try:
                audio = pb_utils.get_input_tensor_by_name(request, "AUDIO").as_numpy()
                sample_rate = pb_utils.get_input_tensor_by_name(request, "SAMPLE_RATE").as_numpy()

                audio = np.asarray(audio, dtype=np.float32).reshape(-1)
                sr = int(np.asarray(sample_rate).reshape(-1)[0])
                transcript = self.recognizer.decode_samples(
                    audio,
                    sr,
                    beam_size=self.beam_size,
                )
                out = pb_utils.Tensor(
                    "TRANSCRIPT",
                    np.array([transcript.encode("utf-8")], dtype=object),
                )
                responses.append(pb_utils.InferenceResponse(output_tensors=[out]))
            except Exception as exc:
                responses.append(
                    pb_utils.InferenceResponse(
                        output_tensors=[],
                        error=pb_utils.TritonError(str(exc)),
                    )
                )
        return responses
'''


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a Triton Python backend repo with custom beam search.")
    parser.add_argument("--onnx-dir", type=Path, default=DEFAULT_ONNX_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--beam-size", type=int, default=4)
    parser.add_argument("--num-threads", type=int, default=2)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output_dir.exists() and not args.overwrite:
        raise SystemExit(f"{args.output_dir} already exists. Re-run with --overwrite to replace it.")
    build_repository(
        onnx_dir=args.onnx_dir,
        output_dir=args.output_dir,
        beam_size=args.beam_size,
        num_threads=args.num_threads,
    )
    print(f"Triton Python beam-search model repository generated at {args.output_dir}")


def build_repository(
    onnx_dir: Path,
    output_dir: Path,
    beam_size: int = 4,
    num_threads: int = 2,
) -> None:
    validate_onnx_dir(onnx_dir)

    if output_dir.exists():
        shutil.rmtree(output_dir)

    model_dir = output_dir / "transducer" / "1"
    model_dir.mkdir(parents=True, exist_ok=True)

    config = CONFIG_TEMPLATE.format(beam_size=beam_size, num_threads=num_threads)
    (output_dir / "transducer" / "config.pbtxt").write_text(config, encoding="utf-8")
    (model_dir / "model.py").write_text(MODEL_TEMPLATE, encoding="utf-8")

    shutil.copy2(ROOT / "scripts" / "triton_asr" / "custom_beam_decode.py", model_dir / "custom_beam_decode.py")
    for name in ["encoder.onnx", "decoder.onnx", "joiner.onnx", "tokens.txt"]:
        shutil.copy2(onnx_dir / name, model_dir / name)


def validate_onnx_dir(onnx_dir: Path) -> None:
    missing = [
        name
        for name in ["encoder.onnx", "decoder.onnx", "joiner.onnx", "tokens.txt"]
        if not (onnx_dir / name).is_file() or (onnx_dir / name).stat().st_size == 0
    ]
    if missing:
        raise SystemExit(f"ONNX directory is incomplete: {onnx_dir}. Missing: {', '.join(missing)}")


if __name__ == "__main__":
    main()
