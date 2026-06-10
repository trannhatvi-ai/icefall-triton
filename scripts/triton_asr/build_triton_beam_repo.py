from __future__ import annotations

import argparse
import json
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
  }},
  {{
    name: "AUDIO_LENGTH"
    data_type: TYPE_INT32
    dims: [ 1 ]
  }},
  {{
    name: "HOTWORDS"
    data_type: TYPE_STRING
    dims: [ -1 ]
    optional: true
  }},
  {{
    name: "DOMAIN"
    data_type: TYPE_STRING
    dims: [ 1 ]
    optional: true
  }}
]

output [
  {{
    name: "TRANSCRIPT"
    data_type: TYPE_STRING
    dims: [ 1 ]
  }},
  {{
    name: "SELECTED_DOMAIN"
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
  }},
  {{
    key: "HOTWORDS_FILE"
    value: {{ string_value: "{hotwords_file}" }}
  }},
  {{
    key: "HOTWORD_SCORE"
    value: {{ string_value: "{hotword_score}" }}
  }},
  {{
    key: "HOTWORD_COMPLETE_SCORE"
    value: {{ string_value: "{hotword_complete_score}" }}
  }},
  {{
    key: "NGRAM_LM_FILE"
    value: {{ string_value: "{ngram_lm_file}" }}
  }},
  {{
    key: "NGRAM_LM_WEIGHT"
    value: {{ string_value: "{ngram_lm_weight}" }}
  }},
  {{
    key: "DOMAIN_CONFIG_FILE"
    value: {{ string_value: "{domain_config_file}" }}
  }}
]

instance_group [
  {{
    kind: KIND_CPU
  }}
]
"""


DYNAMIC_CONFIG_TEMPLATE = """name: "transducer_dynamic"
backend: "python"
max_batch_size: 16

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
  }},
  {{
    name: "AUDIO_LENGTH"
    data_type: TYPE_INT32
    dims: [ 1 ]
  }},
  {{
    name: "HOTWORDS"
    data_type: TYPE_STRING
    dims: [ -1 ]
    optional: true
  }},
  {{
    name: "DOMAIN"
    data_type: TYPE_STRING
    dims: [ 1 ]
    optional: true
  }}
]

output [
  {{
    name: "TRANSCRIPT"
    data_type: TYPE_STRING
    dims: [ 1 ]
  }},
  {{
    name: "SELECTED_DOMAIN"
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
  }},
  {{
    key: "HOTWORDS_FILE"
    value: {{ string_value: "{hotwords_file}" }}
  }},
  {{
    key: "HOTWORD_SCORE"
    value: {{ string_value: "{hotword_score}" }}
  }},
  {{
    key: "HOTWORD_COMPLETE_SCORE"
    value: {{ string_value: "{hotword_complete_score}" }}
  }},
  {{
    key: "NGRAM_LM_FILE"
    value: {{ string_value: "{ngram_lm_file}" }}
  }},
  {{
    key: "NGRAM_LM_WEIGHT"
    value: {{ string_value: "{ngram_lm_weight}" }}
  }},
  {{
    key: "DOMAIN_CONFIG_FILE"
    value: {{ string_value: "{domain_config_file}" }}
  }}
]

dynamic_batching {{
  preferred_batch_size: [ 2, 4, 8, 16 ]
  max_queue_delay_microseconds: 100000
}}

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

from custom_beam_decode import (
    CustomBeamTransducer,
    load_domain_resources,
    load_hotwords,
    load_token_ngram_lm,
    select_domain_resources,
)


class TritonPythonModel:
    def initialize(self, args):
        self.model_config = json.loads(args["model_config"])
        params = self.model_config.get("parameters", {})
        self.beam_size = int(os.environ.get("TRITON_ASR_BEAM_SIZE", params.get("BEAM_SIZE", {}).get("string_value", "4")))
        self.num_threads = int(params.get("NUM_THREADS", {}).get("string_value", "2"))
        self.hotword_score = float(os.environ.get("TRITON_ASR_HOTWORD_SCORE", params.get("HOTWORD_SCORE", {}).get("string_value", "2.0")))
        self.hotword_complete_score = float(os.environ.get("TRITON_ASR_HOTWORD_COMPLETE_SCORE", params.get("HOTWORD_COMPLETE_SCORE", {}).get("string_value", "4.0")))
        self.ngram_lm_weight = float(os.environ.get("TRITON_ASR_NGRAM_LM_WEIGHT", params.get("NGRAM_LM_WEIGHT", {}).get("string_value", "0.0")))
        self.model_dir = os.path.dirname(__file__)

        configured_hotwords = os.environ.get("TRITON_ASR_HOTWORDS_FILE", params.get("HOTWORDS_FILE", {}).get("string_value", ""))
        hotwords_file = configured_hotwords or os.path.join(self.model_dir, "hotwords.txt")
        static_hotwords = load_hotwords(hotwords_file)
        configured_ngram_lm = os.environ.get("TRITON_ASR_NGRAM_LM_FILE", params.get("NGRAM_LM_FILE", {}).get("string_value", ""))
        ngram_lm_file = configured_ngram_lm or os.path.join(self.model_dir, "ngram_lm.json")
        ngram_lm = load_token_ngram_lm(ngram_lm_file, weight=self.ngram_lm_weight)
        configured_domain_config = os.environ.get("TRITON_ASR_DOMAIN_CONFIG_FILE", params.get("DOMAIN_CONFIG_FILE", {}).get("string_value", ""))
        domain_config_file = configured_domain_config or os.path.join(self.model_dir, "domain_config.json")
        self.domains = self._load_domains(domain_config_file)
        self.recognizer = CustomBeamTransducer(
            encoder_path=os.path.join(self.model_dir, "encoder.onnx"),
            decoder_path=os.path.join(self.model_dir, "decoder.onnx"),
            joiner_path=os.path.join(self.model_dir, "joiner.onnx"),
            tokens_path=os.path.join(self.model_dir, "tokens.txt"),
            num_threads=self.num_threads,
            static_hotwords=static_hotwords,
            hotword_score=self.hotword_score,
            hotword_complete_score=self.hotword_complete_score,
            ngram_lm=ngram_lm,
        )

    def execute(self, requests):
        responses = []
        for request in requests:
            try:
                audio = pb_utils.get_input_tensor_by_name(request, "AUDIO").as_numpy()
                sample_rate = pb_utils.get_input_tensor_by_name(request, "SAMPLE_RATE").as_numpy()
                audio_length_tensor = pb_utils.get_input_tensor_by_name(request, "AUDIO_LENGTH")
                audio_length = audio_length_tensor.as_numpy() if audio_length_tensor is not None else None
                hotwords_tensor = pb_utils.get_input_tensor_by_name(request, "HOTWORDS")
                request_hotwords = self._decode_hotwords(hotwords_tensor.as_numpy()) if hotwords_tensor is not None else None
                domain_tensor = pb_utils.get_input_tensor_by_name(request, "DOMAIN")
                requested_domain = self._decode_domain(domain_tensor.as_numpy()) if domain_tensor is not None else ""
                selected_domain, domain_settings = select_domain_resources(requested_domain, self.domains)
                merged_hotwords = list(domain_settings.hotwords)
                merged_hotwords.extend(request_hotwords or [])

                audio_items = self._split_audio_batch(audio, audio_length)
                sample_rates = self._split_sample_rates(sample_rate, len(audio_items))
                transcripts = [
                    self.recognizer.decode_samples_with_metadata(
                        audio_item,
                        sample_rates[index],
                        beam_size=self.beam_size,
                        hotwords=merged_hotwords,
                        ngram_lm=self._optional_token_lm(domain_settings.token_ngram_lm),
                        word_ngram_lm=self._optional_word_lm(domain_settings.word_ngram_lm),
                    ).transcript
                    for index, audio_item in enumerate(audio_items)
                ]
                out = pb_utils.Tensor(
                    "TRANSCRIPT",
                    self._format_transcript_output(transcripts, audio),
                )
                selected_domain_out = pb_utils.Tensor(
                    "SELECTED_DOMAIN",
                    self._format_domain_output(selected_domain, audio),
                )
                responses.append(pb_utils.InferenceResponse(output_tensors=[out, selected_domain_out]))
            except Exception as exc:
                responses.append(
                    pb_utils.InferenceResponse(
                        output_tensors=[],
                        error=pb_utils.TritonError(str(exc)),
                    )
                )
        return responses

    @staticmethod
    def _split_audio_batch(audio, audio_length=None):
        audio = np.asarray(audio, dtype=np.float32)
        lengths = TritonPythonModel._split_audio_lengths(audio_length, audio.shape[0] if audio.ndim > 1 else 1)
        if audio.ndim <= 1:
            flat = audio.reshape(-1)
            return [flat[: min(lengths[0], flat.shape[0])]]
        items = []
        for index in range(audio.shape[0]):
            flat = audio[index].reshape(-1)
            items.append(flat[: min(lengths[index], flat.shape[0])])
        return items

    @staticmethod
    def _split_audio_lengths(audio_length, batch_size):
        if audio_length is None:
            return [2**31 - 1] * batch_size
        values = np.asarray(audio_length).reshape(-1)
        if values.size == 0:
            return [2**31 - 1] * batch_size
        if values.size == 1:
            return [int(values[0])] * batch_size
        if values.size < batch_size:
            raise ValueError(f"AUDIO_LENGTH has {values.size} values for batch_size={batch_size}")
        return [int(value) for value in values[:batch_size]]

    @staticmethod
    def _split_sample_rates(sample_rate, batch_size):
        values = np.asarray(sample_rate).reshape(-1)
        if values.size == 0:
            raise ValueError("SAMPLE_RATE is empty")
        if values.size == 1:
            return [int(values[0])] * batch_size
        if values.size < batch_size:
            raise ValueError(f"SAMPLE_RATE has {values.size} values for batch_size={batch_size}")
        return [int(value) for value in values[:batch_size]]

    @staticmethod
    def _format_transcript_output(transcripts, original_audio):
        encoded = [text.encode("utf-8") for text in transcripts]
        if np.asarray(original_audio).ndim <= 1:
            return np.array(encoded, dtype=object)
        return np.array([[value] for value in encoded], dtype=object)

    @staticmethod
    def _format_domain_output(domain, original_audio):
        encoded = domain.encode("utf-8")
        if np.asarray(original_audio).ndim <= 1:
            return np.array([encoded], dtype=object)
        batch_size = np.asarray(original_audio).shape[0]
        return np.array([[encoded] for _ in range(batch_size)], dtype=object)

    @staticmethod
    def _decode_hotwords(value):
        hotwords = []
        for item in np.asarray(value).reshape(-1):
            if isinstance(item, bytes):
                text = item.decode("utf-8")
            else:
                text = str(item)
            text = text.strip()
            if text:
                hotwords.append(text)
        return hotwords or None

    @staticmethod
    def _decode_domain(value):
        values = np.asarray(value).reshape(-1)
        if values.size == 0:
            return ""
        item = values[0]
        if isinstance(item, bytes):
            return item.decode("utf-8").strip()
        return str(item).strip()

    def _load_domains(self, path):
        return load_domain_resources(path, base_dir=self.model_dir)

    @staticmethod
    def _optional_token_lm(lm):
        if not lm.ngram_scores:
            return None
        return lm

    @staticmethod
    def _optional_word_lm(lm):
        if not lm.ngram_scores:
            return None
        return lm
'''


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a Triton Python backend repo with custom beam search.")
    parser.add_argument("--onnx-dir", type=Path, default=DEFAULT_ONNX_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--beam-size", type=int, default=4)
    parser.add_argument("--num-threads", type=int, default=2)
    parser.add_argument("--hotwords-file", type=Path, help="Static hotword list copied into each Triton model directory.")
    parser.add_argument("--hotword-score", type=float, default=2.0)
    parser.add_argument("--hotword-complete-score", type=float, default=4.0)
    parser.add_argument("--ngram-lm-file", type=Path, help="Token n-gram LM JSON copied into each Triton model directory.")
    parser.add_argument("--ngram-lm-weight", type=float, default=0.0)
    parser.add_argument("--domain-config-file", type=Path, help="Domain routing config JSON copied into each Triton model directory.")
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
        hotwords_file=args.hotwords_file,
        hotword_score=args.hotword_score,
        hotword_complete_score=args.hotword_complete_score,
        ngram_lm_file=args.ngram_lm_file,
        ngram_lm_weight=args.ngram_lm_weight,
        domain_config_file=args.domain_config_file,
    )
    print(f"Triton Python beam-search model repository generated at {args.output_dir}")


def build_repository(
    onnx_dir: Path,
    output_dir: Path,
    beam_size: int = 4,
    num_threads: int = 2,
    hotwords_file: Path | None = None,
    hotword_score: float = 2.0,
    hotword_complete_score: float = 4.0,
    ngram_lm_file: Path | None = None,
    ngram_lm_weight: float = 0.0,
    domain_config_file: Path | None = None,
) -> None:
    validate_onnx_dir(onnx_dir)

    if output_dir.exists():
        shutil.rmtree(output_dir)

    write_model(
        output_dir=output_dir,
        model_name="transducer",
        config=CONFIG_TEMPLATE.format(
            beam_size=beam_size,
            num_threads=num_threads,
            hotwords_file="",
            hotword_score=hotword_score,
            hotword_complete_score=hotword_complete_score,
            ngram_lm_file="",
            ngram_lm_weight=ngram_lm_weight,
            domain_config_file="",
        ),
        onnx_dir=onnx_dir,
        hotwords_file=hotwords_file,
        ngram_lm_file=ngram_lm_file,
        domain_config_file=domain_config_file,
    )
    write_model(
        output_dir=output_dir,
        model_name="transducer_dynamic",
        config=DYNAMIC_CONFIG_TEMPLATE.format(
            beam_size=beam_size,
            num_threads=num_threads,
            hotwords_file="",
            hotword_score=hotword_score,
            hotword_complete_score=hotword_complete_score,
            ngram_lm_file="",
            ngram_lm_weight=ngram_lm_weight,
            domain_config_file="",
        ),
        onnx_dir=onnx_dir,
        hotwords_file=hotwords_file,
        ngram_lm_file=ngram_lm_file,
        domain_config_file=domain_config_file,
    )


def write_model(
    output_dir: Path,
    model_name: str,
    config: str,
    onnx_dir: Path,
    hotwords_file: Path | None = None,
    ngram_lm_file: Path | None = None,
    domain_config_file: Path | None = None,
) -> None:
    model_dir = output_dir / model_name / "1"
    model_dir.mkdir(parents=True, exist_ok=True)

    (output_dir / model_name / "config.pbtxt").write_text(config, encoding="utf-8")
    (model_dir / "model.py").write_text(MODEL_TEMPLATE, encoding="utf-8")
    shutil.copy2(ROOT / "scripts" / "triton_asr" / "custom_beam_decode.py", model_dir / "custom_beam_decode.py")
    if hotwords_file is not None:
        shutil.copy2(hotwords_file, model_dir / "hotwords.txt")
    if ngram_lm_file is not None:
        shutil.copy2(ngram_lm_file, model_dir / "ngram_lm.json")
    if domain_config_file is not None:
        shutil.copy2(domain_config_file, model_dir / "domain_config.json")
        copy_domain_resources(domain_config_file, model_dir)
    for name in ["encoder.onnx", "decoder.onnx", "joiner.onnx", "tokens.txt"]:
        shutil.copy2(onnx_dir / name, model_dir / name)


def copy_domain_resources(domain_config_file: Path, model_dir: Path) -> None:
    payload = json.loads(domain_config_file.read_text(encoding="utf-8"))
    config_root = domain_config_file.parent
    for config in payload.values():
        for key in ("hotwords_file", "token_ngram_lm_file", "word_ngram_lm_file"):
            value = str(config.get(key, "")).strip()
            if not value:
                continue
            source = Path(value)
            if source.is_absolute():
                raise ValueError(f"{key} must be relative for Triton packaging: {value}")
            source = config_root / source
            if not source.is_file():
                raise FileNotFoundError(f"Domain resource not found for {key}: {source}")
            target = model_dir / value
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)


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
