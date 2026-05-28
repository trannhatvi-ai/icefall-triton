from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ONNX_DIR = ROOT / "models/icefall_librispeech_pruned_transducer_stateless7/onnx"
DEFAULT_OUTPUT_DIR = ROOT / "models/triton_asr_model_repository"
DEFAULT_SHERPA_DIR = ROOT / ".cache/sherpa"
SHERPA_REPO = "https://github.com/k2-fsa/sherpa.git"

REPLACEMENTS = {
    "VOCAB_SIZE": "500",
    "DECODER_CONTEXT_SIZE": "2",
    "DECODER_DIM": "512",
    "ENCODER_LAYERS": "12",
    "ENCODER_DIM": "512",
    "CNN_MODULE_KERNEL": "31",
    "MAX_BATCH": "512",
    "FEATURE_EXTRACTOR_INSTANCE_NUM": "2",
    "ENCODER_INSTANCE_NUM": "2",
    "JOINER_INSTANCE_NUM": "1",
    "DECODER_INSTANCE_NUM": "1",
    "SCORER_INSTANCE_NUM": "2",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a Sherpa Triton offline ASR model repository.")
    parser.add_argument("--onnx-dir", type=Path, default=DEFAULT_ONNX_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--sherpa-dir", type=Path, default=DEFAULT_SHERPA_DIR)
    parser.add_argument("--max-batch", default="512")
    parser.add_argument("--triton-mount-path", default="/models")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    replacements = dict(REPLACEMENTS)
    replacements["MAX_BATCH"] = str(args.max_batch)

    ensure_sherpa(args.sherpa_dir)
    validate_onnx_dir(args.onnx_dir)

    template_repo = args.sherpa_dir / "triton/model_repo_offline"
    if not template_repo.is_dir():
        raise SystemExit(f"Sherpa offline Triton template not found: {template_repo}")

    if args.output_dir.exists():
        if not args.overwrite:
            raise SystemExit(f"{args.output_dir} already exists. Re-run with --overwrite to replace it.")
        shutil.rmtree(args.output_dir)
    shutil.copytree(template_repo, args.output_dir)

    copy_model_files(args.onnx_dir, args.output_dir)
    render_config_templates(args.output_dir, replacements, args.triton_mount_path)

    print(f"Triton model repository generated at {args.output_dir}")


def ensure_sherpa(sherpa_dir: Path) -> None:
    if (sherpa_dir / ".git").is_dir():
        return
    sherpa_dir.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "clone", "--depth", "1", SHERPA_REPO, str(sherpa_dir)], check=True)


def validate_onnx_dir(onnx_dir: Path) -> None:
    required = ["encoder.onnx", "decoder.onnx", "joiner.onnx", "bpe.model"]
    missing = [name for name in required if not (onnx_dir / name).is_file() or (onnx_dir / name).stat().st_size == 0]
    if missing:
        raise SystemExit(f"ONNX export is incomplete in {onnx_dir}. Missing: {', '.join(missing)}")


def copy_model_files(onnx_dir: Path, model_repo: Path) -> None:
    targets = {
        "encoder.onnx": model_repo / "encoder/1/encoder.onnx",
        "decoder.onnx": model_repo / "decoder/1/decoder.onnx",
        "joiner.onnx": model_repo / "joiner/1/joiner.onnx",
    }
    for source_name, target in targets.items():
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(onnx_dir / source_name, target)

    scorer_dir = model_repo / "scorer"
    scorer_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(onnx_dir / "bpe.model", scorer_dir / "bpe.model")
    if (onnx_dir / "tokens.txt").is_file():
        shutil.copy2(onnx_dir / "tokens.txt", scorer_dir / "tokens.txt")


def render_config_templates(model_repo: Path, replacements: dict[str, str], triton_mount_path: str) -> None:
    replacements = dict(replacements)
    replacements["TOKENIZER_FILE"] = f"{triton_mount_path.rstrip('/')}/scorer/bpe.model"
    replacements.setdefault("ENCODER_LEFT_CONTEXT", "0")
    replacements.setdefault("ENCODER_RIGHT_CONTEXT", "0")

    for config_template in model_repo.glob("*/config.pbtxt.template"):
        text = config_template.read_text(encoding="utf-8")
        for key, value in replacements.items():
            text = text.replace(key, value)
        config_template.with_name("config.pbtxt").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
