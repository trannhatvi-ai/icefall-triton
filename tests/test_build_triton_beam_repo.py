from pathlib import Path


def test_build_triton_beam_repo_creates_python_backend_layout(tmp_path):
    from scripts.triton_asr.build_triton_beam_repo import build_repository

    root = Path(__file__).resolve().parents[1]
    output_dir = tmp_path / "repo"

    build_repository(
        onnx_dir=root / "models" / "hf_direct_test" / "onnx",
        output_dir=output_dir,
        beam_size=4,
    )

    model_dir = output_dir / "transducer" / "1"
    assert (output_dir / "transducer" / "config.pbtxt").is_file()
    assert (model_dir / "model.py").is_file()
    assert (model_dir / "custom_beam_decode.py").is_file()
    assert (model_dir / "encoder.onnx").is_file()
    assert (model_dir / "decoder.onnx").is_file()
    assert (model_dir / "joiner.onnx").is_file()
    assert (model_dir / "tokens.txt").is_file()

    config = (output_dir / "transducer" / "config.pbtxt").read_text(encoding="utf-8")
    model_source = (model_dir / "model.py").read_text(encoding="utf-8")
    assert 'backend: "python"' in config
    assert "BEAM_SIZE" in config
    assert "TRITON_ASR_EXTRA_SITE" in model_source
