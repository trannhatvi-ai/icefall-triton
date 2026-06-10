from pathlib import Path


def test_build_triton_beam_repo_creates_python_backend_layout(tmp_path):
    from scripts.triton_asr.build_triton_beam_repo import build_repository

    root = Path(__file__).resolve().parents[1]
    output_dir = tmp_path / "repo"
    hotwords_file = tmp_path / "hotwords.txt"
    hotwords_file.write_text("NVIDIA Triton\nIcefall\n", encoding="utf-8")
    ngram_lm_file = tmp_path / "ngram_lm.json"
    ngram_lm_file.write_text('{"order": 3, "weight": 0.7, "ngram_scores": {}}', encoding="utf-8")
    domain_dir = tmp_path / "domains" / "civic_tech"
    domain_dir.mkdir(parents=True)
    (domain_dir / "hotwords.txt").write_text("digital inclusion\n", encoding="utf-8")
    (domain_dir / "token_ngram.json").write_text('{"order": 3, "weight": 0.1, "ngram_scores": {}}', encoding="utf-8")
    (domain_dir / "word_ngram.json").write_text('{"order": 3, "weight": 0.25, "ngram_scores": {}}', encoding="utf-8")
    domain_config_file = tmp_path / "domain_config.json"
    domain_config_file.write_text(
        """
{
  "default": {},
  "civic_tech": {
    "hotwords_file": "domains/civic_tech/hotwords.txt",
    "token_ngram_lm_file": "domains/civic_tech/token_ngram.json",
    "word_ngram_lm_file": "domains/civic_tech/word_ngram.json"
  }
}
""".strip(),
        encoding="utf-8",
    )

    build_repository(
        onnx_dir=root / "models" / "hf_direct_test" / "onnx",
        output_dir=output_dir,
        beam_size=4,
        hotwords_file=hotwords_file,
        ngram_lm_file=ngram_lm_file,
        ngram_lm_weight=0.7,
        domain_config_file=domain_config_file,
    )

    model_dir = output_dir / "transducer" / "1"
    assert (output_dir / "transducer" / "config.pbtxt").is_file()
    assert (model_dir / "model.py").is_file()
    assert (model_dir / "custom_beam_decode.py").is_file()
    assert (model_dir / "encoder.onnx").is_file()
    assert (model_dir / "decoder.onnx").is_file()
    assert (model_dir / "joiner.onnx").is_file()
    assert (model_dir / "tokens.txt").is_file()
    assert (model_dir / "hotwords.txt").read_text(encoding="utf-8") == "NVIDIA Triton\nIcefall\n"
    assert (model_dir / "ngram_lm.json").read_text(encoding="utf-8") == '{"order": 3, "weight": 0.7, "ngram_scores": {}}'
    assert (model_dir / "domain_config.json").read_text(encoding="utf-8") == domain_config_file.read_text(encoding="utf-8")
    assert (model_dir / "domains" / "civic_tech" / "hotwords.txt").read_text(encoding="utf-8") == "digital inclusion\n"
    assert (model_dir / "domains" / "civic_tech" / "token_ngram.json").is_file()
    assert (model_dir / "domains" / "civic_tech" / "word_ngram.json").is_file()

    config = (output_dir / "transducer" / "config.pbtxt").read_text(encoding="utf-8")
    model_source = (model_dir / "model.py").read_text(encoding="utf-8")
    assert 'backend: "python"' in config
    assert "BEAM_SIZE" in config
    assert "HOTWORDS" in config
    assert "DOMAIN" in config
    assert "SELECTED_DOMAIN" in config
    assert "HOTWORDS_FILE" in config
    assert "NGRAM_LM_FILE" in config
    assert "NGRAM_LM_WEIGHT" in config
    assert "DOMAIN_CONFIG_FILE" in config
    assert "TRITON_ASR_EXTRA_SITE" in model_source
    assert "_decode_hotwords" in model_source
    assert "_decode_domain" in model_source
    assert "select_domain_resources" in model_source
    assert "load_token_ngram_lm" in model_source
