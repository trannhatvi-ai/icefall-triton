from pathlib import Path


def test_word_error_counts_handles_substitution_insertion_and_deletion():
    from scripts.triton_asr.benchmark_wer import word_error_counts

    counts = word_error_counts("THE QUICK BROWN FOX", "THE FAST BROWN FOX NOW")

    assert counts["substitutions"] == 1
    assert counts["insertions"] == 1
    assert counts["deletions"] == 0
    assert counts["hits"] == 3
    assert counts["reference_words"] == 4
    assert counts["hypothesis_words"] == 5


def test_char_error_counts_uses_normalized_non_space_characters():
    from scripts.triton_asr.benchmark_wer import char_error_counts

    counts = char_error_counts("AB CD", "AB XD")

    assert counts["char_substitutions"] == 1
    assert counts["char_insertions"] == 0
    assert counts["char_deletions"] == 0
    assert counts["reference_chars"] == 4


def test_derived_word_metrics_include_wil_mer_and_exact_match():
    from scripts.triton_asr.benchmark_wer import derived_word_metrics

    metrics = derived_word_metrics(
        {
            "hits": 3,
            "substitutions": 1,
            "insertions": 1,
            "deletions": 0,
            "reference_words": 4,
            "hypothesis_words": 5,
        },
        exact_match=False,
    )

    assert metrics["word_errors"] == 2
    assert metrics["wer"] == 0.5
    assert metrics["word_accuracy"] == 0.75
    assert metrics["mer"] == 0.4
    assert metrics["wip"] == 0.45
    assert metrics["wil"] == 0.55
    assert metrics["exact_match"] is False


def test_normalize_text_matches_librispeech_style():
    from scripts.triton_asr.benchmark_wer import normalize_text

    assert normalize_text("After, early nightfall!") == "AFTER EARLY NIGHTFALL"


def test_load_manifest_supports_jsonl_paths(tmp_path: Path):
    from scripts.triton_asr.benchmark_wer import load_manifest

    wav = tmp_path / "sample.wav"
    wav.write_bytes(b"not a real wav")
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(
        '{"audio_path":"sample.wav","reference":"THE REFERENCE TEXT"}\n',
        encoding="utf-8",
    )

    rows = load_manifest(manifest)

    assert rows == [{"audio_path": wav, "reference": "THE REFERENCE TEXT"}]


def test_load_manifest_supports_repo_relative_paths(tmp_path: Path):
    import scripts.triton_asr.benchmark_wer as benchmark_wer

    wav = tmp_path / "benchmark" / "outputs" / "sample.wav"
    wav.parent.mkdir(parents=True)
    wav.write_bytes(b"not a real wav")
    manifest = tmp_path / "benchmark" / "outputs" / "manifest.jsonl"
    manifest.write_text(
        '{"audio_path":"benchmark/outputs/sample.wav","reference":"THE REFERENCE TEXT"}\n',
        encoding="utf-8",
    )

    original_root = benchmark_wer.ROOT
    benchmark_wer.ROOT = tmp_path
    try:
        rows = benchmark_wer.load_manifest(manifest)
    finally:
        benchmark_wer.ROOT = original_root

    assert rows == [{"audio_path": wav, "reference": "THE REFERENCE TEXT"}]


def test_evaluate_manifest_uses_official_sherpa_client(tmp_path: Path, monkeypatch):
    import scripts.triton_asr.benchmark_wer as benchmark_wer

    wav_path = tmp_path / "sample.wav"
    wav_path.write_bytes(b"not a real wav")
    calls = []

    def fake_read_wav_info(audio_path):
        calls.append(("read_wav_info", audio_path))
        return type("WavInfo", (), {"duration_sec": 1.0})()

    def fake_run_official_client(client_script, audio_path, url, model_name, keep_stdout):
        calls.append(("run_official_client", client_script, audio_path, url, model_name, keep_stdout))
        return "HELLO WORLD"

    monkeypatch.setattr("scripts.triton_asr.client_offline.read_wav_info", fake_read_wav_info)
    monkeypatch.setattr("scripts.triton_asr.client_offline.run_official_client", fake_run_official_client)

    result = benchmark_wer.evaluate_manifest(
        [{"audio_path": wav_path, "reference": "hello world"}],
        url="localhost:8001",
        model_name="transducer",
        client_script=Path("client.py"),
        keep_client_stdout=True,
    )

    assert result["summary"]["wer"] == 0.0
    assert calls == [
        ("read_wav_info", wav_path),
        (
            "run_official_client",
            Path("client.py"),
            wav_path,
            "localhost:8001",
            "transducer",
            True,
        ),
    ]


def test_prepare_peoples_speech_safe_name_keeps_local_filename_safe():
    from scripts.triton_asr.prepare_peoples_speech_eval import safe_name

    assert safe_name("folder/name with spaces.flac") == "folder_name_with_spaces.flac"
