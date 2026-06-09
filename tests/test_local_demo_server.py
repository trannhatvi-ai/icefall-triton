from pathlib import Path


def test_load_references_indexes_by_audio_filename(tmp_path: Path):
    from scripts.triton_asr.local_demo_server import load_references

    manifest = tmp_path / "manifest_wav.jsonl"
    manifest.write_text(
        '{"audio_path":"wav/example.wav","reference":"hello world"}\n',
        encoding="utf-8",
    )

    assert load_references(manifest) == {"example.wav": "hello world"}


def test_compute_accuracy_returns_wer_cer_and_ser():
    from scripts.triton_asr.local_demo_server import compute_accuracy

    accuracy = compute_accuracy("hello world", "hello there")

    assert accuracy["wer"] == 0.5
    assert accuracy["cer"] is not None
    assert accuracy["sentence_error_rate"] == 1.0


def test_word_diff_marks_substitution_insertion_and_deletion():
    from scripts.triton_asr.local_demo_server import word_diff

    diff = word_diff("THE QUICK BROWN FOX", "THE FAST BROWN FOX NOW")

    assert diff == [
        {"type": "hit", "ref": "THE", "hyp": "THE"},
        {"type": "substitution", "ref": "QUICK", "hyp": "FAST"},
        {"type": "hit", "ref": "BROWN", "hyp": "BROWN"},
        {"type": "hit", "ref": "FOX", "hyp": "FOX"},
        {"type": "insertion", "ref": None, "hyp": "NOW"},
    ]
