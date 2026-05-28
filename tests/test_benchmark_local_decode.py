from pathlib import Path


def test_summarize_results_computes_latency_and_rtf():
    from scripts.triton_asr.benchmark_local_decode import summarize_results

    rows = [
        {"audio_path": "a.wav", "duration_sec": 2.0, "latency_ms": 1000.0},
        {"audio_path": "b.wav", "duration_sec": 3.0, "latency_ms": 3000.0},
    ]

    summary = summarize_results(rows)

    assert summary["file_count"] == 2
    assert summary["total_audio_sec"] == 5.0
    assert summary["total_latency_ms"] == 4000.0
    assert summary["average_latency_ms"] == 2000.0
    assert summary["realtime_factor"] == 0.8


def test_discover_audio_files_accepts_file_or_directory(tmp_path: Path):
    from scripts.triton_asr.benchmark_local_decode import discover_audio_files

    wav_a = tmp_path / "a.wav"
    wav_b = tmp_path / "b.wav"
    txt = tmp_path / "note.txt"
    wav_a.write_bytes(b"a")
    wav_b.write_bytes(b"b")
    txt.write_bytes(b"txt")

    assert discover_audio_files(wav_a) == [wav_a]
    assert discover_audio_files(tmp_path) == [wav_a, wav_b]
