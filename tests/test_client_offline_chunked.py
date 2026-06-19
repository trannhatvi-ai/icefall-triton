import numpy as np


def test_split_samples_keeps_order_and_ranges():
    from scripts.triton_asr.client_offline_chunked import split_samples

    samples = np.arange(10, dtype=np.float32)
    chunks = split_samples(samples, sample_rate=2, chunk_seconds=2.0)

    assert [(c.index, c.start_sample, c.end_sample) for c in chunks] == [
        (0, 0, 4),
        (1, 4, 8),
        (2, 8, 10),
    ]


def test_split_samples_supports_overlap():
    from scripts.triton_asr.client_offline_chunked import split_samples

    samples = np.arange(12, dtype=np.float32)
    chunks = split_samples(samples, sample_rate=2, chunk_seconds=3.0, overlap_seconds=1.0)

    assert [(c.index, c.start_sample, c.end_sample) for c in chunks] == [
        (0, 0, 6),
        (1, 4, 10),
        (2, 8, 12),
    ]


def test_split_samples_silence_aware_moves_boundary_to_quiet_region():
    from scripts.triton_asr.client_offline_chunked import split_samples

    samples = np.ones(40, dtype=np.float32)
    samples[17:23] = 0.0

    chunks = split_samples(
        samples,
        sample_rate=10,
        chunk_seconds=2.0,
        chunk_strategy="silence",
        boundary_search_seconds=0.5,
        silence_threshold=0.05,
    )

    assert chunks[0].end_sample in range(17, 23)
    assert chunks[1].start_sample == chunks[0].end_sample


def test_merge_transcripts_dedupes_overlap_words():
    from scripts.triton_asr.client_offline_chunked import merge_transcripts

    assert merge_transcripts(["HELLO WORLD FROM", "WORLD FROM TRITON"]) == "HELLO WORLD FROM TRITON"


def test_boundary_metrics_report_empty_chunks_and_boundary_shift():
    from scripts.triton_asr.client_offline_chunked import boundary_metrics

    result = {
        "chunk_seconds": 10.0,
        "chunks": [
            {"start_sec": 0.0, "end_sec": 9.8, "transcript": "HELLO"},
            {"start_sec": 9.8, "end_sec": 20.0, "transcript": ""},
        ],
    }

    metrics = boundary_metrics(result)

    assert metrics["empty_chunk_count"] == 1
    assert metrics["max_boundary_shift_sec"] == 0.2
    assert metrics["boundary_risk"] == "review"


def test_load_reference_text_supports_jsonl_manifest(tmp_path):
    from scripts.triton_asr.client_offline_chunked import load_reference_text

    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text('{"reference":"THE LONG REFERENCE"}\n', encoding="utf-8")

    assert load_reference_text(None, manifest) == "THE LONG REFERENCE"


def test_build_markdown_report_contains_chunk_rows():
    from scripts.triton_asr.client_offline_chunked import build_markdown_report

    result = {
        "audio_path": "long.wav",
        "duration_sec": 4.0,
        "chunk_count": 2,
        "total_latency_ms": 1000.0,
        "realtime_factor": 0.25,
        "transcript": "HELLO WORLD",
        "chunks": [
            {
                "index": 0,
                "start_sec": 0.0,
                "end_sec": 2.0,
                "duration_sec": 2.0,
                "latency_ms": 400.0,
                "realtime_factor": 0.2,
                "transcript": "HELLO",
            },
            {
                "index": 1,
                "start_sec": 2.0,
                "end_sec": 4.0,
                "duration_sec": 2.0,
                "latency_ms": 600.0,
                "realtime_factor": 0.3,
                "transcript": "WORLD",
            },
        ],
    }

    report = build_markdown_report(result)

    assert "# Triton Offline Chunked ASR Report" in report
    assert "| Chunks | 2 |" in report
    assert "| 1 | 2.00 | 4.00 | 600.00 | 0.300 | WORLD |" in report


def test_evaluate_chunk_sizes_preserves_requested_order(monkeypatch):
    from scripts.triton_asr import client_offline_chunked as chunked

    calls = []

    def fake_infer_chunked(audio_path, url, model_name, chunk_seconds, overlap_seconds=0.0, **kwargs):
        calls.append(chunk_seconds)
        return {
            "audio_path": str(audio_path),
            "url": url,
            "model_name": model_name,
            "sample_rate": 16000,
            "duration_sec": 20.0,
            "chunk_seconds": chunk_seconds,
            "chunk_strategy": "fixed",
            "chunk_count": int(20 / chunk_seconds),
            "total_latency_ms": chunk_seconds * 100.0,
            "realtime_factor": chunk_seconds / 200.0,
            "transcript": f"CHUNK {chunk_seconds}",
            "chunks": [],
        }

    monkeypatch.setattr(chunked, "infer_chunked", fake_infer_chunked)

    result = chunked.evaluate_chunk_sizes(
        "long.wav",
        url="localhost:8001",
        model_name="transducer",
        chunk_seconds_list=[5.0, 10.0, 30.0],
        reference="CHUNK 10.0",
    )

    assert calls == [5.0, 10.0, 30.0]
    assert [row["chunk_seconds"] for row in result["rows"]] == [5.0, 10.0, 30.0]
    assert result["rows"][1]["wer"] == 0.0


def test_boundary_metrics_review_can_drive_failure():
    from scripts.triton_asr.client_offline_chunked import boundary_metrics

    result = {
        "chunk_seconds": 10.0,
        "chunks": [
            {"start_sec": 0.0, "end_sec": 9.0, "transcript": "HELLO"},
            {"start_sec": 9.0, "end_sec": 20.0, "transcript": ""},
        ],
    }

    assert boundary_metrics(result)["boundary_risk"] == "review"
