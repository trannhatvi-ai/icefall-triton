import numpy as np


def test_split_audio_chunks_keeps_order_and_sample_ranges():
    from scripts.triton_asr.decode_large_audio import split_audio_chunks

    audio = np.arange(10, dtype=np.float32)

    chunks = list(split_audio_chunks(audio, sample_rate=2, chunk_seconds=2.0))

    assert [(c.index, c.start_sample, c.end_sample) for c in chunks] == [
        (0, 0, 4),
        (1, 4, 8),
        (2, 8, 10),
    ]
    assert [c.samples.tolist() for c in chunks] == [
        [0.0, 1.0, 2.0, 3.0],
        [4.0, 5.0, 6.0, 7.0],
        [8.0, 9.0],
    ]


def test_build_markdown_report_contains_summary_and_transcript():
    from scripts.triton_asr.decode_large_audio import build_markdown_report

    result = {
        "audio_path": "sample.wav",
        "duration_sec": 4.0,
        "total_latency_ms": 1000.0,
        "realtime_factor": 0.25,
        "chunk_count": 2,
        "transcript": "HELLO WORLD",
        "chunks": [
            {
                "index": 0,
                "start_sec": 0.0,
                "end_sec": 2.0,
                "latency_ms": 400.0,
                "realtime_factor": 0.2,
                "transcript": "HELLO",
            },
            {
                "index": 1,
                "start_sec": 2.0,
                "end_sec": 4.0,
                "latency_ms": 600.0,
                "realtime_factor": 0.3,
                "transcript": "WORLD",
            },
        ],
    }

    report = build_markdown_report(result)

    assert "# Local Offline ASR Report" in report
    assert "| Chunks | 2 |" in report
    assert "HELLO WORLD" in report
    assert "| 1 | 2.00 | 4.00 | 600.00 | 0.300 | WORLD |" in report
