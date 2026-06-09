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


def test_prepare_peoples_speech_safe_name_keeps_local_filename_safe():
    from scripts.triton_asr.prepare_peoples_speech_eval import safe_name

    assert safe_name("folder/name with spaces.flac") == "folder_name_with_spaces.flac"


def test_dynamic_batching_selects_same_audio_shape(tmp_path: Path):
    from scripts.triton_asr.benchmark_batching import select_audio_files

    files = [tmp_path / "a.wav", tmp_path / "b.wav"]

    assert select_audio_files(files, 4, "dynamic") == [files[0], files[0], files[0], files[0]]
    assert select_audio_files(files, 4, "concurrent") == [files[0], files[1], files[0], files[1]]


def test_latency_first_policy_keeps_short_files_away_from_long_files(tmp_path: Path):
    from scripts.triton_asr.benchmark_batching import build_workload, parse_duration_buckets

    short_a = tmp_path / "short_a.wav"
    short_b = tmp_path / "short_b.wav"
    long = tmp_path / "long.wav"
    files = [short_a, short_b, long]
    durations = {short_a: 2.0, short_b: 2.4, long: 30.0}

    workload = build_workload(
        files,
        batch_size=2,
        mode="dynamic",
        policy="latency_first",
        buckets=parse_duration_buckets("0-5,5-15,15-60"),
        mixed_short_long=True,
        duration_lookup=durations,
    )

    assert workload.duration_bucket == "0-5"
    assert workload.files == [short_a, short_b]
    assert workload.shape_compatible is False


def test_throughput_first_policy_can_mix_short_and_long_files(tmp_path: Path):
    from scripts.triton_asr.benchmark_batching import build_workload, parse_duration_buckets

    short = tmp_path / "short.wav"
    mid = tmp_path / "mid.wav"
    long = tmp_path / "long.wav"
    files = [short, mid, long]
    durations = {short: 2.0, mid: 9.0, long: 30.0}

    workload = build_workload(
        files,
        batch_size=3,
        mode="dynamic",
        policy="throughput_first",
        buckets=parse_duration_buckets("0-5,5-15,15-60"),
        mixed_short_long=True,
        duration_lookup=durations,
    )

    assert workload.duration_bucket == "mixed"
    assert workload.queue_delay_us == 100000
    assert workload.files == [short, mid, long]
    assert workload.shape_compatible is False


def test_all_buckets_policy_processes_short_and_long_buckets(tmp_path: Path):
    from scripts.triton_asr.benchmark_batching import build_workload_plan, combine_workloads, parse_duration_buckets

    short_a = tmp_path / "short_a.wav"
    short_b = tmp_path / "short_b.wav"
    long = tmp_path / "long.wav"
    files = [short_a, short_b, long]
    durations = {short_a: 2.0, short_b: 2.4, long: 30.0}

    workloads = build_workload_plan(
        files,
        batch_size=4,
        mode="dynamic",
        policy="all_buckets",
        buckets=parse_duration_buckets("0-5,5-15,15-60"),
        mixed_short_long=True,
        duration_lookup=durations,
    )
    combined = combine_workloads(workloads)

    assert [workload.duration_bucket for workload in workloads] == ["0-5", "15-60"]
    assert workloads[0].files == [short_a, short_b]
    assert workloads[1].files == [long]
    assert combined.duration_bucket == "0-5 + 15-60"
    assert combined.policy == "all_buckets"


def test_apply_sla_marks_recommended_rows():
    from scripts.triton_asr.benchmark_batching import apply_sla

    rows = [
        {
            "policy": "throughput_first",
            "short_file_p95_ms": 2200.0,
            "long_file_latency_ms": 1800.0,
            "rtf": 0.15,
            "throughput_audio_sec_per_sec": 7.0,
        },
        {
            "policy": "all_buckets",
            "short_file_p95_ms": 700.0,
            "long_file_latency_ms": 2300.0,
            "rtf": 0.18,
            "throughput_audio_sec_per_sec": 5.6,
        },
    ]

    analyzed = apply_sla(rows, short_p95_sla_ms=1000.0, long_latency_sla_ms=3000.0, rtf_target=1.0)

    assert analyzed[0]["meets_short_p95_sla"] is False
    assert analyzed[0]["recommended"] is False
    assert analyzed[1]["meets_short_p95_sla"] is True
    assert analyzed[1]["meets_long_latency_sla"] is True
    assert analyzed[1]["recommended"] is True
    assert "meets SLA" in analyzed[1]["sla_observation"]
