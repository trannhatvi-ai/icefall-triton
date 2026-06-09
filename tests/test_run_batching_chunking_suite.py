def test_build_suite_commands_includes_240s_when_requested(tmp_path):
    from argparse import Namespace

    from scripts.triton_asr.run_batching_chunking_suite import build_suite_commands

    args = Namespace(
        url_grpc="localhost:8001",
        dynamic_model="transducer_dynamic",
        chunk_model="transducer",
        mixed_audio_dir=tmp_path,
        short_p95_sla_ms=1000.0,
        long_latency_sla_ms=3000.0,
        rtf_target=1.0,
        run_240s=True,
    )

    commands = build_suite_commands(args)
    names = [command.name for command in commands]

    assert "all_buckets_dynamic_batching" in names
    assert "chunk_70s_fixed" in names
    assert "chunk_70s_silence" in names
    assert "chunk_240s_fixed" in names
    assert "chunk_240s_silence" in names
    assert any("--reference-file" in command.command for command in commands)


def test_main_dry_run_skips_health_check(monkeypatch, tmp_path, capsys):
    from scripts.triton_asr import run_batching_chunking_suite as suite

    def fail_health(url):
        raise AssertionError("dry-run must not call health check")

    monkeypatch.setattr(suite, "ensure_triton_ready", fail_health)
    monkeypatch.setattr(
        suite,
        "parse_args",
        lambda: type(
            "Args",
            (),
            {
                "dry_run": True,
                "summary_json": tmp_path / "summary.json",
                "url_grpc": "localhost:8001",
                "dynamic_model": "transducer_dynamic",
                "chunk_model": "transducer",
                "mixed_audio_dir": tmp_path,
                "short_p95_sla_ms": 1000.0,
                "long_latency_sla_ms": 3000.0,
                "rtf_target": 1.0,
                "run_240s": False,
            },
        )(),
    )

    suite.main()

    assert "benchmark_batching.py" in capsys.readouterr().out
    assert (tmp_path / "summary.json").exists()
