from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class SuiteCommand:
    name: str
    command: list[str]
    required: bool = True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the production-style batching and long-audio benchmark suite.")
    parser.add_argument("--url-http", default="http://localhost:8000")
    parser.add_argument("--url-grpc", default="localhost:8001")
    parser.add_argument("--dynamic-model", default="transducer_dynamic")
    parser.add_argument("--chunk-model", default="transducer")
    parser.add_argument("--mixed-audio-dir", type=Path, default=ROOT / "benchmark/outputs/mixed_wavs")
    parser.add_argument("--short-p95-sla-ms", type=float, default=1000.0)
    parser.add_argument("--long-latency-sla-ms", type=float, default=3000.0)
    parser.add_argument("--rtf-target", type=float, default=1.0)
    parser.add_argument("--run-240s", action="store_true", help="Also run the 240s long-reference sweep.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--summary-json", type=Path, default=ROOT / "benchmark/outputs/triton_batching_chunking_suite_summary.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.dry_run:
        ensure_triton_ready(args.url_http)
    commands = build_suite_commands(args)
    summary = []
    for item in commands:
        if args.dry_run:
            print(" ".join(item.command))
            summary.append({"name": item.name, "status": "dry_run", "command": item.command})
            continue
        print(f"Running {item.name}...", flush=True)
        completed = subprocess.run(item.command, cwd=ROOT, text=True, capture_output=True)
        summary.append(
            {
                "name": item.name,
                "status": "passed" if completed.returncode == 0 else "failed",
                "returncode": completed.returncode,
                "command": item.command,
                "stdout_tail": completed.stdout[-2000:],
                "stderr_tail": completed.stderr[-2000:],
            }
        )
        if completed.returncode != 0 and item.required:
            write_summary(args.summary_json, summary)
            print(completed.stdout)
            print(completed.stderr, file=sys.stderr)
            raise SystemExit(completed.returncode)
    write_summary(args.summary_json, summary)
    print(f"Wrote suite summary to {args.summary_json}")


def ensure_triton_ready(url_http: str) -> None:
    ready_url = f"{url_http.rstrip('/')}/v2/health/ready"
    try:
        with urlopen(ready_url, timeout=5) as response:
            if response.status != 200:
                raise RuntimeError(f"Triton health returned HTTP {response.status}")
    except Exception as exc:
        raise SystemExit(f"Triton is not ready at {ready_url}: {exc}") from exc


def build_suite_commands(args: argparse.Namespace) -> list[SuiteCommand]:
    py = sys.executable
    commands = [
        SuiteCommand(
            name="all_buckets_dynamic_batching",
            command=[
                py,
                str(ROOT / "scripts/triton_asr/benchmark_batching.py"),
                "--audio-dir",
                str(args.mixed_audio_dir),
                "--url",
                args.url_grpc,
                "--model-name",
                args.dynamic_model,
                "--mode",
                "dynamic",
                "--batch-sizes",
                "4,8",
                "--policy",
                "all_buckets",
                "--duration-buckets",
                "0-5,5-15,15-60",
                "--mixed-short-long",
                "--pad-dynamic-inputs",
                "--short-p95-sla-ms",
                str(args.short_p95_sla_ms),
                "--long-latency-sla-ms",
                str(args.long_latency_sla_ms),
                "--rtf-target",
                str(args.rtf_target),
                "--output",
                str(ROOT / "docs/triton_asr_dynamic_batching_all_buckets_results.md"),
                "--json-output",
                str(ROOT / "benchmark/outputs/triton_dynamic_batching_all_buckets_results.json"),
            ],
        ),
        chunk_command(args, "fixed", "70s", ROOT / "benchmark/outputs/long_real_reference/peoples_speech_long_60s.wav", ROOT / "benchmark/outputs/long_real_reference/manifest.jsonl"),
        chunk_command(args, "silence", "70s", ROOT / "benchmark/outputs/long_real_reference/peoples_speech_long_60s.wav", ROOT / "benchmark/outputs/long_real_reference/manifest.jsonl"),
    ]
    if args.run_240s:
        commands.extend(
            [
                chunk_command(args, "fixed", "240s", ROOT / "benchmark/outputs/long_real_reference/peoples_speech_long_240s.wav", ROOT / "benchmark/outputs/long_real_reference/manifest_240s.jsonl"),
                chunk_command(args, "silence", "240s", ROOT / "benchmark/outputs/long_real_reference/peoples_speech_long_240s.wav", ROOT / "benchmark/outputs/long_real_reference/manifest_240s.jsonl"),
            ]
        )
    return commands


def chunk_command(args: argparse.Namespace, strategy: str, label: str, audio: Path, manifest: Path) -> SuiteCommand:
    py = sys.executable
    suffix = f"{label}_{strategy}"
    return SuiteCommand(
        name=f"chunk_{suffix}",
        command=[
            py,
            str(ROOT / "scripts/triton_asr/client_offline_chunked.py"),
            "--audio",
            str(audio),
            "--url",
            args.url_grpc,
            "--model-name",
            args.chunk_model,
            "--chunk-seconds-list",
            "15,30" if label == "240s" else "10,15,30",
            "--chunk-strategy",
            strategy,
            "--boundary-search-seconds",
            "1.0",
            "--silence-threshold",
            "0.01",
            "--reference-file",
            str(manifest),
            "--markdown-output",
            str(ROOT / f"docs/triton_chunk_size_real_reference_{suffix}_evaluation.md"),
            "--json-output",
            str(ROOT / f"benchmark/outputs/triton_chunk_size_real_reference_{suffix}_evaluation.json"),
        ],
    )


def write_summary(path: Path, summary: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
