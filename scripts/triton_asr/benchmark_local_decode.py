from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.triton_asr.custom_beam_decode import CustomBeamTransducer, read_wav
from scripts.triton_asr.decode_large_audio import DEFAULT_ONNX_DIR


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark local ONNX + beam-search decode without Triton.")
    parser.add_argument("--audio", type=Path, required=True, help="A WAV file or a directory of WAV files.")
    parser.add_argument("--onnx-dir", type=Path, default=DEFAULT_ONNX_DIR)
    parser.add_argument("--beam-size", type=int, default=4)
    parser.add_argument("--num-threads", type=int, default=2)
    parser.add_argument("--json-output", type=Path)
    parser.add_argument("--markdown-output", type=Path)
    return parser.parse_args()


def discover_audio_files(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    if path.is_dir():
        return sorted(path.glob("*.wav"))
    raise FileNotFoundError(path)


def summarize_results(rows: list[dict[str, object]]) -> dict[str, object]:
    total_audio_sec = sum(float(row["duration_sec"]) for row in rows)
    total_latency_ms = sum(float(row["latency_ms"]) for row in rows)
    file_count = len(rows)
    return {
        "file_count": file_count,
        "total_audio_sec": total_audio_sec,
        "total_latency_ms": total_latency_ms,
        "average_latency_ms": total_latency_ms / file_count if file_count else 0.0,
        "realtime_factor": (total_latency_ms / 1000.0) / total_audio_sec if total_audio_sec > 0 else None,
    }


def run_benchmark(
    audio_path: Path,
    onnx_dir: Path = DEFAULT_ONNX_DIR,
    beam_size: int = 4,
    num_threads: int = 2,
) -> dict[str, object]:
    files = discover_audio_files(audio_path)
    if not files:
        raise ValueError(f"No WAV files found in {audio_path}")

    recognizer = CustomBeamTransducer(
        encoder_path=onnx_dir / "encoder.onnx",
        decoder_path=onnx_dir / "decoder.onnx",
        joiner_path=onnx_dir / "joiner.onnx",
        tokens_path=onnx_dir / "tokens.txt",
        num_threads=num_threads,
    )

    rows = []
    for path in files:
        audio, sample_rate = read_wav(path)
        duration_sec = audio.shape[0] / sample_rate
        started = time.perf_counter()
        transcript = recognizer.decode_samples(audio, sample_rate, beam_size=beam_size)
        latency_sec = time.perf_counter() - started
        rows.append(
            {
                "audio_path": str(path),
                "sample_rate": sample_rate,
                "duration_sec": duration_sec,
                "latency_ms": latency_sec * 1000.0,
                "realtime_factor": latency_sec / duration_sec if duration_sec > 0 else None,
                "transcript": transcript,
            }
        )

    return {
        "audio_input": str(audio_path),
        "onnx_dir": str(onnx_dir),
        "beam_size": beam_size,
        "num_threads": num_threads,
        "summary": summarize_results(rows),
        "files": rows,
    }


def build_markdown_report(result: dict[str, object]) -> str:
    summary = dict(result["summary"])
    lines = [
        "# Local Decode Benchmark",
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Files | {int(summary['file_count'])} |",
        f"| Total audio sec | {float(summary['total_audio_sec']):.2f} |",
        f"| Total latency ms | {float(summary['total_latency_ms']):.2f} |",
        f"| Average latency ms | {float(summary['average_latency_ms']):.2f} |",
        f"| Realtime factor | {float(summary['realtime_factor']):.3f} |",
        "",
        "## Files",
        "",
        "| File | Duration sec | Latency ms | RTF | Transcript |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    for row in result["files"]:
        r = dict(row)
        lines.append(
            "| {file} | {duration:.2f} | {latency:.2f} | {rtf:.3f} | {text} |".format(
                file=str(r["audio_path"]).replace("|", "\\|"),
                duration=float(r["duration_sec"]),
                latency=float(r["latency_ms"]),
                rtf=float(r["realtime_factor"]),
                text=str(r["transcript"]).replace("|", "\\|"),
            )
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    result = run_benchmark(
        audio_path=args.audio,
        onnx_dir=args.onnx_dir,
        beam_size=args.beam_size,
        num_threads=args.num_threads,
    )
    text = json.dumps(result, ensure_ascii=False, indent=2)
    print(text)
    if args.json_output:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(text + "\n", encoding="utf-8")
    if args.markdown_output:
        args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_output.write_text(build_markdown_report(result), encoding="utf-8")


if __name__ == "__main__":
    main()
