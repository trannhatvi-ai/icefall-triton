from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ONNX_DIR = ROOT / "models" / "hf_direct_test" / "onnx"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.triton_asr.custom_beam_decode import CustomBeamTransducer, read_wav


@dataclass(frozen=True)
class AudioChunk:
    index: int
    start_sample: int
    end_sample: int
    samples: np.ndarray


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Decode a large WAV offline without Triton.")
    parser.add_argument("--audio", type=Path, required=True, help="Mono 16 kHz 16-bit PCM WAV.")
    parser.add_argument("--onnx-dir", type=Path, default=DEFAULT_ONNX_DIR)
    parser.add_argument("--chunk-seconds", type=float, default=30.0)
    parser.add_argument("--beam-size", type=int, default=4)
    parser.add_argument("--num-threads", type=int, default=2)
    parser.add_argument("--json-output", type=Path)
    parser.add_argument("--markdown-output", type=Path)
    return parser.parse_args()


def split_audio_chunks(
    audio: np.ndarray,
    sample_rate: int,
    chunk_seconds: float,
) -> list[AudioChunk]:
    if chunk_seconds <= 0:
        raise ValueError("chunk_seconds must be > 0")

    chunk_samples = int(round(sample_rate * chunk_seconds))
    if chunk_samples <= 0:
        raise ValueError("chunk_seconds is too small for the sample rate")

    chunks: list[AudioChunk] = []
    for index, start in enumerate(range(0, audio.shape[0], chunk_samples)):
        end = min(start + chunk_samples, audio.shape[0])
        chunks.append(
            AudioChunk(
                index=index,
                start_sample=start,
                end_sample=end,
                samples=audio[start:end],
            )
        )
    return chunks


def decode_large_audio(
    audio_path: Path,
    onnx_dir: Path = DEFAULT_ONNX_DIR,
    chunk_seconds: float = 30.0,
    beam_size: int = 4,
    num_threads: int = 2,
) -> dict[str, object]:
    audio, sample_rate = read_wav(audio_path)
    if sample_rate != 16000:
        raise ValueError(f"Expected 16 kHz audio, got {sample_rate}")

    recognizer = CustomBeamTransducer(
        encoder_path=onnx_dir / "encoder.onnx",
        decoder_path=onnx_dir / "decoder.onnx",
        joiner_path=onnx_dir / "joiner.onnx",
        tokens_path=onnx_dir / "tokens.txt",
        num_threads=num_threads,
    )

    total_started = time.perf_counter()
    chunk_results = []
    for chunk in split_audio_chunks(audio, sample_rate, chunk_seconds):
        duration_sec = (chunk.end_sample - chunk.start_sample) / sample_rate
        started = time.perf_counter()
        transcript = recognizer.decode_samples(chunk.samples, sample_rate, beam_size=beam_size)
        latency_sec = time.perf_counter() - started
        chunk_results.append(
            {
                "index": chunk.index,
                "start_sec": chunk.start_sample / sample_rate,
                "end_sec": chunk.end_sample / sample_rate,
                "duration_sec": duration_sec,
                "latency_ms": latency_sec * 1000.0,
                "realtime_factor": latency_sec / duration_sec if duration_sec > 0 else None,
                "transcript": transcript,
            }
        )

    total_latency_sec = time.perf_counter() - total_started
    duration_sec = audio.shape[0] / sample_rate
    transcript = " ".join(str(c["transcript"]).strip() for c in chunk_results if c["transcript"]).strip()

    return {
        "audio_path": str(audio_path),
        "onnx_dir": str(onnx_dir),
        "sample_rate": sample_rate,
        "duration_sec": duration_sec,
        "chunk_seconds": chunk_seconds,
        "chunk_count": len(chunk_results),
        "beam_size": beam_size,
        "num_threads": num_threads,
        "total_latency_ms": total_latency_sec * 1000.0,
        "realtime_factor": total_latency_sec / duration_sec if duration_sec > 0 else None,
        "transcript": transcript,
        "chunks": chunk_results,
    }


def build_markdown_report(result: dict[str, object]) -> str:
    lines = [
        "# Local Offline ASR Report",
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Audio | {result['audio_path']} |",
        f"| Duration sec | {float(result['duration_sec']):.2f} |",
        f"| Chunks | {int(result['chunk_count'])} |",
        f"| Total latency ms | {float(result['total_latency_ms']):.2f} |",
        f"| Realtime factor | {float(result['realtime_factor']):.3f} |",
        "",
        "## Transcript",
        "",
        str(result["transcript"]),
        "",
        "## Chunks",
        "",
        "| Index | Start sec | End sec | Latency ms | RTF | Transcript |",
        "| ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for chunk in result["chunks"]:
        c = dict(chunk)
        lines.append(
            "| {index} | {start:.2f} | {end:.2f} | {latency:.2f} | {rtf:.3f} | {text} |".format(
                index=int(c["index"]),
                start=float(c["start_sec"]),
                end=float(c["end_sec"]),
                latency=float(c["latency_ms"]),
                rtf=float(c["realtime_factor"]),
                text=str(c["transcript"]).replace("|", "\\|"),
            )
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    result = decode_large_audio(
        audio_path=args.audio,
        onnx_dir=args.onnx_dir,
        chunk_seconds=args.chunk_seconds,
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
