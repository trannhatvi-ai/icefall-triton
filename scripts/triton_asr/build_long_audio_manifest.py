from __future__ import annotations

import argparse
import json
import wave
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Concatenate referenced manifest rows into one long WAV + reference manifest.")
    parser.add_argument("--manifest", type=Path, required=True, help="JSONL manifest with audio_path and reference.")
    parser.add_argument("--output-wav", type=Path, required=True)
    parser.add_argument("--output-manifest", type=Path, required=True)
    parser.add_argument("--target-seconds", type=float, default=60.0)
    parser.add_argument("--silence-seconds", type=float, default=0.3)
    parser.add_argument("--sample-rate", type=int, default=16000)
    return parser.parse_args()


def load_manifest(path: Path) -> list[dict[str, object]]:
    rows = []
    base_dir = path.parent
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        if "audio_path" not in row or "reference" not in row:
            raise ValueError(f"{path}:{line_number} must contain audio_path and reference")
        audio_path = Path(str(row["audio_path"]).replace("\\", "/"))
        if not audio_path.is_absolute():
            audio_path = base_dir / audio_path
        rows.append({**row, "audio_path": audio_path, "reference": str(row["reference"])})
    if not rows:
        raise ValueError(f"No rows found in {path}")
    return rows


def build_long_audio(
    rows: list[dict[str, object]],
    output_wav: Path,
    output_manifest: Path,
    target_seconds: float,
    silence_seconds: float,
    sample_rate: int,
) -> dict[str, object]:
    if target_seconds <= 0:
        raise ValueError("target_seconds must be > 0")
    if silence_seconds < 0:
        raise ValueError("silence_seconds must be >= 0")

    silence = np.zeros(int(round(sample_rate * silence_seconds)), dtype=np.float32)
    parts: list[np.ndarray] = []
    references: list[str] = []
    sources = []
    total_samples = 0

    for row in rows:
        audio, row_sample_rate = read_wav_float32(Path(row["audio_path"]))
        if row_sample_rate != sample_rate:
            raise ValueError(f"{row['audio_path']} has sample_rate={row_sample_rate}, expected {sample_rate}")
        if audio.ndim != 1:
            raise ValueError(f"{row['audio_path']} is not mono")
        if parts and silence.size:
            parts.append(silence)
            total_samples += silence.size
        parts.append(audio)
        references.append(str(row["reference"]))
        sources.append(str(row.get("source_id", row["audio_path"])))
        total_samples += audio.shape[0]
        if total_samples / sample_rate >= target_seconds:
            break

    if not parts:
        raise ValueError("No audio rows selected")

    output_audio = np.concatenate(parts)
    write_wav(output_wav, output_audio, sample_rate)
    manifest_row = {
        "audio_path": str(output_wav),
        "reference": " ".join(ref.strip() for ref in references if ref.strip()),
        "source_count": len(references),
        "source_ids": sources,
        "duration_sec": round(float(output_audio.shape[0] / sample_rate), 3),
        "silence_seconds": silence_seconds,
    }
    output_manifest.parent.mkdir(parents=True, exist_ok=True)
    output_manifest.write_text(json.dumps(manifest_row, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest_row


def read_wav_float32(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as handle:
        channels = handle.getnchannels()
        sample_width = handle.getsampwidth()
        sample_rate = handle.getframerate()
        frames = handle.readframes(handle.getnframes())
    if channels != 1:
        raise ValueError(f"{path} is not mono")
    if sample_width != 2:
        raise ValueError(f"{path} is not 16-bit PCM")
    pcm = np.frombuffer(frames, dtype=np.int16).astype(np.float32)
    return pcm / 32768.0, sample_rate


def write_wav(path: Path, audio: np.ndarray, sample_rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(audio, -1.0, 1.0)
    pcm = np.round(pcm * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm.tobytes())


def main() -> None:
    args = parse_args()
    result = build_long_audio(
        load_manifest(args.manifest),
        output_wav=args.output_wav,
        output_manifest=args.output_manifest,
        target_seconds=args.target_seconds,
        silence_seconds=args.silence_seconds,
        sample_rate=args.sample_rate,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
