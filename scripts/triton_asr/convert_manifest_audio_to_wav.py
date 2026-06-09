from __future__ import annotations

import argparse
import json
import wave
from pathlib import Path

import numpy as np
import soundfile as sf


TARGET_SAMPLE_RATE = 16000


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert manifest audio files to mono 16 kHz WAV.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--wav-manifest", type=Path)
    return parser.parse_args()


def load_manifest(path: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        audio_path = Path(str(item["audio_path"]).replace("\\", "/"))
        if not audio_path.is_absolute():
            audio_path = path.parent / audio_path
        item["resolved_audio_path"] = audio_path
        rows.append(item)
    return rows


def convert_audio(source: Path, target: Path) -> None:
    if target.exists() and target.stat().st_size > 0:
        return
    audio, sample_rate = sf.read(source, dtype="float32", always_2d=False)
    if getattr(audio, "ndim", 1) != 1:
        audio = np.asarray(audio, dtype=np.float32).mean(axis=1)
    if int(sample_rate) != TARGET_SAMPLE_RATE:
        audio = resample_linear(np.asarray(audio, dtype=np.float32), int(sample_rate), TARGET_SAMPLE_RATE)
    pcm = np.clip(audio, -1.0, 1.0)
    pcm = np.round(pcm * 32767.0).astype(np.int16)
    target.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(target), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(TARGET_SAMPLE_RATE)
        handle.writeframes(pcm.tobytes())


def resample_linear(samples: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    if samples.size == 0:
        return samples.astype(np.float32)
    target_length = max(1, int(round(samples.shape[0] * target_rate / source_rate)))
    source_positions = np.linspace(0.0, samples.shape[0] - 1, num=samples.shape[0], dtype=np.float64)
    target_positions = np.linspace(0.0, samples.shape[0] - 1, num=target_length, dtype=np.float64)
    return np.interp(target_positions, source_positions, samples).astype(np.float32)


def main() -> None:
    args = parse_args()
    rows = load_manifest(args.manifest)
    wav_rows = []
    for item in rows:
        source = Path(item["resolved_audio_path"])
        target = args.output_dir / f"{source.stem}.wav"
        convert_audio(source, target)
        wav_rows.append(
            {
                "audio_path": target.relative_to((args.wav_manifest or args.manifest).parent).as_posix(),
                "reference": item["reference"],
                "source_id": item.get("source_id", source.name),
                "duration_ms": item.get("duration_ms"),
            }
        )

    if args.wav_manifest:
        args.wav_manifest.parent.mkdir(parents=True, exist_ok=True)
        args.wav_manifest.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in wav_rows),
            encoding="utf-8",
        )
    print(f"Converted {len(wav_rows)} files to {args.output_dir}")


if __name__ == "__main__":
    main()
