import json
import wave
from pathlib import Path

import numpy as np


def write_wav(path: Path, samples: np.ndarray, sample_rate: int = 16000) -> None:
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(samples.astype(np.int16).tobytes())


def test_build_long_audio_concatenates_audio_and_references(tmp_path: Path):
    from scripts.triton_asr.build_long_audio_manifest import build_long_audio, load_manifest

    wav_a = tmp_path / "a.wav"
    wav_b = tmp_path / "b.wav"
    write_wav(wav_a, np.array([0, 1000, -1000], dtype=np.int16), sample_rate=4)
    write_wav(wav_b, np.array([2000, -2000], dtype=np.int16), sample_rate=4)
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(
        json.dumps({"audio_path": "a.wav", "reference": "HELLO", "source_id": "a"}) + "\n"
        + json.dumps({"audio_path": "b.wav", "reference": "WORLD", "source_id": "b"}) + "\n",
        encoding="utf-8",
    )

    result = build_long_audio(
        load_manifest(manifest),
        output_wav=tmp_path / "long.wav",
        output_manifest=tmp_path / "long.jsonl",
        target_seconds=1.0,
        silence_seconds=0.25,
        sample_rate=4,
    )

    assert result["reference"] == "HELLO WORLD"
    assert result["source_count"] == 2
    assert result["duration_sec"] == 1.5
    written = json.loads((tmp_path / "long.jsonl").read_text(encoding="utf-8"))
    assert written["source_ids"] == ["a", "b"]
