from __future__ import annotations

import argparse
import json
import time
import wave
from pathlib import Path

import numpy as np
import tritonclient.grpc as grpcclient


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one WAV file through the Triton beam-search ASR backend.")
    parser.add_argument("--audio", type=Path, required=True, help="Mono 16 kHz 16-bit PCM WAV file.")
    parser.add_argument("--url", default="localhost:8001", help="Triton gRPC URL.")
    parser.add_argument("--model-name", default="transducer")
    return parser.parse_args()


def load_wav_for_triton(path: Path | str) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as handle:
        channels = handle.getnchannels()
        sample_width = handle.getsampwidth()
        sample_rate = handle.getframerate()
        frame_count = handle.getnframes()
        if channels != 1:
            raise ValueError(f"Expected mono WAV, got channels={channels}")
        if sample_width != 2:
            raise ValueError(f"Expected 16-bit PCM WAV, got sample_width={sample_width}")
        samples = np.frombuffer(handle.readframes(frame_count), dtype=np.int16)

    audio = samples.astype(np.float32) / 32768.0
    return audio, sample_rate


def infer_file(audio_path: Path, url: str, model_name: str) -> dict[str, object]:
    audio, sample_rate = load_wav_for_triton(audio_path)
    duration_sec = float(audio.shape[0] / sample_rate)

    client = grpcclient.InferenceServerClient(url=url)
    audio_input = grpcclient.InferInput("AUDIO", audio.shape, "FP32")
    sample_rate_input = grpcclient.InferInput("SAMPLE_RATE", [1], "INT32")
    audio_input.set_data_from_numpy(audio)
    sample_rate_input.set_data_from_numpy(np.array([sample_rate], dtype=np.int32))
    transcript_output = grpcclient.InferRequestedOutput("TRANSCRIPT")

    started = time.perf_counter()
    result = client.infer(
        model_name=model_name,
        inputs=[audio_input, sample_rate_input],
        outputs=[transcript_output],
    )
    latency_sec = time.perf_counter() - started

    transcript_array = result.as_numpy("TRANSCRIPT")
    transcript_value = transcript_array.reshape(-1)[0]
    if isinstance(transcript_value, bytes):
        transcript = transcript_value.decode("utf-8")
    else:
        transcript = str(transcript_value)

    return {
        "audio_path": str(audio_path),
        "model_name": model_name,
        "sample_rate": sample_rate,
        "duration_sec": duration_sec,
        "latency_ms": latency_sec * 1000.0,
        "realtime_factor": latency_sec / duration_sec if duration_sec > 0 else None,
        "transcript": transcript,
    }


def main() -> None:
    args = parse_args()
    output = infer_file(args.audio, args.url, args.model_name)
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
