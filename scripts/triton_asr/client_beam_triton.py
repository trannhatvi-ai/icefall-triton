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
    parser.add_argument("--audio", type=Path, required=True, help="Mono 16 kHz audio file. WAV uses stdlib; FLAC uses soundfile.")
    parser.add_argument("--url", default="localhost:8001", help="Triton gRPC URL.")
    parser.add_argument("--model-name", default="transducer")
    parser.add_argument(
        "--batched-input",
        action="store_true",
        help="Send one utterance with an explicit Triton batch dimension, e.g. AUDIO shape [1, samples].",
    )
    parser.add_argument(
        "--pad-to-samples",
        type=int,
        help="Right-pad AUDIO to this many samples before sending. Use with --batched-input for duration buckets.",
    )
    parser.add_argument(
        "--pad-to-seconds",
        type=float,
        help="Right-pad AUDIO to this duration in seconds before sending. Use with --batched-input for duration buckets.",
    )
    parser.add_argument("--hotword", action="append", default=[], help="On-the-fly hotword to send with this request.")
    parser.add_argument("--hotwords-file", type=Path, help="Text file with one on-the-fly hotword per line.")
    parser.add_argument("--domain", help="Optional domain key used by the Triton backend to select LM/hotwords.")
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


def load_audio_for_triton(path: Path | str) -> tuple[np.ndarray, int]:
    audio_path = Path(path)
    if audio_path.suffix.lower() == ".wav":
        return load_wav_for_triton(audio_path)

    try:
        import soundfile as sf
    except ImportError as exc:
        raise ValueError(f"Reading {audio_path.suffix} requires the soundfile package.") from exc

    audio, sample_rate = sf.read(audio_path, dtype="float32", always_2d=False)
    if getattr(audio, "ndim", 1) != 1:
        raise ValueError(f"Expected mono audio, got shape={getattr(audio, 'shape', None)}")
    return np.asarray(audio, dtype=np.float32), int(sample_rate)


def pad_audio(audio: np.ndarray, target_samples: int | None) -> np.ndarray:
    if target_samples is None:
        return audio
    if target_samples < audio.shape[0]:
        raise ValueError(f"pad target {target_samples} samples is shorter than audio length {audio.shape[0]}")
    if target_samples == audio.shape[0]:
        return audio
    padded = np.zeros(target_samples, dtype=np.float32)
    padded[: audio.shape[0]] = audio
    return padded


def infer_file(
    audio_path: Path,
    url: str,
    model_name: str,
    batched_input: bool = False,
    pad_to_samples: int | None = None,
    hotwords: list[str] | None = None,
    domain: str | None = None,
) -> dict[str, object]:
    audio, sample_rate = load_audio_for_triton(audio_path)
    duration_sec = float(audio.shape[0] / sample_rate)
    audio_length_samples = int(audio.shape[0])
    audio = pad_audio(audio, pad_to_samples)

    client = grpcclient.InferenceServerClient(url=url)
    if batched_input:
        audio_array = audio.reshape(1, -1)
        sample_rate_array = np.array([[sample_rate]], dtype=np.int32)
        audio_length_array = np.array([[audio_length_samples]], dtype=np.int32)
    else:
        audio_array = audio
        sample_rate_array = np.array([sample_rate], dtype=np.int32)
        audio_length_array = np.array([audio_length_samples], dtype=np.int32)

    audio_input = grpcclient.InferInput("AUDIO", audio_array.shape, "FP32")
    sample_rate_input = grpcclient.InferInput("SAMPLE_RATE", sample_rate_array.shape, "INT32")
    audio_length_input = grpcclient.InferInput("AUDIO_LENGTH", audio_length_array.shape, "INT32")
    audio_input.set_data_from_numpy(audio_array)
    sample_rate_input.set_data_from_numpy(sample_rate_array)
    audio_length_input.set_data_from_numpy(audio_length_array)
    inputs = [audio_input, sample_rate_input, audio_length_input]
    cleaned_hotwords = [value.strip() for value in hotwords or [] if value.strip()]
    if cleaned_hotwords:
        hotwords_array = np.array([value.encode("utf-8") for value in cleaned_hotwords], dtype=object)
        if batched_input:
            hotwords_array = hotwords_array.reshape(1, -1)
        hotwords_input = grpcclient.InferInput("HOTWORDS", hotwords_array.shape, "BYTES")
        hotwords_input.set_data_from_numpy(hotwords_array)
        inputs.append(hotwords_input)
    cleaned_domain = domain.strip() if domain else ""
    if cleaned_domain:
        domain_array = np.array([cleaned_domain.encode("utf-8")], dtype=object)
        if batched_input:
            domain_array = domain_array.reshape(1, 1)
        domain_input = grpcclient.InferInput("DOMAIN", domain_array.shape, "BYTES")
        domain_input.set_data_from_numpy(domain_array)
        inputs.append(domain_input)
    transcript_output = grpcclient.InferRequestedOutput("TRANSCRIPT")
    selected_domain_output = grpcclient.InferRequestedOutput("SELECTED_DOMAIN")

    started = time.perf_counter()
    result = client.infer(
        model_name=model_name,
        inputs=inputs,
        outputs=[transcript_output, selected_domain_output],
    )
    latency_sec = time.perf_counter() - started

    transcript_array = result.as_numpy("TRANSCRIPT")
    transcript_value = transcript_array.reshape(-1)[0]
    if isinstance(transcript_value, bytes):
        transcript = transcript_value.decode("utf-8")
    else:
        transcript = str(transcript_value)
    selected_domain = decode_optional_string_output(result, "SELECTED_DOMAIN")

    return {
        "audio_path": str(audio_path),
        "model_name": model_name,
        "batched_input": batched_input,
        "sample_rate": sample_rate,
        "duration_sec": duration_sec,
        "audio_length_samples": audio_length_samples,
        "padded_samples": int(audio.shape[0]),
        "hotwords": cleaned_hotwords,
        "domain": cleaned_domain or None,
        "selected_domain": selected_domain,
        "latency_ms": latency_sec * 1000.0,
        "realtime_factor": latency_sec / duration_sec if duration_sec > 0 else None,
        "transcript": transcript,
    }


def decode_optional_string_output(result, name: str) -> str | None:
    try:
        value = result.as_numpy(name)
    except Exception:
        return None
    if value is None:
        return None
    flattened = value.reshape(-1)
    if flattened.size == 0:
        return None
    item = flattened[0]
    if isinstance(item, bytes):
        return item.decode("utf-8")
    return str(item)


def load_hotword_args(values: list[str], path: Path | None) -> list[str]:
    hotwords = list(values)
    if path is not None:
        for line in path.read_text(encoding="utf-8").splitlines():
            value = line.split("#", 1)[0].strip()
            if value:
                hotwords.append(value)
    return hotwords


def main() -> None:
    args = parse_args()
    pad_to_samples = args.pad_to_samples
    if args.pad_to_seconds is not None:
        _, sample_rate = load_audio_for_triton(args.audio)
        pad_to_samples = int(round(args.pad_to_seconds * sample_rate))
    hotwords = load_hotword_args(args.hotword, args.hotwords_file)
    output = infer_file(
        args.audio,
        args.url,
        args.model_name,
        batched_input=args.batched_input,
        pad_to_samples=pad_to_samples,
        hotwords=hotwords,
        domain=args.domain,
    )
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
