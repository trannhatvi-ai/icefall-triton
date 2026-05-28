from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
import time
import wave
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CLIENT_SCRIPT = ROOT / ".cache/Triton-ASR-Client/client.py"
TRITON_CLIENT_REPO = "https://github.com/yuekaizhang/Triton-ASR-Client.git"


@dataclass(frozen=True)
class WavInfo:
    path: Path
    channels: int
    sample_rate: int
    sample_width: int
    frames: int

    @property
    def duration_sec(self) -> float:
        return self.frames / self.sample_rate


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run offline ASR for one real WAV through Sherpa Triton.")
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--url", default="localhost:8001")
    parser.add_argument("--model-name", default="transducer")
    parser.add_argument("--client-script", type=Path, default=DEFAULT_CLIENT_SCRIPT)
    parser.add_argument("--chunk-seconds", type=float, default=0.0)
    parser.add_argument("--keep-client-stdout", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    audio = args.audio.resolve()
    wav_info = read_wav_info(audio)
    validate_wav(wav_info)
    ensure_client_script(args.client_script)

    started = time.perf_counter()
    if args.chunk_seconds and wav_info.duration_sec > args.chunk_seconds:
        transcript, chunk_count = infer_chunked(args, wav_info)
    else:
        transcript = run_official_client(args.client_script, audio, args.url, args.model_name, args.keep_client_stdout)
        chunk_count = 1
    latency_ms = round((time.perf_counter() - started) * 1000, 3)

    if not transcript.strip():
        raise SystemExit("Triton inference completed but transcript is empty. This is not a valid ASR result.")

    payload = {
        "audio_path": str(audio),
        "duration_sec": round(wav_info.duration_sec, 3),
        "transcript": transcript.strip(),
        "latency_ms": latency_ms,
        "realtime_factor": round(latency_ms / 1000 / wav_info.duration_sec, 4) if wav_info.duration_sec else None,
        "chunk_count": chunk_count,
        "mode": "offline_chunked" if chunk_count > 1 else "offline",
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def read_wav_info(path: Path) -> WavInfo:
    if not path.is_file():
        raise SystemExit(f"Audio file not found: {path}")
    with wave.open(str(path), "rb") as handle:
        return WavInfo(
            path=path,
            channels=handle.getnchannels(),
            sample_rate=handle.getframerate(),
            sample_width=handle.getsampwidth(),
            frames=handle.getnframes(),
        )


def validate_wav(info: WavInfo) -> None:
    problems = []
    if info.channels != 1:
        problems.append(f"channels={info.channels}; expected mono")
    if info.sample_rate != 16000:
        problems.append(f"sample_rate={info.sample_rate}; expected 16000")
    if info.sample_width != 2:
        problems.append(f"sample_width={info.sample_width}; expected 16-bit PCM")
    if problems:
        raise SystemExit(
            "Unsupported WAV for this Triton ASR client. "
            + "; ".join(problems)
            + ". Convert first: ffmpeg -i input.wav -ac 1 -ar 16000 -sample_fmt s16 output.wav"
        )


def ensure_client_script(client_script: Path) -> None:
    if client_script.is_file():
        return
    target_dir = client_script.parent
    target_dir.parent.mkdir(parents=True, exist_ok=True)
    if not (target_dir / ".git").is_dir():
        subprocess.run(["git", "clone", "--depth", "1", TRITON_CLIENT_REPO, str(target_dir)], check=True)
    if not client_script.is_file():
        raise SystemExit(f"Triton-ASR-Client client.py not found at {client_script}")


def run_official_client(client_script: Path, audio: Path, url: str, model_name: str, keep_stdout: bool) -> str:
    server_addr, server_port = split_url(url)
    with tempfile.TemporaryDirectory(prefix="triton_asr_client_logs_") as log_dir:
        command = [
            sys.executable,
            str(client_script),
            f"--audio-path={audio}",
            f"--server-addr={server_addr}",
            f"--server-port={server_port}",
            f"--model-name={model_name}",
            f"--log-dir={log_dir}",
        ]
        completed = subprocess.run(command, text=True, capture_output=True)
        if keep_stdout and completed.stdout:
            print(completed.stdout, file=sys.stderr)
        if completed.returncode != 0:
            if completed.stdout:
                print(completed.stdout, file=sys.stderr)
            if completed.stderr:
                print(completed.stderr, file=sys.stderr)
            raise SystemExit(f"Triton client failed with exit code {completed.returncode}")
        transcript = extract_transcript(completed.stdout) or extract_transcript_from_logs(Path(log_dir))
        if not transcript:
            print(completed.stdout, file=sys.stderr)
            raise SystemExit("Could not parse a non-empty transcript from Triton client output/logs.")
        return transcript


def split_url(url: str) -> tuple[str, str]:
    if "://" in url:
        url = url.split("://", 1)[1]
    if ":" not in url:
        return url, "8001"
    return tuple(url.rsplit(":", 1))  # type: ignore[return-value]


def extract_transcript(stdout: str) -> str:
    lines = [line.strip() for line in stdout.splitlines() if line.strip()]
    patterns = [
        re.compile(r"^(?:text|transcript|result)\s*[:=]\s*(.+)$", re.IGNORECASE),
        re.compile(r"^.*?hyp\s*=\s*(.+)$", re.IGNORECASE),
    ]
    for line in reversed(lines):
        for pattern in patterns:
            match = pattern.match(line)
            if match and match.group(1).strip():
                return normalize_transcript(match.group(1))
    for line in reversed(lines):
        if re.search(r"[A-Za-z]", line) and not line.lower().startswith(("latency", "rtf", "server", "model")):
            return line
    return ""


def normalize_transcript(value: str) -> str:
    value = value.strip().strip('"')
    if value.startswith("[") and value.endswith("]"):
        tokens = re.findall(r"'([^']*)'|\"([^\"]*)\"", value)
        flattened = [first or second for first, second in tokens]
        if flattened:
            return " ".join(flattened)
    return value


def extract_transcript_from_logs(log_dir: Path) -> str:
    for path in sorted(log_dir.glob("recogs-*.txt")):
        transcript = extract_transcript(path.read_text(encoding="utf-8", errors="ignore"))
        if transcript:
            return transcript
    return ""


def infer_chunked(args: argparse.Namespace, info: WavInfo) -> tuple[str, int]:
    frames_per_chunk = int(args.chunk_seconds * info.sample_rate)
    if frames_per_chunk <= 0:
        raise SystemExit("--chunk-seconds must be positive when chunking is enabled.")

    transcripts: list[str] = []
    chunk_count = 0
    with wave.open(str(info.path), "rb") as source, tempfile.TemporaryDirectory(prefix="triton_asr_chunks_") as temp_dir:
        while True:
            frames = source.readframes(frames_per_chunk)
            if not frames:
                break
            chunk_count += 1
            chunk_path = Path(temp_dir) / f"chunk_{chunk_count:04d}.wav"
            with wave.open(str(chunk_path), "wb") as target:
                target.setnchannels(info.channels)
                target.setsampwidth(info.sample_width)
                target.setframerate(info.sample_rate)
                target.writeframes(frames)
            transcripts.append(
                run_official_client(args.client_script, chunk_path, args.url, args.model_name, args.keep_client_stdout)
            )
    return " ".join(text.strip() for text in transcripts if text.strip()), chunk_count


if __name__ == "__main__":
    main()
