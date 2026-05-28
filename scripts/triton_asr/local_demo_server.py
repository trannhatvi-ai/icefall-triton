from __future__ import annotations

import argparse
import cgi
import json
import mimetypes
import sys
import tempfile
import time
import uuid
import wave
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 7860
TARGET_SAMPLE_RATE = 16000
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.triton_asr.client_beam_triton import infer_file, load_wav_for_triton


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Local upload UI for the Triton Icefall ASR demo.")
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--triton-url", default="localhost:8001")
    parser.add_argument("--model-name", default="transducer")
    return parser.parse_args()


class DemoState:
    def __init__(self, triton_url: str, model_name: str) -> None:
        self.triton_url = triton_url
        self.model_name = model_name


def make_handler(state: DemoState) -> type[BaseHTTPRequestHandler]:
    class DemoHandler(BaseHTTPRequestHandler):
        server_version = "IcefallTritonDemo/1.0"

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path == "/":
                self.send_text(HTML_PAGE, "text/html; charset=utf-8")
                return
            if path == "/health":
                self.send_json({"ok": True, "triton_url": state.triton_url, "model_name": state.model_name})
                return
            self.send_error(HTTPStatus.NOT_FOUND, "Not found")

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            if path != "/api/transcribe":
                self.send_error(HTTPStatus.NOT_FOUND, "Not found")
                return
            try:
                payload = self.handle_transcribe()
                self.send_json(payload)
            except ClientError as exc:
                self.send_json({"ok": False, "error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
            except Exception as exc:
                self.send_json({"ok": False, "error": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)

        def handle_transcribe(self) -> dict[str, object]:
            content_type = self.headers.get("content-type", "")
            if not content_type.lower().startswith("multipart/form-data"):
                raise ClientError("Upload a WAV file with multipart/form-data.")

            form = cgi.FieldStorage(
                fp=self.rfile,
                headers=self.headers,
                environ={
                    "REQUEST_METHOD": "POST",
                    "CONTENT_TYPE": content_type,
                    "CONTENT_LENGTH": self.headers.get("content-length", "0"),
                },
            )
            field = form["audio"] if "audio" in form else None
            if field is None or not getattr(field, "file", None):
                raise ClientError("Missing file field named 'audio'.")

            original_name = Path(field.filename or "upload.wav").name
            suffix = Path(original_name).suffix.lower() or ".wav"
            if suffix != ".wav":
                raise ClientError("This demo accepts WAV only.")
            should_convert = form.getfirst("convert", "") == "1"

            upload_id = uuid.uuid4().hex
            with tempfile.TemporaryDirectory(prefix="icefall_triton_upload_") as temp_dir:
                audio_path = Path(temp_dir) / f"{upload_id}{suffix}"
                audio_path.write_bytes(field.file.read())

                converted = False
                if should_convert:
                    converted_path = Path(temp_dir) / f"{upload_id}_16k.wav"
                    convert_wav_to_required_format(audio_path, converted_path)
                    audio_path = converted_path
                    converted = True

                try:
                    audio, sample_rate = load_wav_for_triton(audio_path)
                except ValueError as exc:
                    raise ClientError(str(exc) + " Use 'Convert to 16 kHz + Run' for WAV uploads.") from exc
                if sample_rate != TARGET_SAMPLE_RATE:
                    raise ClientError(
                        f"Expected 16 kHz WAV, got {sample_rate} Hz. "
                        "Use 'Convert to 16 kHz + Run' to resample on the server."
                    )
                duration_sec = audio.shape[0] / sample_rate

                started = time.perf_counter()
                result = infer_file(audio_path, state.triton_url, state.model_name)
                round_trip_ms = (time.perf_counter() - started) * 1000.0

            latency_ms = float(result["latency_ms"])
            realtime_factor = float(result["realtime_factor"])
            return {
                "ok": True,
                "file_name": original_name,
                "model_name": result["model_name"],
                "triton_url": state.triton_url,
                "sample_rate": sample_rate,
                "converted": converted,
                "duration_sec": round(duration_sec, 3),
                "latency_ms": round(latency_ms, 3),
                "round_trip_ms": round(round_trip_ms, 3),
                "realtime_factor": round(realtime_factor, 4),
                "speedup": round(1.0 / realtime_factor, 2) if realtime_factor > 0 else None,
                "transcript": result["transcript"],
            }

        def send_json(self, payload: dict[str, object], status: HTTPStatus = HTTPStatus.OK) -> None:
            body = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def send_text(self, text: str, content_type: str) -> None:
            body = text.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            print("%s - %s" % (self.address_string(), format % args))

    return DemoHandler


class ClientError(Exception):
    pass


def convert_wav_to_required_format(source: Path, target: Path) -> None:
    samples, source_rate = read_wav_float(source)
    if source_rate <= 0:
        raise ClientError(f"Invalid sample rate: {source_rate}")

    if source_rate != TARGET_SAMPLE_RATE:
        samples = resample_linear(samples, source_rate, TARGET_SAMPLE_RATE)

    samples = np.clip(samples, -1.0, 1.0)
    pcm = np.round(samples * 32767.0).astype(np.int16)
    with wave.open(str(target), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(TARGET_SAMPLE_RATE)
        handle.writeframes(pcm.tobytes())


def read_wav_float(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as handle:
        channels = handle.getnchannels()
        sample_width = handle.getsampwidth()
        sample_rate = handle.getframerate()
        frame_count = handle.getnframes()
        raw = handle.readframes(frame_count)

    if channels <= 0:
        raise ClientError("Invalid WAV: channel count must be positive.")
    if sample_width == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sample_width == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sample_width == 4:
        data = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ClientError(f"Unsupported WAV sample width: {sample_width} bytes.")

    if data.size % channels != 0:
        raise ClientError("Invalid WAV: frame data does not match channel count.")
    audio = data.reshape(-1, channels).mean(axis=1)
    return audio.astype(np.float32), sample_rate


def resample_linear(samples: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    if samples.size == 0:
        return samples.astype(np.float32)
    target_length = max(1, int(round(samples.shape[0] * target_rate / source_rate)))
    source_positions = np.linspace(0.0, samples.shape[0] - 1, num=samples.shape[0], dtype=np.float64)
    target_positions = np.linspace(0.0, samples.shape[0] - 1, num=target_length, dtype=np.float64)
    return np.interp(target_positions, source_positions, samples).astype(np.float32)


HTML_PAGE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Icefall Triton ASR Console</title>
  <style>
    :root {
      --ink: #171717;
      --muted: #65615a;
      --paper: #f7f2e8;
      --panel: #fffaf0;
      --line: #222;
      --accent: #0d7f72;
      --accent-2: #b72f2f;
      --meter: #d5efe8;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      min-height: 100vh;
      background:
        linear-gradient(90deg, rgba(23,23,23,.045) 1px, transparent 1px),
        linear-gradient(rgba(23,23,23,.045) 1px, transparent 1px),
        var(--paper);
      background-size: 28px 28px;
      color: var(--ink);
      font-family: Georgia, "Times New Roman", serif;
    }
    main {
      width: min(1120px, calc(100vw - 32px));
      margin: 0 auto;
      padding: 28px 0 40px;
    }
    header {
      display: grid;
      grid-template-columns: 1fr auto;
      gap: 20px;
      align-items: end;
      border-bottom: 3px solid var(--line);
      padding-bottom: 18px;
      margin-bottom: 26px;
    }
    h1 {
      margin: 0;
      font-size: clamp(34px, 5vw, 64px);
      line-height: .95;
      letter-spacing: 0;
      max-width: 760px;
    }
    .stamp {
      border: 2px solid var(--line);
      padding: 10px 12px;
      font: 700 12px/1.25 "Courier New", monospace;
      text-transform: uppercase;
      background: var(--panel);
      min-width: 174px;
    }
    .layout {
      display: grid;
      grid-template-columns: 360px 1fr;
      gap: 22px;
      align-items: start;
    }
    section {
      border-top: 2px solid var(--line);
      padding-top: 14px;
    }
    h2 {
      margin: 0 0 12px;
      font: 700 15px/1.2 "Courier New", monospace;
      text-transform: uppercase;
    }
    .drop {
      display: grid;
      gap: 14px;
      min-height: 230px;
      align-content: center;
      justify-items: center;
      border: 2px dashed var(--line);
      background: rgba(255, 250, 240, .78);
      padding: 24px;
      text-align: center;
    }
    .drop strong {
      font-size: 24px;
      line-height: 1.1;
    }
    input[type="file"] {
      width: 100%;
      font: 14px "Courier New", monospace;
    }
    button {
      width: 100%;
      border: 2px solid var(--line);
      background: var(--ink);
      color: white;
      padding: 13px 14px;
      font: 700 14px "Courier New", monospace;
      text-transform: uppercase;
      cursor: pointer;
    }
    button:disabled {
      opacity: .55;
      cursor: wait;
    }
    .actions {
      display: grid;
      grid-template-columns: 1fr;
      gap: 8px;
      width: 100%;
    }
    .secondary {
      background: var(--panel);
      color: var(--ink);
    }
    .hint {
      color: var(--muted);
      font-size: 14px;
      line-height: 1.45;
      margin: 12px 0 0;
    }
    .metrics {
      display: grid;
      grid-template-columns: repeat(4, minmax(120px, 1fr));
      gap: 12px;
      margin-bottom: 22px;
    }
    .metric {
      border: 2px solid var(--line);
      background: var(--panel);
      padding: 14px;
      min-height: 106px;
    }
    .metric span {
      display: block;
      font: 700 11px "Courier New", monospace;
      color: var(--muted);
      text-transform: uppercase;
      margin-bottom: 10px;
    }
    .metric strong {
      display: block;
      font-size: 30px;
      line-height: 1;
      overflow-wrap: anywhere;
    }
    .transcript {
      border-left: 8px solid var(--accent);
      background: var(--panel);
      padding: 20px 22px;
      min-height: 180px;
      font-size: 30px;
      line-height: 1.18;
    }
    .bar {
      height: 14px;
      border: 2px solid var(--line);
      margin: 10px 0 18px;
      background: var(--panel);
      overflow: hidden;
    }
    .bar div {
      height: 100%;
      width: 0;
      background: var(--accent);
      transition: width .35s ease;
    }
    pre {
      margin: 14px 0 0;
      padding: 14px;
      overflow: auto;
      background: #111;
      color: #f7f2e8;
      font: 12px/1.45 "Courier New", monospace;
    }
    .error {
      border-left-color: var(--accent-2);
      color: var(--accent-2);
    }
    @media (max-width: 860px) {
      header, .layout { grid-template-columns: 1fr; }
      .metrics { grid-template-columns: repeat(2, minmax(120px, 1fr)); }
      .transcript { font-size: 23px; }
    }
  </style>
</head>
<body>
  <main>
    <header>
      <h1>Icefall Triton ASR Console</h1>
      <div class="stamp">Local gRPC demo<br>Model: transducer<br>Port: 7860</div>
    </header>
    <div class="layout">
      <section>
        <h2>Upload WAV</h2>
        <form id="form" class="drop">
          <strong>Drop one WAV</strong>
          <input id="audio" name="audio" type="file" accept=".wav,audio/wav" required>
          <div class="actions">
            <button id="submit" type="submit" data-convert="0">Run Triton ASR</button>
            <button id="convertSubmit" class="secondary" type="submit" data-convert="1">Convert to 16 kHz + Run</button>
          </div>
        </form>
        <p class="hint">Use the convert button for WAV files with 24 kHz, stereo, or non-16-bit PCM format. The server converts to mono 16 kHz 16-bit PCM before calling Triton.</p>
      </section>
      <section>
        <h2>Result</h2>
        <div class="metrics">
          <div class="metric"><span>Latency</span><strong id="latency">--</strong></div>
          <div class="metric"><span>RTF</span><strong id="rtf">--</strong></div>
          <div class="metric"><span>Speed</span><strong id="speed">--</strong></div>
          <div class="metric"><span>Audio</span><strong id="duration">--</strong></div>
        </div>
        <h2>Realtime Factor</h2>
        <div class="bar"><div id="rtfbar"></div></div>
        <div id="transcript" class="transcript">Upload audio to see the transcript.</div>
        <pre id="raw">{}</pre>
      </section>
    </div>
  </main>
  <script>
    const form = document.getElementById('form');
    const button = document.getElementById('submit');
    const convertButton = document.getElementById('convertSubmit');
    const fields = {
      latency: document.getElementById('latency'),
      rtf: document.getElementById('rtf'),
      speed: document.getElementById('speed'),
      duration: document.getElementById('duration'),
      transcript: document.getElementById('transcript'),
      raw: document.getElementById('raw'),
      rtfbar: document.getElementById('rtfbar')
    };

    let convertUpload = '0';
    form.addEventListener('click', (event) => {
      if (event.target && event.target.dataset && event.target.dataset.convert) {
        convertUpload = event.target.dataset.convert;
      }
    });

    form.addEventListener('submit', async (event) => {
      event.preventDefault();
      const data = new FormData(form);
      data.set('convert', convertUpload);
      button.disabled = true;
      convertButton.disabled = true;
      const activeButton = convertUpload === '1' ? convertButton : button;
      activeButton.textContent = convertUpload === '1' ? 'Converting...' : 'Running...';
      fields.transcript.classList.remove('error');
      fields.transcript.textContent = convertUpload === '1' ? 'Converting audio, then sending to Triton...' : 'Sending audio to Triton...';
      try {
        const response = await fetch('/api/transcribe', { method: 'POST', body: data });
        const payload = await response.json();
        fields.raw.textContent = JSON.stringify(payload, null, 2);
        if (!payload.ok) throw new Error(payload.error || 'Inference failed');
        fields.latency.textContent = `${Math.round(payload.latency_ms)} ms`;
        fields.rtf.textContent = payload.realtime_factor.toFixed(3);
        fields.speed.textContent = `${payload.speedup}x`;
        fields.duration.textContent = `${payload.duration_sec}s`;
        fields.rtfbar.style.width = `${Math.min(100, Math.max(2, payload.realtime_factor * 100))}%`;
        fields.transcript.textContent = payload.transcript || '(empty transcript)';
      } catch (error) {
        fields.transcript.classList.add('error');
        fields.transcript.textContent = error.message;
      } finally {
        button.disabled = false;
        convertButton.disabled = false;
        button.textContent = 'Run Triton ASR';
        convertButton.textContent = 'Convert to 16 kHz + Run';
        convertUpload = '0';
      }
    });
  </script>
</body>
</html>
"""


def main() -> None:
    args = parse_args()
    state = DemoState(triton_url=args.triton_url, model_name=args.model_name)
    handler = make_handler(state)
    server = ThreadingHTTPServer((args.host, args.port), handler)
    print(f"Serving local ASR demo at http://{args.host}:{args.port}")
    print(f"Triton gRPC target: {args.triton_url}, model: {args.model_name}")
    server.serve_forever()


if __name__ == "__main__":
    mimetypes.add_type("audio/wav", ".wav")
    main()
