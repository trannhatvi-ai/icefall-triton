from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
import wave
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.triton_asr.client_offline import DEFAULT_CLIENT_SCRIPT, run_official_client


@dataclass(frozen=True)
class AudioChunk:
    index: int
    start_sample: int
    end_sample: int
    samples: np.ndarray


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run long offline WAV through Triton using fixed-size chunks.")
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--url", default="localhost:8001")
    parser.add_argument("--model-name", default="transducer")
    parser.add_argument("--client-script", type=Path, default=DEFAULT_CLIENT_SCRIPT)
    parser.add_argument("--keep-client-stdout", action="store_true")
    parser.add_argument("--chunk-seconds", type=float, default=30.0)
    parser.add_argument("--merge-max-overlap-words", type=int, default=12)
    parser.add_argument("--max-chunk-concurrency", type=int, default=1)
    parser.add_argument("--fail-on-boundary-risk", action="store_true")
    parser.add_argument(
        "--overlap-seconds",
        type=float,
        default=0.0,
        help="Overlap adjacent chunks by this many seconds and dedupe repeated boundary words.",
    )
    parser.add_argument(
        "--chunk-seconds-list",
        default=None,
        help="Comma-separated chunk-size sweep, e.g. 5,10,15,30. When set, writes a comparison report.",
    )
    parser.add_argument(
        "--chunk-strategy",
        choices=["fixed", "silence"],
        default="fixed",
        help="fixed cuts exactly by time; silence moves boundaries to a nearby low-energy region.",
    )
    parser.add_argument("--boundary-search-seconds", type=float, default=1.0)
    parser.add_argument("--silence-threshold", type=float, default=0.01)
    parser.add_argument("--reference", help="Optional reference transcript for WER/CER during chunk-size sweep.")
    parser.add_argument("--reference-file", type=Path, help="Optional text or JSONL manifest file containing the reference field.")
    parser.add_argument("--json-output", type=Path)
    parser.add_argument("--markdown-output", type=Path)
    return parser.parse_args()


def split_samples(
    samples: np.ndarray,
    sample_rate: int,
    chunk_seconds: float,
    overlap_seconds: float = 0.0,
    chunk_strategy: str = "fixed",
    boundary_search_seconds: float = 1.0,
    silence_threshold: float = 0.01,
) -> list[AudioChunk]:
    if chunk_seconds <= 0:
        raise ValueError("chunk_seconds must be > 0")
    if overlap_seconds < 0:
        raise ValueError("overlap_seconds must be >= 0")
    chunk_samples = int(round(sample_rate * chunk_seconds))
    overlap_samples = int(round(sample_rate * overlap_seconds))
    if chunk_samples <= 0:
        raise ValueError("chunk_seconds is too small")
    if overlap_samples >= chunk_samples:
        raise ValueError("overlap_seconds must be smaller than chunk_seconds")
    chunks: list[AudioChunk] = []
    step_samples = chunk_samples - overlap_samples
    index = 0
    start = 0
    while start < samples.shape[0]:
        target_end = min(start + chunk_samples, samples.shape[0])
        end = target_end
        if chunk_strategy not in {"fixed", "silence"}:
            raise ValueError(f"Unsupported chunk_strategy: {chunk_strategy}")
        if chunk_strategy == "silence" and target_end < samples.shape[0] and overlap_samples == 0:
            end = find_silence_boundary(
                samples,
                target_end=target_end,
                search_samples=int(round(sample_rate * boundary_search_seconds)),
                silence_threshold=silence_threshold,
            )
        if end <= start:
            end = target_end
        chunks.append(AudioChunk(index=index, start_sample=start, end_sample=end, samples=samples[start:end]))
        index += 1
        if end >= samples.shape[0]:
            break
        if overlap_samples:
            start = max(0, end - overlap_samples)
        else:
            start = end
    return chunks


def find_silence_boundary(
    samples: np.ndarray,
    target_end: int,
    search_samples: int,
    silence_threshold: float,
    window_samples: int = 400,
) -> int:
    if search_samples <= 0:
        return target_end
    left = max(1, target_end - search_samples)
    right = min(samples.shape[0] - 1, target_end + search_samples)
    best_index = target_end
    best_score = float("inf")
    half_window = max(1, window_samples // 2)
    for index in range(left, right + 1):
        start = max(0, index - half_window)
        end = min(samples.shape[0], index + half_window)
        window = samples[start:end]
        if window.size == 0:
            continue
        rms = float(np.sqrt(np.mean(np.square(window))))
        distance_penalty = abs(index - target_end) / max(1, search_samples)
        score = rms + (0.05 * distance_penalty)
        if rms <= silence_threshold:
            score -= 1.0
        if score < best_score:
            best_score = score
            best_index = index
    return best_index


def write_chunk_wav(path: Path, samples: np.ndarray, sample_rate: int) -> None:
    pcm = np.clip(samples, -1.0, 1.0)
    pcm = np.round(pcm * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm.tobytes())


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


def infer_chunked(
    audio_path: Path,
    url: str,
    model_name: str,
    chunk_seconds: float,
    merge_max_overlap_words: int = 12,
    max_chunk_concurrency: int = 1,
    overlap_seconds: float = 0.0,
    chunk_strategy: str = "fixed",
    boundary_search_seconds: float = 1.0,
    silence_threshold: float = 0.01,
    client_script: Path = DEFAULT_CLIENT_SCRIPT,
    keep_client_stdout: bool = False,
) -> dict[str, object]:
    if merge_max_overlap_words < 0:
        raise ValueError("merge_max_overlap_words must be >= 0")
    if max_chunk_concurrency <= 0:
        raise ValueError("max_chunk_concurrency must be > 0")
    samples, sample_rate = read_wav_float32(audio_path)
    if sample_rate != 16000:
        raise ValueError(f"Expected 16 kHz WAV, got {sample_rate}")
    chunks = split_samples(
        samples,
        sample_rate=sample_rate,
        chunk_seconds=chunk_seconds,
        overlap_seconds=overlap_seconds,
        chunk_strategy=chunk_strategy,
        boundary_search_seconds=boundary_search_seconds,
        silence_threshold=silence_threshold,
    )
    duration_sec = samples.shape[0] / sample_rate
    started_total = time.perf_counter()

    with tempfile.TemporaryDirectory(prefix="triton_chunked_asr_") as temp_dir:
        temp_root = Path(temp_dir)
        chunk_paths = []
        for chunk in chunks:
            chunk_path = temp_root / f"chunk_{chunk.index:04d}.wav"
            write_chunk_wav(chunk_path, chunk.samples, sample_rate)
            chunk_paths.append((chunk, chunk_path))
        chunk_results = infer_chunk_paths(
            chunk_paths,
            sample_rate=sample_rate,
            url=url,
            model_name=model_name,
            max_chunk_concurrency=max_chunk_concurrency,
            client_script=client_script,
            keep_client_stdout=keep_client_stdout,
        )

    total_wall_latency_ms = (time.perf_counter() - started_total) * 1000.0
    transcript = merge_transcripts(
        [str(row["transcript"]).strip() for row in chunk_results if row["transcript"]],
        max_overlap_words=merge_max_overlap_words,
    )
    return {
        "audio_path": str(audio_path),
        "url": url,
        "model_name": model_name,
        "sample_rate": sample_rate,
        "duration_sec": duration_sec,
        "chunk_seconds": chunk_seconds,
        "merge_max_overlap_words": merge_max_overlap_words,
        "max_chunk_concurrency": max_chunk_concurrency,
        "overlap_seconds": overlap_seconds,
        "chunk_strategy": chunk_strategy,
        "boundary_search_seconds": boundary_search_seconds,
        "silence_threshold": silence_threshold,
        "chunk_count": len(chunk_results),
        "total_latency_ms": total_wall_latency_ms,
        "total_wall_latency_ms": total_wall_latency_ms,
        "realtime_factor": total_wall_latency_ms / 1000.0 / duration_sec if duration_sec else None,
        "transcript": transcript,
        "chunks": chunk_results,
    }


def infer_chunk_paths(
    chunk_paths: list[tuple[AudioChunk, Path]],
    sample_rate: int,
    url: str,
    model_name: str,
    max_chunk_concurrency: int,
    client_script: Path = DEFAULT_CLIENT_SCRIPT,
    keep_client_stdout: bool = False,
) -> list[dict[str, object]]:
    if max_chunk_concurrency <= 1:
        return [
            infer_one_chunk(
                chunk,
                chunk_path,
                sample_rate=sample_rate,
                url=url,
                model_name=model_name,
                client_script=client_script,
                keep_client_stdout=keep_client_stdout,
            )
            for chunk, chunk_path in chunk_paths
        ]
    results = []
    with ThreadPoolExecutor(max_workers=max_chunk_concurrency) as executor:
        futures = [
            executor.submit(
                infer_one_chunk,
                chunk,
                chunk_path,
                sample_rate=sample_rate,
                url=url,
                model_name=model_name,
                client_script=client_script,
                keep_client_stdout=keep_client_stdout,
            )
            for chunk, chunk_path in chunk_paths
        ]
        for future in as_completed(futures):
            results.append(future.result())
    return sorted(results, key=lambda row: int(row["index"]))


def infer_one_chunk(
    chunk: AudioChunk,
    chunk_path: Path,
    sample_rate: int,
    url: str,
    model_name: str,
    client_script: Path = DEFAULT_CLIENT_SCRIPT,
    keep_client_stdout: bool = False,
) -> dict[str, object]:
    started = time.perf_counter()
    transcript = run_official_client(client_script, chunk_path, url, model_name, keep_client_stdout)
    chunk_duration = (chunk.end_sample - chunk.start_sample) / sample_rate
    latency_ms = (time.perf_counter() - started) * 1000.0
    return {
        "index": chunk.index,
        "start_sec": chunk.start_sample / sample_rate,
        "end_sec": chunk.end_sample / sample_rate,
        "duration_sec": chunk_duration,
        "latency_ms": latency_ms,
        "realtime_factor": latency_ms / 1000.0 / chunk_duration if chunk_duration else None,
        "transcript": transcript,
    }


def merge_transcripts(transcripts: list[str], max_overlap_words: int = 12) -> str:
    merged_words: list[str] = []
    for transcript in transcripts:
        words = transcript.split()
        if not words:
            continue
        overlap = find_word_overlap(merged_words, words, max_overlap_words=max_overlap_words)
        merged_words.extend(words[overlap:])
    return " ".join(merged_words)


def find_word_overlap(left_words: list[str], right_words: list[str], max_overlap_words: int) -> int:
    max_size = min(len(left_words), len(right_words), max_overlap_words)
    left_norm = [word.upper() for word in left_words]
    right_norm = [word.upper() for word in right_words]
    for size in range(max_size, 0, -1):
        if left_norm[-size:] == right_norm[:size]:
            return size
    return 0


def parse_chunk_seconds_list(value: str) -> list[float]:
    chunk_sizes = [float(part.strip()) for part in value.split(",") if part.strip()]
    if not chunk_sizes:
        raise ValueError("--chunk-seconds-list must contain at least one value")
    if any(size <= 0 for size in chunk_sizes):
        raise ValueError("chunk sizes must be > 0")
    return chunk_sizes


def evaluate_chunk_sizes(
    audio_path: Path | str,
    url: str,
    model_name: str,
    chunk_seconds_list: list[float],
    reference: str | None = None,
    merge_max_overlap_words: int = 12,
    max_chunk_concurrency: int = 1,
    overlap_seconds: float = 0.0,
    chunk_strategy: str = "fixed",
    boundary_search_seconds: float = 1.0,
    silence_threshold: float = 0.01,
) -> dict[str, object]:
    rows = []
    for chunk_seconds in chunk_seconds_list:
        result = infer_chunked(
            Path(audio_path),
            url=url,
            model_name=model_name,
            chunk_seconds=chunk_seconds,
            merge_max_overlap_words=merge_max_overlap_words,
            max_chunk_concurrency=max_chunk_concurrency,
            overlap_seconds=overlap_seconds,
            chunk_strategy=chunk_strategy,
            boundary_search_seconds=boundary_search_seconds,
            silence_threshold=silence_threshold,
        )
        row = {
            "chunk_seconds": chunk_seconds,
            "chunk_strategy": result["chunk_strategy"],
            "chunk_count": result["chunk_count"],
            "total_latency_ms": round(float(result["total_latency_ms"]), 3),
            "realtime_factor": round(float(result["realtime_factor"]), 4),
            "transcript": result["transcript"],
            "boundary_note": boundary_note(result),
            **boundary_metrics(result),
        }
        if reference is not None:
            row.update(chunk_error_metrics(reference, str(result["transcript"])))
        rows.append(row)

    return {
        "audio_path": str(audio_path),
        "url": url,
        "model_name": model_name,
        "reference": reference,
        "overlap_seconds": overlap_seconds,
        "merge_max_overlap_words": merge_max_overlap_words,
        "max_chunk_concurrency": max_chunk_concurrency,
        "chunk_strategy": chunk_strategy,
        "boundary_search_seconds": boundary_search_seconds,
        "silence_threshold": silence_threshold,
        "selection_strategy": "balanced sweep; choose the smallest chunk size that keeps WER/CER stable while meeting latency/RTF targets",
        "rows": rows,
    }


def load_reference_text(reference: str | None, reference_file: Path | None) -> str | None:
    if reference:
        return reference
    if reference_file is None:
        return None
    text = reference_file.read_text(encoding="utf-8").strip()
    if not text:
        return ""
    if reference_file.suffix.lower() == ".jsonl":
        first = json.loads(text.splitlines()[0])
        return str(first.get("reference", ""))
    if reference_file.suffix.lower() == ".json":
        data = json.loads(text)
        return str(data.get("reference", ""))
    return text


def chunk_error_metrics(reference: str, transcript: str) -> dict[str, object]:
    from scripts.triton_asr.benchmark_wer import char_error_counts, derived_char_metrics, derived_word_metrics, normalize_text, word_error_counts

    word_counts = word_error_counts(reference, transcript)
    char_counts = char_error_counts(reference, transcript)
    exact_match = normalize_text(reference) == normalize_text(transcript)
    return {
        **derived_word_metrics(word_counts, exact_match=exact_match),
        **derived_char_metrics(char_counts),
    }


def boundary_note(result: dict[str, object]) -> str:
    metrics = boundary_metrics(result)
    chunks = list(result.get("chunks", []))
    if not chunks:
        return "no chunk detail"
    if metrics["empty_chunk_count"]:
        return f"{metrics['empty_chunk_count']} empty/low-speech chunk(s); inspect chunk boundaries"
    if len(chunks) == 1:
        return "single chunk; no internal boundary"
    if metrics["max_boundary_shift_sec"] > 0.5:
        return f"boundary shifted up to {metrics['max_boundary_shift_sec']}s; inspect joins"
    return "multi-chunk transcript; inspect joins around chunk boundaries"


def boundary_metrics(result: dict[str, object]) -> dict[str, object]:
    chunks = [dict(chunk) for chunk in result.get("chunks", [])]
    empty_chunk_count = sum(1 for chunk in chunks if not str(chunk.get("transcript", "")).strip())
    chunk_seconds = float(result.get("chunk_seconds") or 0.0)
    shifts = []
    if chunk_seconds > 0:
        for index, chunk in enumerate(chunks[:-1], start=1):
            expected_end = chunk_seconds * index
            shifts.append(abs(float(chunk.get("end_sec", expected_end)) - expected_end))
    max_shift = round(max(shifts), 3) if shifts else 0.0
    boundary_risk = "review" if empty_chunk_count or max_shift > 0.5 else "normal"
    return {
        "empty_chunk_count": empty_chunk_count,
        "max_boundary_shift_sec": max_shift,
        "boundary_risk": boundary_risk,
    }


def build_markdown_report(result: dict[str, object]) -> str:
    lines = [
        "# Triton Offline Chunked ASR Report",
        "",
        "This is offline chunking, not realtime streaming.",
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


def build_chunk_sweep_markdown(result: dict[str, object]) -> str:
    rows = list(result["rows"])
    has_reference = result.get("reference") is not None
    lines = [
        "# Triton Chunk Size Evaluation",
        "",
        "This evaluates offline chunking only. It is not realtime streaming.",
        "",
        f"- Audio: `{result['audio_path']}`",
        f"- Triton URL: `{result['url']}`",
        f"- Model name: `{result['model_name']}`",
        f"- Merge max overlap words: `{result.get('merge_max_overlap_words', 12)}`",
        f"- Max chunk concurrency: `{result.get('max_chunk_concurrency', 1)}`",
        f"- Overlap seconds: `{result.get('overlap_seconds', 0.0)}`",
        f"- Chunk strategy: `{result.get('chunk_strategy', 'fixed')}`",
        f"- Boundary search seconds: `{result.get('boundary_search_seconds', 0.0)}`",
        f"- Silence threshold: `{result.get('silence_threshold', 0.0)}`",
        f"- Selection strategy: {result['selection_strategy']}",
        "",
        "| Chunk sec | Chunks | Total latency ms | RTF | WER | CER | Empty chunks | Max boundary shift sec | Boundary risk | Boundary note |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for row in rows:
        lines.append(
            "| {chunk_seconds} | {chunk_count} | {total_latency_ms} | {realtime_factor} | {wer} | {cer} | {empty_chunk_count} | {max_boundary_shift_sec} | {boundary_risk} | {boundary_note} |".format(
                chunk_seconds=row["chunk_seconds"],
                chunk_count=row["chunk_count"],
                total_latency_ms=row["total_latency_ms"],
                realtime_factor=row["realtime_factor"],
                wer=row.get("wer") if has_reference else "n/a",
                cer=row.get("cer") if has_reference else "n/a",
                empty_chunk_count=row["empty_chunk_count"],
                max_boundary_shift_sec=row["max_boundary_shift_sec"],
                boundary_risk=row["boundary_risk"],
                boundary_note=str(row["boundary_note"]).replace("|", "\\|"),
            )
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- Prefer the smallest chunk size whose WER/CER stays close to the longer chunks and whose RTF stays below 1.",
            "- Empty final chunks or degraded text around joins are boundary-risk signals.",
            "- If accuracy drops at short chunk sizes, use longer chunks or add overlap before production use.",
            "",
            "## Transcripts",
            "",
        ]
    )
    for row in rows:
        lines.extend(
            [
                f"### Chunk {row['chunk_seconds']} sec",
                "",
                str(row["transcript"]),
                "",
            ]
        )
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    reference = load_reference_text(args.reference, args.reference_file)
    if args.chunk_seconds_list:
        result = evaluate_chunk_sizes(
            args.audio,
            url=args.url,
            model_name=args.model_name,
            chunk_seconds_list=parse_chunk_seconds_list(args.chunk_seconds_list),
            reference=reference,
            merge_max_overlap_words=args.merge_max_overlap_words,
            max_chunk_concurrency=args.max_chunk_concurrency,
            overlap_seconds=args.overlap_seconds,
            chunk_strategy=args.chunk_strategy,
            boundary_search_seconds=args.boundary_search_seconds,
            silence_threshold=args.silence_threshold,
        )
        markdown = build_chunk_sweep_markdown(result)
    else:
        result = infer_chunked(
            args.audio,
            url=args.url,
            model_name=args.model_name,
            chunk_seconds=args.chunk_seconds,
            merge_max_overlap_words=args.merge_max_overlap_words,
            max_chunk_concurrency=args.max_chunk_concurrency,
            overlap_seconds=args.overlap_seconds,
            chunk_strategy=args.chunk_strategy,
            boundary_search_seconds=args.boundary_search_seconds,
            silence_threshold=args.silence_threshold,
            client_script=args.client_script,
            keep_client_stdout=args.keep_client_stdout,
        )
        markdown = build_markdown_report(result)
    if args.fail_on_boundary_risk:
        rows = result.get("rows")
        risks = [str(row.get("boundary_risk")) for row in rows] if isinstance(rows, list) else [boundary_metrics(result)["boundary_risk"]]
        if any(risk == "review" for risk in risks):
            raise SystemExit("Boundary risk review detected")
    text = json.dumps(result, ensure_ascii=False, indent=2)
    print(text)
    if args.json_output:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(text + "\n", encoding="utf-8")
    if args.markdown_output:
        args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_output.write_text(markdown, encoding="utf-8")


if __name__ == "__main__":
    main()
