from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BASELINE = ROOT / "benchmark/outputs/peoples_speech_triton_wer_results.json"
DEFAULT_OUTPUT = ROOT / "docs/triton_hotword_biasing_results.md"
STOPWORDS = {
    "A",
    "AN",
    "AND",
    "ARE",
    "AT",
    "BE",
    "BUT",
    "BY",
    "CAN",
    "DO",
    "FOR",
    "FROM",
    "HAVE",
    "HE",
    "HERE",
    "I",
    "IN",
    "IS",
    "IT",
    "LIKE",
    "MORE",
    "OF",
    "ON",
    "OR",
    "SO",
    "THAT",
    "THE",
    "THERE",
    "THIS",
    "TO",
    "WAS",
    "WE",
    "WHAT",
    "WHERE",
    "WITH",
    "YOU",
}

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.triton_asr.benchmark_wer import (  # noqa: E402
    char_error_counts,
    derived_char_metrics,
    derived_word_metrics,
    normalize_text,
    percentile,
    word_error_counts,
)
from scripts.triton_asr.client_beam_triton import infer_file  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark on-the-fly hotword biasing using an existing baseline JSON.")
    parser.add_argument("--baseline-json", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument(
        "--negative-baseline-json",
        type=Path,
        help="Optional baseline JSON for exact-match negative rows that should not contain selected hotwords.",
    )
    parser.add_argument("--url", default="localhost:8001")
    parser.add_argument("--model-name", default="transducer")
    parser.add_argument("--domain", help="Optional domain key sent to the Triton backend.")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--negative-limit", type=int, default=10)
    parser.add_argument("--max-hotwords", type=int, default=4)
    parser.add_argument("--min-word-length", type=int, default=4)
    parser.add_argument(
        "--no-request-hotwords",
        action="store_true",
        help="Do not send HOTWORDS input; use this when benchmarking a static-hotword model repo.",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--json-output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    baseline = json.loads(args.baseline_json.read_text(encoding="utf-8"))
    negative_baseline = (
        json.loads(args.negative_baseline_json.read_text(encoding="utf-8"))
        if args.negative_baseline_json
        else baseline
    )
    positive_rows = select_positive_rows(
        baseline["rows"],
        limit=args.limit,
        max_hotwords=args.max_hotwords,
        min_word_length=args.min_word_length,
    )
    negative_rows = select_negative_rows(
        negative_baseline["rows"],
        positive_rows,
        limit=args.negative_limit,
    )
    result = run_benchmark(positive_rows, negative_rows, args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(render_markdown(args, result), encoding="utf-8")
    json_output = args.json_output or args.output.with_suffix(".json")
    json_output.parent.mkdir(parents=True, exist_ok=True)
    json_output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {args.output}")
    print(f"Wrote {json_output}")


def select_positive_rows(
    rows: list[dict[str, object]],
    limit: int,
    max_hotwords: int,
    min_word_length: int,
) -> list[dict[str, object]]:
    selected = []
    for row in rows:
        reference = str(row["reference"])
        baseline_hypothesis = str(row["hypothesis"])
        hotwords = candidate_hotwords(
            reference=reference,
            baseline_hypothesis=baseline_hypothesis,
            max_hotwords=max_hotwords,
            min_word_length=min_word_length,
        )
        if not hotwords:
            continue
        selected.append({**row, "hotwords": hotwords})
        if len(selected) >= limit:
            break
    return selected


def select_negative_rows(
    rows: list[dict[str, object]],
    positive_rows: list[dict[str, object]],
    limit: int,
) -> list[dict[str, object]]:
    global_hotwords = []
    for row in positive_rows:
        for hotword in row["hotwords"]:
            if hotword not in global_hotwords:
                global_hotwords.append(hotword)
    selected = []
    for row in rows:
        if not row.get("exact_match"):
            continue
        reference_words = set(normalize_text(str(row["reference"])).split())
        hotwords = [word for word in global_hotwords if word not in reference_words][:4]
        if not hotwords:
            continue
        selected.append({**row, "hotwords": hotwords})
        if len(selected) >= limit:
            break
    return selected


def candidate_hotwords(
    reference: str,
    baseline_hypothesis: str,
    max_hotwords: int,
    min_word_length: int,
) -> list[str]:
    ref_words = normalize_text(reference).split()
    hyp_words = set(normalize_text(baseline_hypothesis).split())
    hotwords = []
    for word in ref_words:
        if len(word) < min_word_length:
            continue
        if word in STOPWORDS or word in hyp_words:
            continue
        if word not in hotwords:
            hotwords.append(word)
        if len(hotwords) >= max_hotwords:
            break
    return hotwords


def run_benchmark(
    positive_rows: list[dict[str, object]],
    negative_rows: list[dict[str, object]],
    args: argparse.Namespace,
) -> dict[str, object]:
    started = time.perf_counter()
    positive_outputs = [run_row(row, args, positive=True) for row in positive_rows]
    negative_outputs = [run_row(row, args, positive=False) for row in negative_rows]
    return {
        "summary": summarize(positive_outputs, negative_outputs, wall_sec=time.perf_counter() - started),
        "positive_rows": positive_outputs,
        "negative_rows": negative_outputs,
    }


def run_row(row: dict[str, object], args: argparse.Namespace, positive: bool) -> dict[str, object]:
    reference = str(row["reference"])
    baseline_hypothesis = str(row["hypothesis"])
    hotwords = [str(word) for word in row["hotwords"]]
    inference = infer_file(
        Path(str(row["audio_path"])),
        url=args.url,
        model_name=args.model_name,
        hotwords=None if args.no_request_hotwords else hotwords,
        domain=args.domain,
    )
    hotword_hypothesis = str(inference["transcript"])
    baseline_word_counts = word_error_counts(reference, baseline_hypothesis)
    hotword_word_counts = word_error_counts(reference, hotword_hypothesis)
    baseline_char_counts = char_error_counts(reference, baseline_hypothesis)
    hotword_char_counts = char_error_counts(reference, hotword_hypothesis)
    baseline_exact = normalize_text(reference) == normalize_text(baseline_hypothesis)
    hotword_exact = normalize_text(reference) == normalize_text(hotword_hypothesis)
    return {
        "audio_path": str(row["audio_path"]),
        "duration_sec": float(row["duration_sec"]),
        "positive": positive,
        "hotwords": hotwords,
        "reference": reference,
        "baseline_hypothesis": baseline_hypothesis,
        "hotword_hypothesis": hotword_hypothesis,
        "latency_ms": round(float(inference["latency_ms"]), 3),
        "domain": inference.get("domain"),
        "selected_domain": inference.get("selected_domain"),
        "baseline_hotword_hits": count_hotword_hits(hotwords, baseline_hypothesis),
        "hotword_hits": count_hotword_hits(hotwords, hotword_hypothesis),
        "baseline_false_insertions": 0 if positive else count_hotword_hits(hotwords, baseline_hypothesis),
        "hotword_false_insertions": 0 if positive else count_hotword_hits(hotwords, hotword_hypothesis),
        "baseline": {
            **baseline_word_counts,
            **derived_word_metrics(baseline_word_counts, exact_match=baseline_exact),
            **baseline_char_counts,
            **derived_char_metrics(baseline_char_counts),
        },
        "hotword": {
            **hotword_word_counts,
            **derived_word_metrics(hotword_word_counts, exact_match=hotword_exact),
            **hotword_char_counts,
            **derived_char_metrics(hotword_char_counts),
        },
    }


def count_hotword_hits(hotwords: list[str], hypothesis: str) -> int:
    words = set(normalize_text(hypothesis).split())
    return sum(1 for hotword in hotwords if normalize_text(hotword) in words)


def summarize(
    positive_outputs: list[dict[str, object]],
    negative_outputs: list[dict[str, object]],
    wall_sec: float,
) -> dict[str, object]:
    all_outputs = positive_outputs + negative_outputs
    latencies = [float(row["latency_ms"]) for row in all_outputs]
    total_audio_sec = sum(float(row["duration_sec"]) for row in all_outputs)
    positive_hotwords = sum(len(row["hotwords"]) for row in positive_outputs)
    baseline_hotword_hits = sum(int(row["baseline_hotword_hits"]) for row in positive_outputs)
    hotword_hits = sum(int(row["hotword_hits"]) for row in positive_outputs)
    baseline_false_insertions = sum(int(row["baseline_false_insertions"]) for row in negative_outputs)
    hotword_false_insertions = sum(int(row["hotword_false_insertions"]) for row in negative_outputs)
    return {
        "positive_files": len(positive_outputs),
        "negative_files": len(negative_outputs),
        "total_audio_sec": round(total_audio_sec, 3),
        "wall_latency_ms": round(wall_sec * 1000, 3),
        "average_latency_ms": round(statistics.mean(latencies), 3) if latencies else None,
        "p50_latency_ms": round(statistics.median(latencies), 3) if latencies else None,
        "p95_latency_ms": round(percentile(latencies, 0.95), 3) if latencies else None,
        "rtf": round(wall_sec / total_audio_sec, 4) if total_audio_sec else None,
        "positive_hotwords": positive_hotwords,
        "baseline_hotword_hits": baseline_hotword_hits,
        "hotword_hits": hotword_hits,
        "baseline_hotword_recall": safe_rate(baseline_hotword_hits, positive_hotwords),
        "hotword_recall": safe_rate(hotword_hits, positive_hotwords),
        "hotword_recall_delta": safe_rate(hotword_hits - baseline_hotword_hits, positive_hotwords),
        "baseline_false_insertions": baseline_false_insertions,
        "hotword_false_insertions": hotword_false_insertions,
        **summarize_error_delta(positive_outputs),
    }


def summarize_error_delta(outputs: list[dict[str, object]]) -> dict[str, object]:
    baseline_words = sum(int(row["baseline"]["reference_words"]) for row in outputs)
    baseline_errors = sum(int(row["baseline"]["word_errors"]) for row in outputs)
    hotword_errors = sum(int(row["hotword"]["word_errors"]) for row in outputs)
    baseline_chars = sum(int(row["baseline"]["reference_chars"]) for row in outputs)
    baseline_char_errors = sum(int(row["baseline"]["char_errors"]) for row in outputs)
    hotword_char_errors = sum(int(row["hotword"]["char_errors"]) for row in outputs)
    return {
        "baseline_wer": safe_rate(baseline_errors, baseline_words),
        "hotword_wer": safe_rate(hotword_errors, baseline_words),
        "wer_delta": safe_rate(hotword_errors - baseline_errors, baseline_words),
        "baseline_cer": safe_rate(baseline_char_errors, baseline_chars),
        "hotword_cer": safe_rate(hotword_char_errors, baseline_chars),
        "cer_delta": safe_rate(hotword_char_errors - baseline_char_errors, baseline_chars),
    }


def safe_rate(numerator: float, denominator: float) -> float | None:
    if denominator == 0:
        return None
    return round(numerator / denominator, 6)


def render_markdown(args: argparse.Namespace, result: dict[str, object]) -> str:
    summary = result["summary"]
    mode_description = (
        "static-hotword model repo without HOTWORDS request input"
        if args.no_request_hotwords
        else "on-the-fly HOTWORDS request input"
    )
    lines = [
        "# Triton Hotword Biasing Results",
        "",
        f"These numbers compare an existing baseline JSON against real Triton re-inference using {mode_description}.",
        "",
        f"- Baseline JSON: `{args.baseline_json}`",
        f"- Negative baseline JSON: `{args.negative_baseline_json or args.baseline_json}`",
        f"- Triton URL: `{args.url}`",
        f"- Model: `{args.model_name}`",
        f"- Request hotwords sent: `{not args.no_request_hotwords}`",
        f"- Positive files: `{summary['positive_files']}`",
        f"- Negative files: `{summary['negative_files']}`",
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
    ]
    for key in [
        "baseline_hotword_recall",
        "hotword_recall",
        "hotword_recall_delta",
        "baseline_wer",
        "hotword_wer",
        "wer_delta",
        "baseline_cer",
        "hotword_cer",
        "cer_delta",
        "baseline_false_insertions",
        "hotword_false_insertions",
        "average_latency_ms",
        "p95_latency_ms",
        "rtf",
    ]:
        lines.append(f"| `{key}` | {summary[key]} |")
    lines.extend(["", "## Positive Rows", ""])
    lines.extend(render_rows(result["positive_rows"]))
    lines.extend(["", "## Negative Rows", ""])
    lines.extend(render_rows(result["negative_rows"]))
    return "\n".join(lines) + "\n"


def render_rows(rows: list[dict[str, object]]) -> list[str]:
    lines = [
        "| Audio | Hotwords | Baseline hits | Hotword hits | Baseline WER | Hotword WER |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        audio = Path(str(row["audio_path"])).name
        hotwords = ", ".join(row["hotwords"])
        lines.append(
            f"| `{audio}` | `{hotwords}` | {row['baseline_hotword_hits']} | {row['hotword_hits']} | "
            f"{row['baseline']['wer']} | {row['hotword']['wer']} |"
        )
    return lines


if __name__ == "__main__":
    main()
