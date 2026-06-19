from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = ROOT / "docs/triton_asr_wer_results.md"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Measure WER with real offline Triton ASR inference.")
    parser.add_argument("--manifest", type=Path, required=True, help="JSONL with audio_path and reference fields.")
    parser.add_argument("--url", default="localhost:8001", help="Triton gRPC URL.")
    parser.add_argument("--model-name", default="transducer")
    parser.add_argument("--client-script", type=Path)
    parser.add_argument("--keep-client-stdout", action="store_true")
    parser.add_argument("--limit", type=int, help="Optional maximum number of manifest rows to evaluate.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--json-output", type=Path)
    return parser.parse_args()


def normalize_text(text: str) -> str:
    text = text.upper()
    text = re.sub(r"[^A-Z0-9']+", " ", text)
    return " ".join(text.split())


def word_error_counts(reference: str, hypothesis: str) -> dict[str, int]:
    ref_words = normalize_text(reference).split()
    hyp_words = normalize_text(hypothesis).split()
    counts = edit_counts(ref_words, hyp_words)
    return {
        "substitutions": counts["substitutions"],
        "insertions": counts["insertions"],
        "deletions": counts["deletions"],
        "hits": counts["hits"],
        "reference_words": len(ref_words),
        "hypothesis_words": len(hyp_words),
    }


def char_error_counts(reference: str, hypothesis: str) -> dict[str, int]:
    ref_chars = list(normalize_text(reference).replace(" ", ""))
    hyp_chars = list(normalize_text(hypothesis).replace(" ", ""))
    counts = edit_counts(ref_chars, hyp_chars)
    return {
        "char_substitutions": counts["substitutions"],
        "char_insertions": counts["insertions"],
        "char_deletions": counts["deletions"],
        "char_hits": counts["hits"],
        "reference_chars": len(ref_chars),
        "hypothesis_chars": len(hyp_chars),
    }


def edit_counts(reference_items: list[str], hypothesis_items: list[str]) -> dict[str, int]:
    ref_len = len(reference_items)
    hyp_len = len(hypothesis_items)

    distances = [[0] * (hyp_len + 1) for _ in range(ref_len + 1)]
    operations: list[list[tuple[int, int, int, int]]] = [
        [(0, 0, 0, 0)] * (hyp_len + 1) for _ in range(ref_len + 1)
    ]

    for i in range(1, ref_len + 1):
        distances[i][0] = i
        operations[i][0] = (0, 0, i, 0)
    for j in range(1, hyp_len + 1):
        distances[0][j] = j
        operations[0][j] = (0, j, 0, 0)

    for i in range(1, ref_len + 1):
        for j in range(1, hyp_len + 1):
            if reference_items[i - 1] == hypothesis_items[j - 1]:
                hit_ops = add_counts(operations[i - 1][j - 1], hits=1)
                candidates = [(distances[i - 1][j - 1], hit_ops)]
            else:
                sub_ops = add_counts(operations[i - 1][j - 1], substitutions=1)
                candidates = [(distances[i - 1][j - 1] + 1, sub_ops)]

            ins_ops = add_counts(operations[i][j - 1], insertions=1)
            del_ops = add_counts(operations[i - 1][j], deletions=1)
            candidates.extend(
                [
                    (distances[i][j - 1] + 1, ins_ops),
                    (distances[i - 1][j] + 1, del_ops),
                ]
            )
            distances[i][j], operations[i][j] = min(candidates, key=lambda item: item[0])

    substitutions, insertions, deletions, hits = operations[ref_len][hyp_len]
    return {
        "substitutions": substitutions,
        "insertions": insertions,
        "deletions": deletions,
        "hits": hits,
    }


def add_counts(
    counts: tuple[int, int, int, int],
    substitutions: int = 0,
    insertions: int = 0,
    deletions: int = 0,
    hits: int = 0,
) -> tuple[int, int, int, int]:
    return (
        counts[0] + substitutions,
        counts[1] + insertions,
        counts[2] + deletions,
        counts[3] + hits,
    )


def safe_rate(numerator: float, denominator: float) -> float | None:
    if denominator == 0:
        return None
    return round(numerator / denominator, 6)


def derived_word_metrics(counts: dict[str, int], exact_match: bool) -> dict[str, object]:
    word_errors = counts["substitutions"] + counts["insertions"] + counts["deletions"]
    hits = counts["hits"]
    ref_words = counts["reference_words"]
    hyp_words = counts["hypothesis_words"]
    wip = (hits / ref_words) * (hits / hyp_words) if ref_words and hyp_words else 0.0
    return {
        "word_errors": word_errors,
        "wer": safe_rate(word_errors, ref_words),
        "word_accuracy": safe_rate(hits, ref_words),
        "mer": safe_rate(word_errors, hits + word_errors),
        "wip": round(wip, 6),
        "wil": round(1.0 - wip, 6),
        "exact_match": exact_match,
    }


def derived_char_metrics(counts: dict[str, int]) -> dict[str, object]:
    char_errors = counts["char_substitutions"] + counts["char_insertions"] + counts["char_deletions"]
    return {
        "char_errors": char_errors,
        "cer": safe_rate(char_errors, counts["reference_chars"]),
        "char_accuracy": safe_rate(counts["char_hits"], counts["reference_chars"]),
    }


def load_manifest(path: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    base_dir = path.parent
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        item = json.loads(line)
        if "audio_path" not in item or "reference" not in item:
            raise ValueError(f"{path}:{line_number} must contain audio_path and reference")
        audio_path = Path(str(item["audio_path"]).replace("\\", "/"))
        if not audio_path.is_absolute():
            manifest_relative = base_dir / audio_path
            root_relative = ROOT / audio_path
            audio_path = manifest_relative if manifest_relative.exists() else root_relative
        rows.append({"audio_path": audio_path, "reference": str(item["reference"])})
    if not rows:
        raise ValueError(f"No rows found in {path}")
    return rows


def evaluate_manifest(
    rows: list[dict[str, object]],
    url: str,
    model_name: str,
    client_script: Path | None = None,
    keep_client_stdout: bool = False,
) -> dict[str, object]:
    from scripts.triton_asr.client_offline import DEFAULT_CLIENT_SCRIPT, read_wav_info, run_official_client

    selected_client_script = client_script or DEFAULT_CLIENT_SCRIPT

    def infer(audio_path: Path) -> dict[str, object]:
        wav_info = read_wav_info(audio_path)
        started = time.perf_counter()
        transcript = run_official_client(selected_client_script, audio_path, url, model_name, keep_client_stdout)
        latency_ms = (time.perf_counter() - started) * 1000.0
        return {
            "transcript": transcript,
            "duration_sec": wav_info.duration_sec,
            "latency_ms": latency_ms,
        }

    result = evaluate_rows(rows, infer)
    return result


def evaluate_rows(rows: list[dict[str, object]], infer) -> dict[str, object]:
    outputs = []
    word_total_keys = ["substitutions", "insertions", "deletions", "hits", "reference_words", "hypothesis_words"]
    char_total_keys = [
        "char_substitutions",
        "char_insertions",
        "char_deletions",
        "char_hits",
        "reference_chars",
        "hypothesis_chars",
    ]
    totals = {key: 0 for key in word_total_keys + char_total_keys}
    exact_matches = 0
    started = time.perf_counter()

    for row in rows:
        audio_path = Path(row["audio_path"])
        reference = str(row["reference"])
        inference = infer(audio_path)
        hypothesis = str(inference["transcript"])
        word_counts = word_error_counts(reference, hypothesis)
        char_counts = char_error_counts(reference, hypothesis)
        exact_match = normalize_text(reference) == normalize_text(hypothesis)
        if exact_match:
            exact_matches += 1
        for key in word_total_keys:
            totals[key] += word_counts[key]
        for key in char_total_keys:
            totals[key] += char_counts[key]
        outputs.append(
            {
                "audio_path": str(audio_path),
                "duration_sec": round(float(inference["duration_sec"]), 3),
                "latency_ms": round(float(inference["latency_ms"]), 3),
                "reference": reference,
                "hypothesis": hypothesis,
                **word_counts,
                **derived_word_metrics(word_counts, exact_match=exact_match),
                **char_counts,
                **derived_char_metrics(char_counts),
            }
        )

    wall_sec = time.perf_counter() - started
    total_audio_sec = sum(float(row["duration_sec"]) for row in outputs)
    latencies = [float(row["latency_ms"]) for row in outputs]
    word_summary = derived_word_metrics(totals, exact_match=exact_matches == len(outputs))
    char_summary = derived_char_metrics(totals)
    return {
        "summary": {
            "files": len(outputs),
            "total_audio_sec": round(total_audio_sec, 3),
            "wall_latency_ms": round(wall_sec * 1000, 3),
            "average_latency_ms": round(statistics.mean(latencies), 3) if latencies else None,
            "p50_latency_ms": round(statistics.median(latencies), 3) if latencies else None,
            "p95_latency_ms": round(percentile(latencies, 0.95), 3) if latencies else None,
            "rtf": round(wall_sec / total_audio_sec, 4) if total_audio_sec else None,
            "throughput_audio_sec_per_sec": round(total_audio_sec / wall_sec, 4) if wall_sec else None,
            **totals,
            **word_summary,
            **char_summary,
            "sentence_errors": len(outputs) - exact_matches,
            "sentence_error_rate": safe_rate(len(outputs) - exact_matches, len(outputs)),
            "exact_matches": exact_matches,
            "exact_match_rate": safe_rate(exact_matches, len(outputs)),
        },
        "rows": outputs,
    }


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    index = min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * q))))
    return ordered[index]


def render_markdown(args: argparse.Namespace, result: dict[str, object]) -> str:
    summary = result["summary"]
    rows = result["rows"]
    title = "Triton ASR Accuracy Results"
    lines = [
        f"# {title}",
        "",
        "These numbers are generated by real Sherpa Triton inference against real audio references.",
        "",
        f"- Manifest: `{args.manifest}`",
        "- Backend: `triton`",
        f"- Triton URL: `{args.url}`",
        f"- Model name: `{args.model_name}`",
        "- Text normalization: uppercase, punctuation-stripped ASR normalization",
        "- CER: computed on normalized non-space characters",
        "",
        "## Summary",
        "",
        "| Files | Audio sec | Avg latency ms | P50 latency ms | P95 latency ms | RTF | Throughput audio sec/s |",
        "|---:|---:|---:|---:|---:|---:|---:|",
        "| {files} | {total_audio_sec} | {average_latency_ms} | {p50_latency_ms} | {p95_latency_ms} | {rtf} | {throughput_audio_sec_per_sec} |".format(
            **summary
        ),
        "",
        "## Word Metrics",
        "",
        "| Ref words | Hyp words | Hits | S | I | D | Word errors | WER | Word accuracy | MER | WIL | WIP |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        (
            "| {reference_words} | {hypothesis_words} | {hits} | {substitutions} | {insertions} | {deletions} | "
            "{word_errors} | {wer} | {word_accuracy} | {mer} | {wil} | {wip} |"
        ).format(**summary),
        "",
        "## Character Metrics",
        "",
        "| Ref chars | Hyp chars | Char hits | Char S | Char I | Char D | Char errors | CER | Char accuracy |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        (
            "| {reference_chars} | {hypothesis_chars} | {char_hits} | {char_substitutions} | "
            "{char_insertions} | {char_deletions} | {char_errors} | {cer} | {char_accuracy} |"
        ).format(**summary),
        "",
        "## Sentence Metrics",
        "",
        "| Exact matches | Exact match rate | Sentence errors | Sentence error rate |",
        "|---:|---:|---:|---:|",
        "| {exact_matches} | {exact_match_rate} | {sentence_errors} | {sentence_error_rate} |".format(**summary),
        "",
        "## Files",
        "",
        "| Audio | Duration sec | Latency ms | Ref words | Word errors | WER | CER | Exact |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| `{audio_path}` | {duration_sec} | {latency_ms} | {reference_words} | "
            "{word_errors} | {wer} | {cer} | {exact_match} |".format(**row)
        )
    lines.extend(["", "Known limitations:", "- This is offline file inference, not streaming.", "- The model is English LibriSpeech, not Vietnamese."])
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    rows = load_manifest(args.manifest)
    if args.limit is not None:
        if args.limit <= 0:
            raise SystemExit("--limit must be positive")
        rows = rows[: args.limit]

    result = evaluate_manifest(
        rows,
        url=args.url,
        model_name=args.model_name,
        client_script=args.client_script,
        keep_client_stdout=args.keep_client_stdout,
    )
    result["summary"]["backend"] = "triton"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(render_markdown(args, result), encoding="utf-8")
    if args.json_output:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote WER results to {args.output}")

if __name__ == "__main__":
    main()
