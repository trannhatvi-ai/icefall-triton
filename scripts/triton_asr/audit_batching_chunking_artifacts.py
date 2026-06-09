from __future__ import annotations

import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit batching and long-audio benchmark artifacts for report readiness.")
    parser.add_argument("--output", type=Path, default=ROOT / "docs/triton_batching_chunking_audit.md")
    parser.add_argument("--json-output", type=Path, default=ROOT / "benchmark/outputs/triton_batching_chunking_audit.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = audit_rows()
    result = {"rows": rows, "ready": all(row["status"] == "ready" for row in rows if row["required"])}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(render_markdown(result), encoding="utf-8")
    args.json_output.parent.mkdir(parents=True, exist_ok=True)
    args.json_output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote audit to {args.output}")


def audit_rows() -> list[dict[str, object]]:
    return [
        audit_dynamic_all_buckets(),
        audit_chunk_fixed_70s(),
        audit_chunk_silence_70s(),
        audit_long_240s_dataset(),
        audit_chunk_240s_fixed(),
        audit_chunk_240s_silence(),
    ]


def audit_dynamic_all_buckets() -> dict[str, object]:
    path = ROOT / "benchmark/outputs/triton_dynamic_batching_all_buckets_results.json"
    data = load_json(path)
    rows = list(data.get("rows", [])) if data else []
    recommended = [row for row in rows if row.get("recommended")]
    return {
        "area": "batching",
        "artifact": str(path.relative_to(ROOT)),
        "required": True,
        "status": "ready" if recommended else "missing",
        "evidence": f"{len(recommended)} recommended row(s)" if recommended else "no recommended row found",
    }


def audit_chunk_fixed_70s() -> dict[str, object]:
    path = ROOT / "benchmark/outputs/triton_chunk_size_real_reference_evaluation.json"
    return audit_chunk_result(path, required=True, expected_strategy=None)


def audit_chunk_silence_70s() -> dict[str, object]:
    path = ROOT / "benchmark/outputs/triton_chunk_size_real_reference_silence_evaluation.json"
    return audit_chunk_result(path, required=True, expected_strategy="silence")


def audit_long_240s_dataset() -> dict[str, object]:
    manifest = ROOT / "benchmark/outputs/long_real_reference/manifest_240s.jsonl"
    wav = ROOT / "benchmark/outputs/long_real_reference/peoples_speech_long_240s.wav"
    if not manifest.exists() or not wav.exists():
        return {
            "area": "long_audio",
            "artifact": "benchmark/outputs/long_real_reference/manifest_240s.jsonl",
            "required": True,
            "status": "missing",
            "evidence": "240s manifest or WAV missing",
        }
    row = json.loads(manifest.read_text(encoding="utf-8").splitlines()[0])
    duration = float(row.get("duration_sec", 0.0))
    return {
        "area": "long_audio",
        "artifact": str(manifest.relative_to(ROOT)),
        "required": True,
        "status": "ready" if duration >= 240.0 else "review",
        "evidence": f"duration_sec={duration}, source_count={row.get('source_count')}",
    }


def audit_chunk_240s_fixed() -> dict[str, object]:
    path = ROOT / "benchmark/outputs/triton_chunk_size_real_reference_240s_fixed_evaluation.json"
    return audit_chunk_result(path, required=False, expected_strategy="fixed")


def audit_chunk_240s_silence() -> dict[str, object]:
    path = ROOT / "benchmark/outputs/triton_chunk_size_real_reference_240s_silence_evaluation.json"
    return audit_chunk_result(path, required=False, expected_strategy="silence")


def audit_chunk_result(path: Path, required: bool, expected_strategy: str | None) -> dict[str, object]:
    data = load_json(path)
    if not data:
        return {
            "area": "long_audio",
            "artifact": str(path.relative_to(ROOT)),
            "required": required,
            "status": "pending" if not required else "missing",
            "evidence": "artifact not found",
        }
    rows = list(data.get("rows", []))
    rows_with_wer = [row for row in rows if row.get("wer") is not None and row.get("cer") is not None]
    strategy = data.get("chunk_strategy")
    strategy_ok = expected_strategy is None or strategy == expected_strategy
    ready = bool(rows_with_wer) and strategy_ok
    best = min(rows_with_wer, key=lambda row: (float(row["wer"]), float(row["cer"]))) if rows_with_wer else None
    evidence = "no WER/CER rows"
    if best:
        evidence = f"best_chunk={best.get('chunk_seconds')}, wer={best.get('wer')}, cer={best.get('cer')}, risk={best.get('boundary_risk', 'n/a')}"
    return {
        "area": "long_audio",
        "artifact": str(path.relative_to(ROOT)),
        "required": required,
        "status": "ready" if ready else "review",
        "evidence": evidence,
    }


def load_json(path: Path) -> dict[str, object] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def render_markdown(result: dict[str, object]) -> str:
    lines = [
        "# Triton Batching + Chunking Artifact Audit",
        "",
        f"- Required artifacts ready: `{result['ready']}`",
        "",
        "| Area | Artifact | Required | Status | Evidence |",
        "| --- | --- | ---: | --- | --- |",
    ]
    for row in result["rows"]:
        lines.append(
            "| {area} | `{artifact}` | {required} | {status} | {evidence} |".format(
                area=row["area"],
                artifact=row["artifact"],
                required=row["required"],
                status=row["status"],
                evidence=str(row["evidence"]).replace("|", "\\|"),
            )
        )
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
