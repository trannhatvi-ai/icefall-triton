from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = ROOT / "models/peoples_speech_eval/clean_validation_50"
ROWS_API = "https://datasets-server.huggingface.co/rows"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download a small real People's Speech eval subset.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--dataset", default="MLCommons/peoples_speech")
    parser.add_argument("--config", default="clean")
    parser.add_argument("--split", default="validation")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--page-size", type=int, default=50)
    parser.add_argument("--manifest", type=Path)
    return parser.parse_args()


def fetch_rows(dataset: str, config: str, split: str, offset: int, length: int) -> list[dict]:
    query = urllib.parse.urlencode(
        {
            "dataset": dataset,
            "config": config,
            "split": split,
            "offset": offset,
            "length": length,
        }
    )
    data = read_json_with_retries(f"{ROWS_API}?{query}")
    return data["rows"]


def read_json_with_retries(url: str, attempts: int = 5) -> dict:
    last_error: Exception | None = None
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                return json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            last_error = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Failed to fetch {url}") from last_error


def download_file(url: str, path: Path) -> None:
    if path.exists() and path.stat().st_size > 0:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with urllib.request.urlopen(url, timeout=120) as response:
        tmp_path.write_bytes(response.read())
    tmp_path.replace(path)


def safe_name(value: str) -> str:
    return "".join(char if char.isalnum() or char in "._-" else "_" for char in value)


def build_subset(args: argparse.Namespace) -> list[dict[str, str]]:
    if args.limit <= 0:
        raise ValueError("--limit must be positive")
    if args.page_size <= 0:
        raise ValueError("--page-size must be positive")

    output_dir = args.output_dir
    audio_dir = output_dir / "audio"
    manifest = args.manifest or output_dir / "manifest.jsonl"
    rows: list[dict[str, str]] = []
    current_offset = args.offset

    while len(rows) < args.limit:
        page_length = min(args.page_size, args.limit - len(rows))
        page = fetch_rows(args.dataset, args.config, args.split, current_offset, page_length)
        if not page:
            break
        for item in page:
            row = item["row"]
            audio_entries = row.get("audio") or []
            if not audio_entries:
                continue
            audio_url = audio_entries[0]["src"]
            utterance_id = str(row["id"])
            audio_path = audio_dir / safe_name(Path(utterance_id).name)
            if audio_path.suffix.lower() != ".flac":
                audio_path = audio_path.with_suffix(".flac")
            download_file(audio_url, audio_path)
            rows.append(
                {
                    "audio_path": audio_path.relative_to(manifest.parent).as_posix(),
                    "reference": str(row["text"]),
                    "source_id": utterance_id,
                    "duration_ms": int(row["duration_ms"]),
                }
            )
            if len(rows) >= args.limit:
                break
        current_offset += len(page)

    if not rows:
        raise RuntimeError("No rows downloaded from People's Speech.")

    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    return rows


def main() -> None:
    args = parse_args()
    rows = build_subset(args)
    manifest = args.manifest or args.output_dir / "manifest.jsonl"
    total_sec = sum(row["duration_ms"] for row in rows) / 1000.0
    print(f"Wrote {len(rows)} People's Speech rows ({total_sec:.2f}s audio) to {manifest}")


if __name__ == "__main__":
    main()
