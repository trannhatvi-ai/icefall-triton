from __future__ import annotations

import argparse
import json
import tarfile
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = ROOT / "models/librispeech_eval"
OPENSLR_BASE = "https://www.openslr.org/resources/12"
SPLITS = {
    "test-clean": "test-clean.tar.gz",
    "test-other": "test-other.tar.gz",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download and prepare LibriSpeech eval manifests.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--splits", default="test-clean,test-other")
    return parser.parse_args()


def download_archive(split: str, output_dir: Path) -> Path:
    filename = SPLITS[split]
    archive = output_dir / "cache" / filename
    if archive.exists() and archive.stat().st_size > 0:
        return archive
    archive.parent.mkdir(parents=True, exist_ok=True)
    url = f"{OPENSLR_BASE}/{filename}"
    urllib.request.urlretrieve(url, archive)
    return archive


def extract_archive(archive: Path, output_dir: Path, split: str) -> Path:
    root = output_dir / "LibriSpeech" / split
    if root.exists() and any(root.rglob("*.flac")):
        return root
    output_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:gz") as tar:
        tar.extractall(output_dir)
    return root


def collect_references(split_root: Path) -> dict[str, str]:
    references: dict[str, str] = {}
    for transcript_path in sorted(split_root.rglob("*.trans.txt")):
        for line in transcript_path.read_text(encoding="utf-8").splitlines():
            utterance_id, text = line.split(" ", 1)
            references[utterance_id] = text
    if not references:
        raise RuntimeError(f"No transcripts found under {split_root}")
    return references


def write_manifest(output_dir: Path, split: str, split_root: Path) -> Path:
    references = collect_references(split_root)
    manifest = output_dir / f"{split}.jsonl"
    rows = []
    for flac_path in sorted(split_root.rglob("*.flac")):
        utterance_id = flac_path.stem
        if utterance_id not in references:
            raise RuntimeError(f"Missing reference for {utterance_id}")
        rows.append(
            {
                "audio_path": flac_path.relative_to(manifest.parent).as_posix(),
                "reference": references[utterance_id],
                "source_id": utterance_id,
                "split": split,
            }
        )
    manifest.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    return manifest


def main() -> None:
    args = parse_args()
    splits = [value.strip() for value in args.splits.split(",") if value.strip()]
    for split in splits:
        if split not in SPLITS:
            raise SystemExit(f"Unsupported split {split}. Use one of: {', '.join(SPLITS)}")
    for split in splits:
        archive = download_archive(split, args.output_dir)
        split_root = extract_archive(archive, args.output_dir, split)
        manifest = write_manifest(args.output_dir, split, split_root)
        count = sum(1 for _ in manifest.read_text(encoding="utf-8").splitlines() if _.strip())
        print(f"{split}: {count} rows -> {manifest}")


if __name__ == "__main__":
    main()
