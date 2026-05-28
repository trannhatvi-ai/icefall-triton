from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

REPO_ID = "csukuangfj/icefall-asr-librispeech-pruned-transducer-stateless7-2022-11-11"
REPO_URL = f"https://huggingface.co/{REPO_ID}"
DEFAULT_OUTPUT_DIR = Path("models/icefall_librispeech_pruned_transducer_stateless7")
REQUIRED_RELATIVE_PATHS = [
    "exp/pretrained-epoch-30-avg-9.pt",
    "data/lang_bpe_500/bpe.model",
    "data/lang_bpe_500/tokens.txt",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download the real Icefall LibriSpeech pruned_transducer_stateless7 pretrained model."
    )
    parser.add_argument("--repo-id", default=REPO_ID)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--force", action="store_true", help="Remove output dir before downloading.")
    parser.add_argument(
        "--allow-pattern",
        action="append",
        dest="allow_patterns",
        default=["exp/*", "data/lang_bpe_500/*", "test_wavs/*", "README.md"],
        help="Hugging Face allow pattern. Can be repeated.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.repo_id != REPO_ID:
        raise SystemExit("This Git LFS downloader is pinned to the mentor's Icefall pretrained repo.")
    if args.force and args.output_dir.exists():
        shutil.rmtree(args.output_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    download_with_git_lfs(args.output_dir, args.allow_patterns)

    output_dir = args.output_dir
    missing = [path for path in REQUIRED_RELATIVE_PATHS if not (output_dir / path).is_file()]
    test_wavs = sorted((output_dir / "test_wavs").glob("*.wav"))
    if not test_wavs:
        missing.append("test_wavs/*.wav")

    payload = {
        "repo_id": args.repo_id,
        "output_dir": str(output_dir),
        "required_files": REQUIRED_RELATIVE_PATHS,
        "test_wav_count": len(test_wavs),
        "status": "ok" if not missing else "missing_files",
        "missing": missing,
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    if missing:
        raise SystemExit("Downloaded snapshot is incomplete. Missing: " + ", ".join(missing))
    pointer_files = [path for path in REQUIRED_RELATIVE_PATHS if is_lfs_pointer(output_dir / path)]
    if pointer_files:
        raise SystemExit("Git LFS did not fetch real file content: " + ", ".join(pointer_files))


def download_with_git_lfs(output_dir: Path, allow_patterns: list[str]) -> None:
    if not (output_dir / ".git").is_dir():
        subprocess.run(["git", "clone", "--filter=blob:none", "--no-checkout", REPO_URL, str(output_dir)], check=True)

    subprocess.run(["git", "lfs", "install", "--local"], cwd=output_dir, check=True)
    include = ",".join(allow_patterns)
    subprocess.run(["git", "lfs", "pull", "--include", include], cwd=output_dir, check=True)
    subprocess.run(
        ["git", "checkout", "HEAD", "--", "exp", "data/lang_bpe_500", "test_wavs", "README.md"],
        cwd=output_dir,
        check=True,
    )


def is_lfs_pointer(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size > 1024:
        return False
    text = path.read_text(encoding="utf-8", errors="ignore")
    return "version https://git-lfs.github.com/spec" in text or text.strip() == "pretrained.pt"


if __name__ == "__main__":
    main()
