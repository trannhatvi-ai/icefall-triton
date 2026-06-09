from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TOKENS = ROOT / "models" / "hf_direct_test" / "onnx" / "tokens.txt"
DEFAULT_BASELINE_JSON = ROOT / "benchmark" / "outputs" / "peoples_speech_triton_wer_results.json"
DEFAULT_OUTPUT = ROOT / "models" / "triton_domain_ngram_lm.json"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.triton_asr.custom_beam_decode import (  # noqa: E402
    build_token_ngram_lm,
    load_tokens,
    save_token_ngram_lm,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a token n-gram LM JSON for the custom Triton beam decoder.")
    parser.add_argument("--tokens", type=Path, default=DEFAULT_TOKENS)
    parser.add_argument("--baseline-json", type=Path, default=DEFAULT_BASELINE_JSON)
    parser.add_argument("--text", type=Path, action="append", default=[], help="Extra UTF-8 corpus text file.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--corpus-output", type=Path, help="Optional normalized corpus text output.")
    parser.add_argument("--order", type=int, default=3)
    parser.add_argument("--weight", type=float, default=0.35)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    token_to_id = {token: token_id for token_id, token in load_tokens(args.tokens).items()}
    lines = collect_corpus_lines(args.baseline_json, args.text)
    lm = build_token_ngram_lm(lines, token_to_id, order=args.order, weight=args.weight)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_token_ngram_lm(lm, args.output)
    if args.corpus_output:
        args.corpus_output.parent.mkdir(parents=True, exist_ok=True)
        args.corpus_output.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(json.dumps({
        "output": str(args.output),
        "corpus_lines": len(lines),
        "ngram_count": len(lm.ngram_scores),
        "order": lm.order,
        "weight": lm.weight,
    }, ensure_ascii=False, indent=2))


def collect_corpus_lines(baseline_json: Path, text_files: list[Path]) -> list[str]:
    lines: list[str] = []
    if baseline_json.is_file():
        payload = json.loads(baseline_json.read_text(encoding="utf-8"))
        for row in payload.get("rows", []):
            reference = str(row.get("reference", "")).strip()
            if reference:
                lines.append(reference)
    for path in text_files:
        for line in path.read_text(encoding="utf-8").splitlines():
            value = line.strip()
            if value:
                lines.append(value)
    return list(dict.fromkeys(lines))


if __name__ == "__main__":
    main()
