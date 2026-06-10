from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.triton_asr.custom_beam_decode import build_word_ngram_lm, save_word_ngram_lm


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = ROOT / "models" / "triton_domain_word_ngram_lm.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a word n-gram LM JSON for N-best ASR rescoring.")
    parser.add_argument("--text", type=Path, required=True, help="UTF-8 text corpus, one sentence or phrase per line.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--order", type=int, default=3)
    parser.add_argument("--weight", type=float, default=0.25)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    lines = [
        line.strip()
        for line in args.text.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    lm = build_word_ngram_lm(lines, order=args.order, weight=args.weight)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_word_ngram_lm(lm, args.output)
    print(
        json.dumps(
            {
                "input": str(args.text),
                "output": str(args.output),
                "order": lm.order,
                "weight": lm.weight,
                "ngram_count": len(lm.ngram_scores),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
