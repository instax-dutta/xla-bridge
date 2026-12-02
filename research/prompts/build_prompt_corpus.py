# SPDX-License-Identifier: Apache-2.0
"""Freeze the prompt fixtures to exact token ids before a hardware session.

Run on any machine with the pinned tokenizer available. The output is
committed, so a later session can prove it used the same token ids even if the
tokenizer library version changed.

    python research/prompts/build_prompt_corpus.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "research" / "benchmarks"))

from run_matrix import MODEL_ID, MODEL_REVISION, PROMPTS  # noqa: E402


def ids_sha(ids: list[int]) -> str:
    return hashlib.sha256(json.dumps(ids).encode()).hexdigest()[:16]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--out", default=str(Path(__file__).with_name("prompt_corpus.jsonl"))
    )
    ap.add_argument("--model", default=MODEL_ID)
    ap.add_argument("--revision", default=MODEL_REVISION)
    args = ap.parse_args()

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    rows = []
    for name in sorted(PROMPTS):
        ids = tokenizer(PROMPTS[name], add_special_tokens=False)["input_ids"]
        round_trip = tokenizer.decode(ids)
        rows.append(
            {
                "prompt": name,
                "model": args.model,
                "model_revision": args.revision,
                "tokenizer_revision": args.revision,
                "add_special_tokens": False,
                "chars": len(PROMPTS[name]),
                "token_count": len(ids),
                "ids_sha": ids_sha(ids),
                "ids": ids,
                "decoded_matches": round_trip == PROMPTS[name],
            }
        )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    for row in rows:
        print(
            f"{row['prompt']:<10} {row['token_count']:>5} tokens  "
            f"sha {row['ids_sha']}  roundtrip {row['decoded_matches']}"
        )
    print(f"wrote {out}")
    return 0 if all(row["decoded_matches"] for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
