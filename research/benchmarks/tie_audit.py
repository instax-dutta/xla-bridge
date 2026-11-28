# SPDX-License-Identifier: Apache-2.0
"""Audit top-two margins and divergence in logit_probe JSON files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

THRESHOLDS = (0.0, 0.125, 0.25, 0.5, 1.0)


def first_divergence(native: list[int], compiled: list[int]) -> int | None:
    if len(native) != len(compiled):
        raise ValueError("native and compiled token counts differ")
    return next(
        (i for i, (a, b) in enumerate(zip(native, compiled, strict=True)) if a != b),
        None,
    )


def audit(path: Path) -> dict:
    data = json.loads(path.read_text())
    native = data["native_ids"]
    compiled = data["compiled_ids"]
    native_steps = data["native_steps"]
    compiled_steps = data["compiled_steps"]
    if not (len(native) == len(compiled) == len(native_steps) == len(compiled_steps)):
        raise ValueError(f"{path}: token and score counts differ")

    divergence = first_divergence(native, compiled)
    thresholds = {}
    for threshold in THRESHOLDS:
        flagged = [
            i
            for i, (a, b) in enumerate(
                zip(native_steps, compiled_steps, strict=True)
            )
            if min(a["gap"], b["gap"]) <= threshold
        ]
        thresholds[str(threshold)] = {
            "steps": len(flagged),
            "rate": round(len(flagged) / len(native), 6) if native else 0.0,
            "first_divergence_flagged": (
                divergence in flagged if divergence is not None else None
            ),
        }

    return {
        "file": path.name,
        "prompt": data.get("prompt"),
        "prompt_len": data.get("prompt_len"),
        "new_tokens": data.get("new_tokens"),
        "steps": len(native),
        "first_divergence": divergence,
        "native_top1_matches_scores": data.get("native_top1_matches_scores"),
        "thresholds": thresholds,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    results = [audit(path) for path in args.paths]
    text = json.dumps(results, indent=2) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text)
    for result in results:
        print(
            f"{result['file']}: steps={result['steps']} "
            f"divergence={result['first_divergence']} "
            f"near_ties_0.25={result['thresholds']['0.25']['steps']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
