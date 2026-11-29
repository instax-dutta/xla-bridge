# SPDX-License-Identifier: Apache-2.0
"""Checksum raw research artifacts and count JSONL statuses."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", default="research/results/raw")
    parser.add_argument(
        "--out", default="research/results/processed/results_manifest.csv"
    )
    args = parser.parse_args()
    raw = Path(args.raw)
    rows = []
    totals: Counter[str] = Counter()
    for path in sorted(raw.iterdir()):
        if not path.is_file():
            continue
        counts: Counter[str] = Counter()
        records = 0
        if path.suffix == ".jsonl":
            for line in path.read_text(errors="ignore").splitlines():
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                records += 1
                counts[str(record.get("status", "unknown"))] += 1
                totals[str(record.get("status", "unknown"))] += 1
        rows.append(
            {
                "file": path.name,
                "bytes": path.stat().st_size,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "records": records,
                "ok": counts["ok"],
                "started": counts["started"],
                "timeout": counts["timeout"],
                "error": counts["error"],
            }
        )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "file",
                "bytes",
                "sha256",
                "records",
                "ok",
                "started",
                "timeout",
                "error",
            ],
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {out} ({len(rows)} files)")
    print("statuses:", dict(sorted(totals.items())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
