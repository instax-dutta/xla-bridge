# SPDX-License-Identifier: Apache-2.0
"""Aggregate raw JSONL runs into a summary CSV and print parity evidence.

    python research/benchmarks/aggregate.py

Every row in the CSV traces back to records in research/results/raw/runs.jsonl.
Failed and timed-out runs are counted separately, never dropped silently.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "research/results/raw"
OUT = RAW.parent / "processed/summary.csv"


def _load(path: Path) -> list[dict]:
    out = []
    for line in path.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def _q(values: list[float], q: float) -> float:
    ordered = sorted(values)
    if len(ordered) < 2:
        return ordered[0] if ordered else 0.0
    pos = q * (len(ordered) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(RAW / "runs.jsonl"))
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    runs_path = Path(args.runs)
    out_path = Path(args.out)
    runs = _load(runs_path)
    statuses: dict[str, int] = defaultdict(int)
    for r in runs:
        statuses[str(r.get("status"))] += 1
    print("statuses:", dict(sorted(statuses.items())))

    groups: dict[tuple[int, int, int, str, str, str], list[dict]] = defaultdict(list)
    firsts: dict[tuple[int, int, int, str, str, str], float] = {}
    for r in runs:
        if r.get("status") != "ok":
            continue
        key = (
            int(r["prompt_len"]),
            int(r["requested_new_tokens"]),
            int(r.get("batch_size", 1)),
            str(r.get("precision", "bfloat16")),
            str(r.get("matmul_precision", "medium")),
            r["treatment"],
        )
        if r.get("phase") == "measured":
            groups[key].append(r)
        elif r.get("phase") == "first":
            firsts[key] = float(r["latency_s"])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "prompt_len", "new_tokens", "batch_size", "precision",
        "matmul_precision", "treatment", "n", "median_latency_s",
        "iqr_latency_s", "min_latency_s", "max_latency_s", "median_tok_s",
        "median_peak_bytes", "first_call_s",
    ]
    with out_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for key in sorted(groups):
            rs = groups[key]
            lat = [float(r["latency_s"]) for r in rs]
            tps = [float(r["tokens_per_s"]) for r in rs if r.get("tokens_per_s")]
            mem = [float(r["peak_mem_bytes"]) for r in rs if r.get("peak_mem_bytes")]
            writer.writerow({
                "prompt_len": key[0],
                "new_tokens": key[1],
                "batch_size": key[2],
                "precision": key[3],
                "matmul_precision": key[4],
                "treatment": key[5],
                "n": len(rs),
                "median_latency_s": round(st.median(lat), 4),
                "iqr_latency_s": round(_q(lat, 0.75) - _q(lat, 0.25), 4),
                "min_latency_s": round(min(lat), 4),
                "max_latency_s": round(max(lat), 4),
                "median_tok_s": round(st.median(tps), 3) if tps else "",
                "median_peak_bytes": int(st.median(mem)) if mem else "",
                "first_call_s": round(firsts.get(key, float("nan")), 4)
                if key in firsts else "",
            })
    print(f"wrote {out_path} ({len(groups)} cells)")

    gen: dict[tuple[int, int, int, str, str], dict[str, list[int]]] = defaultdict(dict)
    for r in runs:
        if r.get("status") == "ok" and r.get("phase") == "measured":
            key = (
                int(r["prompt_len"]),
                int(r["requested_new_tokens"]),
                int(r.get("batch_size", 1)),
                str(r.get("precision", "bfloat16")),
                str(r.get("matmul_precision", "medium")),
            )
            gen[key][r["treatment"]] = r["generated_ids"]
    print("\nparity against native default (a):")
    for key in sorted(gen):
        base = gen[key].get("a")
        if not base:
            continue
        for other in sorted(gen[key]):
            if other == "a":
                continue
            ours = gen[key][other]
            div = next(
                (
                    i
                    for i, (x, y) in enumerate(zip(base, ours, strict=False))
                    if x != y
                ),
                None if len(base) == len(ours) else min(len(base), len(ours)),
            )
            verdict = "MATCH" if div is None else f"div={div}"
            print(
                f"  {key[0]}x{key[1]} batch={key[2]} {key[3]}/{key[4]} "
                f"a vs {other}: {verdict}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
