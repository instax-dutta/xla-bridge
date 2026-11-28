# SPDX-License-Identifier: Apache-2.0
"""Self-check that crossover aggregation keeps batch and precision separate."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


class AggregateTests(unittest.TestCase):
    def test_batch_and_precision_are_part_of_cell_key(self) -> None:
        records = []
        for batch, precision in ((1, "bfloat16"), (2, "bfloat16"), (1, "float32")):
            records.extend(
                [
                    {
                        "status": "ok",
                        "phase": "measured",
                        "prompt_len": 64,
                        "requested_new_tokens": 16,
                        "batch_size": batch,
                        "precision": precision,
                        "matmul_precision": (
                            "highest" if precision == "float32" else "medium"
                        ),
                        "treatment": "c_compiled",
                        "latency_s": 1.0,
                        "tokens_per_s": 16.0,
                        "peak_mem_bytes": 100,
                        "generated_ids": [1] * 16,
                    },
                    {
                        "status": "ok",
                        "phase": "first",
                        "prompt_len": 64,
                        "requested_new_tokens": 16,
                        "batch_size": batch,
                        "precision": precision,
                        "matmul_precision": (
                            "highest" if precision == "float32" else "medium"
                        ),
                        "treatment": "c_compiled",
                        "latency_s": 2.0,
                    },
                ]
            )
        with tempfile.TemporaryDirectory() as tmp:
            runs = Path(tmp) / "runs.jsonl"
            out = Path(tmp) / "summary.csv"
            runs.write_text("\n".join(json.dumps(r) for r in records) + "\n")
            subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "research/benchmarks/aggregate.py"),
                    "--runs",
                    str(runs),
                    "--out",
                    str(out),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            with out.open() as fh:
                rows = list(csv.DictReader(fh))
        self.assertEqual(len(rows), 3)
        self.assertEqual(
            {(int(r["batch_size"]), r["precision"]) for r in rows},
            {(1, "bfloat16"), (2, "bfloat16"), (1, "float32")},
        )


if __name__ == "__main__":
    unittest.main()
