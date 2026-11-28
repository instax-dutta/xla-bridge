# SPDX-License-Identifier: Apache-2.0
"""CPU self-checks for the margin-gated rescue baseline."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from selective_head import topk_fp32_rescue  # noqa: E402
from tie_audit import audit, first_divergence  # noqa: E402


class SelectiveHeadTests(unittest.TestCase):
    def test_safe_step_keeps_native_argmax(self) -> None:
        logits = torch.tensor([[3.0, 1.0, 0.0]])
        hidden = torch.zeros(1, 2)
        weight = torch.zeros(3, 2)
        chosen, triggered, margin = topk_fp32_rescue(
            logits, hidden, weight, threshold=0.125, k=2
        )
        self.assertEqual(chosen.tolist(), [0])
        self.assertEqual(triggered.tolist(), [False])
        self.assertEqual(margin.item(), 2.0)

    def test_low_margin_uses_fp32_topk_and_canonical_tie_break(self) -> None:
        logits = torch.tensor([[1.0, 1.0, 0.0]])
        hidden = torch.tensor([[1.0, 0.0]])
        weight = torch.tensor([[0.0, 0.0], [2.0, 0.0], [0.0, 0.0]])
        chosen, triggered, _ = topk_fp32_rescue(
            logits, hidden, weight, threshold=0.125, k=2
        )
        self.assertEqual(chosen.tolist(), [1])
        self.assertEqual(triggered.tolist(), [True])

        chosen, _, _ = topk_fp32_rescue(
            logits, hidden, torch.zeros_like(weight), threshold=0.125, k=2
        )
        self.assertEqual(chosen.tolist(), [0])

    def test_invalid_parameters_fail(self) -> None:
        logits = torch.zeros(1, 3)
        hidden = torch.zeros(1, 2)
        weight = torch.zeros(3, 2)
        with self.assertRaises(ValueError):
            topk_fp32_rescue(logits, hidden, weight, threshold=0)
        with self.assertRaises(ValueError):
            topk_fp32_rescue(logits, hidden, weight, k=1)


class TieAuditTests(unittest.TestCase):
    def test_first_divergence_and_thresholds(self) -> None:
        import json
        import tempfile

        payload = {
            "prompt": "synthetic",
            "prompt_len": 2,
            "new_tokens": 3,
            "native_ids": [1, 2, 3],
            "compiled_ids": [1, 4, 3],
            "native_top1_matches_scores": True,
            "native_steps": [{"gap": 1.0}, {"gap": 0.125}, {"gap": 0.0}],
            "compiled_steps": [{"gap": 1.0}, {"gap": 0.25}, {"gap": 0.0}],
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "probe.json"
            path.write_text(json.dumps(payload))
            result = audit(path)
        self.assertEqual(result["first_divergence"], 1)
        self.assertEqual(result["thresholds"]["0.125"]["steps"], 2)
        self.assertTrue(result["thresholds"]["0.125"]["first_divergence_flagged"])
        self.assertEqual(first_divergence([1, 2], [1, 2]), None)
        with self.assertRaises(ValueError):
            first_divergence([1], [1, 2])


if __name__ == "__main__":
    unittest.main()
