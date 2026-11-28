# SPDX-License-Identifier: Apache-2.0
"""CPU self-checks for the margin-gated rescue baseline."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from no_kv_decoder import greedy_decode_fixed_window  # noqa: E402
from selective_head import (  # noqa: E402
    LastTokenModel,
    SelectiveHeadModel,
    topk_fp32_rescue,
)
from tie_audit import audit, first_divergence  # noqa: E402


def tiny_qwen() -> Qwen3ForCausalLM:
    torch.manual_seed(0)
    config = Qwen3Config(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        max_position_embeddings=64,
    )
    return Qwen3ForCausalLM(config).eval()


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


class SelectiveHeadModelTests(unittest.TestCase):
    def test_last_token_wrapper_matches_unwrapped_decoder(self) -> None:
        model = tiny_qwen()
        wrapped = LastTokenModel(model)
        ids = torch.tensor([[1, 2, 3, 4]])
        mask = torch.ones_like(ids)
        expected, _ = greedy_decode_fixed_window(model, ids, mask, 3, None, 0)
        actual, _ = greedy_decode_fixed_window(wrapped, ids, mask, 3, None, 0)
        self.assertTrue(torch.equal(expected, actual))

    def test_safe_wrapper_matches_unwrapped_decoder(self) -> None:
        model = tiny_qwen()
        wrapped = SelectiveHeadModel(model, threshold=1e-9, k=2)
        ids = torch.tensor([[1, 2, 3, 4]])
        mask = torch.ones_like(ids)
        expected, _ = greedy_decode_fixed_window(model, ids, mask, 3, None, 0)
        actual, _ = greedy_decode_fixed_window(wrapped, ids, mask, 3, None, 0)
        self.assertTrue(torch.equal(expected, actual))

    def test_always_triggered_wrapper_runs(self) -> None:
        model = tiny_qwen()
        wrapped = SelectiveHeadModel(model, threshold=1e9, k=2)
        ids = torch.tensor([[1, 2, 3, 4]])
        mask = torch.ones_like(ids)
        full, finished = greedy_decode_fixed_window(wrapped, ids, mask, 3, None, 0)
        self.assertEqual(full.shape, (1, 7))
        self.assertFalse(finished.any())
        self.assertTrue(torch.isfinite(full).all())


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
