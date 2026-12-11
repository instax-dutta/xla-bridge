# SPDX-License-Identifier: Apache-2.0
"""CPU self-checks for drift_probe (Gate G3 hidden-state & logit attribution)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from drift_probe import _step_metrics, run_probe  # noqa: E402


def _tiny_qwen() -> Qwen3ForCausalLM:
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


class DriftProbeTests(unittest.TestCase):
    def test_step_metrics_zero_and_perturbed(self) -> None:
        ref_l = torch.tensor([3.0, 2.0, 0.5])
        ref_h = torch.tensor([1.0, -2.0, 0.5, 0.0])
        same = _step_metrics(ref_l.unsqueeze(0), ref_h.unsqueeze(0), ref_l, ref_h)
        self.assertEqual(same["hidden_l2_diff_vs_ref"], 0.0)
        self.assertEqual(same["hidden_max_abs_vs_ref"], 0.0)
        self.assertEqual(same["signed_perturbation"], 0.0)

        tgt_l = torch.tensor([2.5, 2.7, 0.5])
        tgt_h = torch.tensor([1.5, -2.0, 0.5, 0.0])
        diff = _step_metrics(tgt_l.unsqueeze(0), tgt_h.unsqueeze(0), ref_l, ref_h)
        self.assertAlmostEqual(diff["hidden_l2_diff_vs_ref"], 0.5, places=5)
        self.assertAlmostEqual(diff["hidden_max_abs_vs_ref"], 0.5, places=5)
        self.assertAlmostEqual(diff["signed_perturbation"], -1.2, places=5)

    def test_run_probe_cpu_parity_across_treatments(self) -> None:
        model = _tiny_qwen()
        result = run_probe(
            model,
            [1, 2, 3, 4],
            tokens=4,
            treatments=["c_kv", "c_kv_compiled", "c_last"],
            batch=2,
            device="cpu",
        )
        self.assertEqual(len(result["ref_ids"]), 4)
        for tr in ("c_kv", "c_kv_compiled", "c_last"):
            comp = result["comparisons"][tr]
            self.assertIsNone(comp["first_divergence"])
            self.assertLess(comp["max_hidden_abs_diff"], 1e-4)
            self.assertEqual(len(comp["steps"]), 4)


if __name__ == "__main__":
    unittest.main()
