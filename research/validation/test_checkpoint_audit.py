# SPDX-License-Identifier: Apache-2.0
"""CPU self-checks for the residual-checkpoint byte accounting."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from checkpoint_audit import (  # noqa: E402
    PAPER_SHAPES,
    Shape,
    audit,
    from_hf_config,
    kv_bytes_per_token,
    one_vector_bytes_per_token,
    per_layer_checkpoint_bytes_per_token,
)


class ByteAccountingTests(unittest.TestCase):
    def test_qwen3_0_6b_numbers(self) -> None:
        shape = PAPER_SHAPES["Qwen3-0.6B"]
        self.assertEqual(kv_bytes_per_token(shape), 114_688)
        self.assertEqual(per_layer_checkpoint_bytes_per_token(shape), 57_344)
        self.assertEqual(one_vector_bytes_per_token(shape), 2_048)
        result = audit(shape)
        self.assertEqual(result["ratio_per_layer"], 2.0)
        self.assertEqual(result["ratio_one_vector"], 56.0)

    def test_gemma3_4b_per_layer_checkpoints_exceed_kv(self) -> None:
        result = audit(PAPER_SHAPES["Gemma3-4B"])
        self.assertEqual(result["kv_bytes_per_token"], 139_264)
        self.assertEqual(result["per_layer_checkpoint_bytes_per_token"], 174_080)
        self.assertFalse(result["per_layer_is_smaller"])

    def test_dtype_scaling(self) -> None:
        shape = Shape(layers=4, hidden=64, kv_heads=2, head_dim=8, dtype="float32")
        self.assertEqual(kv_bytes_per_token(shape), 2 * 4 * 2 * 8 * 4)

    def test_from_hf_config_handles_text_config(self) -> None:
        shape = from_hf_config(
            {
                "text_config": {
                    "hidden_size": 128,
                    "num_hidden_layers": 2,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 1,
                    "head_dim": 32,
                }
            }
        )
        self.assertEqual((shape.layers, shape.hidden, shape.kv_heads), (2, 128, 1))
        self.assertEqual(shape.head_dim, 32)

    def test_head_dim_falls_back_to_hidden_over_heads(self) -> None:
        shape = from_hf_config(
            {
                "hidden_size": 128,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 4,
            }
        )
        self.assertEqual(shape.head_dim, 32)


if __name__ == "__main__":
    unittest.main()
