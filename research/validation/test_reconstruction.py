# SPDX-License-Identifier: Apache-2.0
"""CPU self-checks for residual-to-KV reconstruction and the matched KV decoder.

Uses a tiny randomly initialised Qwen3 so the checks run without downloading
weights. Exactness is asserted on the algebraic identity, not on pretrained
quality.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

BENCH = Path(__file__).resolve().parents[1] / "benchmarks"
sys.path.insert(0, str(BENCH))

from full_kv_decoder import greedy_decode_full_kv  # noqa: E402
from no_kv_decoder import greedy_decode_fixed_window  # noqa: E402
from reconstruction_verifier import reconstruct, verify  # noqa: E402


def tiny_model():
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(0)
    config = Qwen3Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=128,
    )
    return Qwen3ForCausalLM(config).eval()


class ReconstructionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.model = tiny_model()
        torch.manual_seed(1)
        cls.ids = torch.randint(0, 128, (1, 9))

    def test_reconstruction_is_exact_for_every_layer(self) -> None:
        result = verify(self.model, self.ids, dtype_name="float32")
        self.assertTrue(result["all_k_exact"], result["per_layer"])
        self.assertTrue(result["all_v_exact"], result["per_layer"])
        self.assertEqual(result["layers_checked"], 3)

    def test_k_norm_is_required(self) -> None:
        result = verify(self.model, self.ids, dtype_name="float32")
        self.assertTrue(result["k_norm_required"])
        self.assertGreater(result["per_layer"][0]["k_max_abs_without_k_norm"], 0.0)

    def test_layer_residuals_differ(self) -> None:
        result = verify(self.model, self.ids, dtype_name="float32")
        self.assertTrue(result["residuals_differ_across_layers"])

    def test_padded_prompt_uses_position_ids(self) -> None:
        mask = torch.tensor([[0, 0, 1, 1, 1, 1, 1, 1, 1]])
        ids = torch.randint(0, 128, (1, 9))
        position_ids = (mask.cumsum(-1) - 1).clamp_min(0)
        result = verify(
            self.model, ids, attention_mask=mask, position_ids=position_ids,
            dtype_name="float32",
        )
        self.assertTrue(result["all_k_exact"], result["per_layer"])

    def test_missing_k_norm_changes_keys(self) -> None:
        captured, _, _ = __import__(
            "reconstruction_verifier"
        ).capture(self.model, self.ids, None)
        pos = torch.arange(self.ids.shape[1])[None]
        with_norm, _ = reconstruct(self.model, captured[0], 0, pos, True)
        without, _ = reconstruct(self.model, captured[0], 0, pos, False)
        self.assertGreater((with_norm - without).abs().max().item(), 0.0)


class FullKvDecoderTests(unittest.TestCase):
    def test_matches_no_kv_decoder_tokens(self) -> None:
        model = tiny_model()
        torch.manual_seed(2)
        ids = torch.randint(0, 128, (1, 6))
        mask = torch.ones_like(ids)

        cached, _ = greedy_decode_full_kv(model, ids, mask, 4)
        window, _ = greedy_decode_fixed_window(model, ids, mask, 4, None, 0)
        self.assertEqual(cached[0].tolist(), window[0, -4:].tolist())

    def test_generated_tokens_stay_on_device(self) -> None:
        model = tiny_model()
        ids = torch.randint(0, 128, (1, 5))
        out, _ = greedy_decode_full_kv(model, ids, torch.ones_like(ids), 3)
        self.assertEqual(out.device, ids.device)
        self.assertEqual(out.shape, (1, 3))


if __name__ == "__main__":
    unittest.main()
