# SPDX-License-Identifier: Apache-2.0
"""CPU self-checks for full_kv_decoder (treatment c_kv / c_kv_compiled)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from full_kv_decoder import greedy_decode_full_kv  # noqa: E402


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


class FullKVDecoderTests(unittest.TestCase):
    def test_matches_hf_generate_batch1(self) -> None:
        model = _tiny_qwen()
        ids = torch.tensor([[1, 3, 5, 7]])
        mask = torch.ones_like(ids)
        hf_out = model.generate(
            input_ids=ids,
            attention_mask=mask,
            max_new_tokens=5,
            do_sample=False,
            use_cache=True,
        )[:, ids.shape[1] :]
        kv_out, finished = greedy_decode_full_kv(model, ids, mask, 5)
        self.assertTrue(torch.equal(hf_out, kv_out))
        self.assertFalse(finished.any())

    def test_matches_hf_generate_batch2(self) -> None:
        model = _tiny_qwen()
        ids = torch.tensor([[1, 3, 5, 7], [1, 3, 5, 7]])
        mask = torch.ones_like(ids)
        hf_out = model.generate(
            input_ids=ids,
            attention_mask=mask,
            max_new_tokens=4,
            do_sample=False,
            use_cache=True,
        )[:, ids.shape[1] :]
        kv_out, _ = greedy_decode_full_kv(model, ids, mask, 4)
        self.assertTrue(torch.equal(hf_out, kv_out))


if __name__ == "__main__":
    unittest.main()
