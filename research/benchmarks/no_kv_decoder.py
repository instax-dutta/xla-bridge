# SPDX-License-Identifier: Apache-2.0
"""Research-only fixed-buffer, no-KV-cache greedy decoder.

Same algorithm as the legacy `xla_bridge.decode.greedy_decode`, but with no
PyTorch/XLA dependency: the caller supplies the synchronization callable
(`torch.accelerator.synchronize` on TorchTPU, `None` on CPU).

Not imported by the package. Kept separate so the legacy implementation stays
untouched while the experiment runs.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch


def greedy_decode_fixed_window(
    model: Any,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    max_new_tokens: int,
    eos_token_id: int | None,
    pad_token_id: int,
    sync: Callable[[], None] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate `max_new_tokens` tokens in a fixed-shape window.

    The prompt is right-aligned so the logits read at the constant last index
    always belong to the newest token. Each step shifts the window one column
    left and writes the new token at the end: every forward sees the same
    shape, so a backend that compiles per shape compiles once.

    Returns (full_ids, finished). The last `max_new_tokens` columns hold the
    generated tokens.
    """
    with torch.no_grad():
        device = input_ids.device
        batch_size, prompt_len = input_ids.shape
        total_len = prompt_len + max_new_tokens

        full_ids = torch.zeros(
            batch_size, total_len, device=device, dtype=input_ids.dtype
        )
        full_ids[:, -prompt_len:] = input_ids
        full_mask = torch.zeros(
            batch_size, total_len, device=device, dtype=attention_mask.dtype
        )
        full_mask[:, -prompt_len:] = attention_mask

        finished = torch.zeros(batch_size, device=device, dtype=torch.bool)
        eos = (
            torch.tensor(eos_token_id, device=device, dtype=torch.long)
            if eos_token_id is not None
            else None
        )

        for _ in range(max_new_tokens):
            logits = model(input_ids=full_ids, attention_mask=full_mask).logits
            next_token = logits[:, -1, :].argmax(dim=-1)

            if eos is not None:
                next_token = torch.where(
                    finished,
                    torch.full_like(next_token, pad_token_id),
                    next_token,
                )

            # clone(): the slices overlap, which eager PyTorch rejects.
            full_ids[:, :-1] = full_ids[:, 1:].clone()
            full_ids[:, -1] = next_token
            full_mask[:, :-1] = full_mask[:, 1:].clone()
            full_mask[:, -1] = 1

            if eos is not None:
                finished = finished | (next_token == eos)

            if sync is not None:
                sync()

        if sync is not None:
            sync()
        return full_ids, finished
