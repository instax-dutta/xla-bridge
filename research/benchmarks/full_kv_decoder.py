# SPDX-License-Identifier: Apache-2.0
"""Research-only device-resident full-KV greedy decoder (treatment C).

Matched to `no_kv_decoder.greedy_decode_fixed_window`: same token selection
(argmax on device), same no-CPU-round-trip decode loop, same optional sync
hook. The difference is the cache: a preallocated `StaticCache` lives on the
device for the whole run, so this is the cache baseline that D and E are
compared against.

The decode loop is a Python loop over single-token forwards, matching the
no-KV path. It is not a fused autoregressive kernel.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch


def _model_dtype(model: Any) -> torch.dtype:
    for param in model.parameters():
        return param.dtype
    return getattr(model.config, "dtype", None) or torch.float32


def _static_cache(
    config: Any,
    batch: int,
    max_cache_len: int,
    *,
    dtype: torch.dtype | None = None,
    device: torch.device | None = None,
) -> Any:
    from transformers import StaticCache

    try:
        cache = StaticCache(
            config=config,
            max_cache_len=max_cache_len,
            max_batch_size=batch,
        )
    except TypeError:  # older signature without max_batch_size
        cache = StaticCache(config=config, max_cache_len=max_cache_len)

    if (
        dtype is not None
        and device is not None
        and hasattr(cache, "early_initialization")
    ):
        cfg = (
            config.get_text_config(decoder=True)
            if hasattr(config, "get_text_config")
            else config
        )
        num_kv_heads = getattr(cfg, "num_key_value_heads", cfg.num_attention_heads)
        head_dim = getattr(cfg, "head_dim", None) or (
            cfg.hidden_size // cfg.num_attention_heads
        )
        cache.early_initialization(batch, num_kv_heads, head_dim, dtype, device)
    return cache


def greedy_decode_full_kv(
    model: Any,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None,
    max_new_tokens: int,
    eos_token_id: int | None = None,
    pad_token_id: int = 0,
    sync: Callable[[], None] | None = None,
    cache: Any | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate with a device-resident KV cache.

    Returns (generated_ids, finished). `generated_ids` has shape
    (batch, max_new_tokens) and stays on the input device; the caller decides
    when to materialise it to the host.
    """
    with torch.no_grad():
        device = input_ids.device
        batch_size, prompt_len = input_ids.shape
        total_len = prompt_len + max_new_tokens

        if cache is None:
            cache = _static_cache(
                model.config,
                batch_size,
                total_len,
                dtype=_model_dtype(model),
                device=device,
            )

        # Constant-shape mask padded to the cache length, the same pattern
        # generate() uses with a static cache.
        if attention_mask is None:
            full_mask = torch.ones(
                batch_size, total_len, device=device, dtype=torch.long
            )
        else:
            full_mask = torch.zeros(
                batch_size, total_len, device=device, dtype=torch.long
            )
            full_mask[:, :prompt_len] = attention_mask
            full_mask[:, prompt_len:] = 1

        generated = torch.zeros(
            batch_size, max_new_tokens, device=device, dtype=torch.long
        )
        finished = torch.zeros(batch_size, device=device, dtype=torch.bool)
        eos = (
            torch.tensor(eos_token_id, device=device, dtype=torch.long)
            if eos_token_id is not None
            else None
        )

        all_positions = torch.arange(total_len, device=device, dtype=torch.long)
        position = all_positions[:prompt_len]
        logits = model(
            input_ids=input_ids,
            attention_mask=full_mask,
            past_key_values=cache,
            use_cache=True,
            cache_position=position,
        ).logits
        next_token = logits[:, -1, :].argmax(dim=-1)
        if sync is not None:
            sync()

        for step in range(max_new_tokens):
            if eos is not None:
                next_token = torch.where(
                    finished,
                    torch.full_like(next_token, pad_token_id),
                    next_token,
                )
            generated[:, step] = next_token
            if eos is not None:
                finished = finished | (next_token == eos)
            if step + 1 == max_new_tokens:
                break

            pos_idx = prompt_len + step
            position = all_positions[pos_idx : pos_idx + 1]
            logits = model(
                input_ids=next_token.unsqueeze(-1),
                attention_mask=full_mask,
                past_key_values=cache,
                use_cache=True,
                cache_position=position,
            ).logits
            next_token = logits[:, -1, :].argmax(dim=-1)
            if sync is not None:
                sync()

        if sync is not None:
            sync()
        return generated, finished
