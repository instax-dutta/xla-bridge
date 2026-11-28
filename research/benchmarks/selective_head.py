# SPDX-License-Identifier: Apache-2.0
"""Decision-gated top-K FP32 lm_head rescue baseline.

Implements the correction from Du et al., "Greedy Decoding Is Not
Precision-Invariant" (arXiv:2609.26621), as a small compile-friendly primitive.
The top-K correction is computed every step; only low-margin steps use it. This
is not yet the paper's selective-compute implementation and is not wired into
the TPU matrix driver.
"""

from __future__ import annotations

import torch


def topk_fp32_rescue(
    logits: torch.Tensor,
    hidden: torch.Tensor,
    lm_head_weight: torch.Tensor,
    *,
    threshold: float = 1e-3,
    k: int = 8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (token ids, trigger mask, native top-two margin).

    Safe steps keep the native argmax. Low-margin steps use an FP32 correction
    for the top-K vocabulary rows, quantize it into fixed-width bins, and break
    equal-bin ties by smallest token id. The correction is computed on every
    step to avoid a data-dependent branch. The threshold must be calibrated for
    the target model, precision, and backend.
    """
    if threshold <= 0:
        raise ValueError("threshold must be positive")
    if k < 2:
        raise ValueError("k must be at least 2")
    if logits.ndim != 2 or hidden.ndim != 2 or lm_head_weight.ndim != 2:
        raise ValueError("expected logits/hidden [batch, dim] and weight [vocab, dim]")
    if logits.shape[0] != hidden.shape[0]:
        raise ValueError("logits and hidden batch sizes differ")
    if lm_head_weight.shape[1] != hidden.shape[1]:
        raise ValueError("lm_head weight and hidden dimensions differ")
    if k > logits.shape[1]:
        raise ValueError("k exceeds vocabulary size")

    values, ids = logits.float().topk(k, dim=-1)
    margin = values[:, 0] - values[:, 1]
    batch = hidden.shape[0]
    selected = lm_head_weight.index_select(0, ids.reshape(-1)).reshape(
        batch, k, lm_head_weight.shape[1]
    )
    corrected = torch.einsum("bd,bkd->bk", hidden.float(), selected.float())
    bins = torch.round(corrected / threshold)
    best_bin = bins.max(dim=-1, keepdim=True).values
    tied = bins == best_bin
    canonical = ids.masked_fill(~tied, logits.shape[1]).min(dim=-1).values
    triggered = margin < threshold
    chosen = torch.where(triggered, canonical, ids[:, 0])
    return chosen, triggered, margin
