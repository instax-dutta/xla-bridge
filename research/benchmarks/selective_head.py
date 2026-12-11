# SPDX-License-Identifier: Apache-2.0
"""Decision-gated top-K FP32 lm_head rescue baseline.

Implements the correction from Du et al., "Greedy Decoding Is Not
Precision-Invariant" (arXiv:2609.26621), as a small compile-friendly primitive.
The top-K correction is computed every step; only low-margin steps use it. This
is not the paper's selective-compute implementation. The TPU matrix driver uses
it as treatment `c_rescue`; `c_last` isolates the last-token head optimization.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
from transformers.modeling_outputs import CausalLMOutputWithPast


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


class LastTokenModel(nn.Module):
    """Decoder HF model that computes logits only for the final token."""

    def __init__(self, model: Any) -> None:
        super().__init__()
        if not hasattr(model, "model") or not hasattr(model, "lm_head"):
            raise TypeError(
                "LastTokenModel requires a decoder HF model with .model and .lm_head"
            )
        self.model = model

    def _last_hidden(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        **kwargs: Any,
    ) -> torch.Tensor:
        kwargs.pop("output_hidden_states", None)
        kwargs.pop("return_dict", None)
        kwargs.pop("use_cache", None)
        outputs = self.model.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
            return_dict=True,
            **kwargs,
        )
        return outputs.last_hidden_state[:, -1, :]

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        **kwargs: Any,
    ) -> CausalLMOutputWithPast:
        want_hidden = bool(kwargs.get("output_hidden_states", False))
        hidden = self._last_hidden(input_ids, attention_mask, **kwargs)
        logits = self.model.lm_head(hidden)
        if want_hidden:
            return CausalLMOutputWithPast(
                logits=logits.unsqueeze(1),
                hidden_states=(hidden.unsqueeze(1),),
            )
        return CausalLMOutputWithPast(logits=logits.unsqueeze(1))


class SelectiveHeadModel(LastTokenModel):
    """Last-token decoder with a decision-gated top-K FP32 lm_head.

    The returned logits are decision logits for the fixed-window decoder: when
    rescue triggers, the chosen row is raised above the native maximum so the
    decoder's ordinary argmax selects it. Safe rows keep their native logits.
    """

    def __init__(self, model: Any, *, threshold: float = 0.125, k: int = 8) -> None:
        super().__init__(model)
        self.threshold = threshold
        self.k = k

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        **kwargs: Any,
    ) -> CausalLMOutputWithPast:
        hidden = self._last_hidden(input_ids, attention_mask, **kwargs)
        logits = self.model.lm_head(hidden)
        chosen, triggered, _ = topk_fp32_rescue(
            logits,
            hidden,
            self.model.lm_head.weight,
            threshold=self.threshold,
            k=self.k,
        )
        chosen_mask = torch.nn.functional.one_hot(
            chosen, num_classes=logits.shape[-1]
        ).bool()
        boost = logits.max(dim=-1, keepdim=True).values + 1.0
        decision_logits = torch.where(
            chosen_mask & triggered[:, None], boost, logits
        )
        return CausalLMOutputWithPast(logits=decision_logits.unsqueeze(1))
