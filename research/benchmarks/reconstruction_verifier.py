# SPDX-License-Identifier: Apache-2.0
"""Residual-to-KV reconstruction verifier (Stage 2 gate).

Runs one cached forward pass, captures the residual stream entering every
decoder layer, rebuilds each layer's K/V from that residual, and compares
against what the model actually wrote into its KV cache.

This is the CPU/TPU confirmation of KV-Direct Eq 13-14 for Qwen3, whose
attention applies a per-head `k_norm` between the key projection and RoPE.

Usage (CPU gate, no TPU needed):

    python research/benchmarks/reconstruction_verifier.py --dtype float32

Usage (on the TPU, after the runtime gate):

    python research/benchmarks/reconstruction_verifier.py \
        --dtype bfloat16 --device tpu \
        --out research/results/raw/reconstruction_v5e1.jsonl
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
from checkpoint_audit import audit, from_hf_config

DEFAULT_MODEL = "Qwen/Qwen3-0.6B"
DEFAULT_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"


def decoder_layers(model: Any) -> Any:
    """Return the ModuleList of decoder layers for a causal LM or bare model."""
    base = getattr(model, "model", model)
    layers = getattr(base, "layers", None)
    if layers is None:
        raise AttributeError("model has no .layers; expected a Qwen3-style decoder")
    return layers


def cache_tensors(cache: Any, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Read (keys, values) for one layer across transformers cache layouts."""
    layers = getattr(cache, "layers", None)
    if layers is not None:
        return layers[layer_idx].keys, layers[layer_idx].values
    return cache.key_cache[layer_idx], cache.value_cache[layer_idx]


def capture(
    model: Any,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None,
    position_ids: torch.Tensor | None = None,
) -> tuple[dict[int, torch.Tensor], Any, torch.Tensor]:
    """Run one cached prefill and capture the residual entering each layer."""
    from transformers import StaticCache

    layers = decoder_layers(model)
    captured: dict[int, torch.Tensor] = {}
    handles = [
        layer.register_forward_pre_hook(
            lambda _m, args, idx=idx: captured.__setitem__(idx, args[0].detach())
        )
        for idx, layer in enumerate(layers)
    ]
    seq_len = input_ids.shape[1]
    cache = StaticCache(
        config=model.config, max_cache_len=seq_len, max_batch_size=input_ids.shape[0]
    )
    if position_ids is None:
        position_ids = torch.arange(seq_len, device=input_ids.device)[None]
    try:
        with torch.no_grad():
            logits = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=cache,
                use_cache=True,
                cache_position=torch.arange(seq_len, device=input_ids.device),
            ).logits
    finally:
        for handle in handles:
            handle.remove()
    return captured, cache, logits


def reconstruct(
    model: Any,
    residual: torch.Tensor,
    layer_idx: int,
    position_ids: torch.Tensor,
    use_k_norm: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rebuild this layer's K/V from the residual entering the layer."""
    from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

    layer = decoder_layers(model)[layer_idx]
    attn = layer.self_attn
    hidden = layer.input_layernorm(residual)
    batch, seq_len, _ = hidden.shape
    kv_heads = model.config.num_key_value_heads
    head_dim = model.config.head_dim

    def project(weight: torch.Tensor) -> torch.Tensor:
        return (
            (hidden @ weight.t())
            .view(batch, seq_len, kv_heads, head_dim)
            .transpose(1, 2)
        )

    keys = project(attn.k_proj.weight)
    if use_k_norm and hasattr(attn, "k_norm"):
        keys = attn.k_norm(keys)
    values = project(attn.v_proj.weight)

    base = getattr(model, "model", model)
    cos, sin = base.rotary_emb(residual, position_ids)
    keys, _ = apply_rotary_pos_emb(keys, keys, cos, sin)
    return keys, values


def _max_rel(a: torch.Tensor, b: torch.Tensor) -> float:
    scale = b.abs().max().clamp_min(1e-12)
    return ((a - b).abs().max() / scale).item()


def verify(
    model: Any,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
    dtype_name: str = "bfloat16",
) -> dict:
    """Compare reconstructed K/V against the cache, layer by layer."""
    seq_len = input_ids.shape[1]
    captured, cache, logits = capture(model, input_ids, attention_mask, position_ids)
    if position_ids is None:
        position_ids = torch.arange(seq_len, device=input_ids.device)[None]

    results = []
    for idx in range(len(captured)):
        cached_k, cached_v = cache_tensors(cache, idx)
        cached_k = cached_k[:, :, :seq_len, :]
        cached_v = cached_v[:, :, :seq_len, :]
        recon_k, recon_v = reconstruct(model, captured[idx], idx, position_ids)
        recon_k_plain, _ = reconstruct(
            model, captured[idx], idx, position_ids, use_k_norm=False
        )
        results.append(
            {
                "layer": idx,
                "k_max_abs": (recon_k - cached_k).abs().max().item(),
                "v_max_abs": (recon_v - cached_v).abs().max().item(),
                "k_max_rel": _max_rel(recon_k, cached_k),
                "v_max_rel": _max_rel(recon_v, cached_v),
                "k_bitwise_equal": bool(torch.equal(recon_k, cached_k)),
                "v_bitwise_equal": bool(torch.equal(recon_v, cached_v)),
                "k_max_abs_without_k_norm": (recon_k_plain - cached_k)
                .abs()
                .max()
                .item(),
            }
        )

    distinct = [
        (captured[a] - captured[b]).abs().max().item()
        for a in range(len(captured))
        for b in range(a + 1, len(captured))
    ]
    summary = {
        "utc": datetime.now(UTC).isoformat(),
        "model": getattr(model.config, "_name_or_path", None),
        "dtype": dtype_name,
        "device": str(input_ids.device),
        "seq_len": seq_len,
        "layers_checked": len(results),
        "k_max_abs": max(r["k_max_abs"] for r in results),
        "v_max_abs": max(r["v_max_abs"] for r in results),
        "all_k_exact": all(r["k_max_abs"] == 0.0 for r in results),
        "all_v_exact": all(r["v_max_abs"] == 0.0 for r in results),
        "k_norm_required": all(
            r["k_max_abs_without_k_norm"] > 0.0 for r in results
        ),
        "residuals_differ_across_layers": max(distinct) > 0.0 if distinct else False,
        "max_pairwise_residual_diff": max(distinct) if distinct else 0.0,
        "logits_sha": None,
        "bytes": audit(from_hf_config(model.config.to_dict(), dtype_name)),
        "per_layer": results,
    }
    summary["logits_sha"] = str(hash(tuple(logits.flatten()[:32].tolist())))
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--revision", default=DEFAULT_REVISION)
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    ap.add_argument("--device", default="cpu", choices=["cpu", "tpu"])
    ap.add_argument("--prompt", default="The residual stream is all you need.")
    ap.add_argument("--prompt-name", help="use a fixture from run_matrix.PROMPTS")
    ap.add_argument("--prompt-file")
    ap.add_argument("--left-pad", type=int, default=0)
    ap.add_argument("--out")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    text = Path(args.prompt_file).read_text() if args.prompt_file else args.prompt
    if args.prompt_name:
        from run_matrix import PROMPTS

        text = PROMPTS[args.prompt_name]
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    encoded = tokenizer(text, return_tensors="pt")
    input_ids = encoded["input_ids"]
    attention_mask = encoded.get("attention_mask")

    if args.left_pad:
        pad = torch.full((1, args.left_pad), tokenizer.pad_token_id, dtype=torch.long)
        input_ids = torch.cat([pad, input_ids], dim=1)
        mask = torch.cat(
            [torch.zeros(1, args.left_pad, dtype=torch.long), attention_mask], dim=1
        )
        attention_mask = mask
    else:
        mask = attention_mask

    dtype = getattr(torch, args.dtype)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, revision=args.revision, dtype=dtype, device_map=args.device
    ).eval()

    if args.device == "cpu":
        device = torch.device("cpu")
    else:
        device = torch.accelerator.current_accelerator()

    if mask is not None:
        position_ids = (mask.cumsum(-1) - 1).clamp_min(0)
    else:
        position_ids = torch.arange(input_ids.shape[1])[None]
    input_ids = input_ids.to(device)
    mask = mask.to(device) if mask is not None else None
    position_ids = position_ids.to(device)

    result = verify(model, input_ids, mask, position_ids, args.dtype)
    print(json.dumps({k: v for k, v in result.items() if k != "per_layer"}, indent=2))
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("a") as fh:
            fh.write(json.dumps(result) + "\n")
        print(f"appended {out}")
    return 0 if result["all_k_exact"] and result["all_v_exact"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
