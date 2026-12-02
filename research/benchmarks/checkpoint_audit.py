# SPDX-License-Identifier: Apache-2.0
"""Byte accounting for KV caches versus residual checkpoints.

Pure arithmetic, no torch and no device. The formulas are KV-Direct
Eq 23-25, evaluated twice: once with the paper's one-vector-per-token
accounting and once with the per-layer checkpoints that the paper's own
reconstruction procedure actually requires. See
research/reports/stage0_audit.md for why both numbers are reported.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

DTYPE_BYTES = {
    "float32": 4,
    "float16": 2,
    "bfloat16": 2,
    "int8": 1,
    "int4": 1,  # packed; the caller must divide separately if needed
}


@dataclass(frozen=True)
class Shape:
    """Decoder shape needed for the accounting."""

    layers: int
    hidden: int
    kv_heads: int
    head_dim: int
    dtype: str = "bfloat16"

    @property
    def element_bytes(self) -> int:
        return DTYPE_BYTES[self.dtype]


def kv_bytes_per_token(shape: Shape) -> int:
    """Standard cache: one K and one V vector per layer, per token."""
    return 2 * shape.layers * shape.kv_heads * shape.head_dim * shape.element_bytes


def per_layer_checkpoint_bytes_per_token(shape: Shape) -> int:
    """One residual vector per layer, per token.

    This is what the reconstruction needs: layer l's K/V is rebuilt from the
    residual entering layer l, and those residuals differ per layer.
    """
    return shape.layers * shape.hidden * shape.element_bytes


def one_vector_bytes_per_token(shape: Shape) -> int:
    """The paper's Eq 24 accounting: a single residual vector per token."""
    return shape.hidden * shape.element_bytes


def audit(shape: Shape) -> dict:
    kv = kv_bytes_per_token(shape)
    per_layer = per_layer_checkpoint_bytes_per_token(shape)
    single = one_vector_bytes_per_token(shape)
    return {
        "shape": {
            "layers": shape.layers,
            "hidden": shape.hidden,
            "kv_heads": shape.kv_heads,
            "head_dim": shape.head_dim,
            "dtype": shape.dtype,
        },
        "kv_bytes_per_token": kv,
        "per_layer_checkpoint_bytes_per_token": per_layer,
        "one_vector_bytes_per_token": single,
        "ratio_per_layer": round(kv / per_layer, 3),
        "ratio_one_vector": round(kv / single, 3),
        "per_layer_is_smaller": per_layer < kv,
        "kv_bytes_at_1024_tokens": kv * 1024,
        "per_layer_bytes_at_1024_tokens": per_layer * 1024,
    }


def from_hf_config(config: dict, dtype: str = "bfloat16") -> Shape:
    """Build a Shape from a Hugging Face config dict (or its text_config)."""
    cfg = config.get("text_config", config)
    head_dim = cfg.get("head_dim")
    if head_dim is None:
        head_dim = cfg["hidden_size"] // cfg["num_attention_heads"]
    return Shape(
        layers=cfg["num_hidden_layers"],
        hidden=cfg["hidden_size"],
        kv_heads=cfg.get("num_key_value_heads", cfg["num_attention_heads"]),
        head_dim=head_dim,
        dtype=dtype,
    )


# Paper Table 1 values, used only to check the arithmetic against the source.
PAPER_SHAPES = {
    "Qwen3-0.6B": Shape(layers=28, hidden=1024, kv_heads=8, head_dim=128),
    "Gemma3-4B": Shape(layers=34, hidden=2560, kv_heads=4, head_dim=256),
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", help="Hugging Face config.json path")
    ap.add_argument("--dtype", default="bfloat16", choices=sorted(DTYPE_BYTES))
    ap.add_argument("--out", help="write the audit JSON here")
    args = ap.parse_args()

    if args.config:
        shape = from_hf_config(json.loads(Path(args.config).read_text()), args.dtype)
        shapes = {"config": shape}
    else:
        shapes = {name: s for name, s in PAPER_SHAPES.items()}
        if args.dtype != "bfloat16":
            shapes = {
                name: Shape(s.layers, s.hidden, s.kv_heads, s.head_dim, args.dtype)
                for name, s in shapes.items()
            }

    result = {name: audit(s) for name, s in shapes.items()}
    print(json.dumps(result, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
