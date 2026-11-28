# SPDX-License-Identifier: Apache-2.0
"""Verify TorchTPU matmul precision and compiler-cache isolation.

Run once per precision mode before a crossover session:

    TORCHINDUCTOR_AUTOGRAD_CACHE=0 \
    TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor-medium \
    python research/benchmarks/verify_numerical_contract.py --mode medium

    TORCHINDUCTOR_AUTOGRAD_CACHE=0 \
    TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor-highest \
    python research/benchmarks/verify_numerical_contract.py --mode highest
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import UTC, datetime
from pathlib import Path

EXPECTED_HIGH_PRECISION = 1.0078277587890625
EXPECTED_MEDIUM = 1.0


def verify_values(mode: str, eager: float, compiled: float) -> dict:
    """Classify the TPU precision probe without importing torch."""
    if mode == "medium":
        passed = eager == EXPECTED_MEDIUM and compiled == EXPECTED_MEDIUM
    elif mode in ("high", "highest"):
        passed = (
            abs(eager - EXPECTED_HIGH_PRECISION) < 1e-12
            and abs(compiled - EXPECTED_HIGH_PRECISION) < 1e-12
        )
    else:
        raise ValueError(f"unknown mode: {mode}")
    return {
        "mode": mode,
        "eager": eager,
        "compiled": compiled,
        "expected": EXPECTED_MEDIUM if mode == "medium" else EXPECTED_HIGH_PRECISION,
        "passed": passed,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("medium", "high", "highest"), required=True)
    parser.add_argument(
        "--out", default="research/results/raw/numerical_contract.json"
    )
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        result = verify_values("medium", 1.0, 1.0)
        assert result["passed"]
        result = verify_values("highest", EXPECTED_HIGH_PRECISION, 1.0)
        assert not result["passed"]
        print("numerical contract self-test passed")
        return 0

    os.environ.setdefault("TORCHINDUCTOR_AUTOGRAD_CACHE", "0")
    import torch

    torch.set_float32_matmul_precision(args.mode)
    try:
        torch.tpu.allow_excess_precision = False
        excess_precision = bool(torch.tpu.allow_excess_precision)
    except Exception:
        excess_precision = None

    matrix = torch.eye(256, device="tpu", dtype=torch.float32) * (1 + 2**-8)
    eager = float((matrix @ matrix)[0, 0].item())
    compiled_fn = torch.compile(lambda x: x @ x, backend="tpu", dynamic=False)
    compiled = float(compiled_fn(matrix)[0, 0].item())
    torch.accelerator.synchronize()

    result = {
        "utc": datetime.now(UTC).isoformat(),
        **verify_values(args.mode, eager, compiled),
        "requested_mode": args.mode,
        "actual_mode": torch.get_float32_matmul_precision(),
        "allow_excess_precision": excess_precision,
        "compiler_cache": {
            key: os.environ.get(key)
            for key in ("TORCHINDUCTOR_CACHE_DIR", "TORCHINDUCTOR_AUTOGRAD_CACHE")
        },
        "torch": torch.__version__,
    }
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
