# SPDX-License-Identifier: Apache-2.0
"""TorchTPU identity gate.

Importing torch autoloads the torch_tpu backend, so this file touches the chip.
Run probe_env.py first. Every step is recorded; a failure writes the traceback
and exits non-zero so the session can stop early instead of burning the budget.
"""

from __future__ import annotations

import argparse
import json
import traceback
from datetime import UTC, datetime
from pathlib import Path


def step(results: dict, name: str, fn) -> bool:
    try:
        value = fn()
        results[name] = {"ok": True, "value": value}
        print(f"[ok]   {name}: {value}")
        return True
    except Exception as exc:  # noqa: BLE001 - report, never crash the gate
        results[name] = {
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc()[-3000:],
        }
        print(f"[FAIL] {name}: {type(exc).__name__}: {exc}")
        return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="research/results/raw/gate.json")
    ap.add_argument(
        "--model",
        action="store_true",
        help="also load Qwen3-0.6B on the TPU and run one forward pass",
    )
    ap.add_argument(
        "--cpu-reference",
        action="store_true",
        help="compare to a CPU copy",
    )
    args = ap.parse_args()

    results: dict = {"utc": datetime.now(UTC).isoformat()}
    holder: dict = {}

    def _import():
        import torch as t

        holder["torch"] = t
        return t.__version__

    if not step(results, "import_torch", _import):
        return _finish(results, args.out)

    torch = holder["torch"]

    step(
        results,
        "accelerator_available",
        lambda: bool(torch.accelerator.is_available()),
    )
    step(
        results,
        "accelerator_current",
        lambda: str(torch.accelerator.current_accelerator()),
    )
    step(results, "accelerator_count", lambda: int(torch.accelerator.device_count()))

    def _matmul():
        dev = torch.accelerator.current_accelerator()
        a = torch.randn(64, 64, device=dev, dtype=torch.bfloat16)
        b = torch.randn(64, 64, device=dev, dtype=torch.bfloat16)
        c = a @ b
        torch.accelerator.synchronize()
        got = c.cpu().float()
        want = (a.cpu().float() @ b.cpu().float())
        err = (got - want).abs().max().item()
        if err > 1.0:
            raise RuntimeError(f"matmul mismatch, max abs err {err}")
        return {"max_abs_err": round(err, 4), "device": str(dev)}

    step(results, "matmul_roundtrip", _matmul)
    step(
        results,
        "memory_info",
        lambda: repr(torch.accelerator.get_memory_info()),
    )
    step(
        results,
        "max_memory_allocated",
        lambda: int(torch.accelerator.max_memory_allocated()),
    )

    if args.model:
        def _model():
            from transformers import AutoModelForCausalLM, AutoTokenizer

            model_id = "Qwen/Qwen3-0.6B"
            rev = "c1899de289a04d12100db370d81485cdf75e47ca"
            tok = AutoTokenizer.from_pretrained(model_id, revision=rev)
            model = AutoModelForCausalLM.from_pretrained(
                model_id, revision=rev, dtype=torch.bfloat16, device_map="tpu"
            )
            dev = torch.accelerator.current_accelerator()
            ids = tok("The capital of France is", return_tensors="pt")["input_ids"]
            out = model(input_ids=ids.to(dev))
            torch.accelerator.synchronize()
            logits = out.logits[0, -1].float()
            result = {
                "logits_shape": list(out.logits.shape),
                "top_token": int(logits.argmax()),
                "top_token_text": tok.decode([int(logits.argmax())]),
            }
            if args.cpu_reference:
                ref = model.to("cpu")
                ref_out = ref(input_ids=ids)
                ref_logits = ref_out.logits[0, -1].float()
                result["cpu_top_token"] = int(ref_logits.argmax())
                result["top_matches_cpu"] = (
                    result["top_token"] == result["cpu_top_token"]
                )
                result["max_abs_logit_delta"] = round(
                    (logits.cpu() - ref_logits).abs().max().item(), 4
                )
            return result

        step(results, "qwen3_forward", _model)

    return _finish(results, args.out)


def _finish(results: dict, out: str) -> int:
    failed = [k for k, v in results.items() if isinstance(v, dict) and not v["ok"]]
    results["passed"] = not failed
    results["failed_steps"] = failed
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\n{'PASS' if not failed else 'FAIL'} -> {path}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
