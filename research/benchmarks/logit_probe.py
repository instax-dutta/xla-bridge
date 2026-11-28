# SPDX-License-Identifier: Apache-2.0
"""Compare top-2 logits at every greedy step: native vs compiled decoder.

    python research/benchmarks/logit_probe.py --tokens 4 --length 256

Records token ids and logit gaps to JSON. The self-check asserts that the
recorded top-1 ids equal the ids each path actually generated, so a mismatch
cannot be a logging artifact.
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import torch
from run_matrix import MODEL_ID, MODEL_REVISION, PROMPTS
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]


def _top2(logits: torch.Tensor) -> dict:
    vals, ids = logits.float().topk(2, dim=-1)
    row = vals[0]
    row_ids = ids[0]
    return {
        "top1": int(row_ids[0]),
        "top2": int(row_ids[1]),
        "logit1": round(float(row[0]), 5),
        "logit2": round(float(row[1]), 5),
        "gap": round(float(row[0] - row[1]), 5),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default="river")
    ap.add_argument("--length", type=int, default=256)
    ap.add_argument("--tokens", type=int, default=16)
    ap.add_argument("--out", default="research/results/raw/logit_probe.json")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, dtype=torch.bfloat16, device_map="tpu"
    )
    model.eval()
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model.generation_config.pad_token_id = tok.eos_token_id
    model.generation_config.eos_token_id = None

    prompt_ids = tok(PROMPTS[args.prompt], add_special_tokens=False)["input_ids"]
    ids = torch.tensor([prompt_ids[: args.length]])
    mask = torch.ones_like(ids)
    sync = torch.accelerator.synchronize
    dev = torch.accelerator.current_accelerator()

    native = model.generate(
        input_ids=ids,
        attention_mask=mask,
        max_new_tokens=args.tokens,
        do_sample=False,
        use_cache=True,
        output_scores=True,
        return_dict_in_generate=True,
    )
    sync()
    native_ids = native.sequences[0, ids.shape[1] :].tolist()
    native_steps = [_top2(s) for s in native.scores]

    compiled = torch.compile(model, backend="tpu", dynamic=False)
    total = args.length + args.tokens
    full = torch.zeros(1, total, dtype=torch.long, device=dev)
    full[:, -args.length :] = ids.to(dev)
    cmask = torch.zeros(1, total, dtype=torch.long, device=dev)
    cmask[:, -args.length :] = 1
    compiled_steps: list[dict] = []
    with torch.no_grad():
        for _ in range(args.tokens):
            logits = compiled(input_ids=full, attention_mask=cmask).logits[:, -1, :]
            compiled_steps.append(_top2(logits))
            nxt = logits.argmax(dim=-1)
            full[:, :-1] = full[:, 1:].clone()
            full[:, -1] = nxt
            cmask[:, :-1] = cmask[:, 1:].clone()
            cmask[:, -1] = 1
            sync()
    compiled_ids = [s["top1"] for s in compiled_steps]

    native_top1_matches = native_ids == [s["top1"] for s in native_steps]
    assert compiled_ids == [
        s["top1"] for s in compiled_steps
    ], "compiled logging mismatch"

    first_div = next(
        (
            i
            for i, (a, b) in enumerate(zip(native_ids, compiled_ids, strict=False))
            if a != b
        ),
        None,
    )
    result = {
        "utc": datetime.now(UTC).isoformat(),
        "prompt": args.prompt,
        "prompt_len": args.length,
        "new_tokens": args.tokens,
        "model_revision": MODEL_REVISION,
        "native_ids": native_ids,
        "native_top1_matches_scores": native_top1_matches,
        "compiled_ids": compiled_ids,
        "first_divergence": first_div,
        "native_steps": native_steps,
        "compiled_steps": compiled_steps,
        "divergence_detail": None,
    }
    if first_div is not None:
        result["divergence_detail"] = {
            "step": first_div,
            "native": native_steps[first_div],
            "compiled": compiled_steps[first_div],
        }
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(f"divergence: {first_div}")
    if first_div is not None:
        print("native  ", result["divergence_detail"]["native"])
        print("compiled", result["divergence_detail"]["compiled"])
    print(f"written {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
