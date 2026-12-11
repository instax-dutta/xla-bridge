# SPDX-License-Identifier: Apache-2.0
"""Hidden-state drift and logit-tie attribution probe (Gate G3).

Compares an eager batch-1 reference path against target treatments (`b`,
`b_eager`, `c_kv`, `c_kv_compiled`, `c_compiled`, `c_last`, or replicated
`batch > 1`) step by step. Separates layer-body drift (pre-lm_head hidden state
difference) from near-tie logit flips and computes signed directional
perturbation between the reference top-2 candidates.

Usage (CPU smoke test):

    python research/benchmarks/drift_probe.py \
        --model hf-internal-testing/tiny-random-LlamaForCausalLM --revision "" \
        --device cpu --length 16 --tokens 4 --treatments c_kv,c_last \
        --out /tmp/drift_smoke.json

Usage (on TorchTPU):

    python research/benchmarks/drift_probe.py \
        --device tpu --prompt crossover --length 256 --tokens 64 --batch 1 \
        --treatments b,c_kv_compiled,c_last \
        --out research/results/raw/drift_probe_256x64.json
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
from full_kv_decoder import _model_dtype, _static_cache
from run_matrix import MODEL_ID, MODEL_REVISION, PROMPTS
from selective_head import LastTokenModel


def _step_metrics(
    logits: torch.Tensor,
    hidden: torch.Tensor,
    ref_logits: torch.Tensor | None = None,
    ref_hidden: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Summarize top-2 logits and hidden-state drift for batch row 0."""
    row_logits = logits[0].float().cpu()
    row_hidden = hidden[0].float().cpu()
    vals, ids = row_logits.topk(2, dim=-1)
    top1, top2 = int(ids[0]), int(ids[1])
    logit1, logit2 = float(vals[0]), float(vals[1])
    rec: dict[str, Any] = {
        "top1": top1,
        "top2": top2,
        "logit1": round(logit1, 6),
        "logit2": round(logit2, 6),
        "margin": round(logit1 - logit2, 6),
    }
    if ref_logits is not None and ref_hidden is not None:
        ref_l = ref_logits.float().cpu()
        ref_h = ref_hidden.float().cpu()
        diff_h = row_hidden - ref_h
        rec["hidden_l2_diff_vs_ref"] = round(float(diff_h.norm().item()), 6)
        rec["hidden_max_abs_vs_ref"] = round(float(diff_h.abs().max().item()), 6)
        _, ref_ids = ref_l.topk(2, dim=-1)
        r1, r2 = int(ref_ids[0]), int(ref_ids[1])
        ref_gap = float(ref_l[r1] - ref_l[r2])
        tgt_gap = float(row_logits[r1] - row_logits[r2])
        rec["signed_perturbation"] = round(tgt_gap - ref_gap, 6)
    return rec


def _run_stepwise_kv(
    model: Any,
    forward_target: Any,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None,
    tokens: int,
    sync: Any,
) -> tuple[list[int], list[torch.Tensor], list[torch.Tensor]]:
    """Run greedy static-KV decode while capturing last-token logits & norm hidden."""
    device = input_ids.device
    batch, prompt_len = input_ids.shape
    total_len = prompt_len + tokens
    cache = _static_cache(
        model.config,
        batch,
        total_len,
        dtype=_model_dtype(model),
        device=device,
    )

    if attention_mask is None:
        full_mask = torch.ones(batch, total_len, device=device, dtype=torch.long)
    else:
        full_mask = torch.zeros(batch, total_len, device=device, dtype=torch.long)
        full_mask[:, :prompt_len] = attention_mask
        full_mask[:, prompt_len:] = 1

    all_positions = torch.arange(total_len, device=device, dtype=torch.long)
    emitted: list[int] = []
    logits_list: list[torch.Tensor] = []
    hiddens_list: list[torch.Tensor] = []

    with torch.no_grad():
        out = forward_target(
            input_ids=input_ids,
            attention_mask=full_mask,
            past_key_values=cache,
            use_cache=True,
            cache_position=all_positions[:prompt_len],
            output_hidden_states=True,
            return_dict=True,
        )
        if sync is not None:
            sync()
        step_logits = out.logits[:, -1, :].detach().cpu()
        step_hidden = out.hidden_states[-1][:, -1, :].detach().cpu()
        nxt = step_logits.argmax(dim=-1).to(device)
        emitted.append(int(nxt[0].item()))
        logits_list.append(step_logits[0])
        hiddens_list.append(step_hidden[0])

        for step in range(1, tokens):
            pos = prompt_len + step - 1
            out = forward_target(
                input_ids=nxt.unsqueeze(-1),
                attention_mask=full_mask,
                past_key_values=cache,
                use_cache=True,
                cache_position=all_positions[pos : pos + 1],
                output_hidden_states=True,
                return_dict=True,
            )
            if sync is not None:
                sync()
            step_logits = out.logits[:, -1, :].detach().cpu()
            step_hidden = out.hidden_states[-1][:, -1, :].detach().cpu()
            nxt = step_logits.argmax(dim=-1).to(device)
            emitted.append(int(nxt[0].item()))
            logits_list.append(step_logits[0])
            hiddens_list.append(step_hidden[0])

    return emitted, logits_list, hiddens_list


def _run_stepwise_window(
    model: Any,
    forward_target: Any,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    tokens: int,
    sync: Any,
) -> tuple[list[int], list[torch.Tensor], list[torch.Tensor]]:
    """Run fixed-window no-KV decode while capturing last-token logits & norm hidden."""
    device = input_ids.device
    batch, prompt_len = input_ids.shape
    total_len = prompt_len + tokens
    full_ids = torch.zeros(batch, total_len, device=device, dtype=input_ids.dtype)
    full_ids[:, -prompt_len:] = input_ids
    full_mask = torch.zeros(batch, total_len, device=device, dtype=attention_mask.dtype)
    full_mask[:, -prompt_len:] = attention_mask

    emitted: list[int] = []
    logits_list: list[torch.Tensor] = []
    hiddens_list: list[torch.Tensor] = []

    with torch.no_grad():
        for _ in range(tokens):
            out = forward_target(
                input_ids=full_ids,
                attention_mask=full_mask,
                output_hidden_states=True,
                return_dict=True,
            )
            if sync is not None:
                sync()
            step_logits = out.logits[:, -1, :].detach().cpu()
            step_hidden = out.hidden_states[-1][:, -1, :].detach().cpu()
            nxt = step_logits.argmax(dim=-1).to(device)
            emitted.append(int(nxt[0].item()))
            logits_list.append(step_logits[0])
            hiddens_list.append(step_hidden[0])
            full_ids[:, :-1] = full_ids[:, 1:].clone()
            full_ids[:, -1] = nxt
            full_mask[:, :-1] = full_mask[:, 1:].clone()
            full_mask[:, -1] = 1

    return emitted, logits_list, hiddens_list


def run_probe(
    model: Any,
    prompt_ids: list[int],
    tokens: int,
    treatments: list[str],
    *,
    batch: int = 1,
    device: str = "cpu",
    sync: Any = None,
) -> dict[str, Any]:
    """Compare batch-1 eager reference against requested target treatments."""
    dev = (
        torch.device("cpu")
        if device == "cpu"
        else torch.accelerator.current_accelerator()
    )
    ref_ids = torch.tensor([prompt_ids], dtype=torch.long, device=dev)
    ref_mask = torch.ones_like(ref_ids)
    ref_emitted, ref_logits, ref_hiddens = _run_stepwise_kv(
        model, model, ref_ids, ref_mask, tokens, sync
    )

    tgt_ids = torch.tensor([prompt_ids] * batch, dtype=torch.long, device=dev)
    tgt_mask = torch.ones_like(tgt_ids)

    compiled_base = None
    compiled_last = None

    def _compile(target: Any) -> Any:
        if device == "cpu":
            return target
        return torch.compile(target, backend="tpu", dynamic=False)

    comparisons: dict[str, Any] = {}
    for tr in treatments:
        if tr == "c_kv":
            emitted, logits, hiddens = _run_stepwise_kv(
                model, model, tgt_ids, tgt_mask, tokens, sync
            )
        elif tr == "c_kv_compiled":
            if compiled_base is None:
                compiled_base = _compile(model)
            emitted, logits, hiddens = _run_stepwise_kv(
                model, compiled_base, tgt_ids, tgt_mask, tokens, sync
            )
        elif tr == "c":
            emitted, logits, hiddens = _run_stepwise_window(
                model, model, tgt_ids, tgt_mask, tokens, sync
            )
        elif tr == "c_compiled":
            if compiled_base is None:
                compiled_base = _compile(model)
            emitted, logits, hiddens = _run_stepwise_window(
                model, compiled_base, tgt_ids, tgt_mask, tokens, sync
            )
        elif tr == "c_last":
            if compiled_last is None:
                compiled_last = _compile(LastTokenModel(model))
            emitted, logits, hiddens = _run_stepwise_window(
                model, compiled_last, tgt_ids, tgt_mask, tokens, sync
            )
        else:
            raise ValueError(f"unsupported drift_probe treatment: {tr}")

        first_div = next(
            (
                i
                for i, (a, b) in enumerate(
                    zip(ref_emitted, emitted, strict=True)
                )
                if a != b
            ),
            None,
        )
        steps = []
        for i in range(tokens):
            step_rec = _step_metrics(
                logits[i].unsqueeze(0),
                hiddens[i].unsqueeze(0),
                ref_logits[i],
                ref_hiddens[i],
            )
            step_rec["step"] = i
            step_rec["emitted_id"] = emitted[i]
            step_rec["ref_id"] = ref_emitted[i]
            step_rec["matches_ref"] = emitted[i] == ref_emitted[i]
            steps.append(step_rec)

        comparisons[tr] = {
            "batch": batch,
            "first_divergence": first_div,
            "max_hidden_l2_diff": max(s["hidden_l2_diff_vs_ref"] for s in steps),
            "max_hidden_abs_diff": max(s["hidden_max_abs_vs_ref"] for s in steps),
            "steps": steps,
        }

    return {
        "utc": datetime.now(UTC).isoformat(),
        "prompt_len": len(prompt_ids),
        "tokens": tokens,
        "batch": batch,
        "device": device,
        "ref_treatment": "c_kv_batch1_eager",
        "ref_ids": ref_emitted,
        "comparisons": comparisons,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL_ID)
    ap.add_argument("--revision", default=MODEL_REVISION)
    ap.add_argument("--prompt", default="crossover", choices=sorted(PROMPTS))
    ap.add_argument("--length", type=int, default=256)
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--dtype", default="bfloat16", choices=("bfloat16", "float32"))
    ap.add_argument(
        "--matmul-precision", default="medium", choices=("medium", "high", "highest")
    )
    ap.add_argument("--treatments", default="c_kv_compiled,c_last")
    ap.add_argument("--device", default="tpu", choices=("cpu", "tpu"))
    ap.add_argument("--recompile-limit", type=int, default=64)
    ap.add_argument("--out", default="research/results/raw/drift_probe.json")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_float32_matmul_precision(args.matmul_precision)
    torch._dynamo.config.recompile_limit = args.recompile_limit
    if hasattr(torch._dynamo.config, "accumulated_recompile_limit"):
        torch._dynamo.config.accumulated_recompile_limit = max(
            256, args.recompile_limit * 2
        )

    rev = args.revision or None
    tok = AutoTokenizer.from_pretrained(args.model, revision=rev)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        revision=rev,
        dtype=getattr(torch, args.dtype),
        device_map=args.device,
    ).eval()
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model.generation_config.pad_token_id = tok.eos_token_id
    model.generation_config.eos_token_id = None

    ids = tok(PROMPTS[args.prompt], add_special_tokens=False)["input_ids"]
    if len(ids) < args.length:
        raise SystemExit(
            f"prompt {args.prompt!r} has {len(ids)} tokens, need {args.length}"
        )
    prompt_ids = ids[: args.length]

    sync = None if args.device == "cpu" else torch.accelerator.synchronize
    treatments = [t.strip() for t in args.treatments.split(",") if t.strip()]
    result = run_probe(
        model,
        prompt_ids,
        args.tokens,
        treatments,
        batch=args.batch,
        device=args.device,
        sync=sync,
    )
    result.update(
        {
            "model": args.model,
            "revision": args.revision,
            "prompt": args.prompt,
            "dtype": args.dtype,
            "matmul_precision": args.matmul_precision,
        }
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n")
    for tr, comp in result["comparisons"].items():
        print(
            f"{tr:<14} div={comp['first_divergence']} "
            f"max_l2={comp['max_hidden_l2_diff']} max_abs={comp['max_hidden_abs_diff']}"
        )
    print(f"written {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
