# SPDX-License-Identifier: Apache-2.0
"""Primary benchmark matrix on TorchTPU.

Treatments:
  a        native generate, default cache
  b        native generate, static cache (compiles via torch.compile on TPU)
  b_eager  native generate, static cache, disable_compile=True
  c        fixed-window no-KV decoder (research implementation)
  c_compiled  treatment c behind torch.compile(backend="tpu")
  c_last      compiled no-KV decoder with last-token-only lm_head
  c_rescue    c_last plus low-margin top-K FP32 lm_head rescue
  c_kv          device-resident full-KV decoder (matched cache baseline, eager)
  c_kv_compiled c_kv behind torch.compile(backend="tpu", dynamic=False)

Every run is appended to JSONL twice: once as `started`, once with the final
status. A hard timeout writes a `timeout` record and exits 98, so a pathological
treatment cannot silently eat the session. Re-run with --resume to skip runs
that already finished.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import platform
import subprocess
import threading
import time
import traceback
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from full_kv_decoder import greedy_decode_full_kv
from no_kv_decoder import greedy_decode_fixed_window
from selective_head import LastTokenModel, SelectiveHeadModel

MODEL_ID = "Qwen/Qwen3-0.6B"
MODEL_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"

# Two ordinary prose prompts. 64 and 256 token variants are sliced from these
# with the pinned tokenizer, so every treatment sees identical token ids.
PROMPTS = {
    "river": (
        "The river had been running high since the spring thaw, and by the "
        "middle of April the old stone bridge carried more water under it than "
        "anyone in the valley could remember. Farmers walked down at dusk to "
        "watch the current fold over the rocks below the mill, and the miller "
        "himself had taken to sleeping in the upper room with the window open, "
        "listening for the sound of the wheel changing pitch. On the far bank "
        "the orchard was still bare, but the grass between the trees had turned "
        "a hard, bright green, and the bees that lived in the wall behind the "
        "barn had begun to work again in the warm afternoons. Nobody in the "
        "village thought of these things as unusual. They were simply what the "
        "season did, year after year, and the people who lived there measured "
        "the passing of time by them rather than by any calendar. When the "
        "water finally fell in June, the bridge was repaired in three days by "
        "four men and a boy, and by August the whole business had become a "
        "story that the older children told to the younger ones, each time a "
        "little larger than the last. The miller's daughter kept a notebook of "
        "the heights, marked in pencil on the door frame of the upper room, and "
        "when she married and moved to the town she left the notebook behind on "
        "the shelf where anyone who wanted it could find it. Years later a "
        "surveyor came through the valley with instruments and maps, and he "
        "copied the pencil marks into his own book without asking permission, "
        "because there was nobody left who would have thought to refuse him. "
        "The numbers were not precise, but they were consistent, and in a place "
        "where nothing was written down twice, consistency was the closest "
        "thing to proof that anyone expected to get."
    ),
    "workshop": (
        "For eleven years the workshop had occupied the same narrow room above "
        "the hardware store, and in that time its owner had built cabinets, "
        "repaired chairs, replaced stair rails, and once, at the request of a "
        "widow who could not be persuaded to accept anything less, restored a "
        "clock that had not run since before the war. The tools were arranged "
        "by use rather than by size: the chisels nearest the bench, the saws "
        "on the wall behind it, the planes in a shallow drawer that stuck in "
        "humid weather and had to be lifted with both hands. Sawdust gathered "
        "in the corners and was swept out on Fridays. There was a radio that "
        "was never turned off, and a kettle that was never quite empty, and a "
        "chair by the window that was understood to belong to whoever arrived "
        "first and did not wish to work. Customers came up the back stairs "
        "with a broken thing under one arm and left with a promise, and the "
        "promises were kept, mostly, though some of them took a season longer "
        "than anyone had expected. The owner kept no written accounts. He said "
        "that a man who needed a ledger to remember what he owed had already "
        "forgotten something more important, and nobody in the building ever "
        "found a reason to argue with him about it. In the winter the window "
        "froze shut and had to be opened with a chisel, and in the summer it "
        "was propped wide with a length of scrap and the street noise came in "
        "with the flies. The boy who swept the floor on Saturdays was paid in "
        "coins and in lessons, and by the end of his second year he could cut a "
        "dovetail that needed no glue, though he never said so to anyone and "
        "the owner never mentioned it either. When the hardware store below "
        "finally closed, the workshop stayed open for another eleven months on "
        "an arrangement nobody wrote down, and then one April morning the "
        "stairs were empty and the radio was gone, and the room was let to a "
        "man who sold bicycles and did not care what had happened there before."
    ),
}
# Long-context probe: concatenation of the two ordinary prose passages.
PROMPTS["long"] = PROMPTS["river"] + " " + PROMPTS["workshop"]
PROMPTS["technical"] = (
    "A compiler is a program that translates source code written in one "
    "language into an equivalent program in another language, usually with "
    "the goal of making the result run efficiently on a particular machine. "
    "The translation happens in several stages. First the source text is "
    "broken into tokens, which are the smallest meaningful units such as "
    "identifiers, keywords, numbers and punctuation. The parser then groups "
    "those tokens into a tree that describes the grammatical structure of "
    "the program. Each node in the tree represents an operation, and the "
    "children of a node represent the values that operation consumes. After "
    "parsing, a semantic pass checks that names are declared, that types are "
    "compatible and that every expression has a well defined meaning. Only "
    "after those checks succeed does the compiler generate an intermediate "
    "representation. This representation is usually simpler than the source "
    "language and is designed so that optimizations can be applied without "
    "having to reason about surface syntax. Common optimizations remove "
    "computations whose results are never used, replace repeated expressions "
    "with a single shared computation, and reorder instructions so that data "
    "is ready before the unit that needs it. The final stage maps the "
    "intermediate representation onto machine instructions, choosing which "
    "values live in registers and which are spilled to memory. A scheduler "
    "then arranges those instructions to reduce stalls, and an assembler "
    "turns them into binary object code. The linker combines several object "
    "files into one executable by resolving references between them and by "
    "assigning final addresses to symbols. If a function is defined in one "
    "file and called in another, the call site contains a placeholder that "
    "the linker replaces with the correct address. Dynamic linking delays "
    "part of that work until the program starts, which saves disk space and "
    "allows several processes to share one copy of a library. Debugging "
    "information records the relationship between machine instructions and "
    "source lines, so a debugger can show the programmer where an error "
    "occurred rather than only the address of a faulting instruction. "
    "Modern compilers also profile programs and use the resulting counts to "
    "make better decisions about which code paths should be optimized most "
    "aggressively. That is why the same source can produce noticeably "
    "different binaries depending on how the program is typically used."
)
# Deterministic long fixture for the crossover grid; sliced by pinned token ids.
PROMPTS["crossover"] = (
    PROMPTS["long"] + " " + PROMPTS["technical"] + " " + PROMPTS["river"]
)

# Long-range retrieval fixture: one unique code, buried far from the question.
# A hybrid cache that drops old tokens loses the code; a correct one keeps it.
PASSKEY = (
    "A maintenance log was copied into the archive by mistake. Buried in the "
    "middle of it, on page seven, someone recorded the verification code "
    "481-296-5730 next to the date. "
)
PROMPTS["passkey"] = (
    PROMPTS["long"]
    + " "
    + PASSKEY
    + PROMPTS["technical"]
    + " "
    + PROMPTS["river"]
    + " Question: what is the verification code recorded on page seven? "
    + "Answer:"
)


def _sha(ids: list[int]) -> str:
    return hashlib.sha256(json.dumps(ids).encode()).hexdigest()[:16]


def _sh(args: list[str]) -> str:
    try:
        return subprocess.run(
            args, capture_output=True, text=True, timeout=10
        ).stdout.strip()
    except Exception:
        return ""


def _append(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as fh:
        fh.write(json.dumps(record) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def _completed(path: Path) -> set[str]:
    done: set[str] = set()
    if not path.exists():
        return done
    for line in path.read_text().splitlines():
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        run_id = rec.get("run_id")
        if not run_id:
            continue
        if rec.get("status") == "ok":
            done.add(run_id)
        else:
            done.discard(run_id)
    return done


def _env_block() -> dict:
    import torch

    pkgs = {}
    for name in ("torch", "torch_tpu", "transformers", "tokenizers", "libtpu", "numpy"):
        try:
            pkgs[name] = version(name)
        except PackageNotFoundError:
            pkgs[name] = None
    try:
        matmul_precision = torch.get_float32_matmul_precision()
    except Exception:
        matmul_precision = None
    try:
        excess_precision = bool(torch.tpu.allow_excess_precision)
    except Exception:
        excess_precision = None
    return {
        "python": platform.python_version(),
        "packages": pkgs,
        "matmul_precision": matmul_precision,
        "recompile_limit": getattr(torch._dynamo.config, "recompile_limit", None),
        "accumulated_recompile_limit": getattr(
            torch._dynamo.config, "accumulated_recompile_limit", None
        ),
        "allow_excess_precision": excess_precision,
        "compiler_cache": {
            k: os.environ.get(k)
            for k in ("TORCHINDUCTOR_CACHE_DIR", "TORCHINDUCTOR_AUTOGRAD_CACHE")
        },
        "tpu_env": {
            k: os.environ.get(k)
            for k in (
                "TPU_NAME",
                "TPU_TOPOLOGY",
                "TPU_ACCELERATOR_TYPE",
                "COLAB_TPU_ADDR",
            )
        },
    }


def _first_divergence(a: list[int], b: list[int]) -> int | None:
    for i, (x, y) in enumerate(zip(a, b, strict=False)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def _last_generated(
    path: Path, session: str, plen: int, ntok: int, treatment: str
) -> list[int] | None:
    """Last completed measured run for a cell, so --resume still compares."""
    found = None
    if not path.exists():
        return None
    for line in path.read_text().splitlines():
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if (
            rec.get("session") == session
            and rec.get("treatment") == treatment
            and rec.get("prompt_len") == plen
            and rec.get("requested_new_tokens") == ntok
            and rec.get("phase") == "measured"
            and rec.get("status") == "ok"
        ):
            found = rec.get("generated_ids")
    return found


def build_prompts(tokenizer, key: str, lengths: list[int]) -> dict[int, list[int]]:
    text = PROMPTS[key]
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    out = {}
    for length in lengths:
        if len(ids) < length:
            raise SystemExit(f"prompt {key!r} has {len(ids)} tokens, need {length}")
        out[length] = ids[:length]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="research/results/raw/runs.jsonl")
    ap.add_argument("--correctness", default="research/results/raw/correctness.jsonl")
    ap.add_argument("--corpus", default="research/prompts/prompt_corpus.jsonl")
    ap.add_argument("--session", default=None)
    ap.add_argument("--model", default=MODEL_ID)
    ap.add_argument("--revision", default=MODEL_REVISION)
    ap.add_argument(
        "--device",
        default="tpu",
        help="device_map passed to from_pretrained; use cpu for a local smoke test",
    )
    ap.add_argument("--conditions", default="64x16,256x16,64x32,256x32")
    ap.add_argument("--treatments", default="b,c,a")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--batch", type=int, default=1, help="replicated batch size")
    ap.add_argument(
        "--dtype",
        default="bfloat16",
        choices=("bfloat16", "float32"),
        help="model dtype for this session",
    )
    ap.add_argument(
        "--matmul-precision",
        default="medium",
        choices=("medium", "high", "highest"),
        help="TorchTPU float32 matmul precision mode",
    )
    ap.add_argument(
        "--recompile-limit",
        type=int,
        default=64,
        help="torch._dynamo per-function recompile limit",
    )
    ap.add_argument(
        "--rescue-threshold",
        type=float,
        default=0.125,
        help="top-two margin threshold for c_rescue",
    )
    ap.add_argument("--rescue-k", type=int, default=8, help="top-K rows for c_rescue")
    ap.add_argument("--timeout", type=float, default=180.0, help="per-run seconds")
    ap.add_argument("--prompt", default="river", choices=sorted(PROMPTS))
    ap.add_argument("--stop-on-eos", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    conditions = []
    for part in args.conditions.split(","):
        plen, ntok = part.lower().split("x")
        conditions.append((int(plen), int(ntok)))
    treatments = [t.strip() for t in args.treatments.split(",") if t.strip()]
    session = args.session or _sh(["git", "-C", ".", "rev-parse", "--short", "HEAD"])
    session = session or datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")

    if args.dry_run:
        print(f"session {session}")
        print(f"prompt  {args.prompt}  conditions {conditions}")
        print(f"treats  {treatments}  reps {args.reps}  timeout {args.timeout}s")
        return 0

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_float32_matmul_precision(args.matmul_precision)
    torch._dynamo.config.recompile_limit = args.recompile_limit
    if hasattr(torch._dynamo.config, "accumulated_recompile_limit"):
        torch._dynamo.config.accumulated_recompile_limit = max(
            256, args.recompile_limit * 2
        )
    out_path = Path(args.out)
    corr_path = Path(args.correctness)
    done = _completed(out_path) if args.resume else set()

    if args.device == "cpu":
        dev = torch.device("cpu")
        sync = lambda: None  # noqa: E731 - one-line stub for the CPU smoke test
    else:
        sync = torch.accelerator.synchronize
        dev = torch.accelerator.current_accelerator()

    tokenizer = AutoTokenizer.from_pretrained(
        args.model, revision=args.revision or None
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        revision=args.revision or None,
        dtype=getattr(torch, args.dtype),
        device_map=args.device,
    )
    model.eval()
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.generation_config.pad_token_id = tokenizer.eos_token_id
    if not args.stop_on_eos:
        model.generation_config.eos_token_id = None

    compiled = None
    if "c_compiled" in treatments:
        compiled = (
            model
            if args.device == "cpu"
            else torch.compile(model, backend="tpu", dynamic=False)
        )

    kv_compiled = None
    if "c_kv_compiled" in treatments:
        kv_compiled = (
            model
            if args.device == "cpu"
            else torch.compile(model, backend="tpu", dynamic=False)
        )

    last = None
    if "c_last" in treatments:
        last_model = LastTokenModel(model)
        last = (
            last_model
            if args.device == "cpu"
            else torch.compile(last_model, backend="tpu", dynamic=False)
        )

    rescue = None
    if "c_rescue" in treatments:
        rescue_model = SelectiveHeadModel(
            model, threshold=args.rescue_threshold, k=args.rescue_k
        )
        rescue = (
            rescue_model
            if args.device == "cpu"
            else torch.compile(rescue_model, backend="tpu", dynamic=False)
        )

    prompts = build_prompts(tokenizer, args.prompt, sorted({c[0] for c in conditions}))
    corr_path.parent.mkdir(parents=True, exist_ok=True)
    for plen, ids in prompts.items():
        _append(
            corr_path,
            {
                "type": "prompt",
                "session": session,
                "prompt": args.prompt,
                "prompt_len": plen,
                "ids_sha": _sha(ids),
                "ids": ids,
                "tokenizer_revision": args.revision,
                "add_special_tokens": False,
            },
        )

    env = _env_block()

    def reset_peak() -> None:
        with contextlib.suppress(Exception):
            torch.accelerator.reset_peak_memory_stats()

    def peak() -> int | None:
        try:
            return int(torch.accelerator.max_memory_allocated())
        except Exception:
            return None

    def allocated() -> int | None:
        try:
            return int(torch.accelerator.memory_allocated())
        except Exception:
            return None

    for plen, ntok in conditions:
        prompt_ids = prompts[plen]
        ids_cpu = torch.tensor([prompt_ids] * args.batch, dtype=torch.long)
        mask_cpu = torch.ones_like(ids_cpu)

        for treatment in treatments:
            for phase in ("first", "warm", "measured"):
                reps = args.reps if phase == "measured" else 1
                for rep in range(reps):
                    run_id = f"{session}:{treatment}:{plen}x{ntok}:{phase}:{rep}"
                    if run_id in done:
                        print(f"skip   {run_id}")
                        continue

                    pending = {
                        "run_id": run_id,
                        "session": session,
                        "utc": datetime.now(UTC).isoformat(),
                        "treatment": treatment,
                        "phase": phase,
                        "rep": rep,
                        "model_id": args.model,
                        "model_revision": args.revision,
                        "tokenizer_revision": args.revision,
                        "prompt": args.prompt,
                        "prompt_len": plen,
                        "prompt_sha": _sha(prompt_ids),
                        "requested_new_tokens": ntok,
                        "batch_size": args.batch,
                        "precision": args.dtype,
                        "matmul_precision": args.matmul_precision,
                        "recompile_limit": args.recompile_limit,
                        "rescue_threshold": args.rescue_threshold,
                        "rescue_k": args.rescue_k,
                        "greedy": True,
                        "eos_stop": args.stop_on_eos,
                        "compile_state": "cold" if phase == "first" else "warm",
                        "env": env,
                    }
                    _append(out_path, {**pending, "status": "started"})

                    def fire(rec=pending):
                        _append(
                            out_path,
                            {
                                **rec,
                                "status": "timeout",
                                "error": f"exceeded {args.timeout}s",
                            },
                        )
                        os._exit(98)

                    watchdog = threading.Timer(args.timeout, fire)
                    watchdog.daemon = True
                    watchdog.start()

                    started = time.perf_counter()
                    record = dict(pending)
                    try:
                        mem_before = allocated()
                        reset_peak()
                        sync()
                        t0 = time.perf_counter()
                        if treatment in ("c_kv", "c_kv_compiled"):
                            target_kv = (
                                kv_compiled
                                if treatment == "c_kv_compiled"
                                else model
                            )
                            generated, _ = greedy_decode_full_kv(
                                target_kv,
                                ids_cpu.to(dev),
                                mask_cpu.to(dev),
                                ntok,
                                None,
                                0,
                                sync,
                            )
                            sync()
                            t1 = time.perf_counter()
                            m0 = time.perf_counter()
                            gen = generated.cpu()[0].tolist()
                            t2 = time.perf_counter()
                            materialize = t2 - m0
                        elif treatment in (
                            "c",
                            "c_compiled",
                            "c_last",
                            "c_rescue",
                        ):
                            if treatment == "c_rescue":
                                target = rescue
                            elif treatment == "c_last":
                                target = last
                            else:
                                target = (
                                    compiled if treatment == "c_compiled" else model
                                )
                            full, _ = greedy_decode_fixed_window(
                                target,
                                ids_cpu.to(dev),
                                mask_cpu.to(dev),
                                ntok,
                                None,
                                0,
                                sync,
                            )
                            sync()
                            t1 = time.perf_counter()
                            m0 = time.perf_counter()
                            gen = full[:, -ntok:].cpu()[0].tolist()
                            t2 = time.perf_counter()
                            materialize = t2 - m0
                        else:
                            kwargs = {}
                            if treatment in ("b", "b_eager"):
                                kwargs["cache_implementation"] = "static"
                            if treatment == "b_eager":
                                kwargs["disable_compile"] = True
                            out = model.generate(
                                input_ids=ids_cpu,
                                attention_mask=mask_cpu,
                                max_new_tokens=ntok,
                                do_sample=False,
                                use_cache=True,
                                **kwargs,
                            )
                            sync()
                            t1 = time.perf_counter()
                            gen = out[:, ids_cpu.shape[1]:][0].tolist()
                            materialize = 0.0

                        latency = t1 - t0
                        record.update(
                            status="ok",
                            generated_tokens=len(gen),
                            latency_s=round(latency, 4),
                            materialize_s=round(materialize, 4),
                            total_s=round(time.perf_counter() - started, 4),
                            tokens_per_s=(
                                round(len(gen) / latency, 3) if latency else None
                            ),
                            peak_mem_bytes=peak(),
                            mem_allocated_before=mem_before,
                            mem_method="torch.accelerator.max_memory_allocated",
                            generated_ids=gen,
                            generated_sha=_sha(gen),
                        )
                    except Exception as exc:  # noqa: BLE001 - recorded, not hidden
                        record.update(
                            status="error",
                            error=f"{type(exc).__name__}: {exc}",
                            traceback=traceback.format_exc()[-3000:],
                            latency_s=round(time.perf_counter() - started, 4),
                        )
                    finally:
                        watchdog.cancel()

                    _append(out_path, record)
                    print(
                        f"{record['status']:<7} {run_id} "
                        f"{record.get('latency_s')}s {record.get('tokens_per_s')} tok/s"
                    )

        gens = {
            t: g
            for t in treatments
            if (g := _last_generated(out_path, session, plen, ntok, t)) is not None
        }
        order = [t for t in treatments if t in gens]
        if len(order) >= 2:
            base = order[0]
            for other in order[1:]:
                div = _first_divergence(gens[base], gens[other])
                _append(
                    corr_path,
                    {
                        "type": "compare",
                        "session": session,
                        "condition": f"{plen}x{ntok}",
                        "prompt": args.prompt,
                        "base": base,
                        "other": other,
                        "match": div is None,
                        "first_divergence": div,
                        "base_ids": gens[base],
                        "other_ids": gens[other],
                    },
                )
                print(f"parity  {plen}x{ntok} {base} vs {other}: div={div}")

    print(f"\ndone -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
