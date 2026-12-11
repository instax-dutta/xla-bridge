# Upstream Issue Drafts and Closeout Checklist

Status: Ready to copy-paste when closing out `xla-bridge` (Option A, 2026-12-11)  
Evidence source: [`roofline_exactness.md`](roofline_exactness.md) (`v5e1-s4`, `torch 2.14.1+cpu`, `torch_tpu 0.2.0`, `libtpu 0.0.50`, `transformers 5.24.1`, Colab `v5e-1`)

---

## Issue 1 - Hugging Face `transformers`: `StaticCache` scalar CPU tensor (`cumulative_length`) breaks `torch.compile(backend="tpu")` + host-loop ceiling in `generate()`

- **Target repo:** https://github.com/huggingface/transformers/issues/new
- **Suggested title:** `[TPU / torch.compile] StaticCache leaves scalar cumulative_length on CPU until lazy_initialization(), and generate(cache_implementation="static") hits ~40 tok/s host overhead`

```markdown
### System Info
- `transformers`: `5.24.1`
- `torch`: `2.14.1+cpu`
- `torch_tpu`: `0.2.0` (`libtpu 0.0.50`)
- Hardware: Google Colab `v5e-1` TPU (`bfloat16`)
- Model: `Qwen/Qwen3-0.6B` (`c1899de289a04d12100db370d81485cdf75e47ca`) and `Qwen/Qwen3-1.7B`

### Who can help?
@ArthurZucker @gante (KV cache / `generate` maintainers)

### Behavior 1: `StaticCache` fails when prefill runs inside `torch.compile` on `torch_tpu`
When constructing `StaticCache(config=..., max_cache_len=..., max_batch_size=...)` and compiling the model forward pass (`torch.compile(backend="tpu", dynamic=False)`), `StaticLayer` initializes `self.cumulative_length` as a 0-D scalar CPU tensor before the first `lazy_initialization()`. On `torch_tpu 0.2.0`, passing that uninitialized `StaticCache` directly into compiled prefill fails on the first step:

```text
RuntimeError: execute(): failed to prepare compiled mode arguments: failed to get buffer from argument tensor: shape=[], strides=[], numel=1, dtype=4, device=cpu ... expected tensor to be on tpu, got cpu
```

**Workaround verified (`0` errors across `296` runs):** Calling `cache.early_initialization(batch, num_kv_heads, head_dim, dtype, device)` ahead of the compiled call moves buffers and counters onto the TPU cleanly. It would help compile-first backends if `StaticCache.__init__` accepted `device`/`dtype` directly or `early_initialization()` were documented alongside `torch.compile` usage.

### Behavior 2: Host-loop ceiling (~40 tok/s) in `generate(cache_implementation="static")`
On `v5e-1`, running `model.generate(..., cache_implementation="static", do_sample=False)` plateaus at **~37-49 tok/s** across both `Qwen3-0.6B` and `Qwen3-1.7B` from 64 to 1563 prompt tokens:

- `Qwen3-0.6B` (`64x16` to `1563x16`): `39.9-49.2 tok/s` via `generate(cache_implementation="static")` vs **`154.7-242.9 tok/s`** (`3.77x-5.35x` faster) using the exact same `StaticCache` inside a minimal compiled device-resident decode loop (`early_initialization` + `torch.compile(backend="tpu", dynamic=False)`).
- `Qwen3-1.7B` (`64x16` to `1024x16`): `37.3-40.7 tok/s` via `generate()` vs **`93.9-130.7 tok/s`** (`2.32x-3.23x` faster) with device-resident `StaticCache`.

Roughly ~80% of `generate(cache_implementation="static")` decode latency on `v5e-1` comes from per-step host/Python loop work rather than TPU execution.

### Reproducer & raw logs
- Custom loop: https://github.com/instax-dutta/xla-bridge/blob/master/research/benchmarks/full_kv_decoder.py
- Session 4 measurements: https://github.com/instax-dutta/xla-bridge/blob/master/research/reports/roofline_exactness.md
```

---

## Issue 2 - `google-pytorch/torch_tpu`: Eager HF `DynamicCache` (`bfloat16`) diverges between batch 1 and batch 2 while compiled decode stays batch-invariant

- **Target repo:** https://github.com/google-pytorch/torch_tpu/issues/new
- **Suggested title:** `Eager DynamicCache (bfloat16) breaks batch invariance on v5e-1 (batch=1 vs batch=2) while torch.compile(backend="tpu") decode remains batch-invariant`

```markdown
### Environment
- `torch`: `2.14.1+cpu`
- `torch_tpu`: `0.2.0`
- `libtpu`: `0.0.50`
- `transformers`: `5.24.1`
- Hardware: Colab `v5e-1`, `bfloat16`, matmul precision `medium`, `allow_excess_precision=False`
- Model: `Qwen/Qwen3-0.6B` (rev `c1899de289a04d12100db370d81485cdf75e47ca`), greedy decoding (`do_sample=False`)

### Description
When feeding identical replicated prompts (`prompt` in batch=1 vs `[prompt, prompt]` in batch=2) on `v5e-1` in `bfloat16`:
1. **Eager HF `generate()` with default `DynamicCache`** produces different greedy tokens between batch=1 and batch=2 (`first_divergence = step 13` on `64x16`, `step 4` on `256x16`).
2. **`torch.compile(backend="tpu", dynamic=False)` device-resident paths** (`c_last` and `c_kv_compiled`) remain batch-invariant at `256x16` (`div=None` between batch=1 and batch=2, and `div=None` vs eager `c_kv_batch1_eager` in `drift_probe.py`), with pre-`lm_head` L2 drift bounded at `2.24-2.76` (and greedy flips occurring only at `0.0` or `0.125` bf16 logit ties).

### Observed comparison (`runs_v5e1-s4_g1b_b1.jsonl` vs `runs_v5e1-s4_g1b_b2.jsonl`)
- `64x16`: `a_b1 vs a_b2` diverges at step `13`; `c_last_b1 vs c_last_b2` is `None` (`MATCH`).
- `256x16`: `a_b1 vs a_b2` diverges at step `4`; `c_last_b1 vs c_last_b2` and `c_kv_compiled_b1 vs c_kv_compiled_b2` are `None` (`MATCH`).

Under isolated `float32` `HIGHEST` (`TORCHINDUCTOR_AUTOGRAD_CACHE=0`, isolated cache dir), compiled `c_kv_compiled` (`141.1 tok/s`) and `c_last` (`76.5 tok/s`) both match eager `a` (`9.16 tok/s`) identically at `256x16`. Under `HIGHEST` at `512x16`, `c_kv_compiled` exceeded a `240 s` compile+first-call timeout.

### Links
- Drift probe & batch cross-check report: https://github.com/instax-dutta/xla-bridge/blob/master/research/reports/roofline_exactness.md
- `drift_probe.py`: https://github.com/instax-dutta/xla-bridge/blob/master/research/benchmarks/drift_probe.py
```

---

## Issue 3 (Optional Companion) - `google-pytorch/torch_tpu`: Silent Dynamo fallback to ~8 tok/s eager at default `recompile_limit=8` + `HIGHEST` `float32` compile cost

- **Target repo:** https://github.com/google-pytorch/torch_tpu/issues/new
- **Suggested title:** `Multi-shape static-compile LLM evaluation hits default Dynamo recompile_limit=8 and falls back silently to eager (~8 tok/s)`

```markdown
### Summary
In `torch 2.14.1+cpu` + `torch_tpu 0.2.0`, running `torch.compile(backend="tpu", dynamic=False)` across prompt shapes (`64, 128, 256, 512, 1024`) in a single process silently exceeds `torch._dynamo.config.recompile_limit = 8` (and `accumulated_recompile_limit = 256`). Subsequent calls execute in eager at `~7-9 tok/s` instead of compiled `~155-366 tok/s` with no exception unless explicit Dynamo limits or `TORCH_LOGS=recompiles` are checked. Raising `recompile_limit` / `accumulated_recompile_limit` (e.g. `64` / `512`) restores compiled speed across the full shape sweep.

See Session 2 diagnostics (`recompile_limit=8` cliff):
https://github.com/instax-dutta/xla-bridge/blob/master/research/reports/session2_findings.md
```

---

## Closeout Publishing Checklist (Option A - No Further TPU Runs)

1. **GitHub (`instax-dutta/xla-bridge`):**
   - Push the atomic commits to `master` so all Session 4 raw JSONL, CSVs, `roofline_exactness.md`, and `upstream_issues.md` are public.
   - Optionally tag an archive release (for example `v0.1.0-research-archive`) and enable **Archive repository** in GitHub Settings (`Danger Zone`) once satisfied so it is visibly sealed.
2. **Upstream issues (main public contribution):**
   - Open Issue 1 in `huggingface/transformers` (actionable `StaticCache.early_initialization()` + `~40 tok/s` host overhead report).
   - Open Issue 2 (and optionally Issue 3) in `google-pytorch/torch_tpu` (batch-invariance & Dynamo fallback evidence).
3. **Optional write-up (only if you want a permanent public link):**
