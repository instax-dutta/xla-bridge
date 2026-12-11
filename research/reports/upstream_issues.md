# Upstream Issue Drafts and Closeout Checklist

Status: Filed upstream on GitHub (`2026-12-11`):
- `huggingface/transformers#52021`: https://github.com/huggingface/transformers/issues/52021
- `google-pytorch/torch_tpu#7616`: https://github.com/google-pytorch/torch_tpu/issues/7616
- `google-pytorch/torch_tpu#7618`: https://github.com/google-pytorch/torch_tpu/issues/7618  
Evidence source: [`roofline_exactness.md`](roofline_exactness.md) (`v5e1-s4`, `torch 2.14.1+cpu`, `torch_tpu 0.2.0`, `libtpu 0.0.50`, `transformers 5.24.1`, Colab `v5e-1`)

---

## Issue 1 - `huggingface/transformers`

- **Target:** https://github.com/huggingface/transformers/issues/new
- **Title:** `StaticCache leaves scalar cumulative_length on CPU under torch.compile(backend="tpu") without early_initialization()`

```markdown
### System Info

- `transformers`: `5.24.1`
- `torch`: `2.14.1+cpu`
- `torch_tpu`: `0.2.0` (`libtpu 0.0.50`)
- Python: `3.13.18`
- Accelerator: Google Colab TPU `v5e-1` (`bfloat16`)
- Models tested: `Qwen/Qwen3-0.6B` (`c1899de289a04d12100db370d81485cdf75e47ca`) and `Qwen/Qwen3-1.7B`

### Who can help?

@Cyrilvallez @ArthurZucker

### Reproduction

On `torch_tpu 0.2.0`, if you construct a `StaticCache` directly and pass it into a `torch.compile(..., backend="tpu", dynamic=False)` forward pass (including prefill), `StaticLayer` keeps `cumulative_length` as a 0-D scalar tensor on CPU until `lazy_initialization()` runs. When the compiled graph runs, `torch_tpu` rejects that CPU argument:

```python
import torch
import torch_tpu  # noqa: F401
from transformers import AutoModelForCausalLM, AutoTokenizer, StaticCache

model_id = "Qwen/Qwen3-0.6B"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16).to("tpu")
model.eval()

inputs = tokenizer("Hello TPU", return_tensors="pt").to("tpu")
cache = StaticCache(config=model.config, max_cache_len=128, max_batch_size=1)
compiled_model = torch.compile(model, backend="tpu", dynamic=False)

with torch.no_grad():
    compiled_model(
        input_ids=inputs["input_ids"],
        attention_mask=torch.ones(1, 128, device="tpu", dtype=torch.long),
        past_key_values=cache,
        use_cache=True,
        cache_position=torch.arange(inputs["input_ids"].shape[1], device="tpu"),
    )
```

Error across all 35 runs before adding `early_initialization()`:

```text
File ".../torch_tpu/_internal/compile/split_compiler.py", line 273, in forward
  x = self.submod(*args)
File ".../torch_tpu/_internal/compile/torch_tpu_compiled_executable.py", line 430, in __call__
  return self._fast_runner(args)
RuntimeError: execute(): failed to prepare compiled mode arguments: failed to get buffer from argument tensor: shape=[], strides=[], numel=1, dtype=4, device=cpu, is_contiguous=1, is_cpu=1, is_cuda=0, is_meta=0, storage_offset=0, storage_use_count=2, expected tensor to be on tpu, got cpu
```

Calling `cache.early_initialization(...)` on the TPU device right after constructing `StaticCache` fixes it completely (`0` errors across `296` subsequent compiled runs).

On TPU this also matters for throughput: `model.generate(..., cache_implementation="static", do_sample=False)` plateaus around `37-49 tok/s` on both `Qwen3-0.6B` and `Qwen3-1.7B` from `64` to `1563` tokens, whereas running the same pre-initialized `StaticCache` inside a compiled prefill+decode loop reaches `154.7-242.9 tok/s` on `0.6B` and `93.9-130.7 tok/s` on `1.7B`. Raw logs and the minimal decode loop are here:
- `https://github.com/instax-dutta/xla-bridge/blob/master/research/benchmarks/full_kv_decoder.py`
- `https://github.com/instax-dutta/xla-bridge/blob/master/research/reports/roofline_exactness.md`

### Expected behavior

Passing a newly created `StaticCache` into a `torch.compile`-wrapped model (where prefill itself runs compiled, such as on `torch_tpu`) should initialize `cumulative_length` and the cache tensors on the target device automatically, or `StaticCache.__init__` / the `torch.compile` docs should surface `device`/`dtype` and `early_initialization()` directly so users do not hit a CPU scalar error at runtime.
```

---

## Issue 2 - `google-pytorch/torch_tpu`

- **Target:** https://github.com/google-pytorch/torch_tpu/issues/new
- **Title:** `[v5e-1][bfloat16] Eager DynamicCache flips greedy tokens between batch=1 and batch=2 while torch.compile decode stays batch-invariant`

```markdown
### Environment

- `torch`: `2.14.1+cpu`
- `torch_tpu`: `0.2.0` (`libtpu 0.0.50`)
- `transformers`: `5.24.1`
- Python: `3.13.18`
- Hardware: Colab TPU `v5e-1`
- Precision: `bfloat16`, matmul precision `medium`, `allow_excess_precision=False`, greedy decoding (`do_sample=False`)
- Model: `Qwen/Qwen3-0.6B` (revision `c1899de289a04d12100db370d81485cdf75e47ca`)

### What happens

I compared greedy decoding (`16` generated tokens) on the same prompt at `batch=1` vs replicated `[prompt, prompt]` at `batch=2` (`64x16` and `256x16`) across eager Hugging Face `DynamicCache` and two `torch.compile(backend="tpu", dynamic=False)` decode loops (`StaticCache` with `early_initialization()`, and a fixed-window no-KV loop).

At both prompt lengths in `bfloat16`:
1. Eager HF `generate()` (`DynamicCache`) changed its generated tokens when going from `batch=1` to `batch=2`: first divergence at decode step `13` (`64x16`) and step `4` (`256x16`).
2. Compiled fixed-window (`c_last`) stayed batch-invariant at both `64x16` and `256x16` (`0` divergences between `batch=1` and `batch=2`, and `0` divergences vs eager `batch=1` in our `drift_probe.py` cross-check).
3. Compiled `StaticCache` (`c_kv_compiled`) was batch-invariant at `256x16` (`0` divergences between `batch=1` and `batch=2`); at `64x16` it flipped one `0.125` step-0 logit tie (`L2` pre-`lm_head` hidden drift `1.66`).

Looking at the raw `b1` vs `b2` JSONL records, using eager `DynamicCache` as the reference oracle made compiled batch-2 runs look non-invariant when eager `DynamicCache` was the path drifting across batch sizes.

Running the same `256x16` prompt under isolated `float32` `HIGHEST` (`TORCHINDUCTOR_AUTOGRAD_CACHE=0`, isolated `TORCHINDUCTOR_CACHE_DIR` per `#6393`) matched eager `DynamicCache` identically (`141.1 tok/s` for `StaticCache` compiled vs `76.5 tok/s` for no-KV compiled vs `9.16 tok/s` eager). At `512x16`, compiling `StaticCache` under `HIGHEST` hit our `240 s` timeout.

### Raw data and probe script

- Measurements and drift tables: `https://github.com/instax-dutta/xla-bridge/blob/master/research/reports/roofline_exactness.md`
- Probe script: `https://github.com/instax-dutta/xla-bridge/blob/master/research/benchmarks/drift_probe.py`
- Batch-1 & batch-2 JSONL: `runs_v5e1-s4_g1b_b1.jsonl` and `runs_v5e1-s4_g1b_b2.jsonl` in the same repo
```

---

## Issue 3 - `google-pytorch/torch_tpu`

- **Target:** https://github.com/google-pytorch/torch_tpu/issues/new
- **Title:** `Multi-shape torch.compile(dynamic=False) eval hits default recompile_limit=8 and falls back to eager (~7.5-10 tok/s) without raising`

```markdown
### Environment

- `torch`: `2.14.1+cpu`
- `torch_tpu`: `0.2.0` (`libtpu 0.0.50`)
- `transformers`: `5.22.1`
- Hardware: Colab TPU `v5e-1` (`bfloat16`)
- Model: `Qwen/Qwen3-0.6B` (`c1899de289a04d12100db370d81485cdf75e47ca`)

### What happens

When evaluating `torch.compile(model, backend="tpu", dynamic=False)` across several prompt shapes in one Python process (`64, 256, 512, 1024` tokens), PyTorch hits Dynamo's default `config.recompile_limit = 8` (`torch._dynamo hit config.recompile_limit (8)`) and drops subsequent calls back to eager execution without raising an exception.

Observed throughput before vs. after raising `--recompile-limit` from `8` to `64`:
- `256x128` (`c_compiled`): `8.48 tok/s` at limit `8` vs `176.13 tok/s` at limit `64`
- `512x16` (HF `StaticCache` `b`): `9.95 tok/s` at limit `8` vs `39.70 tok/s` at limit `64`
- `1024x16` (`c_compiled`): `7.55 tok/s` at limit `8` vs `73.31 tok/s` at limit `64`

Because multi-shape bucket sweeps are standard when working around static shapes on TPU (`dynamic=False`), silently dropping to eager can easily be misread as compiled TPU performance in benchmarks unless users inspect logs or raise `torch._dynamo.config.recompile_limit` upfront.

Notes and raw measurements:
- `https://github.com/instax-dutta/xla-bridge/blob/master/research/reports/session2_findings.md`

Calling this out in the TorchTPU dynamic-shapes docs (or surfacing a clearer warning / helper when running `backend="tpu"`) would help users avoid silent eager fallbacks during multi-shape runs.
```
