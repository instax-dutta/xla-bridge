# xla-bridge

Empirical study of TorchTPU (`torch_tpu`) autoregressive decoding overhead, MXU roofline crossover, KV-cache reconstruction limits, and `bfloat16` numerical exactness on TPU `v5e-1`, alongside the preserved `0.1.0` PyTorch/XLA helper package.

> **Status (concluded & archived, 2026-12-11):** Single-chip `v5e-1` gates `G0`-`G4` (`1,546` completed runs across four sessions) are complete. We filed three upstream reports from this work: [`huggingface/transformers#52021`](https://github.com/huggingface/transformers/issues/52021), [`google-pytorch/torch_tpu#7616`](https://github.com/google-pytorch/torch_tpu/issues/7616), and [`google-pytorch/torch_tpu#7618`](https://github.com/google-pytorch/torch_tpu/issues/7618).

---

## Abstract

Compiling PyTorch autoregressive LLM decoding with `torch.compile(backend="tpu", dynamic=False)` on TPU `v5e-1` (`torch_tpu 0.2.0`, `libtpu 0.0.50`) separates host-framework bottlenecks from hardware arithmetic intensity and `bfloat16` rounding ties:

1. **Host-loop overhead (`3.2x-5.4x` throughput gap).** Across `Qwen/Qwen3-0.6B` and `Qwen/Qwen3-1.7B`, Hugging Face `generate(cache_implementation="static")` plateaus at `37.3-49.2 tok/s` from `64` to `1563` tokens because of per-step host-loop work (`~80%` of step latency). Pre-allocating the same `StaticCache` via `early_initialization()` inside a device-resident compiled loop (`c_kv_compiled`) fixes a `cumulative_length` CPU scalar error and raises steady-state throughput to `154.7-242.9 tok/s` (`0.6B`) and `93.9-130.7 tok/s` (`1.7B`).
2. **TPU MXU crossover (`~256` effective tokens).** Fixed-buffer full-window recomputation with a final-token `lm_head` (`c_last`) beats compiled `StaticCache` below `~256` `batch * seq_len` tokens (`332.5` vs `215.7 tok/s` at `64x16` on `0.6B`). The two paths cross near `256` tokens (`237.1` vs `242.9 tok/s` at `256x64` on `0.6B`, and `118.0` vs `118.8 tok/s` at `256x16` on `1.7B`). Beyond the crossover, compiled `StaticCache` leads by `2.07x-2.68x` at `1024-1563` tokens.
3. **Compilation drift and batch invariance.** Pre-`lm_head` L2 hidden-state drift stays bounded (`1.66-5.76`), with greedy flips occurring on `0.0` or `0.125` logit margins. Compiled `c_last` and `c_kv_compiled` maintain batch invariance at `256x16`, while eager Hugging Face `DynamicCache` (`a`) diverges between batch `1` and batch `2` (`div=13` at `64x16`, `div=4` at `256x16`). Isolated `float32` `HIGHEST` restores exact parity at `256x16` (`141.1 tok/s` for `c_kv_compiled` vs `76.5 tok/s` for `c_last`), whereas Dynamo's default `recompile_limit=8` silently falls back to `7.6-10.0 tok/s` eager execution across multi-shape sweeps.
4. **Residual-to-KV reconstruction limits.** Layerwise reconstruction from residual activations (`RoPE(RMSNorm(h^(l)) W_k)`) is bitwise exact across all 28 layers on CPU and TPU `v5e-1` (`passkey`, `1563` tokens, `0.0` max abs error) when including Qwen3 `k_norm`. Because residual vectors differ across depth (`6560.0` max pairwise diff), realistic checkpoint storage requires per-layer tensors rather than one shared vector per token, reducing compression on standard GQA models from a claimed `56x` to `2.0x` (`Qwen3-0.6B`) and `0.8x` (`Gemma 3-4B`).

---

## Key empirical results (`v5e-1`, `torch_tpu 0.2.0`)

Steady-state median throughput and parity from Session 4 (`transformers 5.24.1`, `bfloat16`, `matmul_precision=medium`, `allow_excess_precision=False`, `--recompile-limit 64`, isolated compiler caches). Full tables and raw artifact pointers appear in [`research/reports/roofline_exactness.md`](research/reports/roofline_exactness.md).

| Model | Condition (`len x gen`, batch) | Eager `DynamicCache` `a` (tok/s) | HF Static `b` (tok/s) | Compiled Static `c_kv_compiled` (tok/s) | Compiled No-KV `c_last` (tok/s) | `c_kv_compiled / b` | Parity & drift summary |
|---|---|---:|---:|---:|---:|---:|---|
| `Qwen/Qwen3-0.6B` | `64x16`, `b=1` | `8.64` | `40.32` | `215.74` | **`332.50`** | `5.35x` | `c_last` exact, `c_kv_compiled` flips `0.125` step-0 tie (`L2=1.66`) |
| `Qwen/Qwen3-0.6B` | `256x16`, `b=1` | `8.71` | `39.90` | `195.55` | **`242.86`** | `4.90x` | `c_last` leads below `256`-token crossover |
| `Qwen/Qwen3-0.6B` | `256x64`, `b=1` | `8.70` | `49.23` | **`242.85`** | `237.09` | `4.93x` | MXU crossover (`1.02x`), `0.0`-margin tie at step 4 |
| `Qwen/Qwen3-0.6B` | `512x16`, `b=1` | `10.09` | `39.85` | **`192.20`** | `162.56` | `4.82x` | Compiled paths exact vs eager `c_kv`, `c_kv_compiled` `1.18x` |
| `Qwen/Qwen3-0.6B` | `1024x16`, `b=1` | `8.21` | `40.74` | **`175.70`** | `84.87` | `4.31x` | All exact (`MATCH`), `c_kv_compiled` leads `c_last` by `2.07x` |
| `Qwen/Qwen3-0.6B` | `1563x16` (`passkey`), `b=1` | `8.23` | `41.02` | **`154.65`** | `57.62` | `3.77x` | All exact (`MATCH`), emit `' A. 481-296-5730\n'`, `2.68x` over `c_last` |
| `Qwen/Qwen3-0.6B` | `256x16`, `b=2` | `9.32` | `40.24` | **`206.58`** | `172.28` | `5.13x` | Both batch-invariant (`a` diverges batch `1` vs `2`) |
| `Qwen/Qwen3-0.6B` | `256x16`, `b=1` (`HIGHEST` fp32) | `9.16` | - | **`141.11`** | `76.54` | - | Exact `MATCH` vs `a`, `3.09 GB` peak HBM (`1.84x` over `c_last`) |
| `Qwen/Qwen3-1.7B` | `256x16`, `b=1` | `8.59` | `40.69` | **`118.84`** | `117.99` | `2.92x` | MXU crossover on `1.7B`, exact (`div=None`, `L2=2.24-2.66`) |
| `Qwen/Qwen3-1.7B` | `1024x16`, `b=1` | `8.62` | `40.41` | **`93.86`** | `38.62` | `2.32x` | All exact (`MATCH`), `5.22 GB` peak HBM (`2.43x` over `c_last`) |
| `Qwen/Qwen3-1.7B` | `256x16`, `b=2` | `8.54` | `39.93` | **`109.16`** | `71.12` | `2.73x` | Both compiled paths exact (`b` diverges at step 7) |

---

## Upstream bug reports

- [`huggingface/transformers#52021`](https://github.com/huggingface/transformers/issues/52021) - `StaticCache` leaves scalar `cumulative_length` on CPU under `torch.compile(backend="tpu")` without `early_initialization()`, plus the `~40 tok/s` `generate()` host ceiling.
- [`google-pytorch/torch_tpu#7616`](https://github.com/google-pytorch/torch_tpu/issues/7616) - Eager HF `DynamicCache` flips greedy tokens between `batch=1` and `batch=2` in `bfloat16` (`64x16`, `256x16`) while compiled paths remain batch-invariant.
- [`google-pytorch/torch_tpu#7618`](https://github.com/google-pytorch/torch_tpu/issues/7618) - Multi-shape `torch.compile(dynamic=False)` runs hit default `config.recompile_limit=8` and drop silently to `7.55-9.95 tok/s` eager execution.

---

## Repository structure

```text
xla-bridge/
├── src/xla_bridge/               # Legacy 0.1.0 PyTorch/XLA package (import-safe, zero hard deps)
├── tests/                        # CPU import-safety unit tests for src/xla_bridge/
├── scripts/scan_secrets.sh       # Automated filename and gitleaks secret checks
└── research/
    ├── benchmarks/               # Drivers (run_matrix.py, full_kv_decoder.py, drift_probe.py, runners)
    ├── validation/               # CPU correctness test suite (no TPU required)
    ├── prompts/                  # Pinned prompt fixtures and SHA-verified token corpus
    ├── results/
    │   ├── raw/                  # Authoritative per-run JSONL and drift/contract JSON logs
    │   └── processed/            # Aggregated CSVs, session summaries, and SHA256 manifest
    ├── plans/                    # Completed execution plans for each research phase
    └── reports/                  # Primary empirical and audit reports
```

### Technical reports

- [`research/reports/roofline_exactness.md`](research/reports/roofline_exactness.md) - Primary study: `StaticCache.early_initialization()` host-overhead isolation, `0.6B`/`1.7B` MXU crossover, `drift_probe` hidden-state attribution, batch-invariance cross-check, `HIGHEST` fp32 cost, and `passkey` retrieval (`G0`-`G4`).
- [`research/reports/stage0_audit.md`](research/reports/stage0_audit.md) - Bitwise exactness proof (`k_norm` requirement) and per-layer memory-accounting falsification of residual-to-KV reconstruction (`arXiv:2603.19664`).
- [`research/reports/session2_findings.md`](research/reports/session2_findings.md) - Last-token head ablation (`c_last`), top-K FP32 rescue (`c_rescue`) threshold sweep, Dynamo `recompile_limit=8` cliff, and cache-isolated `HIGHEST` diagnostic.
- [`research/reports/extended_probe.md`](research/reports/extended_probe.md) - Compiled reversal discovery, `b_eager` isolation, and logit near-tie probes.
- [`research/reports/findings.md`](research/reports/findings.md) - Initial negative result on eager fixed-buffer no-KV decoding.
- [`research/reports/literature_review.md`](research/reports/literature_review.md) - Prior-art comparison and limitations.
- [`research/reports/session3_blocker.md`](research/reports/session3_blocker.md) - Device lock diagnostic (`/dev/vfio/0` held by `jaxlib` `PID 356`).
- [`research/reports/upstream_issues.md`](research/reports/upstream_issues.md) - Filed upstream issue reports and reproducer snippets.
- [`research/RESEARCH_DIRECTION.md`](research/RESEARCH_DIRECTION.md), [`research/SPEC.md`](research/SPEC.md), [`research/RESUME.md`](research/RESUME.md), [`research/RUNBOOK.md`](research/RUNBOOK.md) - Decision gates, methodology specification, session inventory, and runtime runbook.

---

## Reproducibility and verification

### Local CPU suite (no TPU required)

```bash
uv run --extra dev pytest tests/ -q
uvx ruff check src tests research
PYTHONPATH=src python3.14 research/validation/test_buffer_semantics.py
python3.14 research/validation/test_selective_head.py
python3.14 research/validation/test_numerical_contract.py
python3.14 research/validation/test_full_kv_decoder.py
python3.14 research/validation/test_drift_probe.py
python3.14 research/validation/test_aggregate.py
bash research/benchmarks/run_crossover.sh dryrun --dry-run
bash scripts/scan_secrets.sh --tracked
```

### Pinned hardware and software environment

- Runtime: Google Colab managed `v5e-1` (`16.9 GB` HBM, single chip)
- Software stack: `torch 2.14.1+cpu`, `torch_tpu 0.2.0`, `libtpu 0.0.50`, `transformers 5.22.1` (Sessions 1-2) and `5.24.1` (Session 4), `TORCHINDUCTOR_AUTOGRAD_CACHE=0`
- Models: `Qwen/Qwen3-0.6B` (revision `c1899de289a04d12100db370d81485cdf75e47ca`) and `Qwen/Qwen3-1.7B`
- TPU benchmark entry points (documented in [`research/RUNBOOK.md`](research/RUNBOOK.md)): `probe_env.py`, `torchtpu_gate.py`, `verify_numerical_contract.py`, `run_roofline_session.sh`, `drift_probe.py`, and `aggregate.py`

---

## Scope and limitations

- TPU results come from single-chip `v5e-1` containers (`16.9 GB` HBM) using greedy decoding (`do_sample=False`) up to `1563` tokens on `Qwen3-0.6B` and `Qwen3-1.7B`.
- Under `float32` `HIGHEST` precision, `c_kv_compiled` matched eager parity at `256x16` (`141.1 tok/s`) but hit the `240 s` compile-plus-first-call timeout at `512x16`.
- Session 4 `batch=4` raw JSONL (`runs_v5e1-s4_b4.jsonl`) remained on the ephemeral container when reclaimed at `~98` min. Captured stdout summaries sit in [`research/results/raw/b4_s4_console_partial.txt`](research/results/raw/b4_s4_console_partial.txt) and are excluded from CSV aggregates.
- We make no claims for `v6e`, multi-chip TPUs, `8B+` models, paid TPU VMs, or `vLLM-TorchTPU` serving kernels.

---

## Legacy package (`src/xla_bridge/`)

The original `0.1.0` PyTorch/XLA helpers remain as an import-safe historical reference (`torch_xla` is deprecated in favor of `torch_tpu`, and the package retains zero hard dependencies). Historical validation ran on `torch 2.8.0`/`torch_xla 2.8.0` (Kaggle TPU `v5e-8`) and `torch 2.9.0`/`torch_xla 2.9.0` (Colab TPU `v5e-1`) and does not transfer to TorchTPU.

| Module | Responsibility |
|---|---|
| `detection` | Non-initializing `torch_xla` detection, TPU availability, and core count |
| `environment` | Pre-init `XLA_USE_SPMD=1` configuration |
| `device` | XLA device resolution, synchronous `mark_step`, and cache cleanup |
| `fsdp` | Single-process multi-core SPMD FSDP wrapping |
| `decode` | Static-shape sliding-window greedy decoder |
| `merge` | XLA-safe LoRA merge and clean re-export |

```bash
pip install "xla-bridge[transformers,tpu]" -f https://storage.googleapis.com/libtpu-releases/index.html
```

## License

Apache-2.0
