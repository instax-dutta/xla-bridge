# xla-bridge

**Status:** Research concluded & repository archived (`2026-12-11`) after completing Colab `v5e-1` Gates `G0`-`G4` (`1,546` ok runs). Three upstream bug reports were filed from this work ([`transformers#52021`](https://github.com/huggingface/transformers/issues/52021), [`torch_tpu#7616`](https://github.com/google-pytorch/torch_tpu/issues/7616), [`torch_tpu#7618`](https://github.com/google-pytorch/torch_tpu/issues/7618)).

A small, dependency-free library for Hugging Face Transformers on TPUs, plus the empirical study of TorchTPU inference compilation, KV-cache overhead, and numerical exactness.

The repository has two distinct layers:

- **Archived research (`research/`)**: four Colab `v5e-1` sessions (`2026-11-29` to `2026-12-11`) covering the no-KV crossover baseline, Stage 0 residual-KV falsification, and the `G0`-`G4` TorchTPU compilation roofline (matched `c_kv_compiled` vs `c_last` and HF `StaticCache` host overhead) and batch/precision exactness study.
- **Legacy package (`src/xla_bridge/`)**: the original `0.1.0` PyTorch/XLA helpers, preserved as a reproducibility reference and import-safe on machines without `torch_xla`.

All hardware claims are scoped to the exact runtime recorded in the reports.
No TPU VM or multi-chip result is claimed here.

## Research at a glance

The first study answered its question: the **eager** fixed-buffer decoder is not
a win. The extended study found that compiling the same decoder changes the
answer, but with a correctness caveat.

| Path | Steady-state throughput | First call | Token parity |
|---|---:|---:|---|
| Native `generate()` | 7-10 tok/s | 3-32 s | reference |
| Static cache (`cache_implementation="static"`) | 40-50 tok/s | 7-21 s | bf16 flips on some long prompts |
| Eager fixed-window, no KV cache | 6-10 tok/s | 3-19 s | matches in most cells |
| Compiled fixed-window, no KV cache | 136-299 tok/s | 7-24 s | bf16 flips on some long prompts |
| Compiled last-token-only no KV (`c_last`, `0.6B`) | 58-366 tok/s | 17-25 s | matches `a` on `1500-1563`; batch-invariant at `64/256` |
| Compiled device-resident StaticCache (`c_kv_compiled`, `0.6B`) | 155-243 tok/s | 39-42 s | crosses `c_last` at `~256` tokens; `2.07-2.68x` faster at `1024-1563` |
| Compiled device-resident StaticCache (`c_kv_compiled`, `1.7B`) | 94-131 tok/s | 38-45 s | beats `c_last` (`39-71 tok/s`) above `256` tokens; `2.3-3.2x` vs HF `b` |
| Compiled `c_kv_compiled`, `HIGHEST` fp32 (`0.6B`, `256x16`) | 141.1 tok/s | 54.2 s | exact `MATCH` (`1.84x` faster than `HIGHEST` `c_last` at `76.5 tok/s`) |

The second session added a reported crossover map through 1024-token prompts, where
last-token no-KV stayed 1.8-8.4x faster than HF static-cache `generate()` (`b`).
Those Session 2 numbers were not equalised for host overhead because `generate()`
runs a Python loop on CPU while `c_last` runs device-resident; Session 4 resolved
that confound using compiled device-resident `StaticCache` (`c_kv_compiled`).

### Why the compiled path is not yet a recommendation

The bf16 token flips coincide with zero or near-zero top-two logit gaps.
Compiled and native kernels can resolve those close decisions differently.
The earlier fp32-dtype processes were not controlled precision experiments.
A fresh session selected `HIGHEST`, disabled excess precision, isolated the
compiler cache, and verified the numerical contract. At 256x16, native and
compiled no-KV then matched exactly; compiled throughput was 64.6 tok/s versus
9.97 tok/s native. This is one cell, not a universal fp32 guarantee.

Batch shape is its own correctness case: at batch 2 and 4 all alternatives
diverged from native on a 64-token prompt. Longer generation also produced
non-monotonic divergence, so neither "longer is worse" nor "eager always safe"
holds universally.

### Final phase: TorchTPU roofline, matched KV baseline, and exactness contract (Concluded)

The study framing and `G0`-`G4` decision gates are recorded in
[`research/RESEARCH_DIRECTION.md`](research/RESEARCH_DIRECTION.md) and
[`research/plans/2026-12-05-torchtpu-roofline-exactness.md`](research/plans/2026-12-05-torchtpu-roofline-exactness.md).

Stage 0 of the earlier residual-KV track completed on CPU
([`research/reports/stage0_audit.md`](research/reports/stage0_audit.md)):
reconstruction is bitwise exact for all 28 `Qwen3-0.6B` layers when `k_norm` is
included, but layer residuals differ across depth. Honest per-layer accounting
reduces the saving from `56x` to `2.0x` on `Qwen3-0.6B` and `0.8x` on `Gemma 3-4B`
(larger than full KV), so the residual-KV direction is closed rather than built
into a hybrid decoder.

Completed gates (`G0`-`G4` on free-tier Colab `v5e-1`) **finished in Session 4 (`2026-12-11`)** and are reported in [`research/reports/roofline_exactness.md`](research/reports/roofline_exactness.md):

- **Gate G0:** verified fresh-session `medium` and `HIGHEST` numerical contracts (`v5e1-s4`).
- **Gate G1:** compiled device-resident `c_kv_compiled` (using `StaticCache.early_initialization()`) jumped throughput to `155-243 tok/s` vs HF `StaticCache` (`b`: `40-49 tok/s`), proving ~80% of `b`'s latency was framework host overhead while pinning the `~256`-token TPU MXU crossover.
- **Gate G2:** confirmed bitwise-exact per-layer KV reconstruction on TPU (`reconstruction_v5e1-s4_passkey.jsonl`, closing the residual-KV track).
- **Gate G3:** `drift_probe.py` proved pre-`lm_head` drift stays bounded (`1.66-5.76` L2), flips occur at `0.0`/`0.125` ties, and eager `a` (`DynamicCache`) flipped under batching while `c_last` remained batch-invariant (`64/256`).
- **Gate G4:** replicated the roofline and exactness results on `Qwen/Qwen3-1.7B` (`94-131 tok/s` for `c_kv_compiled` vs `37-41 tok/s` for HF `b`, crossover at `256` tokens) and `1563`-token `passkey` retrieval (`481-296-5730`).

[`research/SPEC.md`](research/SPEC.md) and
[`research/plans/2026-11-29-recompute-cache-crossover.md`](research/plans/2026-11-29-recompute-cache-crossover.md)
record the completed baseline phase. [`research/RESUME.md`](research/RESUME.md)
summarizes the concluded Session 1-4 inventory and archive status.

The archived research harness includes:

- `c_kv` / `c_kv_compiled` (`full_kv_decoder.py`), compiled device-resident `StaticCache` decoder (`early_initialization()` + `torch.compile(backend="tpu", dynamic=False)`);
- `c_last`, which isolates final-token `lm_head` optimization from cache elimination;
- `c_rescue`, a low-margin top-K FP32 `lm_head` correction wired into the matrix driver;
- `drift_probe.py`, hidden-state L2/max-abs and logit-margin attribution across decoding paths;
- a numerical-contract verifier for `medium` and `HIGHEST`;
- recorded Dynamo recompile limits (`--recompile-limit 64`) to prevent silent eager fallback;
- staged runners (`run_crossover.sh`, `run_roofline_session.sh`) with isolated compiler caches;
- batch- and precision-aware aggregation;
- CPU tests for buffer semantics, `full_kv_decoder`, `drift_probe`, rescue, numerical contract, aggregation, reconstruction, and checkpoint audit.

See [`research/reports/upstream_issues.md`](research/reports/upstream_issues.md) for the filed upstream bug reports ([`transformers#52021`](https://github.com/huggingface/transformers/issues/52021), [`torch_tpu#7616`](https://github.com/google-pytorch/torch_tpu/issues/7616), [`torch_tpu#7618`](https://github.com/google-pytorch/torch_tpu/issues/7618)).

### Research documents

- [research/reports/roofline_exactness.md](research/reports/roofline_exactness.md) - primary Session 4 (`G0`-`G4`) report: `c_kv_compiled` vs `c_last` roofline, `Qwen3-1.7B`, `drift_probe`, `HIGHEST`, and `passkey`
- [research/reports/upstream_issues.md](research/reports/upstream_issues.md) - filed upstream issue reports for Hugging Face Transformers and `google-pytorch/torch_tpu`
- [research/RESEARCH_DIRECTION.md](research/RESEARCH_DIRECTION.md) - concluded research direction, `G0`-`G4` decision index, and closeout status
- [research/plans/2026-12-05-torchtpu-roofline-exactness.md](research/plans/2026-12-05-torchtpu-roofline-exactness.md) - Session 4 `G0`-`G4` execution plan
- [research/RESUME.md](research/RESUME.md) - concluded Session 1-4 evidence inventory and archive links
- [research/reports/findings.md](research/reports/findings.md) - primary negative result, runtime manifest, and full primary matrix
- [research/reports/extended_probe.md](research/reports/extended_probe.md) - compiled reversal, parity map, logit probes, and the precision-confounded fp32-dtype observation
- [research/reports/session2_findings.md](research/reports/session2_findings.md) - crossover map, last-token control, rescue thresholds, recompile limits, and HIGHEST diagnostic
- [research/reports/stage0_audit.md](research/reports/stage0_audit.md) - CPU reconstruction verification (`k_norm` requirement) and per-layer byte accounting falsification
- [research/reports/literature_review.md](research/reports/literature_review.md) - prior art, novelty assessment, and limitations from the completed baseline phase
- [research/RUNBOOK.md](research/RUNBOOK.md) - session timing, identity gate, environment requirements, recovery
- [research/AGENT_HANDOFF.md](research/AGENT_HANDOFF.md) - original experiment brief
- [research/results/](research/results/) - raw JSONL files, derived CSVs, checksum manifest, and session-2 summary

Raw records are authoritative. Every derived table is generated by
`research/benchmarks/aggregate.py` from those records.

## Reproduce

CPU checks, no TPU or model download required:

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
```

On a TPU runtime, follow `research/RUNBOOK.md`. The short version:

```bash
python research/benchmarks/probe_env.py
python research/benchmarks/torchtpu_gate.py
python research/benchmarks/run_matrix.py --session v5e1 --reps 3 --resume
python research/benchmarks/aggregate.py
```

The gate must pass before collecting any performance number. A setup failure is
reported as a blocker, not as a benchmark result.

The runtimes used for the published results were free-tier Colab managed
`v5e-1` sessions with torch `2.14.1+cpu`, `torch_tpu 0.2.0`, libtpu `0.0.50`,
transformers `5.22.1` (Sessions 1-2) and `5.24.1` (Session 4), on
`Qwen/Qwen3-0.6B` (revision `c1899de289a04d12100db370d81485cdf75e47ca`) and
`Qwen/Qwen3-1.7B`. The sessions needed environment variables that the tunnel
cell did not export by default, notably `TPU_SKIP_MDS_QUERY=1` and
`TPU_CHIPS_PER_HOST_BOUNDS=2,2,1`; see the runbook.

## Legacy package

PyTorch/XLA is deprecated. These modules remain as a historical reference and
are not the recommended backend for new work. They have zero hard dependencies
and import safely without `torch_xla`; hardware imports happen at call time.

| Module | Purpose |
|---|---|
| `detection` | Detect `torch_xla` without initializing it, find TPUs and core count |
| `environment` | Set `XLA_USE_SPMD=1` before any device access |
| `device` | XLA device resolution, synchronous `mark_step`, cache cleanup |
| `fsdp` | SPMD FSDP wrapping for single-process multi-core hosts |
| `decode` | Static-shape sliding-window greedy decode |
| `merge` | XLA-safe LoRA merge with clean re-export |

Install for legacy use:

```bash
# On a PyTorch/XLA TPU VM:
pip install "xla-bridge[transformers,tpu]" -f https://storage.googleapis.com/libtpu-releases/index.html

# Import safety, type checking, or local development:
pip install "xla-bridge[dev]"
```

The historical validation pairing was torch `2.8.0` with torch_xla `2.8.0` on
Kaggle TPU v5e-8, and torch `2.9.0` with torch_xla `2.9.0` on Colab TPU v5e-1.
Those results predate the TorchTPU research above and do not transfer to it.

## Limits

- Single free-tier Colab `v5e-1` chip (`16.9 GB` HBM), `Qwen3-0.6B` and `Qwen3-1.7B`, greedy decoding, max context `1563` tokens.
- Session 4 `batch=4` raw JSONL (`runs_v5e1-s4_b4.jsonl`) remained on the ephemeral Colab VM at disconnect; stdout summary is in `research/results/raw/b4_s4_console_partial.txt`.
- Under `HIGHEST` fp32 (`float32`), `c_kv_compiled` matched `a` at `256x16` (`141.1 tok/s`) but exceeded the `240 s` compile+first-call timeout at `512x16`.
- No claim is made for `v6e`, multi-chip TPUs, `8B+` models, paid TPU VMs, or `vLLM-TorchTPU` serving.

## License

Apache-2.0.
