# xla-bridge

A small, dependency-free library for Hugging Face Transformers on TPUs, plus the
research that tests whether a fixed-buffer decoder is worth keeping.

The repository has two distinct layers:

- **Active research**: a TorchTPU study of residual-to-KV reconstruction
  and hardware-aware KV-cache budgeting, building on the completed no-KV
  crossover and token-exactness baseline from one Colab `v5e-1` runtime.
- **Legacy package**: the original `0.1.0` PyTorch/XLA helpers, preserved as a
  reproducibility reference and import-safe on machines without `torch_xla`.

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
| Compiled last-token-only no KV | 73-366 tok/s | 17-25 s | same bf16 parity as compiled no-KV |
| Compiled no-KV, `HIGHEST` fp32 | 64.6 tok/s at 256x16 | 32.7 s | MATCH in the tested cell |

The second session added a reported crossover map through 1024-token prompts.
Last-token no-KV stayed 1.8-8.4x faster than the tested static-cache baseline.
These are historical measurements, not a clean cache-algorithm comparison: the
custom path is TPU-resident and excludes final output materialisation from its
reported latency, while `generate()` uses CPU-resident generation inputs. The
next phase must add a matched custom device-resident KV baseline and equalise
timing boundaries before making causal performance claims.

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

### Next phase: residual-to-KV reconstruction on TorchTPU

The proposed next direction is documented in
[`research/RESEARCH_DIRECTION.md`](research/RESEARCH_DIRECTION.md). It narrows
the research gap to reproducing residual-checkpoint KV reconstruction on TPU,
auditing the checkpoint semantics and real peak-memory cost, building matched
device-resident baselines, and testing whether a TPU-calibrated cache-budget
policy beats fixed budgets. KV-Direct already proposes hybrid residual/KV
caching and evaluates nonzero budgets, so that mechanism is prior art rather
than a new algorithmic claim.

Stage 0 of that phase is complete without hardware. Residual-to-KV
reconstruction is bitwise exact for all 28 Qwen3-0.6B layers on CPU in float32
and bfloat16, Qwen3's per-head `k_norm` is required for that exactness, and
per-layer checkpoint accounting gives a 2x saving on this model rather than the
56x implied by a single vector per token. Results and raw evidence:
[`research/reports/stage0_audit.md`](research/reports/stage0_audit.md).

[`research/SPEC.md`](research/SPEC.md) and
[`research/plans/2026-11-29-recompute-cache-crossover.md`](research/plans/2026-11-29-recompute-cache-crossover.md)
record the completed no-KV crossover and token-exactness baseline. Session 2
is complete; [`research/RESUME.md`](research/RESUME.md) preserves the collection
state and outstanding raw-artifact notes.

The baseline now includes:

- `c_last`, which isolates final-token lm-head optimization from cache elimination;
- `c_rescue`, a low-margin top-K FP32 lm-head correction wired into the matrix driver;
- a numerical-contract verifier for `medium` and `HIGHEST`;
- recorded Dynamo recompile limits to prevent silent eager fallback;
- a staged `run_crossover.sh` with isolated compiler caches;
- batch- and precision-aware aggregation;
- six CPU rescue tests, three numerical-contract tests, and one aggregation test.

The existing [`research/proposals/TRC.md`](research/proposals/TRC.md) is a
draft for the earlier crossover study. It must be revised to match the new
research direction and supported by new evidence before submission.

### Research documents

- [research/reports/findings.md](research/reports/findings.md) - primary negative result, runtime manifest, and full primary matrix
- [research/reports/extended_probe.md](research/reports/extended_probe.md) - compiled reversal, parity map, logit probes, and the precision-confounded fp32-dtype observation
- [research/RESEARCH_DIRECTION.md](research/RESEARCH_DIRECTION.md) - current proposed direction, prior-art boundary, reconstruction audit, matched baselines, and staged TPU plan
- [research/reports/literature_review.md](research/reports/literature_review.md) - prior art, novelty assessment, and limitations from the completed baseline phase
- [research/reports/session2_findings.md](research/reports/session2_findings.md) - crossover map, last-token control, rescue thresholds, recompile limits, and HIGHEST diagnostic
- [research/RUNBOOK.md](research/RUNBOOK.md) - session timing, identity gate, environment requirements, recovery
- [research/AGENT_HANDOFF.md](research/AGENT_HANDOFF.md) - original experiment brief
- [research/results/](research/results/) - 64 raw files, 29 derived CSVs, the checksum manifest, and the session-2 summary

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

The runtime used for the published results was a free-tier Colab managed
`v5e-1` session with torch `2.14.1+cpu`, `torch_tpu 0.2.0`, libtpu `0.0.50`,
transformers `5.22.1`, and `Qwen/Qwen3-0.6B` revision
`c1899de289a04d12100db370d81485cdf75e47ca`. The session needed environment
variables that the tunnel cell did not export by default, notably
`TPU_SKIP_MDS_QUERY=1` and `TPU_CHIPS_PER_HOST_BOUNDS=2,2,1`; see the runbook.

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

- One chip, one model, and a small prompt set; batch/precision extensions are separate probes.
- Historical first-call numbers depend on shared compilation-cache order.
- Historical fp32-dtype runs did not isolate the cache or select `HIGHEST`.
- `c_rescue` ran on TPU, but repair is cell-specific and the final batch-4 raw pull was partial.
- Parity flips were located and counted, not fully root-caused.
- No claim is made for other accelerators, paid TPU VMs, or production traffic.

## License

Apache-2.0.
