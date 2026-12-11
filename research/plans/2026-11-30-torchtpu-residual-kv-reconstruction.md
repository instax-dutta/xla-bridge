# TorchTPU Residual KV Reconstruction: Implementation Plan

> **Status: SUPERSEDED (2026-12-05).** Closed after Stage 0 CPU audit
> ([`reports/stage0_audit.md`](../reports/stage0_audit.md)) showed per-layer
> checkpoint accounting gives only `2.0x` on `Qwen3-0.6B` (not `56x`) and `0.8x`
> on `Gemma 3-4B`. Retained as historical record of Stage 0 (`checkpoint_audit.py`,
> `reconstruction_verifier.py`, `full_kv_decoder.py`). Active execution is now
> governed by [`2026-12-05-torchtpu-roofline-exactness.md`](2026-12-05-torchtpu-roofline-exactness.md)
> and [`../RESEARCH_DIRECTION.md`](../RESEARCH_DIRECTION.md).

> **For agentic workers:** Use `executing-plans` for inline execution or
> `subagent-driven-development` for independent leaves. Hardware stages require
> a real Colab TPU session and must not be marked complete from CPU output.
> All CPU-only stages may be completed before the TPU session.

**Goal:** Reproduce residual-checkpoint KV reconstruction for Qwen3-0.6B on TorchTPU,
audit its true checkpoint/replay cost and peak-memory behavior, build matched
device-resident baselines, and test whether a TPU-calibrated cache-budget policy
improves the latency/memory Pareto frontier over fixed budgets.

**Research question:** Does residual-checkpoint KV reconstruction transfer to TorchTPU,
and can a TPU-calibrated cache-budget policy improve the latency/memory trade-off
over fixed cache budgets?

**Spec:** `research/RESEARCH_DIRECTION.md`
**Parent contract:** Root `AGENTS.md` and `research/AGENTS.md`

**Status:** Stage 0 complete on 2026-12-02 with CPU evidence only; see
`research/reports/stage0_audit.md`. Per-layer checkpoint accounting is the
convention (2x on Qwen3-0.6B, not 56x). Stage 1 code (`full_kv_decoder.py`,
treatment `c_kv`) is written and CPU-validated. Stages 2-4 await a TPU session.

**Tech Stack:** Python 3.11+, PyTorch, TorchTPU, Hugging Face Transformers,
Qwen3-0.6B (revision `c1899de289a04d12100db370d81485cdf75e47ca`), Bash, CSV/JSONL.

**Global Constraints:**
- Free-tier Colab managed TPU v5e-1 only. No paid TPU VM, multi-chip claim, or
  silent backend substitution.
- One process and one compiler-cache directory per precision mode.
- `TORCHINDUCTOR_AUTOGRAD_CACHE=0` on torch_tpu 0.2.0.
- Do not call fp32 tensor dtype full fp32 unless `HIGHEST` passes the contract gate.
- Raw JSONL is authoritative; preserve failures and timeouts.
- No model weights, credentials, caches, or large profiler dumps in Git.
- No emojis; dashes not em dashes.
- Do not claim residual checkpointing or hybrid KV caching as a new algorithm;
  KV-Direct (arXiv:2603.19664) is prior art.
- Match device residency and timing boundaries across C, D, and E; include
  output materialisation in end-to-end latency.

---

## Research Questions and Hypotheses

| ID | Question | Falsification |
|---|---|---|
| RQ0 | Can residual checkpoints reproduce every Qwen3-0.6B layer's K/V? Does the one-vector-per-token storage claim hold without hidden replay? | Reconstruction cannot reproduce layer K/V, or actual storage/replay cost removes the claimed benefit. |
| RQ1 | Can TPU reconstruction match full-KV logits and greedy tokens under a fixed numerical contract? | Reconstructed K/V or logits differ beyond tolerance; token divergence occurs. |
| RQ2 | When is reconstructing K/V faster than reading retained K/V from TPU memory? | Reconstruction is consistently slower after matching data placement, attention work, and output materialisation. |
| RQ3 | Can a hardware-calibrated budget policy beat the best fixed budget? | Policy does not outperform best fixed budget on held-out conditions, or decision/recompile overhead erases the gain. |
| RQ4 | Do residual checkpoints reduce peak device memory (not just persistent KV bytes)? | Reconstruction materialises near-full KV history; peak HBM unchanged or worse. |
| RQ5 | Can TPU implementation preserve performance across shapes without excessive recompilation? | Excessive recompilation, padded-work overhead, or first-request cost erase gains. |

---

## Treatments

All treatments use identical model, tokenizer revision, token IDs, BF16 precision,
prompt content, generation length, greedy decoding, and matched device residency.

| ID | Treatment | Purpose |
|---|---|---|
| A | HF `generate()` default cache | Framework reference |
| B | HF `generate(cache_implementation="static")` | Framework static-cache reference |
| C | Custom device-resident full-KV decoder | Primary matched cache baseline |
| D | Custom full-context recomputation, no retained KV | Existing no-KV endpoint (`c_compiled`) |
| E | Residual-checkpoint hybrid at nonzero cache budgets | Method under investigation |

For treatment E, define B explicitly as the number of recent tokens whose K/V
entries remain resident per layer. Older positions are represented by the
verified checkpoint scheme. (B=0) residual-checkpoint is not interchangeable
with treatment D; representations and computation must be described separately.

Initial budget set: B in {64, 256, 512, 1024, T}, restricted to values not
exceeding tested context T. Include full-cache (B=T).

---

## Required New Files

| File | Purpose |
|---|---|
| `research/benchmarks/full_kv_decoder.py` | Treatment C: device-resident KV-cache greedy decoder matching A/B placement and timing |
| `research/benchmarks/residual_kv_decoder.py` | Treatment E: residual-checkpoint hybrid decoder with explicit B budgets |
| `research/benchmarks/reconstruction_verifier.py` | Stage 2: capture layer inputs + cached K/V, verify reconstruction identity, report error bounds |
| `research/benchmarks/checkpoint_audit.py` | Stage 0/2: byte-accounting audit of checkpoint storage vs replay cost vs one-vector-per-token claim |
| `research/benchmarks/cost_model.py` | Stage 4: fit reconstruction vs cache-read cost model, predict best B under latency/memory constraint |
| `research/validation/test_reconstruction.py` | CPU self-checks for reconstruction math and position handling |
| `research/validation/test_checkpoint_audit.py` | CPU self-checks for checkpoint byte accounting |
| `research/prompts/prompt_corpus.jsonl` | Deterministic prompt fixtures (river, workshop, long, technical, crossover) with token IDs and hashes |

---

## Stage 0 — Audit the Paper and Current Harness (CPU, no TPU quota)

**Entry:** None. Exit: Gate G0.

1. Re-read KV-Direct Sections 3.2-3.4 and 5.1-5.8.
2. Inspect current decoder (`no_kv_decoder.py`) and benchmark timing boundaries
   (`run_matrix.py`, `aggregate.py`).
3. Write down the exact layer/checkpoint dataflow for Qwen3-0.6B before coding:
   - residual input `h[l, p]` per layer per token
   - RMSNorm, Wk, Wv, RoPE conventions, position indices
   - how Qwen3 computes position IDs and cache positions
4. Define the byte-accounting convention for persistent vs peak memory
   (persistent KV bytes, checkpoint bytes, transient reconstructed K/V bytes,
   attention workspace, host memory).
5. Add CPU tests for reconstruction math and position handling
   (`test_reconstruction.py`, `test_checkpoint_audit.py`).
6. Keep current no-KV crossover results as historical evidence.

**Gate G0:** No TPU implementation until the required residual state and its true
per-token storage/replay cost are unambiguous.

**G0 result (2026-12-02, CPU):** passed. K/V is rebuilt exactly from the
residual entering each layer, `k_norm` is required for Qwen3, layer residuals
differ so one vector cannot serve all layers, and the honest per-layer cost is
2x on Qwen3-0.6B. Evidence: `research/reports/stage0_audit.md`.

---

## Stage 1 — Build a Matched Custom Full-KV Baseline (Treatment C)

**Entry:** Gate G0 passed. TorchTPU identity gate passed. Exit: Gate G1.

1. Implement `full_kv_decoder.py`: a research-only device-resident KV-cache
   greedy decoder for Qwen3-0.6B.
2. Validate it against Hugging Face full-cache logits and greedy output
   (treatment A/B reference).
3. Use the same model wrapper and token-selection semantics planned for D and E.
4. Include end-to-end timing and output materialisation.
5. Record cold compile/first-call cost, warm latency, compilation/recompile count,
   and cache state separately.

**Gate G1:** Treatment C matches the reference within the declared numerical
contract, and its latency/memory accounting is reproducible across reps.

---

## Stage 2 — Verify Residual-to-KV Reconstruction (Treatment E, RQ0/RQ1)

**Entry:** Gate G1 passed. Exit: Gate G2.

1. Capture layer inputs and cached K/V during prefill on TorchTPU and CPU.
2. Verify the reconstruction identity on TPU and CPU:
   - Reconstruct K/V from matching layer-specific residuals using exact
     RMSNorm, projection weights, dtype, RoPE convention, and position indices.
   - Verify elementwise equality (or quantify floating-point difference) for
     every layer.
3. Audit the one-checkpoint-per-token claim:
   - Determine how the chosen checkpoint provides correct layer-specific state
     for every layer.
   - If replay through part of the model is required, count FLOP and latency cost.
   - If multiple layer checkpoints are required, count their bytes.
4. Test absolute RoPE positions, masks, padding, GQA dimensions, and BF16
   precision.
5. Record maximum absolute error, maximum relative error, bitwise equality,
   and token/logit agreement.

**Gate G2:** Do not implement the hybrid decoder until K/V reconstruction passes
for Qwen3-0.6B and its actual checkpoint cost is known. Record both CPU and TPU
verification results.

---

## Stage 3 — Implement Fixed-Budget Hybrid Decoding (Treatment E, RQ2/RQ4)

**Entry:** Gate G2 passed. Exit: Gate G3.

1. Implement `residual_kv_decoder.py` with explicit B budgets.
2. Run on the single available chip:
   - Context: 256, 512, 1,024 tokens first; extend to 2K/4K only if memory and
     runtime allow.
   - Batch: 1 first; screen batch 2 only after single-sequence path is stable.
   - Precision: BF16 with the established TorchTPU numerical contract.
   - Budgets: 64, 256, 512, full cache, plus B=0 if checkpoint semantics support it.
   - Prompt types: existing prompts plus at least one long-range retrieval/passkey workload.
3. Measure warm and cold latency, memory, recomputation time, and exactness.
4. Measure persistent KV bytes, checkpoint bytes, transient reconstructed K/V
   bytes, scratch/workspace, peak TPU memory, and host memory.

**Gate G3:** At least one nontrivial hybrid budget improves the measured
latency/memory Pareto frontier over the custom full-KV baseline (treatment C),
with repeated measurements and no hidden correctness regression. Report the
region where full KV remains better.

---

## Stage 4 — Build a TPU Cost Model and Choose Budgets (Treatment E, RQ3/RQ5)

**Entry:** Gate G3 passed. Exit: Gate G4.

1. Measure K/V reconstruction and cache reads over multiple numbers of evicted
   tokens. Record effective bandwidth, achieved matrix throughput, and
   launch/synchronisation overhead where tooling permits.
2. Fit a simple model to predict the best B under a latency or memory constraint.
3. Compare the model's prediction against the best fixed budget on conditions
   not used to calibrate it.
4. Record cold compile/first-call cost, warm latency, recompilation count, and
   cache state separately for each budget.

**Gate G4:** The hardware-calibrated budget policy must outperform the best fixed
budget on held-out context/batch conditions after including policy and
compilation overhead.

---

## Stage 5 — Broader Validation (only if justified)

**Entry:** Gate G4 passed. Exit: Report.

1. Test a second standard-attention model if it fits the available hardware.
2. Test longer contexts and batch variation.
3. Test sliding-window attention only with explicit position-aware reconstruction.
4. Investigate vLLM TorchTPU/Pallas integration only if Colab evidence justifies
   a larger serving study and suitable compute becomes available.

Do not assume paid TPU resources, TPU VMs, multi-chip systems, or expanded TPU allocation.

---

## Artifact and Commit Discipline

- Raw JSONL records go to `research/results/raw/` and are authoritative.
- Derived CSV tables are generated by `research/benchmarks/aggregate.py` and go
  to `research/results/processed/`.
- Commit order for every stage: raw JSONL first, processed CSV second, report
  or interpretation third. Preserve failed and timed-out records in the raw commit.
- Run `bash scripts/scan_secrets.sh` before every research commit and push.
- Never commit secrets, model weights, downloaded caches, private notebooks,
  tunnel logs, or large transient runtime files.
- Make small atomic commits: one logical change per commit, with code, raw data,
  derived tables, and prose separated when they can be reviewed independently.
- Never mix behavior changes with formatting or unrelated cleanup.
- Work on `master`; the old research branch was deleted after merge.

---

## Verification Checklist (CPU, before hardware)

Run before any TPU experiment:

```bash
uv run --extra dev pytest tests/ -q
PYTHONPATH=src python research/validation/test_buffer_semantics.py
python research/validation/test_selective_head.py
python research/validation/test_numerical_contract.py
python research/validation/test_aggregate.py
python research/validation/test_reconstruction.py
python research/validation/test_checkpoint_audit.py
uvx ruff check src tests research
bash scripts/scan_secrets.sh
```

---

## TPU Session Runbook (summary)

1. Start Colab TPU v5e-1 runtime, run the zrok tunnel cell, copy share token.
2. SSH to Colab (`password: colab`).
3. Confirm required env vars are set (from kernel `/proc/<pid>/environ`):
   `TPU_SKIP_MDS_QUERY=1`, `TPU_CHIPS_PER_HOST_BOUNDS=2,2,1`,
   `TPU_HOST_BOUNDS=1,1,1`, `XRT_TPU_CONFIG=localservice;0;localhost:51011`.
   Put them in `/root/.ssh/environment` and `/etc/profile.d/00-colab-tpu.sh`.
4. Clone/pull repo on `master`, record `git rev-parse HEAD`.
5. `python research/benchmarks/probe_env.py` — capture baseline before touching chip.
6. `python research/benchmarks/torchtpu_gate.py` — fast gate.
7. `python research/benchmarks/torchtpu_gate.py --model` — model load + forward gate.
8. If gate fails: spend at most 10 minutes on ordered troubleshooting, then stop
   and report blocker. Do not silently fall back to PyTorch/XLA.
9. Numerical contract: isolated `medium` and `HIGHEST` compiler-cache probes before
   any precision comparison.
10. Run stages 1-4 sequentially, pulling results after every stage.
11. Stop at 105 minutes wall clock or when the runtime may be reclaimed.
12. Aggregate `runs.jsonl` into `summary.csv`; write report.

---

## Stop Rules

- Stop by 105 minutes even if the VM survives.
- Stop immediately if the numerical contract fails and the process begins
  reusing stale precision programs.
- Stop a stage after one hard timeout or repeated compile failure; preserve the
  record and move to the next stage manually.
- Do not start a long stage with less than 15 minutes remaining.
- Do not kill the notebook kernel; sshd and zrok are its children.
- Do not treat setup failures, CPU fallbacks, or incomplete runs as TPU results.

---

## Success Criteria and Publication Gate

A paper or research report must distinguish:
- what is reproduced from KV-Direct;
- what is newly measured on TorchTPU;
- what is newly implemented or proposed;
- what cannot be concluded from one v5e-1 device.

A one-chip reproduction may justify a workshop/artifact report. It does not
establish general TPU superiority or production serving gains.

State the limits of single-chip v5e-1 results in every research report.