# Recompute or Cache on TPU Implementation Plan

> **For agentic workers:** Use `executing-plans` for inline execution or
> `subagent-driven-development` for independent leaves. Hardware steps require
> a real Colab TPU session and must not be marked complete from CPU output.

**Goal:** Close the strongest literature-backed gap with a TPU crossover map,
a measured token-exactness contract, and a tested selective-repair treatment.

**Architecture:** Reuse the existing JSONL matrix driver. Add a numerical
contract gate, a `c_rescue` treatment, a staged crossover runner, and
batch/precision-aware aggregation. Keep all hardware artifacts under
`research/` and pull them locally after every stage.

**Tech Stack:** Python 3.11+, PyTorch, TorchTPU, Hugging Face Transformers,
Qwen3-0.6B, Bash, CSV/JSONL.

**Spec:** `research/SPEC.md`

## Global Constraints

- Free-tier Colab managed TPU v5e-1 only for the current phase.
- No paid TPU VM, multi-chip claim, or silent backend substitution.
- One process and one compiler-cache directory per precision mode.
- `TORCHINDUCTOR_AUTOGRAD_CACHE=0` on torch_tpu 0.2.0.
- Do not call fp32 tensor dtype full fp32 unless `HIGHEST` passes the contract gate.
- Raw JSONL is authoritative; preserve failures and timeouts.
- No model weights, credentials, caches, or large profiler dumps in Git.
- No emojis; dashes not em dashes.

---

## Completed foundation

- [x] `c_rescue` wrapper and top-K FP32 correction exist in
  `research/benchmarks/selective_head.py`.
- [x] `run_matrix.py` exposes `--rescue-threshold`, `--rescue-k`, and treatment
  `c_rescue`.
- [x] Tiny Qwen3 CPU integration tests pass for safe and always-triggered rescue.
- [x] `verify_numerical_contract.py` detects stale compiled precision programs.
- [x] `run_crossover.sh` stages contract, core, batch, and precision runs.
- [x] `aggregate.py` keeps batch, dtype, and matmul precision in the cell key.
- [x] A 1,503-token deterministic crossover prompt exists.

Verification for the completed foundation:

```bash
python3.14 research/validation/test_selective_head.py
python3.14 research/validation/test_numerical_contract.py
python3.14 research/validation/test_aggregate.py
PYTHONPATH=src python3.14 research/validation/test_buffer_semantics.py
uvx ruff check src tests research
bash -n research/benchmarks/run_crossover.sh
research/benchmarks/run_crossover.sh dryrun --dry-run
```

Expected: 6 selective-head tests, 3 numerical-contract tests, 1 aggregation
test, 8 buffer checks, clean Ruff, clean Bash syntax, and seven printed
commands.

## Task 1: Fresh-session numerical contract

**Files:**

- Modify: none.
- Produce: `research/results/raw/numerical_contract_<session>_<mode>.json`.

**Interfaces:**

- Consumes: `research/benchmarks/verify_numerical_contract.py`.
- Produces: two passing contract records, one for `medium` and one for
  `highest`, with isolated cache directories.

- [ ] **Step 1: Start a fresh Colab runtime and verify identity**

Run:

```bash
python research/benchmarks/probe_env.py
python research/benchmarks/torchtpu_gate.py
```

Expected: real TorchTPU v5e-1 identity and a passing gate.

- [ ] **Step 2: Run the staged contract checks**

Run:

```bash
bash research/benchmarks/run_crossover.sh v5e1-crossover
```

The script stops immediately if either contract check fails. Expected:
`passed: true` for both modes and different cache directories in the records.

- [ ] **Step 3: Pull and commit the contract records**

Run locally:

```bash
bash research/benchmarks/pull_results.sh
git add research/results/raw/numerical_contract_v5e1-crossover_*.json
git commit -m "research: verify TPU numerical contract"
```

## Task 2: Rescue pilot

**Files:**

- Produce: `research/results/raw/runs_crossover_pilot.jsonl`.
- Produce: `research/results/raw/correctness_crossover_pilot.jsonl`.

**Interfaces:**

- Consumes: `run_matrix.py` treatment `c_rescue`.
- Produces: one complete 64x16 cell for `a`, `b`, `c_compiled`, and `c_rescue`.

- [ ] **Step 1: Run the pilot in an isolated medium cache**

```bash
TORCHINDUCTOR_AUTOGRAD_CACHE=0 \
TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor-v5e1-pilot-medium \
python research/benchmarks/run_matrix.py \
  --session v5e1-pilot \
  --prompt crossover \
  --conditions 64x16 \
  --treatments a,b,c_compiled,c_rescue \
  --batch 1 \
  --dtype bfloat16 \
  --matmul-precision medium \
  --rescue-threshold 0.125 \
  --rescue-k 8 \
  --reps 3 \
  --timeout 240 \
  --out research/results/raw/runs_crossover_pilot.jsonl \
  --correctness research/results/raw/correctness_crossover_pilot.jsonl
```

Expected: 20 records - four started and four ok per phase across first, warm,
and measured phases.

- [ ] **Step 2: Aggregate and inspect parity**

```bash
python research/benchmarks/aggregate.py \
  --runs research/results/raw/runs_crossover_pilot.jsonl \
  --out research/results/processed/summary_crossover_pilot.csv
```

Expected: four cells, separate batch/precision columns, and parity lines for
`b`, `c_compiled`, and `c_rescue` against `a`.

- [ ] **Step 3: Pull and commit before expanding**

```bash
bash research/benchmarks/pull_results.sh
git add research/results/raw/*crossover_pilot* research/results/processed/summary_crossover_pilot.csv
git commit -m "research: crossover rescue pilot"
```

## Task 3: Core batch-1 crossover

**Files:**

- Produce: `research/results/raw/runs_crossover_core.jsonl`.
- Produce: `research/results/processed/summary_crossover_core.csv`.

**Interfaces:**

- Consumes: staged runner core matrix.
- Produces: 60 cells across four prompt lengths, three generation lengths,
  and five treatments.

- [ ] **Step 1: Run the core matrix**

```bash
bash research/benchmarks/run_crossover.sh v5e1-crossover
```

If the session cannot finish, let `--resume` continue in the next session.
Do not change the session name when resuming the same matrix.

- [ ] **Step 2: Aggregate after every pulled batch**

```bash
python research/benchmarks/aggregate.py \
  --runs research/results/raw/runs_crossover_core.jsonl \
  --out research/results/processed/summary_crossover_core.csv
```

- [ ] **Step 3: Check the performance gate**

A cell counts as a no-KV win only when `c_compiled` median tok/s is at least
10% above `b` and the direction holds across all three measured reps.

- [ ] **Step 4: Commit raw and derived artifacts**

```bash
git add research/results/raw/*crossover_core* research/results/processed/summary_crossover_core.csv
git commit -m "research: core TPU crossover matrix"
```

## Task 4: Batch 2 and batch 4 screen

**Files:**

- Produce: `runs_crossover_batch2.jsonl`, `runs_crossover_batch4.jsonl`.
- Produce: matching summary CSVs.

**Interfaces:**

- Consumes: staged runner batch matrices.
- Produces: exact-agreement and aggregate-throughput evidence for batch-shaped
  execution.

- [ ] **Step 1: Run both batch matrices**

```bash
bash research/benchmarks/run_crossover.sh v5e1-crossover
```

- [ ] **Step 2: Aggregate each file separately**

```bash
python research/benchmarks/aggregate.py \
  --runs research/results/raw/runs_crossover_batch2.jsonl \
  --out research/results/processed/summary_crossover_batch2.csv
python research/benchmarks/aggregate.py \
  --runs research/results/raw/runs_crossover_batch4.jsonl \
  --out research/results/processed/summary_crossover_batch4.csv
```

- [ ] **Step 3: Record first divergence and rescue outcome**

Compare `a`, `c_compiled`, and `c_rescue` token IDs in every cell. A rescue is
successful only when it changes a divergent sequence into an exact match.

- [ ] **Step 4: Commit the batch evidence**

```bash
git add research/results/raw/*crossover_batch* research/results/processed/summary_crossover_batch*.csv
git commit -m "research: TPU crossover batch screen"
```

## Task 5: Precision diagnostic

**Files:**

- Produce: `runs_crossover_precision-medium.jsonl` and
  `runs_crossover_precision-highest.jsonl`.
- Produce: matching summary CSVs and contract JSON.

**Interfaces:**

- Consumes: isolated `medium` and `highest` processes.
- Produces: evidence for or against a full-fp32 exactness claim.

- [ ] **Step 1: Confirm the `highest` contract record**

Expected: compiled and eager probe values both equal
`1.0078277587890625`, with `passed: true`.

- [ ] **Step 2: Run both precision matrices**

```bash
bash research/benchmarks/run_crossover.sh v5e1-crossover
```

- [ ] **Step 3: Aggregate separately**

```bash
python research/benchmarks/aggregate.py \
  --runs research/results/raw/runs_crossover_precision-medium.jsonl \
  --out research/results/processed/summary_crossover_precision_medium.csv
python research/benchmarks/aggregate.py \
  --runs research/results/raw/runs_crossover_precision-highest.jsonl \
  --out research/results/processed/summary_crossover_precision_highest.csv
```

- [ ] **Step 4: State the result narrowly**

Allowed claim: "HIGHEST changed parity in these cells under an isolated cache."
Forbidden claim: "fp32 fixes determinism" unless every tested execution
variation is bitwise identical.

## Task 6: Crossover report and artifact release

**Files:**

- Create: `research/reports/crossover.md`.
- Modify: `README.md` with the new result and corrected precision language.
- Modify: `research/SPEC.md` only if the measured result changes the design.

**Interfaces:**

- Consumes: all crossover raw JSONL, summaries, and contract records.
- Produces: public report, reproduction commands, figures or tables, and a
  go/no-go recommendation.

- [ ] **Step 1: Write the report sections**

Required sections: abstract, runtime manifest, numerical contract, treatments,
performance crossover, exactness map, rescue result, precision diagnostic,
negative regions, threats to validity, reproduction, artifact index.

- [ ] **Step 2: Verify every number against raw data**

Re-run aggregation and compare report tables with CSV output. Do not copy a
number from an earlier report without checking the raw file.

- [ ] **Step 3: Run full local verification**

```bash
python3.14 research/validation/test_selective_head.py
python3.14 research/validation/test_numerical_contract.py
python3.14 research/validation/test_aggregate.py
PYTHONPATH=src python3.14 research/validation/test_buffer_semantics.py
uv run --extra dev pytest tests/ -q
uvx ruff check src tests research
```

- [ ] **Step 4: Commit and push the release**

```bash
git add README.md research
git commit -m "research: TPU crossover and exactness report"
git push origin master
```

## Task 7: TRC application package

**Files:**

- Create: `research/proposals/TRC.md`.
- Modify: `README.md` proposal link if the proposal is public.

**Interfaces:**

- Consumes: completed crossover report and official TRC pages.
- Produces: a concise, evidence-backed project narrative and compute request.

- [ ] **Step 1: Write the one-page narrative**

Include problem, prior work, current evidence, proposed TPU-scale extension,
open-source deliverables, feedback commitment, and exact acknowledgement text.

- [ ] **Step 2: Verify official program statements**

Use only the current official TRC About and FAQ pages. Do not invent deadlines,
eligibility restrictions, chip allocations, or award guarantees.

- [ ] **Step 3: Submit only after the crossover report exists**

The proposal must link to public code and data. A plan without measurements is
not the application package.
