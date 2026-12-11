# TorchTPU Roofline, Matched KV-vs-Recompute Crossover, and Exactness Contract: Research Direction


**Primary Session 4 report:** [`reports/roofline_exactness.md`](reports/roofline_exactness.md)

**Prior baseline evidence:** [`reports/findings.md`](reports/findings.md), [`reports/extended_probe.md`](reports/extended_probe.md), [`reports/session2_findings.md`](reports/session2_findings.md), [`reports/stage0_audit.md`](reports/stage0_audit.md), and [`reports/session3_blocker.md`](reports/session3_blocker.md)

**Target hardware currently available:** one free-tier Google Colab managed TPU v5e-1

**Starting model:** `Qwen/Qwen3-0.6B`, revision `c1899de289a04d12100db370d81485cdf75e47ca`

## Executive decision

Close the residual-to-KV reconstruction track (KV-Direct, arXiv:2603.19664) as a primary direction and steer the project into a **TorchTPU compilation roofline and numerical-exactness study** structured around explicit decision gates (`G0` through `G5`) on single-chip Colab TPU `v5e-1`.

Two evidence-based reasons drive this pivot:

1. **Stage 0 refuted the residual-checkpoint memory premise for modern GQA models.** [`reports/stage0_audit.md`](reports/stage0_audit.md) established on CPU that Qwen3-0.6B layer residuals differ across all 28 layers (up to `6560` in float32), so per-layer checkpoints are required unless layers are replayed. Under per-layer accounting, Qwen3-0.6B saves only **2.0x** (not 56x), `Gemma 3-4B` is **0.8x** (strictly larger than its full KV cache), and any GQA model with `d_hidden >= 2 * n_kv * d_head` saves zero or negative memory while adding projection and norm FLOPs. At 1024 tokens, Qwen3-0.6B's full KV cache is ~117 MB on a 16 GB HBM v5e-1, so capacity is not the bottleneck.
2. **Sessions 1-2 uncovered high-signal TorchTPU systems findings that remain unisolated.** Compiled no-KV (`c_last`) ran at `73-366 tok/s` vs `40-50 tok/s` for HF `cache_implementation="static"` (`b`), **but** HF `generate()` keeps inputs on CPU and pays host-loop overhead per token, while our matched device-resident baseline `c_kv` (`full_kv_decoder.py`) is not yet wrapped in `torch.compile(backend="tpu", dynamic=False)`. Meanwhile, Sessions 1-2 recorded four under-studied TorchTPU correctness and compiler hazards: compilation-induced bf16 flips (`b_eager` matches `a` while `b` diverges), universal batch>=2 parity loss even on replicated prompts, cell-dependent failure of top-K FP32 `lm_head` rescue (`c_rescue`), and silent eager fallback at Dynamo `recompile_limit=8`.

The new research question is:

> **On TorchTPU, how much of the apparent no-KV speedup over `StaticCache` is HF `generate()` host overhead versus true TPU MXU arithmetic-intensity crossover, and what compiler, precision, and batch-invariance contract makes compiled TPU decoding both fast and token-exact?**


Free-tier Colab `v5e-1` (~105-minute ephemeral sessions, 16 GB HBM, single chip) can establish the single-chip roofline, resolve the host-overhead confound, and map precision/batch divergence mechanisms. It **cannot** answer the multi-generation and serving questions that make the study broadly useful to the TorchTPU and vLLM-TorchTPU ecosystem:

- **Cross-generation TPU scaling:** v5e vs v6e (Trillium) MXU ridge-point shifts, compile times, and numerical parity behavior.
- **Long-context and larger-model HBM pressure:** 2K-16K contexts and 1.7B-8B models (`Qwen3-1.7B/4B`, `Llama-3.2-1B/3B`, `Gemma-3-4B`) where KV footprint and compiled graph memory actually pressure HBM.
- **Production runner comparison:** comparing compiled `c_kv_compiled` and `c_last` against `vLLM-TorchTPU` / Pallas ragged-paged-attention kernels under controlled batch sizes.
- **Reproducible numerical contracts:** testing whether batch invariance and `HIGHEST`/selective-FP32 contracts hold across TPU generations and `torch_tpu` releases.

These gaps directly match expanded expectations: open benchmark harness, raw public datasets, reproducible compiler/precision contracts, and structured feedback to Google on TorchTPU.

## 2. Research questions and falsification criteria

### RQ1 - Compiled KV vs recompute roofline and host-overhead isolation

When `c_kv` uses identical device residency, sync boundaries, and `torch.compile(backend="tpu", dynamic=False)` (`c_kv_compiled`), how fast is compiled static KV compared to HF `generate(cache_implementation="static")` (`b`) and compiled last-token no-KV (`c_last`) across context lengths `64-1024` and batches `1-4`?

- **Falsification / branch:** If `c_kv_compiled` beats `c_last` at every tested shape, drop any claim that no-KV is faster than KV caching on TPU and center the performance finding on (a) quantifying HF `generate()` host-loop overhead and (b) measuring the MXU arithmetic-intensity curve against hardware roofline limits. If `c_last` matches or beats `c_kv_compiled` at short contexts, pinpoint the exact `batch * seq_len` crossover.

### RQ2 - Batch invariance and compilation-induced token divergence

Why do replicated batch `>=2` runs diverge from batch `1` across all compiled/cached treatments (`b`, `c_compiled`, `c_last`, `c_rescue`), and why do compiled paths (`b`, `c_compiled`) flip greedy tokens relative to `a` and `b_eager` on 256-512 token prompts?

- **Falsification:** Divergences are non-reproducible across isolated-cache runs, or disappear once cache layout / reduction contract is fixed.

### RQ3 - Drift attribution: logit ties vs body drift

When `c_rescue` fails (e.g., `256x64`, `512x16`, `512x64`, batch `2`), is the failure caused by hidden-state drift accumulated across transformer layers before `lm_head`, or by multi-candidate logit ties outside top-K / threshold `0.125`? Can targeted precision boundaries (e.g., FP32 RMSNorm/RoPE/attention scores or selective layers) recover parity at lower latency/memory cost than full-model `HIGHEST` (`64.6 tok/s`)?

- **Falsification:** Full `HIGHEST` is the only configuration that stabilizes parity, or targeted FP32 layers cost nearly as much latency as full `HIGHEST` without closing the divergence gap.

### RQ4 - Cross-model and cross-session numerical contract

Does the documented contract (`TORCHINDUCTOR_AUTOGRAD_CACHE=0`, isolated `TORCHINDUCTOR_CACHE_DIR` per precision mode, explicit `recompile_limit`, pinned matmul precision and `allow_excess_precision`) produce reproducible throughput and exact parity across fresh Colab sessions and a second model architecture (`Qwen3-1.7B` or `Llama-3.2-1B`)?

- **Falsification:** Cross-session parity varies despite isolated caches and identical software/model revisions, or the contract fails to transfer to a second standard-attention model.

## 3. Required benchmark treatments

All device-resident treatments (`c_kv_compiled`, `c_kv`, `c`, `c_compiled`, `c_last`, `c_rescue`, and targeted-precision variants) must use identical token IDs, pinned model/tokenizer revisions, device placement, synchronization boundaries, and separate first-call vs steady-state accounting.

| ID | Treatment | Purpose |
|---|---|---|
| `a` | HF `generate()` default cache | Eager reference and parity anchor |
| `b` | HF `generate(cache_implementation="static")` | Framework static-cache reference (measures framework host+compile path) |
| `b_eager` | HF `generate(cache_implementation="static", disable_compile=True)` | Separates `StaticCache` structure from `torch.compile` numerics |
| `c_kv` | Custom device-resident `StaticCache` decoder, eager | Eager device-resident KV control |
| `c_kv_compiled` | Custom device-resident `StaticCache` decoder behind `torch.compile(backend="tpu", dynamic=False)` | **Primary matched KV baseline** (eliminates HF `generate()` host overhead) |
| `c_last` | Compiled fixed-window no-KV with last-token `lm_head` | **Primary matched recompute endpoint** |
| `c_rescue` | `c_last` + top-K FP32 `lm_head` rescue | Tests head-only numerical repair |
| `c_kv_highest` / `c_last_highest` | Cache-isolated fp32 `HIGHEST` controls | Reference full-precision ceiling |

## 4. Multigated decision index

Every TPU session and milestone is governed by explicit gates. Do not advance to a downstream gate or submit a follow-up study unless the prerequisite gate passes with committed raw JSONL evidence.

| Gate | Scope & Hardware | Entry Criteria | Pass Criteria | Fail / Pivot Rule |
|---|---|---|---|---|
| **G0: Runtime & Numerical Contract** | Colab `v5e-1` | Fresh runtime; `probe_env.py` + `torchtpu_gate.py --model` | `torch_tpu` active; `verify_numerical_contract.py` passes in isolated caches for both `medium` and `highest`. | Stop immediately; record blocker. Never substitute `torch_xla` or CPU. |
| **G1: Matched `c_kv_compiled` Confound** | Colab `v5e-1` | G0 passed; `c_kv_compiled` wired and CPU smoke-tested | `c_kv_compiled` matches `b` parity (`div=None` or characterized tie); steady-state tok/s measured across `64x16, 256x16, 512x16, 1024x16` (batch 1) and `64x16, 256x16` (batch 2) alongside `b` and `c_last`. | **Always informative:** if `c_kv_compiled` beats `c_last` everywhere, retire "no-KV speedup" claim and pivot performance thesis to HF `generate()` host overhead + MXU roofline. If `c_last` wins at short context, record exact crossover. |
| **G2: Residual-KV Closure (Optional, <=10 min)** | Colab `v5e-1` | G0 passed | One-shot `reconstruction_verifier.py --dtype bfloat16 --device tpu --prompt-name passkey` confirms `all_k_exact` and `all_v_exact` on chip. | Record raw JSONL and close the KV-Direct track regardless of outcome; do not build `residual_kv_decoder.py` unless a >4B HBM-bound case arises later. |
| **G3: Drift Attribution & Selective Repair** | Colab `v5e-1` | G1 passed | Hidden-state drift (layerwise L2/max-abs vs `a` / `b_eager`) and top-2 logit gaps collected on divergent batch-1 (`256x64, 512x16`) and batch-2 (`64x16, 256x16`) cells; targeted precision intervention tested against `c_rescue` and `HIGHEST`. | If targeted FP32 fails to beat `HIGHEST` on cost/parity, report negative repair result and document exactness cost frontier. |
| **G4: Cross-Model & Fresh-Session Contract** | Colab `v5e-1` | G1 and G3 passed | Core roofline (`c_kv_compiled` vs `c_last`) + batch/precision contract reproduced on a fresh Colab session and at least one second model (`Qwen/Qwen3-1.7B` or `Llama-3.2-1B`) + second prompt family (`passkey` / `technical`). | If second model fails to fit or compile cleanly, document exact OOM/unsupported-op boundary before revising scope. |

## 5. Status of existing repository work

### Keep as foundational baseline evidence

- `research/reports/findings.md` - negative eager no-KV result and runtime setup record.
- `research/reports/extended_probe.md` - compiled reversal, `b_eager` isolation, and logit-tie probes.
- `research/reports/session2_findings.md` - `c_last`, `c_rescue` threshold sweep, Dynamo `recompile_limit=8` fallback discovery, batch 2/4 results, and cache-isolated `HIGHEST` diagnostic.
- `research/reports/stage0_audit.md` - CPU proof of Qwen3 `k_norm` requirement and falsification of KV-Direct's one-vector-per-token (`56x` -> `2.0x`) accounting claim.
- All 64+ raw files, derived CSVs, `verify_numerical_contract.py`, `selective_head.py`, `tie_audit.py`, and `prompts/prompt_corpus.jsonl`.

### Demote or close

- **Residual-checkpoint hybrid decoder (`residual_kv_decoder.py`) and budget policy (`cost_model.py`):** Closed at Gate G0/Stage 0; do not spend live TPU quota building a hybrid decoder whose per-layer memory ratio is `<=1x` on modern GQA models.
- **Unmatched `c_last` vs HF `b` speedup claims:** Demote to "framework host-overhead vs compiled recompute" until Gate G1 measures `c_kv_compiled` under identical device residency.

### Completed in Session 4 (`2026-12-11`, `6ffbcc588f32`)

1. Wired `c_kv_compiled` (with `StaticCache.early_initialization()`) into `research/benchmarks/run_matrix.py` and `research/benchmarks/full_kv_decoder.py`, resolving the host-overhead confound (`155-243 tok/s` vs HF `StaticCache` `40-49 tok/s` on `0.6B`; `94-131 tok/s` vs `37-41 tok/s` on `1.7B`) and locating the `~256`-token MXU crossover.
2. Built and ran `research/benchmarks/drift_probe.py` across `0.6B` and `1.7B`, establishing bounded pre-`lm_head` hidden drift (`1.66-5.76` L2) and proving eager `a` (`DynamicCache`) flipped across batch sizes while `c_last` remained batch-invariant.
3. Executed Gates `G0`-`G4` plus `1500x16` and `1563x16` `passkey` retrieval, documented in [`reports/roofline_exactness.md`](reports/roofline_exactness.md).

## 6. Explicit non-goals

- Claiming residual checkpointing or hybrid KV caching as a contribution, or reviving KV-Direct's `56x` memory claim.
- Claiming no-KV beats KV caching on TPU without a compiled, device-resident `c_kv_compiled` comparison.
- Claiming production serving superiority over `vLLM-TorchTPU` or Pallas kernels from single-chip Colab runs.
- Provisioning paid TPU VMs or claiming multi-chip / `v6e` behavior without hardware runs on those devices.
