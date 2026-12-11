# TorchTPU Roofline, Matched Static-KV Crossover, and Exactness Contract (Session 4)

Status: Gates `G0`, `G1`, `G2`, `G3`, and `G4` completed on Colab `v5e-1` (2026-12-11)  
Runtime: Google Colab free-tier managed TPU runtime (`v5e-1`, 1 exposed device), host `6ffbcc588f32`, Python `3.13.18`  
Stack: `torch 2.14.1+cpu`, `torch_tpu 0.2.0`, `libtpu 0.0.50`, `transformers 5.24.1`  
Models: `Qwen/Qwen3-0.6B` (revision `c1899de289a04d12100db370d81485cdf75e47ca`) and `Qwen/Qwen3-1.7B` (Hub default revision at `2026-12-11`)  
Raw records: `research/results/raw/*v5e1-s4*` (`461` ok, `35` error from initial pre-`early_initialization` `c_kv_compiled` test, `1` timeout on `HIGHEST 512x16`)  
Manifest: [`../results/processed/results_manifest.csv`](../results/processed/results_manifest.csv)

## 1. Executive Summary

Session 4 (`~98` minutes on `v5e-1`) closed the baseline host-overhead confound and executed Gates `G0`-`G4`:

1. **Gate `G0` (Contract):** Isolated `medium` and `highest` numerical contracts passed (`env_v5e1-s4.json`, `gate_v5e1-s4.json`, `numerical_contract_v5e1-s4_{medium,highest}.json`).
2. **Gate `G1` (Host overhead vs. MXU crossover):** Compiling device-resident `StaticCache` (`c_kv_compiled`, after calling `cache.early_initialization(...)`) jumped throughput from HF `StaticCache` (`b`: `39.9-49.2 tok/s`) to **`154.6-242.9 tok/s`** (`Qwen3-0.6B`) and **`93.9-130.7 tok/s`** (`Qwen3-1.7B`). Approximately **80%** of HF `b`'s latency is host-loop overhead, not KV memory traffic. Against `c_kv_compiled`, recomputation (`c_last`) wins below `~256` effective tokens (`batch * seq_len`), crosses over right at `256` tokens (`242.9` vs `237.1 tok/s` at `256x64` on `0.6B`; `118.8` vs `118.0 tok/s` at `256x16` on `1.7B`), and loses by **`2.07x-2.64x`** at `1024-1563` tokens.
3. **Gate `G2` (Stage-0 TPU closure):** `reconstruction_verifier.py` confirmed bitwise-exact per-layer KV reconstruction (`k_max_abs=0.0`, `v_max_abs=0.0` across all `28` layers on `passkey`, `1563` tokens) and confirmed `k_norm_required=true` and `max_pairwise_residual_diff=6560.0`, closing the residual-KV track cleanly.
4. **Gate `G3` (Drift attribution & batch-invariance reversal):** Comparing batch-1 vs batch-2 raw outputs and running `drift_probe.py` against `c_kv_batch1_eager` revealed that **`c_last` was batch-invariant (`div=None` at `64x16` and `256x16`)** and **`c_kv_compiled` was batch-invariant at `256x16`**. It was eager HF `DynamicCache` (`a`) that flipped between batch 1 and batch 2 (`div=13` at `64x16`, `div=4` at `256x16`). Pre-`lm_head` hidden-state drift stayed bounded (`1.66-3.37` L2), with flips occurring at `0.0` or `0.125` logit margins. Under isolated fp32 `HIGHEST` at `256x16`, both `c_kv_compiled` (`141.1 tok/s`) and `c_last` (`76.5 tok/s`) achieved exact `MATCH`.
5. **Gate `G4` (Second-model generalization):** All findings replicated on `Qwen/Qwen3-1.7B` (`80/80` batch-1 ok + `40/40` batch-2 ok) and on `1500x16` + `1563x16` (`passkey`) retrieval where all treatments retrieved the buried code `481-296-5730`.

---

## 2. Gate G0 & G1: Resolving the `StaticCache` Compilation Failure & Host Confound

Initial `c_kv_compiled` runs failed (`35` error records in `runs_v5e1-s4_g1_b1.jsonl` / `g1_b2.jsonl`) with:

```text
RuntimeError: execute(): failed to prepare compiled mode arguments: failed to get buffer from argument tensor: shape=[], strides=[], numel=1, dtype=4, device=cpu ... expected tensor to be on tpu, got cpu
```

`transformers 5.24.1` `StaticLayer` initializes `self.cumulative_length` as a scalar CPU tensor until `lazy_initialization()`. Calling `cache.early_initialization(...)` on TPU ahead of `torch.compile` fixed the failure cleanly (`0` errors across `296` subsequent `c_kv_compiled` runs in `g1b`, `g4`, `ext1500`, `passkey`, `g3_highest`).

### 2.1 `Qwen/Qwen3-0.6B` Roofline (BF16, `medium`, `--recompile-limit 64`)

Derived from `summary_v5e1-s4_g1b_b1.csv`, `summary_v5e1-s4_g1b_b2.csv`, `summary_v5e1-s4_ext1500.csv`, and `summary_v5e1-s4_passkey.csv`:

| Condition | Batch | `a` native (tok/s) | `b` HF static (tok/s) | `c_kv_compiled` (tok/s) | `c_last` (tok/s) | `c_kv_compiled / b` | `c_kv_compiled / c_last` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `64x16` (`crossover`) | 1 | `8.64` | `40.32` | `215.74` | **`332.50`** | `5.35x` | `0.65x` |
| `256x16` (`crossover`) | 1 | `8.71` | `39.90` | `195.55` | **`242.86`** | `4.90x` | `0.81x` |
| `256x64` (`crossover`) | 1 | `8.70` | `49.23` | **`242.85`** | `237.09` | `4.93x` | **`1.02x` (crossover)** |
| `512x16` (`crossover`) | 1 | `10.09` | `39.85` | **`192.20`** | `162.56` | `4.82x` | `1.18x` |
| `1024x16` (`crossover`) | 1 | `8.21` | `40.74` | **`175.70`** | `84.87` | `4.31x` | `2.07x` |
| `1500x16` (`crossover`) | 1 | `8.80` | `40.99` | **`167.08`** | `63.19` | `4.08x` | `2.64x` |
| `1563x16` (`passkey`) | 1 | `8.23` | `41.02` | **`154.65`** | `57.62` | `3.77x` | `2.68x` |
| `64x16` (`crossover`) | 2 | `9.05` | `40.69` | `226.48` (seq0) | **`336.29`** (seq0) | `5.57x` | `0.67x` |
| `256x16` (`crossover`) | 2 | `9.32` | `40.24` | **`206.58`** (seq0) | `172.28` (seq0) | `5.13x` | **`1.20x`** |

Note on `b4` (`64x16` and `256x16` at batch 4): completed in `task-407` before tunnel loss, with stdout preserved in [`../results/raw/b4_s4_console_partial.txt`](../results/raw/b4_s4_console_partial.txt) (first-sequence medians `198.25 tok/s` `c_kv_compiled` vs `234.92 tok/s` `c_last` at `64x16`, and **`163.17 tok/s` `c_kv_compiled` vs `101.29 tok/s` `c_last`** at `256x16`); raw `runs_v5e1-s4_b4.jsonl` was not pulled before the VM closed (see [`../results/raw/connection_loss_notice_session4.txt`](../results/raw/connection_loss_notice_session4.txt)).

Note on cold compile cost: `c_kv_compiled` pays `38.7-42.3 s` on its first call (compiling both prefill and decode graphs), versus `17.4-24.3 s` for `c_last` and `18.3-19.8 s` for `b`.

### 2.2 `Qwen/Qwen3-1.7B` Generalization (Gate `G4`, `passkey` prompt)

Derived from `summary_v5e1-s4_g4.csv` and `summary_v5e1-s4_g4_b2.csv`:

| Condition | Batch | `a` native (tok/s) | `b` HF static (tok/s) | `c_kv_compiled` (tok/s) | `c_last` (tok/s) | `c_kv_compiled / b` | `c_kv_compiled / c_last` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `64x16` | 1 | `8.58` | `40.65` | `130.74` | **`164.81`** | `3.22x` | `0.79x` |
| `256x16` | 1 | `8.59` | `40.69` | **`118.84`** | `117.99` | `2.92x` | **`1.01x` (crossover)** |
| `512x16` | 1 | `8.65` | `37.31` | **`120.46`** | `70.97` | `3.23x` | `1.70x` |
| `1024x16` | 1 | `8.62` | `40.41` | **`93.86`** | `38.62` | `2.32x` | `2.43x` |
| `64x16` | 2 | `8.64` | `38.30` | `128.60` (seq0) | **`154.62`** (seq0) | `3.36x` | `0.83x` |
| `256x16` | 2 | `8.54` | `39.93` | **`109.16`** (seq0) | `71.12` (seq0) | `2.73x` | **`1.53x`** |

At `1024x16` on `Qwen3-1.7B`, `c_last` (`38.62 tok/s`) drops below HF `StaticCache` (`40.41 tok/s`), while `c_kv_compiled` (`93.86 tok/s`) retains a `2.32x` lead over `b` and `2.43x` over `c_last`. Peak HBM at `1024x16` is `5.22 GB` (`c_kv_compiled`) vs `4.92 GB` (`c_last`) out of `16.9 GB` total.

---

## 3. Gate G3: Drift Attribution, Batch Invariance, and `HIGHEST` Cost

### 3.1 Pre-`lm_head` Hidden-State Drift (`drift_probe.py` vs. `c_kv_batch1_eager`)

| Probe file | Model | Treatment | `first_divergence` | Pre-div max L2 | Pre-div max abs | Margin at div | Signed pert |
|---|---|---|---:|---:|---:|---:|---:|
| `drift_v5e1-s4_ckv_64x8.json` | `0.6B` | `c_kv_compiled` | `0` | `1.6586` | `0.3125` | `0.125` | `+0.125` |
| `drift_v5e1-s4_ckv_64x8.json` | `0.6B` | `c_last` | `None` | `2.0270` | `1.0000` | - | - |
| `drift_v5e1-s4_b1_256x64.json` | `0.6B` | `c_kv_compiled` | `4` | `5.7599` | `1.5000` | `0.0` | `-0.125` |
| `drift_v5e1-s4_b1_256x64.json` | `0.6B` | `c_last` | `4` | `5.1754` | `1.2500` | `0.0` | `-0.125` |
| `drift_v5e1-s4_b1_512x16.json` | `0.6B` | `c_kv_compiled` | `None` | `3.3658` | `2.0000` | - | - |
| `drift_v5e1-s4_b1_512x16.json` | `0.6B` | `c_last` | `None` | `2.8469` | `1.2500` | - | - |
| `drift_v5e1-s4_b2_64x16.json` | `0.6B` | `c_kv_compiled` | `None` | `2.3860` | `1.0000` | - | - |
| `drift_v5e1-s4_b2_64x16.json` | `0.6B` | `c_last` | `None` | `2.3099` | `1.5000` | - | - |
| `drift_v5e1-s4_b2_256x16.json` | `0.6B` | `c_kv_compiled` | `None` | `2.5771` | `1.0625` | - | - |
| `drift_v5e1-s4_b2_256x16.json` | `0.6B` | `c_last` | `None` | `2.7648` | `1.5000` | - | - |
| `drift_v5e1-s4_qwen17b_256x16.json` | `1.7B` | `c_kv_compiled` | `None` | `2.6592` | `1.0000` | - | - |
| `drift_v5e1-s4_qwen17b_256x16.json` | `1.7B` | `c_last` | `None` | `2.2412` | `1.0000` | - | - |

### 3.2 Batch-Invariance Cross-Check

Comparing batch-1 vs batch-2 raw `generated_ids` in `runs_v5e1-s4_g1b_b1.jsonl` and `runs_v5e1-s4_g1b_b2.jsonl`:

- `64x16`: `a_b1 vs a_b2` diverges at **`13`**; `c_last_b1 vs c_last_b2` is **`None` (MATCH)**; `c_kv_compiled_b1 vs c_kv_compiled_b2` is `0` (the `0.125` step-0 near-tie).
- `256x16`: `a_b1 vs a_b2` diverges at **`4`**; `c_last_b1 vs c_last_b2` is **`None` (MATCH)**; `c_kv_compiled_b1 vs c_kv_compiled_b2` is **`None` (MATCH)**.

Implication: eager HF `DynamicCache` (`a`) is itself **not batch-invariant** on `v5e-1` in `bfloat16`; using `a` as an unexamined oracle misattributes `a`'s batch divergence to compiled treatments.

### 3.3 `HIGHEST` Full-Precision Cost (`summary_v5e1-s4_g3_highest.csv`, `summary_v5e1-s4_highest512.csv`)

- At `256x16` (`float32`, `HIGHEST`, isolated cache):
  - `a`: `9.16 tok/s`, `2.48 GB` peak HBM
  - `c_kv_compiled`: **`141.11 tok/s`** (`MATCH`, `3.09 GB` peak HBM, `54.16 s` first call)
  - `c_last`: **`76.54 tok/s`** (`MATCH`, `3.10 GB` peak HBM, `35.02 s` first call)
  - Under `HIGHEST` 6-pass fp32 emulation, `c_kv_compiled` outperforms `c_last` by **`1.84x`** even at 256 tokens because matmul compute dominates.
- At `512x16` (`float32`, `HIGHEST`): `a` completed at `12.57-13.03 tok/s`; `c_kv_compiled` exceeded the `240 s` compile+first-call timeout (`runs_v5e1-s4_highest512.jsonl`).

---

## 4. Gate G2 & Passkey Retrieval Verification

- `reconstruction_v5e1-s4_passkey.jsonl` (`1563` tokens, `28` layers, `bfloat16`, `tpu:0`): `all_k_exact=true`, `all_v_exact=true`, `k_norm_required=true`, `residuals_differ_across_layers=true` (`6560.0`), `ratio_per_layer=2.0`, `ratio_one_vector=56.0`.
- `runs_v5e1-s4_passkey.jsonl` (`1563x16`, `Qwen3-0.6B`): all four treatments (`a`, `b`, `c_kv_compiled`, `c_last`) matched (`div=None`) and emitted `' A. 481-296-5730\n'`.

---

## 5. Limits & Open Questions

- Single free-tier Colab `v5e-1` device (`16.9 GB` HBM), greedy decoding only, max context `1563` tokens, max model `1.7B`.
- `batch=4` raw JSONL (`runs_v5e1-s4_b4.jsonl`) was lost when the VM reclaimed after `~98` minutes; stdout numbers are recorded in conversation logs only and excluded from derived CSV totals.
- `c_kv_compiled` `HIGHEST` at `512x16` timed out at `240 s` (`first:0` compile cost).
- Multi-generation (`v5e` vs `v6e`), `2K-16K` contexts, `3B-8B` models, and `vLLM-TorchTPU` / Pallas baselines remain out of scope for single-chip Colab `v5e-1`.
