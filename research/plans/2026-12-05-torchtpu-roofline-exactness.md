# TorchTPU Compilation Roofline and Exactness Contract: Implementation Plan

> **For agentic workers:** Hardware steps require a real Colab TPU `v5e-1`
> session and must not be marked complete from CPU output. All CPU-side code
> additions (`c_kv_compiled`, `drift_probe.py`, CPU tests) must pass before
> starting a TPU session.

**Goal:** Resolve the HF `generate()` vs device-resident compiled-KV confound,
measure the true TPU `v5e-1` MXU roofline crossover, attribute batch and
compile token divergences to layer drift vs logit near-ties, and verify the
cross-model `G0`-`G4` evidence bar on single-chip Colab `v5e-1`.

**Direction spec:** [`../RESEARCH_DIRECTION.md`](../RESEARCH_DIRECTION.md)
**Parent contract:** Root `AGENTS.md` and `research/AGENTS.md`

**Status:** Active plan (created 2026-12-05). Replaces
`2026-11-30-torchtpu-residual-kv-reconstruction.md` after Stage 0 falsification.

**Global Constraints:**
- Free-tier Colab managed TPU `v5e-1` only.
- One process and one `TORCHINDUCTOR_CACHE_DIR` per precision mode; set
  `TORCHINDUCTOR_AUTOGRAD_CACHE=0` on `torch_tpu 0.2.0`.
- Raise and record `--recompile-limit 64` so multi-shape runs never silently
  fall back to eager at Dynamo's default limit of `8`.
- Raw JSONL under `research/results/raw/` is authoritative; preserve failures
  and timeouts; commit raw JSONL -> processed CSV -> report sequentially.
- No emojis; dashes not em dashes.

---

## Pre-Session CPU Engineering (Before Touching Colab Quota)

Complete these tasks locally on CPU before requesting a TPU session. All new
code stays under `research/` (zero changes to `src/xla_bridge/`).

1. **Wire `c_kv_compiled` (and fix loop overheads) in `research/benchmarks/full_kv_decoder.py` and `run_matrix.py`:**
   - Currently `run_matrix.py` passes uncompiled `model` to
     `greedy_decode_full_kv` for treatment `c_kv`.
   - Add treatment `c_kv_compiled` in `run_matrix.py`: wrap `model` (or a
     last-token-only prefill+decode wrapper if needed, matching `c_last` on
     `lm_head` slicing) with `torch.compile(model, backend="tpu", dynamic=False)`
     on TPU and eager fallback on `--device cpu`.
   - Audit `full_kv_decoder.py` lines 107-116: currently `position = torch.tensor([prompt_len + step], device=device, dtype=torch.long)` allocates a new H2D/scalar tensor every decode step. Replace with a pre-allocated device tensor or pre-sliced `position_ids` buffer (`all_positions = torch.arange(total_len, device=device, dtype=torch.long)`) indexed by constant-shape slice `all_positions[step_pos:step_pos+1]` (or passed from a pre-allocated device tensor updated in place without Python scalar transfer) so `c_kv_compiled` does not pay unnecessary per-step host-to-device allocations or shape/value recompilations.
   - Add/extend a CPU validation test (e.g., `research/validation/test_full_kv_decoder.py` or `run_matrix.py --device cpu`) verifying `c_kv` and `c_kv_compiled` match `a` (`div=None`) on a tiny random model for batch 1 and batch 2.

2. **Add `research/benchmarks/drift_probe.py` (with CPU test):**
   - Purpose: separate **layer-body drift** (hidden states diverging before `lm_head`) from **near-tie logit flips** across `a`, `b_eager`, `b`, `c_kv_compiled`, `c_compiled`, and `c_last` at batch 1 (`256x64`, `512x16`) and replicated batch 2 (`64x16`, `256x16`).
   - Implementation: extend the pattern in `research/benchmarks/logit_probe.py` using forward hooks (similar to `research/benchmarks/reconstruction_verifier.py`) on `model.model.layers` (or `model.model.norm` output) to capture per-step final hidden states (and optional per-layer residual norm/max-abs diff vs eager batch-1 reference).
   - Required JSON output fields per step: `step`, `emitted_id`, `top1`, `top2`, `margin`, `hidden_l2_diff_vs_ref`, `hidden_max_abs_vs_ref`, and optional per-layer `layer_max_abs_diff`.
   - Add a CPU self-test (`research/validation/test_drift_probe.py`) using a tiny random Qwen3/Llama model verifying schema, exact parity with `hidden_l2_diff_vs_ref == 0.0` on identical paths, and nonzero diff detection under injected perturbation.

3. **Optional stage runner (`research/benchmarks/run_roofline_session.sh`):**
   - Mirror `run_next_session.sh` with stages `g0`, `g1`, `g2`, `g3`, `g4`,
     enforcing isolated `TORCHINDUCTOR_CACHE_DIR`, `TORCHINDUCTOR_AUTOGRAD_CACHE=0`,
     `--recompile-limit 64`, and `--dry-run` syntax checks.

4. **Run full CPU verification checklist:**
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

## Gate-by-Gate Live TPU Execution (Colab `v5e-1`, 105-min timebox)

### Gate G0 - Runtime & Numerical Contract (Target: T+0 to T+15 min)

1. Run `probe_env.py` and `torchtpu_gate.py --model`.
2. Run `verify_numerical_contract.py` in isolated cache directories for both
   `medium` and `highest`.
3. **Pass:** `torch_tpu` confirmed active and both contract JSONs report
   `"passed": true`.
4. **Fail:** Stop, preserve error records, do not fall back to `torch_xla`.

### Gate G1 - Matched Compiled-KV Confound & MXU Roofline (Target: T+15 to T+45 min)

Run in one isolated `medium` / `bfloat16` process with `--recompile-limit 64`:

- **Batch 1 conditions:** `64x16, 256x16, 512x16, 1024x16` and `256x64`.
- **Batch 2 conditions:** `64x16, 256x16` (plus `512x16` if time permits).
- **Treatments:** `b, c_kv, c_kv_compiled, c_last` (plus `a` on batch-2 / parity
  anchor cells).
- **Measurements:** Cold first-call latency, warm median tok/s, `materialize_s`,
  peak HBM (`max_memory_allocated`), and greedy parity vs `a`/`b`.

**Decision rule:**
- If `c_kv_compiled` beats `c_last` at every shape -> retire any "no-KV is faster
  than KV caching" claim; frame findings around HF `generate()` host overhead
  (`b` vs `c_kv_compiled`) and MXU utilization (`c_kv_compiled` vs `c_last`).
- If `c_last` beats `c_kv_compiled` at short context -> measure exact crossover
  where quadratic recompute loses to static-KV memory reads.

### Gate G2 - Stage-0 Residual-KV Closure Check (Optional, <=10 min)

Run once on `v5e-1` only if session time allows after G1:
```bash
python research/benchmarks/reconstruction_verifier.py \
  --dtype bfloat16 --device tpu --prompt-name passkey \
  --out research/results/raw/reconstruction_v5e1_passkey.jsonl
```
Record TPU confirmation of Stage 0 and keep the residual-KV track closed.

### Gate G3 - Drift Attribution & Batch-Invariance Diagnostics (Target: T+45 to T+75 min)

Run `drift_probe.py` and targeted precision diagnostics on divergent cells:
- Batch 1: `256x64` and `512x16` (`a`, `b_eager`, `b`, `c_kv_compiled`, `c_last`).
- Batch 2: `64x16` and `256x16` (replicated prompt, comparing batch-row 0 vs batch-1
  reference hidden states and logits).
- Test whether targeted precision boundaries (e.g., FP32 RMSNorm/RoPE or
  `HIGHEST` on `c_kv_compiled` and `c_last` in isolated caches) eliminate batch
  and compile divergence and at what latency/memory cost.

**Pass:** Clean separation of tie-only flips vs body-drift flips, plus measured
cost-vs-parity points for `bf16 medium`, `c_rescue`, targeted FP32, and `HIGHEST`.

### Gate G4 - Cross-Model & Fresh-Session Reproducibility (Session 2 / Next Quota)

In a **fresh** Colab `v5e-1` session:
1. Re-verify Gate G0 (`medium` and `highest` contracts).
2. Run a second model that fits `16 GB` HBM (`Qwen/Qwen3-1.7B` or
   `meta-llama/Llama-3.2-1B` / open equivalent) on `64x16, 256x16, 512x16` for
   `a, b, c_kv_compiled, c_last` across two prompt families (`crossover`, `passkey`).
3. **Pass:** Core G1 roofline relationship and G3 compile/batch exactness
   findings replicate on >=2 models and >=2 prompt families.
