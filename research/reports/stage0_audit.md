# Stage 0 audit: KV-Direct on Qwen3-0.6B

Status: complete; CPU evidence only, no TPU claim
Date: 2026-12-02
Evidence base: arXiv:2603.19664v1, 13 pages, read in full; Qwen3-0.6B at
revision `c1899de289a04d12100db370d81485cdf75e47ca`; transformers 5.12.1,
torch 2.12.1, CPU only
Raw evidence: `research/results/raw/reconstruction_cpu_float32.jsonl`,
`research/results/raw/reconstruction_cpu_bfloat16.jsonl`

This report answers the Stage 0 gate in
[`RESEARCH_DIRECTION.md`](../RESEARCH_DIRECTION.md): what state does the method
actually need, what does it cost, and is the paper's one-vector-per-token
memory accounting reproducible.

## 1. What the paper claims

- Reconstruction identity (Eq 13-14): the cached key and value for layer `l`
  at position `p` are `RoPE(RMSNorm(h^(l)_p) W_k)` and
  `RMSNorm(h^(l)_p) W_v`.
- Per-token memory (Eq 23-25): KV costs `2 L n_kv d_head b` bytes, a residual
  checkpoint costs `d_hidden b` bytes, so the compression ratio is
  `2 L n_kv d_head / d_hidden`.
- Section 3.4 states: "A single residual vector serves all L layers; downstream
  K and V at any depth can be recomputed from it." Eq 28 likewise charges
  `(T - B) d_hidden b` for checkpoints, "shared across all layers".
- Table 1 reports `rho = 56` for Qwen3-0.6B and `27.2` for Gemma 3-4B.

## 2. What the paper's verified procedure requires

The empirical verification in Section 5.1 does not use one vector per token:

> "During a forward pass we capture both the cached KV entries and the residual
> stream `h^(l)` entering each layer, then reconstruct `K^(l)_recon` and
> `V^(l)_recon` from the residual and compare element-wise."

Algorithm 1 is consistent with that: the eviction step is
`STORE_RESIDUAL(C, l)` and takes the layer index, so `C` is layer-indexed.

`h^(l)` is layer-specific by construction. In a pre-norm block,
`h^(l+1) = h^(l) + attention(...) + MLP(...)`, so the residual entering layer
`l+1` is not the residual entering layer `l`. Eq 10 also quantifies over the
whole set `{h^(l)_p}` across layers, not a single vector.

There are therefore two readings of the memory claim:

1. **Per-layer checkpoints** (what the verification and Algorithm 1 do): storage
   is `L d_hidden b` per token, and the ratio is `2 n_kv d_head / d_hidden`.
2. **One vector per token** (what Eq 24, Eq 28, and Table 1 charge): storage is
   `d_hidden b`, but then layers other than the stored one require replaying
   part of the model, which contradicts the stated cost of "one matrix multiply
   plus a normalisation per evicted token per layer".

This audit does not allege that the implementation is wrong. Algorithm 1
suggests the implementation stores per layer, and the prose accounting is what
does not match. The distinction still changes the decision, because the ratio
differs by a factor of `L`.

## 3. Qwen3-0.6B dataflow

For each decoder layer `l`, with `h` the residual entering the layer:

1. `hn = input_layernorm(h)` (RMSNorm over the hidden dimension)
2. `k = k_proj(hn)`, reshaped to `(batch, seq, n_kv, d_head)`
3. `k = k_norm(k)` (per-head RMSNorm over `d_head`) - **Qwen3-specific**
4. `k = RoPE(k, position)`
5. `v = v_proj(hn)`, no norm, no RoPE
6. the cache stores the post-RoPE `k` and the post-projection `v`

The equation printed in the paper and in the first draft of the research
direction omits step 3. Omitting it does not produce a small error, as the
numbers below show.

## 4. CPU result: exact, and the `k_norm` trap

Prompt: the `passkey` fixture, 1563 tokens. All 28 layers checked against the
values the model wrote into its own `StaticCache`.

| dtype | max abs K error | max abs V error | bitwise equal | K error if `k_norm` omitted |
|---|---|---|---|---|
| float32 | 0.0 | 0.0 | all 28 layers | 23.4 to 479.2 |
| bfloat16 | 0.0 | 0.0 | all 28 layers | 23.5 to 478.0 |

The identity is exact in both dtypes when the operation order matches the
model. The `k_norm` omission is not a rounding issue; it is a wrong quantity.

Layer residuals are also clearly distinct: the maximum pairwise difference
between the captured residuals of two layers is 6560 (float32) and 6528
(bfloat16). One stored vector cannot reconstruct another layer's keys.

## 5. Byte accounting

bf16, from `research/benchmarks/checkpoint_audit.py`:

| Model | KV per token | Per-layer checkpoints | Single vector | Ratio (per-layer) | Ratio (single) |
|---|---|---|---|---|---|
| Qwen3-0.6B (L=28, n_kv=8, d_head=128, d=1024) | 114,688 B | 57,344 B | 2,048 B | **2.0x** | 56x |
| Gemma 3-4B (L=34, n_kv=4, d_head=256, d=2560) | 139,264 B | 174,080 B | 5,120 B | **0.8x** | 27.2x |

Under per-layer accounting, Qwen3-0.6B saves exactly 2x, and Gemma 3-4B is
worse than a plain KV cache. The paper's headline ratios require the
single-vector reading.

At 1024 tokens the Qwen3-0.6B cache is about 117 MB against 16 GB of v5e-1
HBM. Memory capacity is not the constraint at this model size either way.

## 6. What this means for the TPU phase

- The reconstruction itself is not in doubt and does not need TPU discovery
  time. Stage 2 on the TPU is a confirmation that the same identity holds under
  TorchTPU compilation, not an open question.
- The interesting question is now the one the paper leaves open and that our
  own baseline already motivates: with a 2x memory reduction and a real
  recompute cost, is there any context or batch where a hybrid budget beats
  reading the cache? That is RQ2, and it is a latency and bandwidth question
  on TPU.
- A peak-memory claim must be reported per-layer. Reporting the single-vector
  formula on Qwen3-0.6B would overstate the saving by 28x.
- The paper's sliding-window caveat does not affect Qwen3-0.6B, which is
  full-attention, but it must be recorded before any second model is added.

## 7. Revised gates

- **G0 passes** with per-layer checkpoint accounting as the convention. The
  one-vector reading is treated as unverified and is not used for any memory
  claim.
- **G2 on TPU** must reproduce the CPU result: exact K/V per layer under the
  declared numerical contract, with the same `k_norm` handling.
- **G3** must compare budgets against the custom full-KV baseline at matched
  placement and timing, and report the per-layer checkpoint bytes as part of
  the budget's real cost.
- **RQ4** is reclassified from "expected win" to "accounting check". At this
  model size the answer is likely that peak memory barely moves, because the
  full history is materialised for attention anyway.

## 8. Non-claims

- No TPU measurement exists for reconstruction. The CPU result does not
  predict TorchTPU exactness.
- The paper's implementation is not accused of being incorrect. The
  inconsistency identified here is between its memory equations and its stated
  verification procedure.
- The 2x figure is arithmetic for this model and dtype, not a measured
  end-to-end saving.
- Nothing here establishes that hybrid decoding is faster than a full cache.
