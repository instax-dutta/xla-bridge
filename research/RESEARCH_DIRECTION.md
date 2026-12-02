# TPU Hardware-Aware KV Reconstruction: Research Direction

**Status:** proposed next phase; Stage 0 audited on CPU (2026-12-02), no TPU validation has been performed for this direction

**Stage 0 result:** [`reports/stage0_audit.md`](reports/stage0_audit.md) - reconstruction is exact per layer on CPU, `k_norm` is required for Qwen3, and per-layer checkpoints save 2x on Qwen3-0.6B rather than the paper's 56x

**Decision date:** 2026-11-29

**Target hardware currently available:** one Google Colab managed TPU v5e-1

**Starting model:** `Qwen/Qwen3-0.6B`, revision `c1899de289a04d12100db370d81485cdf75e47ca`

## Executive decision

Keep the existing no-KV TorchTPU measurements as baseline evidence, but do not continue treating a comparison between full KV caching and full-window recomputation as the main research contribution.

The next research phase should investigate:

> **Does residual-checkpoint KV reconstruction transfer to TorchTPU, and can a TPU-calibrated cache-budget policy improve the latency/memory trade-off over fixed cache budgets?**

This is a hardware-specific systems question, not a claim that hybrid KV caching or residual checkpointing is a new algorithm.

The closest paper, *The Residual Stream Is All You Need: On the Redundancy of the KV Cache in Transformer Inference* (KV-Direct, arXiv:2603.19664), already proposes retaining a bounded recent KV cache and replacing evicted KV entries with residual checkpoints. It also evaluates multiple nonzero cache budgets. Its stated open problem is that the optimal budget depends on the hardware compute-to-memory-bandwidth ratio; it also calls for production-serving integration. A generic implementation of KV-Direct or a simple cache-budget sweep would therefore be a reproduction, not a new algorithmic contribution.

The defensible opportunity is a carefully controlled TorchTPU implementation and evaluation, including the compiler, memory, execution-placement, and transient-buffer costs that determine whether the method actually helps on TPU.

## 1. What prior work already establishes

### 1.1 KV-Direct is direct prior art

The KV-Direct preprint makes the following claims and reports the following experiments:

- K/V entries in standard pre-norm, full-attention transformer layers can be reconstructed from the corresponding layer's residual state using its normalisation, projection weights, and position encoding.
- It proposes keeping recent KV entries while retaining residual checkpoints for older tokens, reconstructing evicted K/V entries when attention needs them.
- It evaluates cache budgets from 32 to 384 tokens, compares against full caching and several eviction baselines, and reports token identity for its tested standard-attention models.
- Its hardware experiments use an Apple M3 Max and MLX, not TorchTPU or Google TPU hardware.
- It explicitly leaves hardware-dependent budget selection and production-serving integration as future work.

Primary source: [The Residual Stream Is All You Need / KV-Direct (arXiv:2603.19664)](https://arxiv.org/abs/2603.19664), especially Sections 3.2-3.4, 4.1, 5.5-5.8, and 6.

**Novelty boundary:** do not claim to have invented residual checkpoints, hybrid KV caching, nonzero cache-budget sweeps, or full no-KV recomputation. The existing paper already covers those ideas.

### 1.2 Related recomputation work also exists

- [KVPR: Efficient LLM Inference with I/O-Aware KV Cache Partial Recomputation](https://arxiv.org/abs/2411.17089) studies partial KV recomputation to trade computation against data movement.
- [CAPTURE: Efficient LLM Inference with Activation Checkpointing and Hybrid Caching](https://arxiv.org/abs/2501.01792) studies activation checkpoints alongside caching.

A new cache-eviction or partial-recomputation heuristic would enter a crowded area. The work must identify a measurable TPU-specific systems gap rather than relabel an existing policy.

### 1.3 TorchTPU introduces a different execution environment

TorchTPU compiles PyTorch graphs to StableHLO/XLA and is sensitive to shapes, compilation, and memory layout. Its dynamic-shape documentation describes bounded-dynamism buckets and limitations, including bucket bounds, padding overhead, layout-triggered recompilation, and incomplete operator support.

Relevant documentation:

- [TorchTPU dynamic shapes](https://torchtpu.readthedocs.io/en/latest/dynamic_shapes/)
- [vLLM TorchTPU](https://vllm-project.github.io/2026/10/20/vllm-torchtpu.html)

These constraints make a TPU implementation more than a mechanical port. However, static-cache decoding and compiled TPU serving already exist; neither is a novelty claim.

## 2. A critical method detail to audit before implementation

KV-Direct's reconstruction equations use the residual state entering a particular layer:

```
K[l, p] = RoPE(RMSNorm(h[l, p]) @ Wk[l], position[p])
V[l, p] = RMSNorm(h[l, p]) @ Wv[l]
```

Qwen3-0.6B does not match that equation as written. `Qwen3Attention` applies a
per-head `k_norm` RMSNorm to the projected key before RoPE
(`modeling_qwen3.py`, `k_norm(self.k_proj(...))` then `apply_rotary_pos_emb`).
The reconstruction for this model is therefore
`K = RoPE(k_norm(Wk @ RMSNorm(h)))`, and the verifier must include the
head-dim norm weights. The query-side `q_norm` is irrelevant here because
queries are not cached.

The paper also describes a single residual vector per token as shared across all layers. The implementation must reconcile these statements: the state `h[l, p]` is layer-indexed, while the memory claim is one checkpoint vector per token.

Do not assume this is either impossible or already solved. Reproduce the method and establish exactly what state is required:

1. During a teacher-forced pass, capture the residual input to every transformer layer and the corresponding cached K/V tensors.
2. Reconstruct K/V from the matching layer-specific residuals, using the exact normalisation, projection, dtype, RoPE convention, and position indices.
3. Verify elementwise equality (or quantify any floating-point difference) for every layer.
4. Independently test the paper's one-checkpoint-per-token storage claim: determine how the chosen checkpoint provides the correct layer-specific state for every layer.
5. If other layer states require replay through part of the model, count that FLOP and latency cost. If multiple layer checkpoints are actually required by the implementation, count their bytes. Do not use the one-vector memory formula unless the implementation demonstrates it.

Decision-relevant sizes for Qwen3-0.6B (hidden 1024, 28 layers, 8 KV heads,
head dim 128, bf16): one token's KV costs `2 * 8 * 128 * 2 = 4096` bytes per
layer, while one residual checkpoint costs `1024 * 2 = 2048` bytes per layer.
So a per-layer-checkpoint implementation can save at most 2x on persistent
cache bytes, while the paper's one-vector-per-token claim would save about 58x.
That factor is the difference between an interesting result and a rounding
error, and it should be settled before any TPU implementation work.

At 1024 tokens the full KV cache is about 117 MB against 16 GB of v5e-1 HBM,
so memory capacity is not the binding constraint at this model size. The
plausible TPU benefit is latency and bandwidth, which is what RQ2 measures;
RQ4 stays a correctness-of-accounting check rather than an expected win.

Stage 0 settled the checkpoint question on CPU: the reconstruction is bitwise
exact per layer when the residual entering that layer is stored, layer
residuals differ from each other, and omitting Qwen3's `k_norm` breaks
exactness by a large margin. Per-layer accounting is therefore the convention,
and it gives 2x on Qwen3-0.6B. Details and raw evidence are in
[`reports/stage0_audit.md`](reports/stage0_audit.md).

This is a correctness and accounting gate, not an allegation that the paper's result is wrong. A mismatch here would invalidate a naive port and must be understood before TPU performance work proceeds.

### Position and architecture constraints

The preprint identifies a concrete sliding-window boundary: window-relative RoPE can make reconstructed keys differ from cached keys unless the local position/window state is reproduced. Values do not have the same RoPE dependency. Its reported Gemma 3 sliding-window failure is a warning against assuming the method transfers to every attention architecture.

Start with Qwen3-0.6B because it is already used in this repository and has standard full attention. Record the exact model configuration and position semantics. Do not start with Gemma 3 or another sliding-window model until the standard-attention reconstruction passes.

## 3. Research questions

### RQ0 — Reconstruction semantics

Can the residual checkpoints needed by KV-Direct be represented and reconstructed correctly for every Qwen3-0.6B layer? Does the paper's one-vector-per-token memory accounting hold for the implemented algorithm, without hidden layer replay or temporary state?

**Falsification:** the proposed checkpoint representation cannot reproduce the original layer K/V state, or its actual storage/replay cost removes the claimed memory/latency benefit.

### RQ1 — TPU reconstruction correctness

Can the TPU implementation reconstruct K/V from checkpoints with the required numerical fidelity and produce the same logits and greedy tokens as a full-KV reference under a fixed numerical contract?

**Falsification:** reconstructed K/V or logits differ beyond the declared tolerance, or token divergence occurs under the controlled reference configuration.

### RQ2 — TPU compute/memory crossover

For a given context length, batch size, and number of evicted tokens, when is reconstructing K/V faster than reading retained K/V from TPU memory?

Measure this directly on v5e-1. Do not import the Apple M3 Max crossover point from KV-Direct.

**Falsification:** reconstruction is consistently slower after accounting for the same data placement, attention work, and output materialisation.

### RQ3 — Cache-budget selection

Can a simple hardware-calibrated policy select a KV budget (B) that improves the latency/memory Pareto frontier over fixed budgets?

The policy should use measured TPU characteristics and the workload dimensions that actually change cost, such as context length, batch size, model dimensions, and precision. It should be compared with a small fixed-budget sweep, not just full cache and no cache.

**Falsification:** the policy does not outperform the best fixed budget on held-out workload conditions, or its decision overhead and recompilation cost erase the gain.

### RQ4 — Real memory savings

Do residual checkpoints reduce **peak device memory**, not just persistent KV-cache allocation?

The KV-Direct pseudocode reconstructs evicted K/V tensors and assembles them with retained K/V before attention. The benchmark must measure those temporary tensors, scratch buffers, and any attention workspace. A smaller persistent cache does not automatically imply a smaller peak HBM footprint.

**Falsification:** reconstruction temporarily materialises essentially the full KV history, leaving peak HBM unchanged or worse.

### RQ5 — Compiler and serving integration

Can a TPU implementation preserve its performance across the relevant context/batch shapes without excessive recompilation, padded-work overhead, or first-request cost? A later phase may integrate with vLLM TorchTPU, but that is outside the first Colab v5e-1 milestone.

## 4. Required benchmark treatments

The framework-level Hugging Face paths remain useful references, but the primary comparison must use matched custom execution paths.

| ID | Treatment | Purpose |
|---|---|---|
| A | Hugging Face `generate()` with its normal cache | Framework reference, not the only baseline |
| B | Hugging Face StaticCache | Framework static-cache reference |
| C | Custom device-resident full-KV decoder | Primary matched cache baseline |
| D | Custom full-context recomputation without retained KV | Existing no-KV endpoint |
| E | Residual-checkpoint hybrid at nonzero cache budgets | Method under investigation |

For treatment E, define (B) explicitly as the number of recent tokens whose K/V entries remain resident per layer. Older positions are represented by the verified checkpoint scheme. The (B=0) residual-checkpoint implementation is not interchangeable with the repository's existing full-context no-KV decoder; the representations and computation must be described separately.

Use an initial budget set such as (B in {64, 256, 512, 1024, T}), restricted to values not exceeding the tested context (T). These are starting experimental settings, not presumed optima. Include the full-cache point (B=T).

## 5. Benchmark fairness and measurement contract

The existing `research/benchmarks/run_matrix.py` is valuable baseline infrastructure, but its current throughput numbers are not sufficient to isolate cache strategy:

- Custom decoder inputs and buffers are moved to the TPU and remain device-resident.
- Hugging Face `generate()` receives CPU-resident input IDs and masks.
- The custom path records device-to-CPU token materialisation after the timer stops, while the Hugging Face path returns CPU-resident output within the measured call.
- The custom Python loop compiles the model forward; it is not a single compiled autoregressive loop.

Keep the existing numbers as historical results. Do not silently rewrite or discard them. For the next comparison:

1. Make C, D, and E use equivalent device residency, token selection, masks, position IDs, and synchronisation.
2. Include all required host/device transfers in end-to-end latency. Also report device-only decode latency separately.
3. Keep prefill, time-to-first-token, per-token decode, and total request latency separately identifiable.
4. Report cold compile/first-call cost, warm latency, compilation/recompilation count, and cache state separately.
5. Report both aggregate batch throughput and per-sequence latency.
6. Measure persistent KV bytes, checkpoint bytes, transient reconstructed K/V bytes, scratch/workspace, peak TPU memory, and host memory where applicable.
7. Pin model and tokenizer revisions, prompt token IDs, precision mode, RoPE/position behaviour, software versions, runtime identity, and Git SHA.
8. Preserve every run, including failures, timeouts, and correctness divergences. Use raw JSONL as the authority.

Do not present A/B versus C/D/E as an apples-to-apples cache-algorithm comparison unless the placement and timing differences are explicitly controlled or separately quantified.

## 6. Staged execution plan

### Stage 0 — Audit the paper and the current harness

No TPU quota is required.

- Re-read KV-Direct Sections 3.2-3.4 and 5.1-5.8.
- Inspect the current decoder and benchmark timing boundaries.
- Write down the exact layer/checkpoint dataflow before coding.
- Define the byte-accounting convention for persistent and peak memory.
- Add CPU tests for the reconstruction math and position handling.
- Keep the current no-KV crossover results as historical evidence.

**Gate:** no TPU implementation until the required residual state and its true per-token storage/replay cost are unambiguous.

### Stage 1 — Build a matched custom full-KV baseline

- Implement a research-only custom device-resident KV-cache decoder for Qwen3-0.6B.
- Validate it against Hugging Face full-cache logits and greedy output.
- Use the same model wrapper and token-selection semantics planned for D and E.
- Include end-to-end timing and output materialisation.

**Gate:** C must match the reference within the declared numerical contract, and its latency/memory accounting must be reproducible.

### Stage 2 — Verify residual-to-KV reconstruction

- Capture layer inputs and cached K/V during prefill.
- Verify the reconstruction identity on TPU and CPU.
- Audit the one-checkpoint-per-token claim and compare actual storage against per-layer checkpoint alternatives.
- Test absolute RoPE positions, masks, padding, GQA dimensions, and the selected precision.
- Record maximum absolute error, maximum relative error, bitwise equality, and token/logit agreement.

**Gate:** do not implement the hybrid decoder until K/V reconstruction passes for the selected architecture and its actual checkpoint cost is known.

### Stage 3 — Implement fixed-budget hybrid decoding

Start with a small set of budgets on the single available chip:

- Context: 256, 512, 1,024 tokens first; extend to 2K/4K only if memory and runtime allow.
- Batch: 1 first; screen batch 2 only after the single-sequence path is stable.
- Precision: BF16 with the established TorchTPU numerical contract.
- Budgets: 64, 256, 512, and full cache, plus (B=0) if the checkpoint semantics support it.
- Prompt types: existing prompts plus at least one long-range retrieval/passkey workload.

Measure warm and cold latency, memory, recomputation time, and exactness.

### Stage 4 — Build a TPU cost model and choose budgets

Measure K/V reconstruction and cache reads over multiple numbers of evicted tokens. Record effective bandwidth, achieved matrix throughput, and launch/synchronisation overhead where tooling permits.

Fit a simple model to predict the best (B) under a latency or memory constraint. Compare it against the best fixed budget on conditions not used to calibrate it.

A policy that only memorises the measured table is not a contribution. It must explain why the chosen budget changes as workload or hardware properties change.

### Stage 5 — Broader validation, only if justified

After the single-chip result is sound:

- Test a second standard-attention model if it fits the available hardware.
- Test longer contexts and batch variation.
- Investigate sliding-window attention only with explicit position-aware reconstruction.
- Consider vLLM TorchTPU/Pallas integration only if the Colab evidence justifies a larger serving study and suitable compute becomes available.

Do not assume paid TPU resources, TPU VMs, multi-chip systems, or expanded TPU allocation.

## 7. Success criteria and decision gates

### Correctness gate

- Reconstructed K/V matches the correct reference for every tested layer and position, or any nonzero error is characterised and explicitly bounded.
- The checkpoint representation is fully accounted for.
- Greedy parity and logit differences are reported for every benchmark cell.

### Fair-comparison gate

- C, D, and E use matched execution placement and timing boundaries.
- Device-only and end-to-end latency are both reported.
- Transient reconstructed K/V and attention workspace are included in peak-memory analysis.

### Performance gate

At least one nontrivial hybrid budget must improve the measured latency/memory Pareto frontier over the custom full-KV baseline, with repeated measurements and no hidden correctness regression. Report the region where full KV remains better.

### Policy gate

The hardware-calibrated budget policy must outperform the best fixed budget on held-out context/batch conditions after including policy and compilation overhead.

### Publication gate

A paper or research report must distinguish:
- what is reproduced from KV-Direct;
- what is newly measured on TorchTPU;
- what is newly implemented or proposed;
- what cannot be concluded from one v5e-1 device.

A one-chip reproduction may justify a workshop/artifact report. It does not establish general TPU superiority or production serving gains.

## 8. Current repository work: keep, demote, and add

### Keep as baseline evidence

- `research/reports/findings.md`
- `research/reports/extended_probe.md`
- `research/reports/session2_findings.md`
- Existing raw and processed benchmark artifacts
- `c_last` and `c_rescue` as supporting performance/numerical diagnostics
- The precision verifier, recompile-limit recording, and result manifest

### Demote from the main research claim

- Full-window no-KV versus Hugging Face StaticCache speedup
- The selective LM-head rescue
- The low-margin/token-parity analysis

These remain useful supporting observations, but they do not establish a new cache algorithm or a fair device-resident cache comparison.

### Add before the next major TPU run

1. A custom device-resident full-KV baseline.
2. A layer-wise K/V reconstruction verifier.
3. A checkpoint memory/replay audit.
4. A hybrid decoder with explicit (B) budgets.
5. Peak-memory accounting that includes transient reconstruction buffers.
6. A benchmark comparison with matched placement and timing.

## 9. Explicit non-goals

- Claiming residual checkpointing or hybrid KV caching as a new algorithm.
- Claiming the KV-Direct method is already validated on TPU.
- Claiming the one-vector-per-token storage formula without reproducing its layer dataflow.
- Claiming reduced peak HBM based only on persistent cache bytes.
- Claiming production throughput from a single request or one chip.
- Implementing a new eviction heuristic before a correct KV-Direct-style baseline exists.
- Provisioning paid hardware without a separate decision.

## 10. References

1. Qasim et al., *The Residual Stream Is All You Need: On the Redundancy of the KV Cache in Transformer Inference*, arXiv:2603.19664 (2026): https://arxiv.org/abs/2603.19664
2. Jiang et al., *KVPR: Efficient LLM Inference with I/O-Aware KV Cache Partial Recomputation*, arXiv:2411.17089 (2024/2025): https://arxiv.org/abs/2411.17089
3. Lee et al., *Efficient LLM Inference with Activation Checkpointing and Hybrid Caching (CAPTURE)*, arXiv:2501.01792 (2025): https://arxiv.org/abs/2501.01792
4. TorchTPU, *Dynamic Shapes*: https://torchtpu.readthedocs.io/en/latest/dynamic_shapes/
5. vLLM, *Introducing vLLM TorchTPU* (2026-10-20): https://vllm-project.github.io/2026/10/20/vllm-torchtpu.html

**Evidence cutoff:** 2026-11-29. Re-run the literature search before making a submission or a priority claim.
