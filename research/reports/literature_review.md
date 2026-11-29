# Literature review: TPU no-KV decoding, compilation, and exactness

Date: 2026-11-29

> Direction update: this review's earlier recommendation to continue the pure no-KV versus KV crossover is superseded by [`../RESEARCH_DIRECTION.md`](../RESEARCH_DIRECTION.md). The KV-Direct paper already evaluates hybrid residual/KV budgets; the new direction focuses on checkpoint-semantics verification, fair TorchTPU baselines, peak-memory accounting, and TPU-specific budget selection.

## Executive summary

In simple terms: **the decoding idea is not new, but the TPU result is unusual
enough to be worth a stronger systems study.**

Three research lines already exist:

1. **Bounded or eliminated KV state.** StreamingLLM benchmarked fixed-window
   recomputation in 2023. A 2026 preprint, *The Residual Stream Is All You Need*,
   reports full no-cache recomputation with token-identical greedy output on
   Qwen3-0.6B and other models, but on an Apple M3 Max using MLX.
2. **Compiled TPU inference.** JetStream, PyTorch/XLA, TorchTPU, vLLM, Pallas,
   Ragged Paged Attention, and FlyWheel have made compiled or kernel-optimized
   TPU serving a mature area. These systems normally keep a KV cache.
3. **Numerical nondeterminism.** GPU work shows that batch size, cache layout,
   compilation, and low-precision arithmetic can flip greedy tokens. TPU
   incident reports and compiler studies show the same class of problem, but a
   controlled public single-chip `torch.compile` versus eager LLM study is
   still hard to find.

We found no public source matching all four of these at once: softmax
Transformer, full-window no-KV recomputation, TPU, and
`torch.compile(backend="tpu", dynamic=False)`. That makes our result a **narrow
empirical systems contribution**, not a new decoding algorithm.

The strongest viable project is:

> **Map when recomputation beats KV caching on TPU, and define the numerical
> contract needed to make the fast compiled path token-exact.**

The first baseline already exists in this repository. The current phase is
specified in [`../SPEC.md`](../SPEC.md), with an execution plan under
[`../plans/2026-11-29-recompute-cache-crossover.md`](../plans/2026-11-29-recompute-cache-crossover.md).
It includes a CPU-tested decision-gated top-K FP32 rescue treatment, a
numerical-contract gate, and a tie audit.

This is a broad landscape review, not a systematic review. Public-search
absence cannot prove priority.

## What our project actually established

The raw record contains 495 successful runs across 14 sessions, with zero errors
and zero timeouts. On one free-tier Colab managed TPU v5e-1:

| Path | Steady-state throughput | Interpretation |
|---|---:|---|
| Native `generate()` | 7-10 tok/s | eager reference |
| HF static KV cache | 40-50 tok/s | compiled fixed-shape cache baseline |
| Eager fixed-window no-KV | 6-10 tok/s | not a win |
| Compiled fixed-window no-KV | 136-299 tok/s | 3-6x the tested static-cache baseline |

The compiled path also changed greedy tokens on some long prompts. Two logit
probes found the first divergence at a zero or near-zero top-two margin. Batch
2 and batch 4 changed parity for every treatment.

Two caveats materially weaken the current precision claim:

- TorchTPU's default fp32 matmul mode is `medium`, which uses bf16 inputs with
  fp32 accumulation. Our fp32-dtype runs did not select `HIGHEST`.
- TorchTPU issue #6393 reports that this exact stack can reuse a compiled
  program from another precision when the AOTAutograd cache is shared. Our
  fp32 sessions did not isolate that cache.

Therefore the current result is "fp32-dtype process changed parity," not "full
fp32 arithmetic fixes parity."

## Prior-art map

### 1. Bounded KV caches and cache compression

| Work | Main idea | Stated limitation or future work |
|---|---|---|
| [StreamingLLM, 2023/ICLR 2024](https://arxiv.org/abs/2309.17453) | Keep attention sinks plus a rolling KV window; also evaluates sliding-window **recomputation** as a baseline. | Does not extend long-term memory; poor fit for long-document QA or summarization. |
| [H2O, 2023](https://arxiv.org/abs/2306.14048) | Evict low-attention tokens dynamically. | Quality depends on workload and budget; eviction is irreversible. |
| [SnapKV, 2024](https://arxiv.org/abs/2404.14469) | Compress the prompt using observed attention before decoding. | Prompt-only selection can miss tokens that become important later. |
| [PyramidInfer, ACL 2024](https://arxiv.org/abs/2405.12532) | Allocate fewer KV entries in deeper layers. | Inter-layer allocation is model-dependent; broad serving validation remains open. |
| [Quest, ICML 2024](https://arxiv.org/abs/2406.10774) | Query-aware page selection for long-context decode. | Page granularity and selection overhead; negligible loss is benchmark-dependent. |
| [InfLLM, 2024](https://arxiv.org/abs/2402.04617) | Store distant context in memory units and retrieve relevant units. | Retrieval quality and memory-unit design remain task-dependent. |
| [DuoAttention, 2024](https://arxiv.org/abs/2410.10819) | Full cache for retrieval heads, constant cache for streaming heads. | Requires identifying retrieval heads; hybrid memory still grows with context. |
| [KV cache management survey, TMLR 2025](https://arxiv.org/abs/2412.19442) | Taxonomy: token, model, and system-level cache management. | Calls for hardware-aware evaluation and better multi-task benchmarks. |
| [PagedAttention, SOSP 2023](https://arxiv.org/abs/2309.06180) | Block-level KV allocation and batching for vLLM. | GPU-specific; paging does not remove KV growth. |
| [KVPR, ACL Findings 2025](https://arxiv.org/abs/2411.17089) | Partial KV recomputation while offloading over PCIe. | CPU and interconnect can dominate; not full no-KV decode. |

Additional close work reinforces how crowded this area is:
[PyramidKV](https://arxiv.org/abs/2406.02069) varies cache budget by layer;
[Keyformer](https://arxiv.org/abs/2403.09054) and
[Scissorhands](https://arxiv.org/abs/2305.17118) retain historically important
tokens; [Ada-KV](https://arxiv.org/abs/2407.11550) adapts budgets across heads;
[CAPTURE](https://arxiv.org/abs/2501.01792) mixes activation checkpoints with KV
caching; [Echo](https://arxiv.org/abs/2605.06997) trains a fixed spectral state
for associative recall; and
[On-Demand Attention](https://arxiv.org/abs/2609.20734) learns when to recompute
a step with global attention. Their open problems are recall, policy transfer,
large-model validation, and systems cost - not the basic idea of keeping or
regenerating less state.

**Takeaway:** bounded-cache and recomputation baselines are well established.
A new eviction rule would enter a very crowded field.

### 2. No-KV recomputation and constant-state decoding

| Work | Main idea | Stated limitation or future work |
|---|---|---|
| [The Residual Stream Is All You Need, 2026](https://arxiv.org/abs/2603.19664) | Reconstruct KV from residual checkpoints; also tests full no-cache recomputation. Qwen3-0.6B is included. | MLX on M3 Max, not TPU; sliding-window RoPE, LayerNorm, MoE, >4B models, and 100K+ contexts remain open. |
| [TConstFormer, 2025](https://arxiv.org/abs/2509.00202) | Constant-size cache with periodic global synchronization. | About 41M parameters; billion-scale behavior and exact retrieval are open. Amortized refresh is not unconditional O(1) over unbounded sequence length. |
| [Block Transformer, NeurIPS 2024](https://arxiv.org/abs/2406.02657) | Global block embeddings plus local token decoding. | Requires retraining; more parameters/FLOPs; block state still grows with sequence length. |
| [Compression Barriers, 2025](https://arxiv.org/abs/2502.15955) | Worst-case lower bounds for generic attention state compression. | Does not rule out data-dependent approximation or fixed-window truncation. |
| [Compiler-First State Space Duality, 2026](https://arxiv.org/abs/2603.09555) | Compiled Mamba-2 cached versus full-prefix recompute on TPU v6e. | Mamba-2/JAX, not a softmax Transformer; fixed chunk size and batch 1. |
| [Linear Transformers, 2020](https://arxiv.org/abs/2006.16236) | Fixed recurrent state from linear attention. | Approximates softmax and has finite-state recall limits. |
| [Mamba, 2023](https://arxiv.org/abs/2312.00752) | Selective state-space model with fixed decode state. | Exact recall and state tracking remain weak. |
| [Retentive Network, 2023](https://arxiv.org/abs/2307.08621) | Parallel, recurrent, and chunkwise retention. | Fixed state compresses history lossily. |
| [Infini-attention, 2024](https://arxiv.org/abs/2404.07143) | Local attention plus fixed compressive memory. | Bounded memory is not lossless memory. |
| [Log-Linear Attention, 2025](https://arxiv.org/abs/2506.04761) | Hierarchical recurrent states with log-space decode. | Not constant-state; trades memory for recall. |
| [Kimi Linear, 2025](https://arxiv.org/abs/2510.26692) | Large-scale linear/full-attention hybrid. | Retains global KV; reports cache reduction, not elimination. |
| [Sliding-window information relay, 2026](https://arxiv.org/abs/2609.34049) | Evicted tokens can still influence cached contextual states. | Rolling KV-window decode and raw-token window recompute are not always equivalent. |

**Takeaway:** full-window no-KV recomputation is a known baseline. The open
problem is useful long-range memory under bounded state, not merely deleting a
KV tensor.

### 3. TPU compilation and serving

| Work | Main result | Limitation relative to our study |
|---|---|---|
| [Efficiently Scaling Transformer Inference, MLSys 2023](https://arxiv.org/abs/2211.05102) | JAX/XLA partitioning and low-level TPU optimizations for very large models. | KV-based, multi-chip, no `torch.compile` no-KV path. |
| [Ragged Paged Attention, 2026](https://arxiv.org/abs/2604.15464) | Pallas/Mosaic ragged paged attention; production TPU backend. | Assumes KV cache; optimized for larger serving workloads. |
| [FlyWheel, 2026](https://arxiv.org/abs/2611.01426) | TPU softmax and linear-attention kernels; strong prefill gains. | KV-based decode; not no-KV or TorchTPU. |
| [TorchTPU architecture paper, 2026](https://arxiv.org/abs/2610.24161) | Native PyTorch eager/compiled TPU backend and serving integration. | Does not report full-window no-KV decode. |
| [Static-shape serving cost study, 2026](https://arxiv.org/abs/2609.34663) | Compile-time-static serving tradeoffs on a non-TPU accelerator. | Shows static serving cost is more than padding, but different hardware. |
| [PyTorch/XLA LLaMA latency work, 2023](https://pytorch.org/blog/path-achieve-low-inference-latency/) | Fixed shapes, prompt buckets, precompiled graphs, KV updates. | KV-based and not a no-KV comparison. |
| [JetStream-PyTorch repository](https://github.com/AI-Hypercomputer/jetstream-pytorch) | PyTorch/XLA TPU serving with batching and KV caches. | Archived in 2026; rolling window still means rolling KV cache. |
| [vLLM TorchTPU, 2026](https://vllm.ai/blog/2026-10-20-vllm-torchtpu) | Standard vLLM runner with `torch.compile(backend="tpu")` and Pallas ops. | Production KV serving, not a no-KV benchmark. |
| [Qwen3-0.6B TorchTPU pipeline, 2026](https://huggingface.co/blog/rishiraj/qwen3-pipeline-on-tpu-v6e) | Reports 263.8 tok/s for compiled static KV on one v6e core. | Community blog, 32 steps, different chip and custom kernels. |

**Takeaway:** compiled TPU decode itself is not novel. The narrow novelty is
the full-window no-KV treatment under that compiler path. Our numbers must not
be compared directly with large-batch JetStream or vLLM throughput.

### 4. Numerical nondeterminism and token parity

| Work | Main finding | Limitation or future work |
|---|---|---|
| [Understanding and Mitigating Numerical Sources, 2025](https://arxiv.org/abs/2506.09501) | Batch/GPU/configuration changes alter greedy outputs; LayerCast reduces but does not eliminate drift. | GPU study; TPU compilation not isolated. |
| [Thinking Machines, 2025](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/) | Run-to-run determinism is not batch invariance; fixed reduction topology matters. | Technical blog; CPU/TPU generalization is asserted, not measured. |
| [The Illusion of Equivalence, 2026](https://arxiv.org/abs/2604.15409) | Cache-on and cache-off can diverge systematically in FP16; FP32 removed observed flips. | FP16 GPU study; not bf16 TPU. |
| [Greedy Decoding Is Not Precision-Invariant, TMLR 2026](https://arxiv.org/abs/2609.26621) | Low top-two margins drive flips; selective FP32 lm_head repair gives 22-36 pp exact-agreement gains at <4% overhead. | Mostly A10G; greedy, low batch; head-only repair fails at batch >=8 and end-to-end FP8. |
| [Deterministic Inference across TP Sizes, 2025](https://arxiv.org/abs/2511.17826) | Tree-based invariant kernels align reduction order across tensor-parallel sizes. | NVIDIA/Triton; not TPU/XLA. |
| [MarginGate, 2026](https://arxiv.org/abs/2605.30218) | Verify only low-margin steps and repair the KV column. | GPU; threshold-specific; assumes limited pre-divergence drift. |
| [Margin regularisation, 2026](https://arxiv.org/abs/2611.19135) | Training-time margin penalty reduces token flips. | Small models/short training; does not change worst-case perturbation. |
| [ReproFuse, 2026](https://arxiv.org/abs/2609.25624) | Fused-upcast deterministic GEMMs across GPU architectures. | NVIDIA only; residual attention/normalization differences remain. |
| [Vosti, 2026](https://arxiv.org/abs/2609.38981) | Formal system-level deterministic inference with verified kernels and cache semantics. | Fixed deployment; GPU/Triton, not cross-compiler TPU. |
| [Vega-Fafnir, 2026](https://arxiv.org/abs/2611.27554) | On Qwen3-0.6B, padding/batching/verification change greedy output; fixed-width decode restored parity in tests. | One GPU stack and small model. |
| [Rounding-location alignment, 2026](https://arxiv.org/abs/2610.32951) | Compiled/eager BF16 rounding placement changes RL stability; selective FP32 helps. | Qwen training study, not a greedy-decoding guarantee. |
| [XLA from the Trenches, 2026](https://arxiv.org/abs/2611.00624) | Google reports 142 XLA:TPU compiler bugs, including silent numerical miscompilations. | Not an LLM token-flip benchmark. |
| [Anthropic TPU postmortem, 2025](https://www.anthropic.com/research/a-postmortem-of-three-recent-issues) | Mixed precision and approximate top-k on TPU changed token selection; exact top-k plus enhanced precision fixed it. | Proprietary multi-chip production incident, not a controlled single-chip study. |
| [TorchTPU precision documentation](https://torchtpu.readthedocs.io/en/latest/numerical_precision/) | Default fp32 matmul is bf16-input; `HIGHEST` is a six-pass approximation; excess precision is compiler-controlled. | Documentation, not an independent benchmark. |
| [TorchTPU issue #6393, 2026](https://github.com/google-pytorch/torch_tpu/issues/6393) | Compiled programs can be reused across precision modes on torch_tpu 0.2.0. | Closed before our session, but the installed 0.2.0 build still needs cache isolation unless it contains the fix. |
| [Google Zero-TIM, 2026](https://developers.googleblog.com/unlocking-stable-on-policy-rl-on-tpu-with-bitwise-zero-traininference-mismatch/) | Batch-invariant Pallas kernels and explicit reduction/cast contracts give bitwise sampler/trainer logprobs on TPU. | JAX/Pallas, 64 v5p chips, RL rather than single-chip greedy decode. |

**Takeaway:** our tie explanation is consistent with prior work, but it is not
new. The TPU-specific compiler/cache interaction is the less-studied part.

## Novelty assessment

| Claim | Assessment | Reason |
|---|---|---|
| "We invented no-KV decoding" | **False** | StreamingLLM evaluated recomputation; KV-Direct evaluates full no-cache recompute. |
| "We invented fixed-window Transformer decoding" | **False** | StreamingLLM, sliding-window attention, and many cache-eviction methods predate this. |
| "We invented constant-state decoding" | **False** | Mamba, RWKV, RetNet, linear attention, and hybrid memories are established. |
| "We showed compiled no-KV can beat eager no-KV" | **Useful but not novel alone** | Compilation removing launch overhead is expected; the surprising part is beating the tested static KV path. |
| "We evaluated full-window no-KV under TorchTPU compile on v5e-1" | **Narrow empirical novelty** | No direct public match found. Closest work uses MLX/M3 Max or JAX/Mamba on TPU. |
| "We observed TPU compile/batch-induced greedy flips at low margins" | **Plausible narrow novelty** | GPU mechanisms and TPU incidents exist, but no controlled public single-chip TorchTPU LLM study was found. |
| "We proved fp32 fixes it" | **Not supported** | Default `medium` mode and shared compiler cache confound the existing fp32 runs. |
| "This is production SOTA" | **False** | Production TPU serving uses optimized KV kernels, batching, quantization, and often newer chips. |

**Overall:** low algorithmic novelty, moderate narrow systems novelty. The
current work is a strong seed for a workshop paper, artifact, or expanded
measurement study. It is not yet a top-tier algorithm paper.

## Limitations and future work in the literature

### Cache compression

- Quality claims are usually averaged over benchmarks; multi-instruction,
  agentic, and exact-retrieval workloads expose failures.
- Eviction is often irreversible even when token importance changes later.
- Budgets are frequently tuned per model and task; transfer is unreliable.
- Most methods are evaluated on GPUs, not TPU compilation pipelines.
- Future work repeatedly calls for hardware-aware policies, joint
  allocation/quantization, and production serving integration.

### No-KV and constant-state methods

- Full recomputation is quadratic within the retained window.
- Fixed windows discard old context; bounded recurrent state is lossy.
- Sliding-window-relative position encodings break naive KV reconstruction.
- Worst-case theory rules out generic lossless sublinear state for arbitrary
  attention, so useful methods must exploit learned structure.
- Future work: explicit distortion/recall guarantees, hybrid memories,
  position-aware reconstruction, and quality-versus-memory curves.

### TPU systems

- Dynamic and ragged shapes remain harder than fixed shapes.
- Compilation latency and persistent-cache behavior are part of the system,
  not warm-up noise.
- Production kernels optimize KV reads; no-KV must be compared with those,
  not only eager HF generation.
- Future work: crossover studies across context, batch, model size, and TPU
  generation; roofline models; compile-cache-aware evaluation.

### Determinism and parity

- A low margin is a risk signal, not a complete predictor.
- Body error can dominate, especially at larger batch or lower precision.
- Repairing only the emitted token is insufficient if cache or hidden state
  has already drifted.
- FP32 alone is not a proof: reduction order and exact ties still matter.
- Future work: signed directional perturbation, shape-independent reduction
  contracts, canonical tie handling, and relational verification across
  eager/compiled/cache-on/cache-off.

## Candidate gaps

| Direction | Novelty | Feasibility on free Colab v5e-1 | Value | Verdict |
|---|---|---|---|---|
| New KV eviction policy | Low | High | Medium | Crowded; skip for now |
| New constant-state architecture | High | Low | High | Too large without training compute |
| Full no-KV algorithm | Low | High | Medium | Already exists |
| **Recompute-vs-cache crossover on TPU** | **Medium** | **High** | **High** | **Primary recommendation** |
| **TPU margin-gated selective repair** | **Low-medium** | **Medium** | **High** | **Correctness track** |
| Formal TPU deterministic inference | High | Low | High | Long-term, needs compiler expertise |

## Recommended project

### Title

**Recompute or Cache on TPU: Performance Crossover and Token-Exact Decoding**

### Research questions

1. **Performance:** for Qwen3-0.6B, where does compiled full-window no-KV
   decoding beat or lose to compiled static KV decoding as context length,
   generation length, and batch size change?
2. **Correctness:** are first token divergences concentrated at low top-two
   margins, and does the signed directional perturbation predict them better
   than margin alone?
3. **Repair:** can a top-K FP32 lm_head rescue, calibrated for TorchTPU, reduce
   exact-sequence divergence with less overhead than full-model fp32?
4. **Contract:** can fixed shapes, explicit bf16 cast boundaries, isolated
   compiler caches, and a documented precision mode make eager and compiled
   paths agree on the tested grid?

### Why this is viable

- The performance baseline already exists: `run_matrix.py` has native,
   static-cache, eager no-KV, and compiled no-KV treatments.
- The correctness baseline already exists: `logit_probe.py` records top-two
   logits at every step.
- The literature supplies a concrete repair algorithm: Du et al.'s top-K
  FP32 lm_head intervention.
- The main missing evidence is a systematic TPU grid, not a new architecture.

### Baseline built in this pass

- `research/benchmarks/selective_head.py`: CPU-testable implementation of Du
  et al.'s top-K FP32 lm_head correction, plus a decoder-model wrapper. The
  baseline computes the correction every step but uses it only on low-margin
  steps, avoiding a data-dependent branch. `run_matrix.py` now exposes it as
  treatment `c_rescue`; it has not yet run on TPU.
- `research/benchmarks/tie_audit.py`: summarizes near-tie rates and whether the
  first divergence is flagged at several thresholds.
- `research/results/processed/tie_audit.json`: audit of all three existing
  logit probes.
- `research/validation/test_selective_head.py`: six CPU self-checks, including tiny-Qwen3 decoder integration; all pass.
- `research/benchmarks/verify_numerical_contract.py` and `run_crossover.sh`: precision/cache gate and staged matrix runner.
- `research/benchmarks/aggregate.py`: cell keys now include batch, dtype, and matmul precision.
- `logit_probe.py`: first divergence now uses actual emitted native token IDs,
  not pre-processing score top-1 IDs.
- `run_matrix.py`: records requested/actual matmul precision, excess-precision
  state, and compiler-cache environment; accepts `--matmul-precision`.
- `RUNBOOK.md`: documents cache isolation and `HIGHEST` requirements.

The tie audit shows why threshold calibration matters:

| Probe | Steps | First divergence | Steps with either gap <=0.125 | Steps with either gap <=0.25 |
|---|---:|---:|---:|---:|
| river 256x16 | 16 | none | 3 | 5 |
| river 256x32 | 32 | 4 | 4 | 11 |
| workshop 256x16 | 16 | 13 | 2 | 5 |

Both observed first divergences are flagged at 0.125, but many matched steps
are also flagged. A rescue rule therefore needs measured precision, false
positive cost, and downstream state handling.

### Next TPU experiment

Use the existing driver, with one process and one cache directory per numerical
configuration:

- Prompt lengths: 64, 256, 512, 1024 tokens.
- Generation lengths: 16, 64, 128 tokens.
- Batch sizes: 1, 2, 4.
- Treatments: native default, compiled static KV, eager no-KV, compiled no-KV,
  compiled no-KV with selective rescue once integrated.
- Precision: bf16 `medium`; fp32 `HIGHEST` only as a diagnostic subset.
- Repetitions: at least 3 measured reps after warm-up.
- Record: first-call latency, warmed tok/s, peak memory, exact token match,
  first divergence, top-two margin, signed directional perturbation, rescue
  trigger rate, and rescue success.

Do not start with a larger model. First establish the crossover and numerical
contract on the existing 0.6B model.

### Success criteria

- A published crossover table or roofline model, not a single headline speedup.
- Exact-sequence agreement reported for every cell, not only aggregate quality.
- Selective rescue reduces divergence with measured overhead below full fp32.
- A written numerical contract that another Colab session can reproduce.
- A clear negative region where KV caching should be preferred.

## Conclusion

Our work is not a new decoding algorithm. It is a useful TPU systems datapoint:
the same no-KV decoder is slow eager and surprisingly fast compiled, but the
compiled path changes greedy decisions on some inputs. Prior work explains why
that can happen and already proposes selective repair, so the next contribution
must be the TPU crossover map and the TPU-specific exactness contract.

That is a realistic project with the current baseline and free-tier hardware.
It is much stronger than inventing another cache-eviction heuristic or claiming
a new constant-state architecture without the compute to train one.

## Sources

### Foundational cache and serving papers

- StreamingLLM: https://arxiv.org/abs/2309.17453
- H2O: https://arxiv.org/abs/2306.14048
- SnapKV: https://arxiv.org/abs/2404.14469
- PyramidInfer: https://arxiv.org/abs/2405.12532
- Quest: https://arxiv.org/abs/2406.10774
- InfLLM: https://arxiv.org/abs/2402.04617
- DuoAttention: https://arxiv.org/abs/2410.10819
- KV cache management survey: https://arxiv.org/abs/2412.19442
- PagedAttention: https://arxiv.org/abs/2309.06180
- KVPR: https://arxiv.org/abs/2411.17089
- PyramidKV: https://arxiv.org/abs/2406.02069
- Keyformer: https://arxiv.org/abs/2403.09054
- Scissorhands: https://arxiv.org/abs/2305.17118
- Ada-KV: https://arxiv.org/abs/2407.11550
- CAPTURE: https://arxiv.org/abs/2501.01792

### No-KV, recurrent, and constant-state work

- Residual Stream / KV-Direct: https://arxiv.org/abs/2603.19664
- TConstFormer: https://arxiv.org/abs/2509.00202
- Block Transformer: https://arxiv.org/abs/2406.02657
- Compression Barriers: https://arxiv.org/abs/2502.15955
- Compiler-First State Space Duality: https://arxiv.org/abs/2603.09555
- Linear Transformers: https://arxiv.org/abs/2006.16236
- Mamba: https://arxiv.org/abs/2312.00752
- Retentive Network: https://arxiv.org/abs/2307.08621
- Infini-attention: https://arxiv.org/abs/2404.07143
- Log-Linear Attention: https://arxiv.org/abs/2506.04761
- Kimi Linear: https://arxiv.org/abs/2510.26692
- Sliding-window information relay: https://arxiv.org/abs/2609.34049
- Echo: https://arxiv.org/abs/2605.06997
- On-Demand Attention: https://arxiv.org/abs/2609.20734

### TPU compilation and kernels

- Efficiently Scaling Transformer Inference: https://arxiv.org/abs/2211.05102
- Ragged Paged Attention: https://arxiv.org/abs/2604.15464
- FlyWheel: https://arxiv.org/abs/2611.01426
- TorchTPU architecture: https://arxiv.org/abs/2610.24161
- Static-shape serving cost: https://arxiv.org/abs/2609.34663
- JetStream-PyTorch: https://github.com/AI-Hypercomputer/jetstream-pytorch
- vLLM TorchTPU: https://vllm.ai/blog/2026-10-20-vllm-torchtpu
- Qwen3 TorchTPU pipeline: https://huggingface.co/blog/rishiraj/qwen3-pipeline-on-tpu-v6e

### Determinism and numerical correctness

- Understanding and Mitigating Numerical Sources: https://arxiv.org/abs/2506.09501
- The Illusion of Equivalence: https://arxiv.org/abs/2604.15409
- Greedy Decoding Is Not Precision-Invariant: https://arxiv.org/abs/2609.26621
- Deterministic Inference across Tensor Parallel Sizes: https://arxiv.org/abs/2511.17826
- MarginGate: https://arxiv.org/abs/2605.30218
- Margin regularisation: https://arxiv.org/abs/2611.19135
- ReproFuse: https://arxiv.org/abs/2609.25624
- Vosti: https://arxiv.org/abs/2609.38981
- Vega-Fafnir: https://arxiv.org/abs/2611.27554
- Rounding-location alignment: https://arxiv.org/abs/2610.32951
- XLA from the Trenches: https://arxiv.org/abs/2611.00624
- Thinking Machines: https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/
- Anthropic TPU postmortem: https://www.anthropic.com/research/a-postmortem-of-three-recent-issues
- TorchTPU precision: https://torchtpu.readthedocs.io/en/latest/numerical_precision/
- TorchTPU issue #6393: https://github.com/google-pytorch/torch_tpu/issues/6393
- Google Zero-TIM: https://developers.googleblog.com/unlocking-stable-on-policy-rl-on-tpu-with-bitwise-zero-traininference-mismatch/
