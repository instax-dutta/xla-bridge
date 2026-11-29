# Google TPU Research Cloud proposal draft

Status: prior-phase draft, not submission-ready; revise against `research/RESEARCH_DIRECTION.md` before any submission  
Evidence cutoff: 2026-11-29  
Repository: https://github.com/instax-dutta/xla-bridge

This draft becomes submission-ready only after the crossover report contains
fresh, cache-isolated TPU measurements. It does not claim an award, a deadline,
or a guaranteed allocation.

## Project title

**Recompute or Cache on TPU: Performance Crossover and Token-Exact Decoding**

## One-paragraph summary

Transformer inference normally stores a growing key-value cache. A simpler
alternative recomputes the full context every generated token, using no KV
state. This trades more computation for a fixed memory shape and can interact
very differently with compilers. We have a preliminary single-chip TorchTPU
result where the same no-KV decoder is slow in eager mode but substantially
faster than the tested Hugging Face static-cache path after compilation. The
compiled path also changes greedy tokens in some bf16 cases. We propose a
controlled TPU study mapping the performance crossover and the numerical
conditions required for token-exact decoding, followed by a comparison with
Pallas/vLLM-backed serving on larger TPU configurations.

## Research problem

Three questions matter for TPU inference:

1. When is recomputing attention state cheaper than reading a KV cache?
2. Where is the crossover as context length, batch size, and model size grow?
3. Can a compiled decoder remain token-exact across eager/compiled, cache-on/
   cache-off, batch, and precision changes?

These questions sit at the intersection of ML systems, compilers, and numerical
reproducibility. They are directly relevant to TorchTPU, Pallas, and vLLM on
TPU.

## Prior work and gap

The literature review covers 54 sources, including 45 arXiv papers. The main
findings are:

- Fixed-window recomputation is already a StreamingLLM baseline.
- Full no-cache recomputation has been reported for Qwen3-0.6B on MLX/Apple M3
  Max, not TPU.
- Compiled TPU serving is established, but production systems normally retain
  KV caches and use Pallas or XLA kernels.
- GPU work shows that low-margin logits, batch shape, cache layout, and
  compilation can flip greedy tokens.
- TPU incident and compiler reports show the same class of numerical issue, but
  a controlled public single-chip `torch.compile` versus eager LLM study is
  still hard to find.

The gap is therefore a TPU-specific crossover and exactness study, not a new
no-KV algorithm.

## Current evidence

On one free-tier Colab managed TPU v5e-1 with Qwen3-0.6B:

| Path | Steady-state throughput |
|---|---:|
| Native `generate()` | 7-10 tok/s |
| HF static KV cache | 40-50 tok/s |
| Eager fixed-window no-KV | 6-10 tok/s |
| Compiled fixed-window no-KV | 136-299 tok/s |

The repository contains 495 successful run records with zero error or timeout
records. Compiled bf16 paths diverged in some cells, and two logit probes found
the first divergence at a zero or near-zero top-two margin.

A separate fp32-dtype process matched native in the tested 256-token cells,
but that is not a full-fp32 result: the runs did not select `HIGHEST` and did
not isolate the compiler cache. The next phase fixes both confounds.

## Proposed work

### Phase 1: Free-tier Colab reproduction

- Verify `medium` and `HIGHEST` matmul modes in isolated compiler caches.
- Run Qwen3-0.6B across 64/256/512/1024-token prompts, 16/64/128 generated
  tokens, and batch 1/2/4.
- Compare native, static KV, eager no-KV, compiled no-KV, and a low-margin
  top-K FP32 rescue treatment.
- Publish exact token agreement, first divergence, top-two margins, latency,
  throughput, memory, and compilation cost.

### Phase 2: TRC-scale extension

- Add Qwen3-1.7B and Llama-3.2-1B/3B.
- Add a sliding-window or hybrid model such as Gemma 3.
- Extend context to 2K/4K and study the recompute/cache crossover.
- Compare against vLLM-TorchTPU or Pallas-backed static KV under matched
  workloads.
- Repeat on v5e and v6e if quota allows.
- Build a roofline model that includes compile-cache amortization and numerical
  repair cost.

### Phase 3: Open release

- Public benchmark harness and prompt fixtures.
- Raw JSONL and derived CSV tables.
- Numerical-contract verifier.
- Crossover and exactness report.
- Paper submission and blog post.
- Detailed feedback to Google on TorchTPU precision, cache behavior, and
  reproducibility.

## Why TRC compute is necessary

The Colab phase can establish direction, but not generality. A credible result
needs repeated experiments across models, TPU generations, longer contexts,
and production serving backends. TRC would support:

- multi-model and multi-generation validation;
- longer-context crossover measurements;
- vLLM/Pallas comparisons;
- repeated fresh-session reproduction;
- larger batch and memory-pressure studies.

The compute request should be sized after the Colab pilot using measured
latencies and compile times. The current matrix is 60 core cells, 48 batch-screen
cells, and a precision diagnostic subset; these counts are in `research/SPEC.md`.

## Open-source and reproducibility commitments

- All benchmark code remains under `research/` and separate from the legacy
  package.
- Raw records are committed incrementally.
- Every run records model revision, Git SHA, TPU identity, precision mode, and
  compiler-cache state.
- Failed and divergent runs are retained.
- No credentials, model weights, or caches are published.
- The final report will state negative regions and hardware limits explicitly.

## Alignment with official TRC requirements

The official TRC About and FAQ pages state that participants are expected to:

- share TRC-supported research through peer-reviewed publications, open source,
  blog posts, or similar means;
- provide detailed feedback to Google;
- follow Google AI Principles;
- accept Google Terms and Privacy Policy.

This project directly supports those expectations through open code, raw data,
a public report, and focused TorchTPU feedback.

Official sources checked on 2026-11-29:

- https://sites.research.google/trc/about/
- https://sites.research.google/trc/faq/
- https://sites.research.google/trc/publications/

TRC provides temporary free Cloud TPU quota to accepted participants. Other
GCP services may incur small costs. Invitations are rolling; this draft makes no
award guarantee.

## Acknowledgement text

> Research supported with Cloud TPUs from Google's TPU Research Cloud (TRC).

## Evidence links for the application form

- Repository: https://github.com/instax-dutta/xla-bridge
- Literature review: `research/reports/literature_review.md`
- Primary findings: `research/reports/findings.md`
- Extended probes: `research/reports/extended_probe.md`
- Current specification: `research/SPEC.md`
- Execution plan: `research/plans/2026-11-29-recompute-cache-crossover.md`

## Submission gate

Do not submit this draft until all of the following exist:

- fresh numerical-contract records for `medium` and `HIGHEST`;
- the 64x16 `c_rescue` pilot;
- at least the core batch-1 crossover matrix;
- a public `research/reports/crossover.md` linked from the README;
- a final compute estimate based on measured run times.
