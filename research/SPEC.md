# Recompute or Cache on TPU: Performance Crossover and Token-Exact Decoding

Status: completed baseline specification; session 2 is complete. Retained as the record for the no-KV crossover and token-exactness phase.

Next-phase direction: [`RESEARCH_DIRECTION.md`](RESEARCH_DIRECTION.md). Use that document for new experiment design; this specification is historical baseline context.

Baseline commit: `0841c60`
Last updated: 2026-11-29

## 1. Purpose

Determine where full-window, no-KV recomputation is a useful decoding strategy
on TPU, and define a reproducible numerical contract for token-exact greedy
decoding across eager, compiled, cache-on, cache-off, and batch-shape changes.

The project is systems research. It does not claim a new decoding algorithm,
a new attention architecture, or production serving superiority.

## 2. Claims we own

The following statements are supported by the committed raw record:

1. On one free-tier Colab managed TPU v5e-1, Qwen3-0.6B eager fixed-window
   no-KV decoding ran at 6-10 tok/s and did not beat native generation.
2. The same decoder under `torch.compile(backend="tpu", dynamic=False)` ran at
   136-299 tok/s in the tested cells, versus 40-50 tok/s for the tested Hugging
   Face static-cache path.
3. The compiled path changed greedy tokens in some bf16 cells. Two logit probes
   found the first divergence at a zero or near-zero top-two margin.
4. Batch 2 and batch 4 changed parity for every tested treatment.
5. A last-token-only lm_head wrapper adds about 10-25% over the original
   compiled no-KV path and reaches 73-366 tok/s across the tested cells.
6. With recompile limit 64, last-token no-KV remains 1.8-8.4x faster than the
   tested static-KV baseline from 64x16 through 1024x64.
7. A cache-isolated `HIGHEST` run at 256x16 produces exact native parity at
   64.6 tok/s compiled versus 9.97 tok/s native.
8. Rescue threshold calibration changes the selected token; threshold 0.001
   follows the wrong static-KV sequence at 256x16, while 0.125 and 0.25 match
   native.

The earlier fp32-dtype processes were not controlled precision experiments:
they did not select `HIGHEST` or isolate the AOTAutograd cache. Claim 7 is the
valid full-precision result.

Across all committed sessions, the repository contains 1,085 successful run
records and 7 timeout records. The timeouts are static-KV batch-2 512x16. This
is evidence of harness completion, not evidence that every treatment was
correct. The final batch-4 raw pull was partial; its remaining stdout is
preserved separately.

## 3. Novelty boundary

The defensible contribution is the exact combination of:

- pretrained softmax Transformer decoding;
- full-window recomputation every generated token;
- no retained KV state;
- Google TPU execution;
- `torch.compile(backend="tpu", dynamic=False)`;
- token-level parity and low-margin analysis.

No direct public match was found in the literature review. This is a search
result, not proof of priority. The fixed-window recomputation algorithm itself
is prior art in StreamingLLM, and full no-cache recomputation is prior art in
the 2026 residual-stream preprint.

Do not claim:

- first no-KV decoding;
- first fixed-window decoding;
- first compiled TPU decoding;
- lossless full-history memory;
- production SOTA;
- a general fp32 fix;
- multi-chip or TPU VM validation.

## 4. Research questions

### RQ1: Performance crossover

For fixed model and precision, how do compiled no-KV and compiled static-KV
decoding compare across prompt length, generation length, and batch size?

### RQ2: Exactness

Which execution changes cause the first greedy token divergence: eager versus
compiled, cache versus no cache, batch shape, padding, requested generation
length, or precision mode?

### RQ3: Low-margin mechanism

Does the signed directional perturbation between the top-two logits predict a
flip better than the top-two margin alone?

### RQ4: Selective repair

Can the `c_rescue` treatment reduce exact-sequence divergence with less latency
and memory cost than full-model fp32?

### RQ5: Numerical contract

Can a fixed contract - precision mode, cast boundaries, shape, cache directory,
and tie rule - reproduce token-identical output across repeated Colab sessions?

## 5. Hypotheses

| ID | Hypothesis | Falsification |
|---|---|---|
| H1 | Compiled no-KV has a measurable performance advantage over compiled static KV at short and medium contexts. | The advantage disappears under matched cache and shape controls. |
| H2 | The advantage decreases as prompt length or batch size grows. | No crossover is observed in the tested range. |
| H3 | First divergences occur at low top-two margins more often than chance. | Divergences occur independently of margin. |
| H4 | `c_rescue` improves exact agreement over compiled no-KV without full-fp32 cost. | Rescue adds cost but does not improve exact agreement. |
| H5 | Full fp32 is not a complete exactness contract. | `HIGHEST` remains bitwise identical across every execution variation. |
| H6 | Cache isolation and precision recording are necessary for reproducible fp32 experiments. | Results are unchanged with shared caches or unrecorded modes. |

## 6. Treatments

| ID | Implementation | Purpose |
|---|---|---|
| `a` | Native `model.generate()` with default cache | eager reference |
| `b` | Native `generate(cache_implementation="static")` | compiled static-KV baseline |
| `c` | Fixed-window no-KV decoder, eager | isolates compilation benefit |
| `c_compiled` | Same decoder under `torch.compile(backend="tpu", dynamic=False)` | performance candidate |
| `c_last` | Compiled no-KV with lm_head computed only for the final token | isolates head-shape optimization |
| `c_rescue` | `c_last` plus decision-gated top-K FP32 lm_head correction | correctness repair candidate |

`c_rescue` currently computes the top-K correction every step and uses it only
when the native top-two margin is below the threshold. This avoids a
data-dependent branch. It is not the paper's selective-compute implementation.

## 7. Numerical contract

Every run must record and control:

- model and tokenizer revision;
- tensor dtype;
- `torch.get_float32_matmul_precision()`;
- `torch.tpu.allow_excess_precision` where available;
- `TORCHINDUCTOR_CACHE_DIR`;
- `TORCHINDUCTOR_AUTOGRAD_CACHE`;
- Dynamo per-function and accumulated recompile limits;
- TPU runtime type and device properties;
- prompt token IDs and hash;
- batch size and exact padded shape;
- requested and actual generated length;
- Git commit and dirty state.

Rules:

- Use one process and one cache directory per precision mode.
- Set `TORCHINDUCTOR_AUTOGRAD_CACHE=0` on torch_tpu 0.2.0.
- Set matmul precision before the first TPU operation.
- Do not call fp32 tensor dtype "full fp32" unless `HIGHEST` is selected and the
  numerical-contract verifier passes.
- Treat `HIGHEST` as a diagnostic reference, not an assumed oracle.
- Preserve both eager and compiled values in the contract check.

## 8. Experimental stages

### Stage 0: Contract verification

Run `verify_numerical_contract.py` for `medium` and `highest` in isolated cache
directories. Stop if the compiled result does not match the requested mode.

### Stage 1: Core crossover, batch 1

Model: Qwen3-0.6B, bf16 `medium`.

- Prompt lengths: 64, 256, 512, 1024.
- New tokens: 16, 64, 128.
- Treatments: `a`, `b`, `c`, `c_compiled`, `c_last`, `c_rescue`.
- Repetitions: one first call, one warm-up, three measured reps.

This is 60 cells and 300 run records. Split across Colab sessions if needed.

### Stage 2: Batch screen

- Prompt lengths: 64, 256, 512.
- New tokens: 16, 64.
- Batch sizes: 2, 4.
- Treatments: `a`, `b`, `c_compiled`, `c_last`, `c_rescue`.
- Repetitions: one first call, one warm-up, three measured reps.

This is 48 cells and 240 run records.

### Stage 3: Precision diagnostic

- Prompt lengths: 256, 512.
- New tokens: 16, 32.
- Configurations: bf16 `medium`; fp32 `HIGHEST`.
- Treatments: `a`, `b`, `c_compiled`.
- Isolated cache directory per configuration.

This is a diagnostic subset, not the main performance matrix.

### Stage 4: TRC-scale extension

Only after the Colab result is stable:

- add Qwen3-1.7B and Llama-3.2-1B/3B;
- add a sliding-window or hybrid model such as Gemma 3;
- compare against vLLM-TorchTPU or Pallas-backed static KV;
- repeat on v5e and v6e if quota allows;
- extend context to 2K/4K and study the crossover;
- add roofline and compile-cache amortization analysis.

## 9. Metrics

Performance:

- first-call latency, labeled compile-plus-execution;
- warmed median latency and IQR;
- generated tokens per second;
- aggregate batch tokens per second;
- peak device memory and measurement method;
- compiler cache hit/miss and recompilation evidence where available.

Correctness:

- exact token sequence match;
- first divergence index;
- top-two margin at each step;
- signed directional perturbation between top-two candidates;
- rescue trigger rate from offline tie audit;
- rescue success rate on triggered prompts;
- semantic agreement on task prompts where applicable.

Analysis:

- speedup ratio `c_compiled / b` and `c_rescue / b`;
- crossover point as a function of context and batch;
- exact-agreement rate by treatment and shape;
- latency overhead of rescue;
- memory overhead of rescue;
- sensitivity to threshold and K.

## 10. Decision gates

### Gate A: Baseline validity

Proceed only if:

- the numerical contract verifier passes;
- all five treatments complete the 64x16 pilot;
- raw JSONL is pulled and checksummed locally;
- no treatment is compared with a different precision or cache state.

### Gate B: Performance claim

A no-KV performance region is credible only if:

- `c_compiled` beats `b` by at least 10% in a cell;
- the direction holds across three measured reps;
- the same direction appears in at least two prompt lengths;
- exact parity is reported separately, not hidden.

### Gate C: Repair claim

`c_rescue` is useful only if:

- exact agreement improves over `c_compiled`;
- measured overhead is below full-model `HIGHEST`;
- the result holds on at least two prompt families;
- failures are reported, including body-dominated cases.

### Gate D: Publication claim

A paper or TRC report is ready only if:

- the crossover map covers more than one context and batch regime;
- the numerical contract is reproducible in a fresh session;
- raw data, code, and analysis are public;
- all negative cells and failed runs are retained;
- claims are scoped to the exact hardware/software pairing.

## 11. Artifacts

Required files:

- `research/SPEC.md` - this specification.
- `research/plans/2026-11-29-recompute-cache-crossover.md` - execution plan.
- `research/benchmarks/run_matrix.py` - matrix driver with `c_rescue`.
- `research/benchmarks/selective_head.py` - rescue implementation.
- `research/benchmarks/tie_audit.py` - offline margin audit.
- `research/benchmarks/verify_numerical_contract.py` - precision/cache gate.
- `research/benchmarks/run_crossover.sh` - full staged crossover commands.
- `research/benchmarks/run_next_session.sh` - time-boxed next-session stages.
- `research/benchmarks/watch_and_pull.sh` - local two-minute sync watcher.
- `research/benchmarks/manifest_results.py` - checksummed raw-artifact manifest.
- `research/SESSION_LINEUP.md` - next-session operating order and stop rules.
- `research/RESUME.md` - paused-session handoff and next-experiment queue.
- `research/results/raw/` - authoritative run records.
- `research/results/processed/` - derived tables, audits, and checksum manifest.
- `research/reports/session2_findings.md` - completed crossover and exactness report.
- `research/proposals/TRC.md` - grant-ready project narrative.

## 12. Google TRC alignment

Official TRC pages checked on 2026-11-29 state:

- TRC provides access to more than 1,000 Cloud TPU devices.
- Accepted researchers receive temporary free Cloud TPU quota.
- Other GCP services can incur small costs.
- Participants must share research through publications, open code, blogs, or
  similar outputs.
- Participants must provide detailed feedback and follow Google AI Principles,
  Terms, and Privacy Policy.
- Invitations are rolling; expressing interest is not an award guarantee.

Sources:

- https://sites.research.google/trc/about/
- https://sites.research.google/trc/faq/
- https://sites.research.google/trc/publications/

This project fits TRC because it needs repeated, controlled experiments across
models, TPU generations, longer contexts, and production serving backends -
not because the current Colab result alone guarantees acceptance.

## 13. Non-goals

- No new architecture training in the Colab phase.
- No multi-chip claims without multi-chip runs.
- No claim that no-KV is universally faster.
- No claim that fp32 is a universal exactness fix.
- No production package changes.
- No paid TPU provisioning without a separate user decision.

## 14. Completion definition

The gap is closed when the repository contains:

1. a validated crossover map;
2. a measured exactness map;
3. a tested `c_rescue` result;
4. a fresh-session reproduction of the numerical contract;
5. a public report with negative regions and limitations;
6. a TRC proposal backed by the completed Colab evidence.
