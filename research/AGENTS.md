# Research DOX

## Purpose

Own the controlled TPU inference research for xla-bridge, beginning with the fixed-buffer, no-KV-cache decoding investigation on the available Google Colab TPU v5e-1 runtime.

## Ownership

- Own all research protocols, runtime probes, benchmark scripts, correctness tests, prompt fixtures, raw/processed research results, figures, logs, and reports under `research/`.
- `AGENT_HANDOFF.md` is the historical initial experiment brief.
- `RESEARCH_DIRECTION.md` is the authoritative proposed direction for the next research phase: residual-to-KV reconstruction, matched TPU baselines, hybrid cache budgets, and hardware-aware budget selection.
- `SPEC.md` records the completed crossover and token-exactness baseline; it is not the next-phase experiment specification.
- `plans/2026-11-29-recompute-cache-crossover.md` records the completed plan for that baseline phase.
- `plans/2026-11-30-torchtpu-residual-kv-reconstruction.md` records the plan for the next residual KV reconstruction phase.
- `SESSION_LINEUP.md` is the time-boxed lineup for the next live v5e-1 session.
- `RESUME.md` is the paused-session handoff and next-experiment queue.
- `proposals/TRC.md` is the evidence-gated Google TPU Research Cloud narrative.
- `RUNBOOK.md` is the operational procedure for the v5e-1 session: timing, gates, recovery.
- `reports/findings.md` is the primary report of the completed v5e-1 session.
- `reports/extended_probe.md` records post-session compiled-decoder and long-context probes.
- `reports/literature_review.md` owns the sourced novelty assessment, prior-work limitations, and next research direction.
- `reports/session2_findings.md` owns the live second-session crossover, last-token, rescue, and recompile-limit findings.
- `reports/stage0_audit.md` owns the CPU Stage 0 audit: KV-Direct claims versus its verified procedure, the Qwen3 reconstruction dataflow, and the per-layer checkpoint byte accounting.
- `benchmarks/checkpoint_audit.py`, `benchmarks/full_kv_decoder.py`, and `benchmarks/reconstruction_verifier.py` own the byte accounting, the matched device-resident full-KV baseline (treatment `c_kv`), and the residual-to-KV reconstruction gate.
- `prompts/build_prompt_corpus.py` freezes the prompt fixtures to exact token ids and hashes before a hardware session.
- `benchmarks/selective_head.py`, `benchmarks/tie_audit.py`, `benchmarks/verify_numerical_contract.py`, `benchmarks/run_crossover.sh`, `benchmarks/run_next_session.sh`, `benchmarks/watch_and_pull.sh`, and `benchmarks/manifest_results.py` own the rescue treatment, parity audit, numerical gate, staged runners, local sync watcher, and checksummed artifact manifest.
- Root `AGENTS.md` remains the parent contract for repository-wide rules.
- The production package under `src/xla_bridge/` remains separate from experimental research code.

## Local Contracts

- PyTorch/XLA code is legacy reference code. TorchTPU (`torch_tpu`) is the primary research backend only after it is positively identified and validated on the actual runtime.
- The approved hardware scope is the available single Google Colab TPU v5e-1 session. No larger or paid TPU resources, multi-chip claims, or distributed experiments are in scope.
- Record exact hardware, runtime type, software versions, model revision, and Git SHA for every result.
- Do not infer TorchTPU availability from the presence of `torch_xla`.
- Do not treat setup failures, CPU fallbacks, or incomplete runs as TPU benchmark results.
- Preserve raw data and record all failed runs. Never fabricate, interpolate, or silently discard measurements.
- Keep experiment-specific dependencies out of the package's hard dependencies.
- Do not commit secrets, model weights, downloaded caches, private notebooks, tunnel logs, or large transient runtime files.
- Commit each hardware stage atomically: raw JSONL first, processed CSV second, report or interpretation third. Preserve failed and timed-out records in the raw commit.
- Run `bash scripts/scan_secrets.sh` before every research commit and push.

## Work Guidance

- Read `AGENT_HANDOFF.md` before conducting or modifying experiments.
- Follow `RUNBOOK.md` for session timing, decision gates, and recovery.
- Generate `results/processed/summary.csv` with `research/benchmarks/aggregate.py`; raw JSONL stays authoritative.
- Verify the runtime before installing or upgrading packages.
- Follow current official TorchTPU and Hugging Face TPU documentation; capture the access date and installed versions.
- Make experimental changes under `research/` unless a separately justified production change is required.
- Before planning new TPU experiments, follow `RESEARCH_DIRECTION.md` and its correctness, memory-accounting, and fair-comparison gates.
- Do not claim residual checkpointing or hybrid KV caching as a new algorithm; KV-Direct and related work are prior art.
- Audit the layer-specific residual state and actual checkpoint/replay cost before relying on one-checkpoint-per-token memory claims.
- Match device residency and timing boundaries across custom cache, recomputation, and hybrid treatments; include output materialisation in end-to-end latency.
- Keep treatments semantically equivalent and document any unavoidable differences.
- Separate first-call/compilation latency from warmed steady-state performance.
- Record and isolate matmul precision and compiler-cache state before any precision or parity comparison.
- Do not call fp32 tensor dtype full fp32 arithmetic unless the TorchTPU precision mode and cache behavior are verified.
- Use documented public APIs; do not depend on private TorchTPU internals.
- State the limits of single-chip v5e-1 results in every research report.

## Verification

- Run applicable CPU correctness tests before hardware experiments:
  `PYTHONPATH=src python research/validation/test_buffer_semantics.py`,
  `python research/validation/test_selective_head.py`,
  `python research/validation/test_numerical_contract.py`, and
  `python research/validation/test_aggregate.py`.
- Run the documented TPU runtime smoke test before collecting benchmark measurements.
- Validate result JSONL/CSV schemas and ensure every plotted result can be traced to raw records.
- Run `bash scripts/scan_secrets.sh` and keep raw evidence in a separate commit from derived analysis.
- Do not mark a TPU experiment verified unless it completed on the named TPU with the recorded TorchTPU software stack.

## Child DOX Index

- No child AGENTS.md files.
