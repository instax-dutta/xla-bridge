# Research DOX

## Purpose

Own the completed TPU inference research archive for xla-bridge on Google Colab TPU v5e-1 (2026-11-29 to 2026-12-11): fixed-buffer no-KV crossover baseline, Stage 0 residual-KV falsification, Session 4 (`G0`-`G4`) TorchTPU compilation roofline, host-overhead isolation, and batch/precision exactness study, plus closeout upstream issue reports. No further Colab TPU sessions are planned.

## Ownership

- Own all research protocols, runtime probes, benchmark scripts, correctness tests, prompt fixtures, raw/processed research results, figures, logs, and reports under `research/`.
- `AGENT_HANDOFF.md` is the historical initial experiment brief.
- `RESEARCH_DIRECTION.md` records the concluded study direction: TorchTPU compilation roofline, matched `c_kv_compiled` vs `c_last` crossover, batch/precision exactness contract, and the `G0`-`G4` multigated decision index.
- `SPEC.md` records the completed crossover and token-exactness baseline; it is not the next-phase experiment specification.
- `plans/2026-11-29-recompute-cache-crossover.md` records the completed plan for that baseline phase.
- `plans/2026-11-30-torchtpu-residual-kv-reconstruction.md` records the superseded residual-KV phase closed after Stage 0.
- `plans/2026-12-05-torchtpu-roofline-exactness.md` owns the completed Session 4 `G0`-`G4` execution plan.
- `SESSION_LINEUP.md` is the historical Session 2 time-boxed lineup.
- `RESUME.md` records the Session 4 closeout state and archived experimental queue (no active sessions pending).
- `RUNBOOK.md` is the operational procedure for the v5e-1 session: timing, gates, recovery.
- `reports/findings.md` is the primary report of the completed v5e-1 session.
- `reports/extended_probe.md` records post-session compiled-decoder and long-context probes.
- `reports/literature_review.md` owns the sourced novelty assessment, prior-work limitations, and next research direction.
- `reports/session2_findings.md` owns the live second-session crossover, last-token, rescue, and recompile-limit findings.
- `reports/session3_blocker.md` records the `a7ad94730b65` Gate G0 hardware lock (`PID 356` `jaxlib` holding `/dev/vfio/0`).
- `reports/roofline_exactness.md` owns the Session 4 (`v5e1-s4`) `G0`-`G4` results: `c_kv_compiled` host-overhead isolation, MXU crossover on `Qwen3-0.6B` and `Qwen3-1.7B`, `drift_probe` batch-invariance reversal, `HIGHEST` cost, and `passkey` retrieval.
- `reports/upstream_issues.md` owns the reproducible upstream bug-report drafts (`huggingface/transformers` and `google-pytorch/torch_tpu`) and closeout publishing checklist.
- `reports/stage0_audit.md` owns the CPU Stage 0 audit: KV-Direct claims versus its verified procedure, the Qwen3 reconstruction dataflow, and the per-layer checkpoint byte accounting.
- `benchmarks/checkpoint_audit.py`, `benchmarks/full_kv_decoder.py`, `benchmarks/reconstruction_verifier.py`, `benchmarks/drift_probe.py`, and `benchmarks/run_roofline_session.sh` own byte accounting, the matched device-resident full-KV baseline (`c_kv` / `c_kv_compiled`), residual-to-KV verification, hidden-state/logit drift attribution, and the `G0`-`G4` staged runner.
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

- Read `RESEARCH_DIRECTION.md`, `RESUME.md`, and `plans/2026-12-05-torchtpu-roofline-exactness.md` before conducting or modifying experiments (`AGENT_HANDOFF.md` is the historical initial brief).
- Follow `RUNBOOK.md` for session timing, decision gates, and recovery.
- Generate `results/processed/summary.csv` with `research/benchmarks/aggregate.py`; raw JSONL stays authoritative.
- Verify the runtime before installing or upgrading packages.
- Follow current official TorchTPU and Hugging Face TPU documentation; capture the access date and installed versions.
- Make experimental changes under `research/` unless a separately justified production change is required.
- Before planning new TPU experiments, follow `RESEARCH_DIRECTION.md`, its `G0`-`G4` decision gates, and `plans/2026-12-05-torchtpu-roofline-exactness.md`.
- Do not build `residual_kv_decoder.py` or revive the residual-KV direction unless a >4B HBM-capacity need is established; Stage 0 already closed the per-layer memory premise for standard GQA models.
- Match device residency, compilation (`torch.compile(backend="tpu", dynamic=False)`), and timing boundaries across `c_kv_compiled` and `c_last`; do not compare HF `generate()` (`b`) directly against compiled device-resident loops without isolating host overhead.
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
  `python research/validation/test_numerical_contract.py`,
  `python research/validation/test_full_kv_decoder.py`,
  `python research/validation/test_drift_probe.py`, and
  `python research/validation/test_aggregate.py`.
- Run the documented TPU runtime smoke test before collecting benchmark measurements.
- Validate result JSONL/CSV schemas and ensure every plotted result can be traced to raw records.
- Run `bash scripts/scan_secrets.sh` and keep raw evidence in a separate commit from derived analysis.
- Do not mark a TPU experiment verified unless it completed on the named TPU with the recorded TorchTPU software stack.

## Child DOX Index

- No child AGENTS.md files.
