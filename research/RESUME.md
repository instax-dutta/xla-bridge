# Research Archive Summary (Concluded 2026-12-11)

Status: **Concluded / Archived (2026-12-11)** - Gates `G0`-`G4` completed on Colab `v5e-1` Session 4 (`6ffbcc588f32`, `~98` min). Repository sealed after publishing raw/processed Session 4 artifacts, final report [`reports/roofline_exactness.md`](reports/roofline_exactness.md), and upstream issues [`reports/upstream_issues.md`](reports/upstream_issues.md).

Last TPU session: `v5e1-s4`, ran 2026-12-11T14:44Z to ~16:22Z (`6ffbcc588f32`, `v5e-1`)

Branch: `master`

Authoritative raw records: `research/results/raw/`

## Final evidence inventory

- **Sessions 1 & 2 (`v5e1`, `v5e1-next`):** `1,085` ok records and `7` timeouts covering `a`, `b`, `b_eager`, `c`, `c_compiled`, `c_last`, `c_rescue`, and `HIGHEST` at `256x16`. Reported in [`reports/findings.md`](reports/findings.md), [`reports/extended_probe.md`](reports/extended_probe.md), and [`reports/session2_findings.md`](reports/session2_findings.md).
- **Stage 0 CPU Audit:** Proved `k_norm` requirement on `Qwen3-0.6B` and falsified KV-Direct's `56x` per-layer memory claim (`2.0x` on `0.6B`, `0.8x` on `Gemma 3-4B`). Reported in [`reports/stage0_audit.md`](reports/stage0_audit.md).
- **Session 3 Blocker (`v5e1-s3`):** Documented `/dev/vfio/0` hardware lock (`PID 356` `jaxlib`) in [`reports/session3_blocker.md`](reports/session3_blocker.md).
- **Session 4 (`v5e1-s4`):** `461` ok records, `35` initial pre-`early_initialization()` errors, `1` `HIGHEST 512x16` timeout (`240 s`). Executed Gates `G0`-`G4` (`Qwen3-0.6B` and `Qwen3-1.7B`, batch `1/2`, `64-1563` tokens, `drift_probe.py`, `HIGHEST 256x16`, TPU Gate `G2` reconstruction, `passkey` retrieval `481-296-5730`). Reported in [`reports/roofline_exactness.md`](reports/roofline_exactness.md).
- **Known Session 4 archive gaps:** `runs_v5e1-s4_b4.jsonl` stayed on the ephemeral Colab VM at reclaim (stdout summary in `results/raw/b4_s4_console_partial.txt`, disconnect logged in `results/raw/connection_loss_notice_session4.txt`); selective FP32 norm/RoPE/attention isolation and `Llama-3.2-1B` / `Qwen3-4B` remain untested and out of scope for this archived repository.

## Closeout artifacts

- Primary empirical report: [`reports/roofline_exactness.md`](reports/roofline_exactness.md)
- Ready-to-file upstream bug drafts (`huggingface/transformers` & `google-pytorch/torch_tpu`): [`reports/upstream_issues.md`](reports/upstream_issues.md)
- Checksummed artifact index: [`results/processed/results_manifest.csv`](results/processed/results_manifest.csv)
- Session 4 structured digest: [`results/processed/session4_summary.json`](results/processed/session4_summary.json)
