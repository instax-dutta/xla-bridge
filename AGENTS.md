# DOX framework

- DOX is highly performant AGENTS.md hierarchy installed here
- Agent must follow DOX instructions across any edits

## Core Contract

- AGENTS.md files are binding work contracts for their subtrees
- Work products, source materials, instructions, records, assets, and durable docs must stay understandable from the nearest applicable AGENTS.md plus every parent AGENTS.md above it

## Read Before Editing

1. Read the root AGENTS.md
2. Identify every file or folder you expect to touch
3. Walk from the repository root to each target path
4. Read every AGENTS.md found along each route
5. If a parent AGENTS.md lists a child AGENTS.md whose scope contains the path, read that child and continue from there
6. Use the nearest AGENTS.md as the local contract and parent docs for repo-wide rules
7. If docs conflict, the closer doc controls local work details, but no child doc may weaken DOX

Do not rely on memory. Re-read the applicable DOX chain in the current session before editing.

## Update After Editing

Every meaningful change requires a DOX pass before the task is done.

Update the closest owning AGENTS.md when a change affects:

- purpose, scope, ownership, or responsibilities
- durable structure, contracts, workflows, or operating rules
- required inputs, outputs, permissions, constraints, side effects, or artifacts
- user preferences about behavior, communication, process, organization, or quality
- AGENTS.md creation, deletion, move, rename, or index contents

Update parent docs when parent-level structure, ownership, workflow, or child index changes. Update child docs when parent changes alter local rules. Remove stale or contradictory text immediately. Small edits that do not change behavior or contracts may leave docs unchanged, but the DOX pass still must happen.

## Hierarchy

- Root AGENTS.md is the DOX rail: project-wide instructions, global preferences, durable workflow rules, and the top-level Child DOX Index
- Child AGENTS.md files own domain-specific instructions and their own Child DOX Index
- Each parent explains what its direct children cover and what stays owned by the parent
- The closer a doc is to the work, the more specific and practical it must be

## Child Doc Shape

- Create a child AGENTS.md when a folder becomes a durable boundary with its own purpose, rules, responsibilities, workflow, materials, or quality standards
- Work Guidance must reflect the current standards of the project or user instructions; if there are no specific standards or instructions yet, leave it empty
- Verification must reflect an existing check; if no verification framework exists yet, leave it empty and update it when one exists

Default section order:
- Purpose
- Ownership
- Local Contracts
- Work Guidance
- Verification
- Child DOX Index

## Style

- Keep docs concise, current, and operational
- Document stable contracts, not diary entries
- Put broad rules in parent docs and concrete details in child docs
- Prefer direct bullets with explicit names
- Do not duplicate rules across many files unless each scope needs a local version
- Delete stale notes instead of explaining history
- Trim obvious statements, repeated rules, misplaced detail, and warnings for risks that no longer exist

## Closeout

1. Re-check changed paths against the DOX chain
2. Update nearest owning docs and any affected parents or children
3. Refresh every affected Child DOX Index
4. Remove stale or contradictory text
5. Run existing verification when relevant
6. Report any docs intentionally left unchanged and why

## User Preferences

- No emojis; dashes not em dashes
- No TPU-dependent claims without a real TPU hardware run in the current session. Record the exact runtime type (Colab runtime or TPU VM), chip/topology, OS/Python, and torch/torch_tpu/transformers versions. Never infer TorchTPU validation from a PyTorch/XLA run.

## Purpose

- xla-bridge is a research repository that investigated efficient PyTorch model execution and inference correctness on Google TPUs, alongside a preserved 0.1.0 PyTorch/XLA helper package.
- The original 0.1.0 PyTorch/XLA helper package is preserved as a legacy implementation and reproducibility reference, not an active backend target.
- The single-chip Colab TPU v5e-1 research phase (fixed-buffer no-KV baseline, Stage 0 residual-KV falsification, and Session 4 `G0`-`G4` TorchTPU compilation roofline & exactness study) concluded on 2026-12-11 and is archived as evidence; no further TPU sessions are planned.

## Ownership

- Root owns repository-wide policy and the package/build surface: `pyproject.toml`, `uv.lock`, `README.md`, `LICENSE`, `src/xla_bridge/`, and `tests/`.
- `research/AGENTS.md` owns research protocols, experimental scripts, prompt fixtures, runtime manifests, raw/processed results, figures, and research reports.
- `research/reports/roofline_exactness.md` and `research/reports/upstream_issues.md` hold the final Session 4 conclusions and filed upstream issue summaries; `research/RESEARCH_DIRECTION.md` records the archived `G0`-`G4` study structure (`research/AGENT_HANDOFF.md` is the historical initial brief).
- The `research/` subtree has its own DOX contract; package code and research experiments must remain clearly separated.

## Local Contracts

- Python >=3.11, uv-based build (`uv_build` backend), package name `xla-bridge`, Apache-2.0.
- The package retains zero hard dependencies; torch, transformers, peft, and torch_xla remain optional for the legacy package surface.
- Existing module contracts under `src/xla_bridge/` describe the historical PyTorch/XLA implementation; do not assume those APIs apply to TorchTPU.
- Research-only dependencies and experimental implementations stay under `research/` and must not become package hard dependencies.
- TorchTPU availability must be verified from the actual `torch_tpu` backend and TPU device, not inferred from `torch_xla` presence.
- The current research scope is single-chip Colab TPU v5e-1 only. Do not provision or assume larger/paid TPU hardware.
- Hardware validation records must state runtime type, chip/topology, Python and package versions, model revision, and commit SHA.
- Do not widen any backend-support claim without a run on the exact hardware/software pairing being claimed.

## Work Guidance

- Keep the legacy public package import-safe without torch_xla installed; guard legacy hardware imports at call time, never at module top.
- Do not expand PyTorch/XLA-specific functionality unless a narrowly scoped maintenance or reproducibility need is documented.
- Conduct the approved hardware research on the available Colab TPU v5e-1 runtime only. Do not provision paid TPU VMs or larger accelerators.
- Verify TorchTPU before model experiments; never silently substitute PyTorch/XLA or CPU execution for a TorchTPU run.
- Keep experiment code and result artifacts under `research/`; avoid broad production refactors during the research phase.
- Save Colab research artifacts incrementally because the runtime filesystem is ephemeral.
- Make small atomic commits: one logical change per commit, with code, raw data, derived tables, and prose separated when they can be reviewed independently.
- Never mix behavior changes with formatting or unrelated cleanup. Commit raw evidence before the analysis or report that cites it.
- Before every public commit or push, run `bash scripts/scan_secrets.sh`. Never commit tokens, credentials, private notebooks, private keys, environment files, or tunnel logs.

## Verification

- `uv run --extra dev pytest tests/ -q` (import safety, no-TPU behavior)
- `uvx ruff check src tests` clean
- `bash scripts/scan_secrets.sh` clean on staged changes
- Hardware behavior only counts when run on the named real TPU in-session; record runtime type, chip/topology, and exact software pairing in the research manifest and report. A Colab runtime must not be called a TPU VM unless verified.

## Child DOX Index

- `research/AGENTS.md`: research protocols, runtime rules, experiment artifacts, and reporting standards.
