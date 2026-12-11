# Research Agent Handoff: Fixed-Buffer Decoding on TorchTPU

> **Historical brief:** this document records the original v5e-1 experiment.
> Archived research direction and `G0`-`G4` gates are defined in
> [`RESEARCH_DIRECTION.md`](RESEARCH_DIRECTION.md) and
> [`plans/2026-12-05-torchtpu-roofline-exactness.md`](plans/2026-12-05-torchtpu-roofline-exactness.md).
> Active handoff and pre-session queue are in [`RESUME.md`](RESUME.md).
> Completed baseline phases are recorded in [`SPEC.md`](SPEC.md),
> [`reports/findings.md`](reports/findings.md),
> [`reports/extended_probe.md`](reports/extended_probe.md),
> [`reports/session2_findings.md`](reports/session2_findings.md), and
> [`reports/stage0_audit.md`](reports/stage0_audit.md).

**Prepared:** 2026-11-28  
**Repository:** https://github.com/instax-dutta/xla-bridge  
**Research target:** Google Colab TPU v5e-1, subject to runtime verification  
**Primary model:** Qwen/Qwen3-0.6B  
**Primary backend:** TorchTPU (the `torch_tpu` package), only if it is genuinely available on the assigned runtime  
**Research mode:** Single-chip inference, moderate compute budget, reproducible experiments

> **This is an experimental research brief, not a request to turn xla-bridge into a production TPU framework.** Preserve the existing PyTorch/XLA implementation as a legacy reference. Do not rewrite it, remove it, or claim that it works with TorchTPU without direct evidence from the target runtime.

---

## 1. Mission

Investigate whether the repository's existing fixed-buffer, no-KV-cache greedy decoding approach has a measurable advantage on the current PyTorch TPU stack, compared with native Hugging Face Transformers generation.

The research must focus on the actual trade-off:

- The xla-bridge decoder preallocates a fixed-size input buffer and recomputes the model over the full context at every generated token.
- Native generation can use a dynamic KV cache or a preallocated static KV cache.
- Recomputing the full context may reduce KV-cache storage, but it performs substantially more model computation per generated token.
- TorchTPU and current Transformers already provide native compilation and static-cache paths. The custom algorithm must therefore demonstrate a real advantage rather than merely demonstrate that it runs.

The primary research question is:

**On a single Google TPU v5e-1, under what prompt lengths and generation lengths, if any, does xla-bridge's fixed-buffer no-KV-cache decoder offer a useful memory/latency/throughput trade-off against native Transformers generation on TorchTPU?**

The research should produce a defensible answer, including a negative answer if native generation is equal or better.

## 2. Research boundaries and resource constraints

The available accelerator is a single Google Colab TPU v5e-1 session. Larger TPU slices, multi-chip runs, distributed FSDP, tensor parallelism, pretraining, fine-tuning, and large-model serving are outside this phase.

Treat the available v5e-1 as a constrained experimental device:

- Start with Qwen3-0.6B in BF16.
- Use batch size 1 for the primary experiment.
- Keep prompts and generated outputs short enough to avoid wasting the session on a workload that cannot complete.
- Do not provision paid TPU VMs, request larger hardware, or assume access to another chip.
- Do not extrapolate single-chip results to v5e-8, v5p, v6e, multi-host systems, or production serving.
- If the runtime is reclaimed or disconnected, save small experiment results incrementally and resume from the recorded manifest.

**Important runtime gate:** the user has identified the available Colab hardware as v5e-1, but the agent must verify the actual chip, topology, runtime type, and installed backend at the beginning of every research session. Do not assume that a Colab TPU runtime exposing PyTorch/XLA also exposes TorchTPU.

If TorchTPU cannot be installed and initialized on this exact Colab runtime using the current official instructions, stop the TorchTPU hardware experiment. Record the blocker and environment. Do not silently fall back to PyTorch/XLA and label the result TorchTPU research. CPU-only correctness work may continue, but it is not a TPU performance result.

## 3. Current ecosystem context

PyTorch/XLA is deprecated and the upstream project announced an archive date of 2026-11-15. New PyTorch TPU work is directed toward TorchTPU. TorchTPU uses a native PyTorch backend registered as the `tpu` device and supports eager execution, `torch.compile`, distributed APIs, and TPU-specific profiling and kernels.

Current Hugging Face Transformers TPU guidance documents:

- Installing and using `torch_tpu`.
- Explicit model placement with `device_map="tpu"`; do not assume `device_map="auto"` detects TPU.
- Keeping generation input tensors on CPU for the documented generation path.
- Using `cache_implementation="static"` for static-cache generation; the documented TPU path automatically uses `torch.compile` for the forward pass.

TorchTPU's own documentation also contains an autoregressive decoding case study comparing static and dynamic KV caches. **Do not present a basic static-cache-versus-dynamic-cache comparison as the novelty of this project.** The specific xla-bridge research treatment is its fixed-buffer decoder that does not retain a KV cache.

Documentation is fast-moving. Re-check the official sources at the beginning of the experiment and record the access date and exact software versions:

- PyTorch/XLA deprecation notice: https://github.com/pytorch/xla
- TorchTPU repository and installation: https://github.com/google-pytorch/torch_tpu
- TorchTPU documentation: https://torchtpu.readthedocs.io/
- TorchTPU API reference: https://torchtpu.readthedocs.io/en/latest/api_reference/
- TorchTPU autoregressive decoding case study: https://torchtpu.readthedocs.io/en/latest/case_studies_muse_glimmer_30b_inference/
- Hugging Face Google TPU guide: https://huggingface.co/docs/transformers/google_tpu

Do not rely on old PyTorch/XLA installation commands, old PJRT environment workarounds, old SPMD APIs, or old compatibility assumptions when setting up TorchTPU.

## 4. Non-goals

Do not spend this research phase on:

- Replacing every existing xla-bridge module.
- Building a generic device abstraction for CPU, CUDA, XLA, and TPU.
- Porting the old FSDP helpers.
- Implementing distributed or multi-chip execution.
- Adding training, fine-tuning, LoRA training, quantization, serving, or inference APIs unrelated to the stated research question.
- Rewriting the package's public API before the experiment proves a need.
- Optimizing for GitHub stars, downloads, or feature count.
- Producing performance claims from one successful run or one prompt.
- Treating a successful import or tensor operation as proof that model generation is supported.

Keep the experiment small, isolated, and falsifiable.

## 5. Mandatory first actions: repository and runtime reconnaissance

Before changing source files:

1. Read the root `AGENTS.md` and this directory's `research/AGENTS.md`.
2. Read the current README and inspect the existing `src/xla_bridge/decode.py`, `device.py`, `environment.py`, and current tests.
3. Record the Git commit SHA from which the experiment starts.
4. Inspect the Colab runtime before installing, uninstalling, or upgrading anything.
5. Save a baseline environment manifest before making changes.

The runtime probe must record, where available:

- UTC timestamp.
- Colab/runtime type and operating system.
- Python version.
- TPU name/model and visible chip/device count.
- TPU topology if exposed.
- PyTorch version.
- TorchTPU package version.
- PyTorch/XLA package version, if installed.
- Transformers, Accelerate, Tokenizers, Safetensors, and Hugging Face Hub versions.
- Relevant package versions and the exact installation commands used.
- Whether `torch.accelerator.is_available()` is true.
- Whether `torch.accelerator.current_accelerator()` identifies a TPU.
- Whether a real TPU tensor can be allocated, used in a matrix multiplication, synchronized, and copied back to CPU.
- The exact model and tokenizer revision used later.

Use package metadata inspection and ordinary Python introspection. Do not initialize the legacy XLA runtime merely to discover whether the package is installed.

### Runtime identity gate

A successful TorchTPU preflight requires all of the following:

1. The installed backend is `torch_tpu`, not just `torch_xla`.
2. PyTorch exposes a TPU accelerator using the documented public APIs available in the installed PyTorch version.
3. Device properties identify the attached TPU. Record the returned properties rather than guessing from the Colab runtime label.
4. A small TPU tensor operation completes successfully.
5. Synchronization succeeds and the result can be read on CPU.
6. A small Transformers model can load on the TPU and execute a forward pass.

If any step fails, preserve the full traceback and environment manifest. Do not repeatedly reinstall packages or make uncontrolled version changes.

### Installation discipline

- Follow the current TorchTPU installation instructions and the compatibility requirements of the installed Colab image.
- Inspect existing PyTorch and TPU packages first.
- Do not blindly replace Colab's PyTorch build with a different wheel.
- Do not mix PyTorch/XLA and TorchTPU in one environment unless the official current installation instructions explicitly support that combination.
- If a clean runtime restart is required, save the reconnaissance output first.
- Do not use private or undocumented TorchTPU APIs to bypass setup failures.

## 6. Research hypotheses

Test these hypotheses rather than assuming they are true.

| ID | Hypothesis | Evidence required |
|---|---|---|
| H1 | The custom fixed-buffer no-KV decoder can produce the same greedy tokens as native generation when positions, masks, and stopping rules are equivalent. | Token parity and first-divergence analysis. |
| H2 | The custom decoder can reduce peak TPU memory by avoiding retained KV-cache tensors. | Comparable peak device-memory measurements. |
| H3 | The custom decoder can keep compilation behaviour stable for a fixed workload shape. | First-call and steady-state timings plus supported compiler/profiler evidence. |
| H4 | Any memory advantage may be offset by lower throughput and higher total latency because the model recomputes the full context for every output token. | End-to-end latency and generated tokens per second. |
| H5 | The trade-off changes with prompt length and output length. | Results across more than one prompt/output configuration. |

A result that rejects H1 is a correctness finding, not a reason to hide the result. A result that supports H2 but rejects H3 or H4 may still be useful for a narrowly defined memory-constrained workload. State the workload boundary explicitly.

## 7. Experimental treatments

Use the same model checkpoint, tokenizer revision, token IDs, BF16 precision, prompt content, generation length, and greedy decoding settings for every treatment.

### A. Native Transformers default generation

Use the supported Transformers generation API on TorchTPU with caching enabled. Start with the default cache behaviour for the installed Transformers version.

Record the actual cache class/implementation used. Do not call it DynamicCache without verifying the installed version's behaviour.

### B. Native Transformers static-cache generation

Use the documented TPU path with a static cache, for example:

- `model.generate(..., cache_implementation="static")`
- `do_sample=False`
- `use_cache=True`
- Fixed output length for controlled tests.

Hugging Face's current TPU documentation states that the static-cache generation path automatically compiles the model forward with the TPU backend. Verify this against the installed Transformers version and record whether compilation was actually used.

For the documented Transformers TPU path:

- Load the model with explicit TPU placement, such as `device_map="tpu"`.
- Do not use `device_map="auto"` as a TPU placement shortcut.
- Keep the generation input tensors on CPU unless the installed version's official guidance has changed.
- Do not move CPU inputs to `model.device` merely out of habit.

### C. xla-bridge fixed-buffer, no-KV decoder

Evaluate the algorithm currently implemented in `src/xla_bridge/decode.py` as a separate research treatment.

The defining properties are:

- A preallocated fixed-shape token buffer.
- A fixed attention-mask buffer.
- Greedy token selection.
- A constant output index.
- Full model forward recomputation at each decode iteration.
- No retained KV cache.

Create an experimental adapter or research-only implementation under `research/`. Do not make the production package depend on TorchTPU or alter the legacy PyTorch/XLA decoder simply to make the experiment work.

Where supported, test a compiled version of the custom forward path using the documented public `torch.compile` TPU backend with static shape assumptions. If compilation fails, preserve the failure and report it. An eager-only run can be recorded as exploratory, but must not be substituted silently for the compiled treatment.

**Important fairness note:** treatment C does not use KV caching, whereas A and B do. This is intentionally a comparison of complete decoding strategies and their memory/compute trade-offs, not a controlled isolation of a single compiler feature. The report must state this limitation prominently. Do not attribute all observed differences to static shapes alone.

## 8. Mandatory correctness audit of the existing decoder

Do not assume the legacy decoder is correct for every Transformers architecture just because the README records a previous short token-parity run.

Audit these areas before performance benchmarking:

### Position IDs and RoPE

The existing implementation right-aligns the prompt in a larger preallocated sequence buffer. This can change absolute position indices if the model derives positions from the full padded sequence rather than from the attention mask.

For Qwen3 and any additional architecture:

- Inspect how the installed model forward computes position IDs and cache positions.
- Compare position IDs used by native `generate` with those supplied to the custom forward pass.
- Verify that masked prefix positions do not shift the real prompt tokens' effective positional encoding.
- Do not assume that left padding plus an attention mask guarantees equivalent RoPE positions.
- If explicit position IDs are needed, derive them consistently with the installed model's native generation logic and document the implementation.

### Attention masks and buffer updates

Verify:

- The prompt tokens occupy the expected positions.
- Masked buffer slots are never treated as real prompt content.
- The mask shifts in lockstep with the token buffer.
- Newly generated positions become visible to subsequent decoding steps.
- The original prompt is not accidentally discarded before the requested generation length.
- Prompt truncation behaviour is explicit and equivalent across treatments.

### Stopping and batch semantics

Test:

- Fixed generation length with EOS stopping disabled or consistently delayed.
- Early EOS behaviour separately.
- Correct handling of already-finished sequences.
- Pad token behaviour after EOS.
- Zero or invalid generation lengths.
- Batch size 1 first; variable-length batch prompts only as an optional extension.

### Output comparison

For every correctness run:

- Compare generated token IDs, not only decoded text.
- Record the first divergence position.
- Record whether the mismatch begins at the first token or later.
- Where possible, compare first-step logits and top-k token rankings.
- Investigate numerical near-ties before attributing a mismatch to algorithmic error.
- Record the exact generation configuration.

Run a short CPU correctness test where practical to distinguish algorithm errors from TorchTPU backend errors. The final research claim must be based on the actual TPU run.

## 9. Model and workload selection

### Primary model

Use **Qwen/Qwen3-0.6B** as the primary model, in BF16.

- Pin the model and tokenizer to an immutable Hub revision or record the resolved commit SHA.
- Record the Transformers and Tokenizers versions.
- Do not use `trust_remote_code=True` unless a documented incompatibility requires it and the reason is recorded.
- Do not change model weights, quantize the model, or fine-tune it during this experiment.
- Keep model loading and download time separate from inference timing.

If Qwen3-0.6B is unsupported on the installed stack, identify the precise incompatibility before selecting an alternative. Do not silently switch models.

### Primary workload matrix

Start with this small matrix:

| Variable | Primary values |
|---|---|
| Batch size | 1 |
| Prompt length | 64, 256 tokens |
| New tokens | 16, 32 |
| Precision | BF16 |
| Decoding | Greedy |
| Treatments | A, B, C |

This yields 12 primary treatment/shape combinations before repetitions.

After the primary matrix is successful, optional extensions are:

- Prompt length 512.
- New tokens 64.
- Batch size 2.
- A second small model, only if the v5e-1 memory and session budget allow it.

Do not start with all optional conditions. The 64/256 prompt and 16/32 output matrix takes precedence.

### Prompt corpus

Create a small, deterministic prompt corpus and commit it under `research/`.

- Use several ordinary natural-language prompts with different content.
- Generate exact token-length variants using the pinned tokenizer.
- Use the same resulting input token IDs for A, B, and C.
- Store prompt text and tokenization metadata, not downloaded datasets.
- Record token IDs' hash, exact prompt token count, tokenizer revision, and special-token policy.
- Do not use random prompts unless the random seed and token IDs are saved.

## 10. Benchmark methodology

### Separate phases

Report these separately:

1. Environment setup and package installation.
2. Model/tokenizer download and load time.
3. First execution for a new shape, including compilation where it occurs.
4. Warmed steady-state generation.
5. Synchronization and output materialization.
6. Cleanup and memory reset.

Do not report first execution as pure compiler time unless the profiler or supported compiler instrumentation separates compilation from execution. Label it **first-call latency (compile plus first execution)** when it cannot be separated.

### Timing discipline

- Use a monotonic high-resolution wall clock.
- Synchronize the TPU immediately before and after each timed interval using the documented accelerator API.
- Use inference mode and set the model to evaluation mode.
- Do not include tokenization, network downloads, or model loading in inference timing.
- Ensure each condition generates the intended number of tokens; if EOS terminates early, mark the sample and do not compare it as a fixed-length run.
- Run one compilation/warm-up pass for every distinct shape/configuration.
- Record warm-up separately from measured repetitions.
- Perform at least 3 measured repetitions per primary condition if the session allows; use 5 for the most important conditions.
- Report median, minimum, maximum, and interquartile range where the sample count permits.
- Do not remove outliers silently. Annotate interrupted, failed, or clearly contaminated runs.
- Rotate treatment order between conditions where practical to reduce ordering effects.
- Record whether compilation caches were warm or cold. Do not compare a cold first run of one treatment with a warm cached run of another as if they were equivalent.

### Required metrics

| Metric | Required treatment |
|---|---|
| First-call latency | Record for each new shape/configuration; label compile-plus-execution if not separable. |
| End-to-end generation latency | Record for every measured run. |
| Generated tokens per second | Calculate from actual generated token count and generation interval. |
| Peak TPU/device memory | Use documented public APIs when supported; otherwise report unavailable and preserve the raw profiler evidence. |
| Host RAM peak | Record where practical, using a standard process-memory tool. |
| Correctness | Token parity, first divergence, and output length. |
| Recompilation behaviour | Use supported logs/profiling evidence; do not infer recompilation solely from latency. |
| Failure behaviour | Record OOMs, unsupported operations, compile errors, and runtime failures. |

Use documented APIs such as the current `torch.accelerator` interface where available. TorchTPU API availability is version-dependent. Do not assume that CUDA memory APIs, PyTorch/XLA metrics, private TorchTPU internals, or undocumented environment variables work on this backend.

If a metric cannot be measured reliably on the available v5e-1 runtime, mark it **not available** rather than inventing or estimating it.

### Statistical reporting

For each treatment and condition, report:

- Number of successful measured repetitions.
- Median and IQR for throughput and latency.
- Peak memory and how it was measured.
- Correctness pass/fail and exact token match count.
- Compilation/cache state.
- Any environmental or runtime anomaly.

Do not claim a general performance win from a single prompt, a single run, or a difference smaller than run-to-run variation.

## 11. Results and artifact format

Save research artifacts incrementally. The Colab filesystem is ephemeral.

Use this structure:

```text
research/
├── AGENTS.md
├── AGENT_HANDOFF.md
├── README.md
├── methodology.md
├── prompts/
│   └── prompt_corpus.jsonl
├── benchmarks/
│   ├── runtime_probe.py
│   ├── hf_default.py
│   ├── hf_static_cache.py
│   ├── bridge_no_kv.py
│   └── run_matrix.py
├── validation/
│   ├── test_token_parity.py
│   └── test_buffer_semantics.py
├── results/
│   ├── raw/
│   │   ├── environment.json
│   │   └── runs.jsonl
│   ├── processed/
│   │   └── summary.csv
│   └── figures/
└── reports/
    └── findings.md
```

Adapt the structure only when there is a concrete reason. Do not create empty files merely to match the diagram.

Every raw run record must contain:

- Run ID and UTC timestamp.
- Git commit SHA and dirty/clean state.
- Treatment name.
- Model ID and resolved model revision.
- Tokenizer revision.
- Prompt token count and token-ID hash.
- Requested and actual generated token count.
- Batch size and precision.
- Python, PyTorch, TorchTPU, Transformers and relevant package versions.
- TPU name/topology and runtime type.
- First-call latency and steady-state run timings.
- Memory values and measurement method.
- Compilation/cache state.
- Correctness result.
- Error/notes fields.

Use JSONL for raw per-run measurements and CSV for processed tables. Preserve the raw records even if a later analysis changes the aggregation method.

Do not commit model weights, Hugging Face cache directories, access tokens, Colab secrets, large profiler dumps, or notebook checkpoint debris. Commit small scripts, prompts, manifests, processed metrics, concise plots, and reports. Large raw profiler traces may remain external; document their location and checksums without committing credentials or private URLs.

## 12. Execution phases and checkpoints

### Phase 0 - Reconnaissance and feasibility

- Read the repository instructions.
- Record the initial Git SHA.
- Probe the runtime and hardware.
- Verify TorchTPU installation and actual TPU execution.
- Load Qwen3-0.6B and run a short forward/generation smoke test.
- Save the environment manifest.

**Checkpoint:** proceed to benchmark work only if TorchTPU and model inference both work on the actual Colab v5e-1 runtime.

If this checkpoint fails, create a blocker report with exact errors and stop hardware benchmarking. Do not spend the session repeatedly reinstalling packages.

### Phase 1 - Correctness baseline

- Run the native default and static-cache paths.
- Implement the custom decoder as a research-only script.
- Audit position IDs, RoPE, masks, buffer updates, and stopping.
- Compare token IDs on short deterministic prompts.
- Add CPU-side unit tests for pure buffer semantics where practical.

**Checkpoint:** no performance conclusion until the custom path has a documented correctness result.

### Phase 2 - Pilot

Run one short condition for all three treatments:

- Batch 1.
- Prompt length 64.
- 16 generated tokens.
- BF16.
- At least one warm-up and one measured run.

Check that all treatments complete and that the outputs are comparable. Estimate resource use from actual measurements, not guesses.

**Checkpoint:** only expand the matrix if the pilot is stable and the remaining Colab session budget is adequate.

### Phase 3 - Primary benchmark matrix

Run prompt lengths 64 and 256 with output lengths 16 and 32 across A, B, and C.

- Warm up each distinct condition.
- Capture compile-plus-first-call latency separately.
- Collect at least 3 measured repetitions where feasible.
- Save raw JSONL after every condition.
- Preserve failures as records.

Run optional prompt-512, output-64, or batch-2 experiments only after the primary matrix is complete.

### Phase 4 - Analysis and report

- Validate raw records and remove no data silently.
- Calculate medians and IQRs.
- Create plots for latency, throughput, and memory where reliable data exists.
- Separate observed facts from interpretations.
- State the exact runtime and package versions.
- Explain limitations imposed by a single v5e-1 chip.
- Answer each hypothesis explicitly.
- Make a go/no-go recommendation for further decoder work.

## 13. Decision criteria

These are pre-registered engineering thresholds for deciding whether to continue, not universal scientific standards.

Continue investigating the custom decoder only if it demonstrates at least one reproducible benefit on multiple primary workload conditions:

- At least 10% better steady-state throughput, or
- At least 15% lower peak TPU memory, or
- A meaningful and repeatable reduction in first-call/compilation overhead.

The correctness requirement is non-negotiable: a performance result is invalid if the generated tokens or model semantics differ unexpectedly.

A result that shows lower memory but much worse latency may justify a narrowly scoped memory-constrained use case, but it does not justify calling the decoder generally faster.

Stop active decoder development if:

- The custom decoder cannot be made semantically equivalent.
- Native static-cache generation is equal or better across the tested conditions.
- Any apparent advantage disappears across repetitions.
- The memory/latency trade-off is not useful for any tested workload.
- The necessary functionality is already provided by native Transformers/TorchTPU without a meaningful gap.

If the custom implementation loses, publish the negative result. Preserve the legacy code and the benchmark harness; do not invent another feature to rescue the project.

## 14. Required final report

Create `research/reports/findings.md` with these sections:

1. Title, author, date, Git commit SHA.
2. Abstract and research question.
3. Hardware/software environment.
4. Background and related official implementations.
5. Existing xla-bridge decoder description.
6. Experimental treatments and controls.
7. Correctness audit and token-parity results.
8. Compilation and first-call results.
9. Steady-state latency and throughput.
10. Memory utilisation.
11. Failures and unsupported paths.
12. Results by hypothesis.
13. Threats to validity and limitations.
14. Conclusions and go/no-go recommendation.
15. Reproduction instructions and artifact index.

The report must explicitly state that this is a single-chip Colab TPU v5e-1 investigation. Do not generalize to other TPU generations or multi-chip systems without new experiments.

## 15. Agent execution and Git discipline

- Work on a dedicated branch named `research/torchtpu-v5e1`, created from the current repository default branch.
- Keep the existing production package stable while the research is underway.
- Read and follow both root and research DOX instructions.
- Make small, coherent commits; do not commit a large unreviewed rewrite.
- Commit the runtime probe and benchmark harness before or alongside the first reproducible results.
- Commit raw JSONL and processed results incrementally when they are small and contain no secrets.
- Never commit Colab credentials, Hugging Face tokens, environment secrets, model weights, or caches.
- Do not rewrite historical README validation claims. Add new results separately and state the exact environment.
- Do not describe a Colab runtime as a TPU VM unless it is verified to be one.
- Do not claim TorchTPU validation if the run used PyTorch/XLA.
- Do not report a benchmark that was interrupted as a completed result.
- If an API or feature is unsupported, document the exact version and error rather than substituting a different treatment without recording the change.
- At each checkpoint, update the research log with completed work, remaining work, and blockers.
- At the end, provide the commit SHA, changed-file summary, reproduction command, and concise findings.

## 16. Expected outcome

The desired outcome is one rigorous, reproducible research result - not a large library rewrite.

At the end of this phase, the repository should contain:

- A verified runtime/environment record, or a precise TorchTPU feasibility blocker.
- A correctness-tested custom decoder experiment.
- A fair comparison against native Transformers default and static-cache generation.
- Raw and processed measurements with provenance.
- A technical report with explicit limitations and a go/no-go decision.

**The research is successful if it produces a trustworthy answer. It does not need to prove that xla-bridge is faster.**
