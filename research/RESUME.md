# Resume after Colab quota reset

Status: paused by user request

Last session: `v5e1-next`, completed 2026-11-29T01:43:17Z

Branch: `master`

Authoritative results: `research/results/raw/`

Current report: `research/reports/session2_findings.md`

**Scope note:** the queue below belongs to the completed no-KV crossover phase.
The next research phase is [`RESEARCH_DIRECTION.md`](RESEARCH_DIRECTION.md).
Its Stage 0 audit needs no TPU quota and gates all further TPU work, so when
quota returns, do Stage 0 first and treat this queue as baseline evidence
completion rather than the main line.

## What is complete

- Numerical contract verified for `medium` and `HIGHEST`.
- `c_rescue` ran on real TPU hardware.
- `c_last` added to isolate final-token lm-head optimization.
- Crossover mapped from 64x16 through 1024x64.
- Dynamo recompile-limit fallback found and controlled.
- Native parity matrix completed through 512x64.
- Batch 2 completed except static KV 512x16, which timed out repeatedly.
- Batch 4 64x16 completed on the VM; raw pull is partial.
- Cache-isolated `HIGHEST` model diagnostic completed at 256x16 with exact parity.
- All artifacts are committed, checksummed, and indexed in
  `research/results/processed/results_manifest.csv`.

## What is not complete

- Full raw JSONL for batch-4 `c_last` and `c_rescue`. Their stdout is preserved in
  `research/results/raw/batch4_console_partial.txt`.
- Crossover beyond 1024 tokens. No 2K/4K prompt fixture exists yet.
- `HIGHEST` at 512 tokens or batch >1.
- Logit-margin probes on the new divergent cells: 256x64, 512x16, 512x64.
- Rescue threshold sweep on a second prompt family.
- Fresh-session reproduction of the full numerical contract.

## Before starting the next VM

1. Check the Colab UI for available TPU quota. Do not assume an exact reset time.
2. Use the private updated notebook:
   `/Users/saiduttaabhishekdash/ruffwork/colab_tpu_zrok_ssh.ipynb`.
3. Start the local watcher after the tunnel is up:

   ```bash
   cd /Users/saiduttaabhishekdash/xla-bridge
   NOTICE=research/results/raw/connection_loss_notice_session3.txt \
     INTERVAL=120 bash research/benchmarks/watch_and_pull.sh
   ```

4. On the VM:

   ```bash
   cd /content
   if [ -d xla-bridge/.git ]; then
     cd xla-bridge
     git fetch origin
     git checkout master
     git pull --ff-only
   else
     git clone https://github.com/instax-dutta/xla-bridge.git
     cd xla-bridge
   fi
   python research/benchmarks/probe_env.py
   python research/benchmarks/torchtpu_gate.py
   ```

## Crossover-phase queue (baseline evidence completion)

### 1. Re-establish the contract

```bash
bash research/benchmarks/run_next_session.sh v5e1-next3 contract
```

Stop if either mode fails. Keep isolated cache directories.

### 2. Repair the batch-4 raw gap

```bash
TORCHINDUCTOR_AUTOGRAD_CACHE=0 \
TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor-v5e1-next3-batch4-64 \
python research/benchmarks/run_matrix.py \
  --session v5e1-next3-batch4-64 \
  --prompt crossover \
  --conditions 64x16 \
  --treatments a,b,c_compiled,c_last,c_rescue \
  --batch 4 \
  --dtype bfloat16 \
  --matmul-precision medium \
  --recompile-limit 64 \
  --rescue-threshold 0.125 \
  --rescue-k 8 \
  --reps 3 \
  --timeout 300 \
  --resume \
  --out research/results/raw/runs_v5e1-next3_batch4_64.jsonl \
  --correctness research/results/raw/correctness_v5e1-next3_batch4_64.jsonl
```

Pull and commit this raw file before running anything else.

### 3. Extend HIGHEST to 512x16

Run native and compiled no-KV in separate fresh processes with isolated caches.
The key question is whether exact parity survives the longer context and how much
throughput remains.

### 4. Probe the new divergent cells

Run `logit_probe.py` or an equivalent margin probe for:

- 256x64;
- 512x16;
- 512x64.

Record top-two margin and signed directional perturbation, not only token ids.

### 5. Add a 2K/4K fixture before crossover extension

The current `crossover` prompt is 1,503 tokens. Create a deterministic longer
fixture, verify its token count with the pinned tokenizer, then run a fresh
process with `--recompile-limit 64`.

## Commit discipline

- Raw JSONL first.
- Processed CSV or manifest second.
- Report interpretation third.
- Run `bash scripts/scan_secrets.sh` before every commit and push.
- Never commit the private notebooks, tokens, tunnel logs, or environment files.

## Stop rules

- Stop by 105 minutes even if the VM survives.
- Preserve partial files and timeouts.
- Do not kill the notebook kernel.
- Do not start a long stage with less than 15 minutes remaining.
