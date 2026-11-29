# Next v5e-1 session lineup

Date: 2026-11-29  
Expected budget: about 1 hour 45 minutes, based on the previous instance  
Primary goal: validate `c_rescue` on TPU and collect the first crossover/exactness map

## 1. Start the runtime and tunnel

Use the updated private notebook:

`/Users/saiduttaabhishekdash/ruffwork/colab_tpu_zrok_ssh.ipynb`

- Choose a TPU runtime.
- Run the configuration cell.
- Run the setup cell and leave it running.
- Copy the share token and start `zrok2 access private` on the Mac.
- Connect over SSH with the printed password.

## 2. Update the repository on the VM

Run over SSH:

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
git rev-parse HEAD
python research/benchmarks/probe_env.py
python research/benchmarks/torchtpu_gate.py
```

Stop if the gate fails. Do not substitute PyTorch/XLA.

## 3. Start local sync before benchmarks

On the Mac, in a separate terminal:

```bash
cd /Users/saiduttaabhishekdash/xla-bridge
bash research/benchmarks/watch_and_pull.sh
```

This pulls every two minutes and writes
`research/results/raw/connection_loss_notice_next.txt` if the tunnel dies.
Set `SSH_PASS` if you used a non-default notebook password.

## 4. Run stages individually

Run each stage over SSH from `/content/xla-bridge`. Pull locally after every
stage. Running stages individually prevents one compile failure from blocking
the rest of the session.

### Stage 0: numerical contract, target 0-10 min

```bash
bash research/benchmarks/run_next_session.sh v5e1-next contract
```

Expected: two JSON records with `passed: true`, one for `medium` and one for
`highest`, each with an isolated cache directory.

If `highest` fails, keep the record and skip the later precision stage. Continue
with bf16 `medium`.

### Stage 1: rescue pilot, target 10-25 min

```bash
bash research/benchmarks/run_next_session.sh v5e1-next pilot
```

Conditions: 64x16 and 256x16. Treatments: native, static KV, eager no-KV,
compiled no-KV, last-token no-KV (`c_last`), and `c_rescue`.

This is the first real TPU test of the new rescue wrapper. Preserve any compile
error exactly; do not hide it or replace it with CPU output.

### Stage 2: rescue threshold sweep, target 25-35 min

```bash
bash research/benchmarks/run_next_session.sh v5e1-next rescue-sweep
```

Tests thresholds `0.001`, `0.125`, and `0.25` at 256x16. The purpose is to see
whether a wider gate repairs more divergences or introduces new ones.

### Stage 3: performance crossover, target 35-70 min

```bash
bash research/benchmarks/run_next_session.sh v5e1-next crossover
```

Treatments: compiled static KV, compiled no-KV, last-token no-KV, and rescue.

Conditions:

- 64, 256, 512, and 1024 prompt tokens;
- 16 and 64 generated tokens;
- one 256x128 long-generation cell.

This stage maps where recomputation wins or loses. Native generation is omitted
here because it is slow and already characterized.

### Stage 4: token parity, target 70-90 min

```bash
bash research/benchmarks/run_next_session.sh v5e1-next parity
```

Treatments: native, compiled no-KV, last-token no-KV, and rescue across six
short/medium cells. This supplies the exactness reference for the performance map.

### Stage 5: batch 2, target 90-100 min

```bash
bash research/benchmarks/run_next_session.sh v5e1-next batch2
```

Conditions: 64x16, 256x16, and 512x16. Treatments: native, static KV, compiled
no-KV, last-token no-KV, and rescue.

### Stage 6: HIGHEST diagnostic, only if time remains

```bash
bash research/benchmarks/run_next_session.sh v5e1-next precision
```

Conditions: 256x16 and 512x16 with fp32 tensors and `HIGHEST` matmul precision.
This is the first valid test of whether true high precision changes parity.

### Stage 7: batch 4, optional

```bash
bash research/benchmarks/run_next_session.sh v5e1-next batch4
```

Run only if the session is still healthy and at least 15 minutes remain.

## 5. Pull, aggregate, and commit after each stage

On the Mac:

```bash
bash research/benchmarks/pull_results.sh
python3.14 research/benchmarks/aggregate.py \
  --runs research/results/raw/runs_v5e1-next_pilot.jsonl \
  --out research/results/processed/summary_v5e1-next_pilot.csv
git add research/results
git commit -m "research: next v5e-1 session stage"
git push origin master
```

Repeat aggregation with the matching `runs_v5e1-next_<stage>.jsonl` file.

## 6. Stop rules

- Stop at 105 minutes even if the VM is still alive.
- Stop immediately if the numerical contract fails and the process begins
  reusing stale precision programs.
- Stop a stage after one hard timeout or repeated compile failure; preserve the
  record and move to the next stage manually.
- Do not start batch 4 or HIGHEST with less than 15 minutes remaining.
- Do not kill the notebook kernel; sshd and zrok are its children.

## 7. What this session must prove

1. `c_rescue` compiles and runs on real v5e-1 hardware.
2. Rescue either improves exact agreement or produces a clear negative result.
3. The compiled no-KV advantage has a measured crossover against static KV.
4. Batch 2 changes parity and performance in a measured way.
5. The `HIGHEST` result is cache-isolated and precision-verified, or is skipped
   with a recorded reason.

A negative or partial result is acceptable. Missing raw records are not.
