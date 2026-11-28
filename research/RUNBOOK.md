# v5e-1 session runbook (TorchTPU, free tier)

Budget: **90 minutes wall clock**, and the runtime may be terminated without
warning at any point. Free-tier Colab explicitly disallows remote SSH, so the
tunnel itself is the termination trigger. Everything is pulled to the Mac
within 5 minutes of being produced.

Scope for this session: Phase 0 gate, the correctness baseline, and as much of
the 12-cell matrix as the clock allows. No report writing, no extensions
(prompt 512, 64 new tokens, batch 2).

## Mac pre-flight, before touching Colab

```bash
cd ~/xla-bridge
uv run --extra dev pytest tests/ -q                      # 2 passed
PYTHONPATH=src python3.14 research/validation/test_buffer_semantics.py   # 8/8
uvx ruff check research/                                 # clean
git push -u origin research/torchtpu-v5e1
zrok2 config get apiEndpoint                             # https://zrok.sdad.pro
```

Optional but cheap: a full driver dry run on CPU against a 2 MB random Llama.
This exercises every code path except the TPU backend, and takes about a minute:

```bash
python3.14 research/benchmarks/run_matrix.py \
  --model hf-internal-testing/tiny-random-LlamaForCausalLM --revision "" \
  --device cpu --session smoke --conditions 64x2 \
  --treatments a,b_eager,b,c --reps 1 \
  --out /tmp/smoke/runs.jsonl --correctness /tmp/smoke/correctness.jsonl
```

Expected: four treatments recorded `ok` and parity comparisons with
`div=None`. Run it if any of the benchmark code has been edited since the last
run.

Open three Mac terminals: tunnel, ssh, pull loop.

## T+0-3  tunnel

1. Colab: `Runtime -> Change runtime type -> TPU`, run the single cell.
2. Copy the **last** `Share token` printed.
3. Terminal 1: `zrok2 access private <TOKEN>` (leave running).
4. Terminal 2:

```bash
ssh -tt -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
    -o PreferredAuthentications=password -o PubkeyAuthentication=no \
    -p 9191 root@127.0.0.1
```

Password `colab`. If the tunnel is not up in 3 minutes, restart the cell and
use the new token; do not debug zrok mid-session.

## T+3-6  code and manifest

```bash
cd /content
git clone --branch research/torchtpu-v5e1 https://github.com/instax-dutta/xla-bridge
cd xla-bridge
git rev-parse HEAD
python research/benchmarks/probe_env.py
```

`probe_env.py` never imports torch, so the manifest is captured before the chip
is touched. Pull it immediately (terminal 3):

```bash
cd ~/xla-bridge
bash research/benchmarks/pull_results.sh
```

Then start the pull loop and leave it running:

```bash
while true; do bash research/benchmarks/pull_results.sh; sleep 300; done
```

## T+6-14  install

```bash
python -V
python -m pip install -q "torch>=2.11" --index-url https://download.pytorch.org/whl/cpu
python -m pip install -q torch_tpu --extra-index-url https://download.pytorch.org/whl/cpu
python -m pip install -q "transformers>=5" tokenizers safetensors accelerate
python -c "import torch, transformers; print(torch.__version__, transformers.__version__)"
```

Install torch from the CPU index **first**; otherwise `torch_tpu` resolves a
CUDA torch build and burns minutes on a 2.5 GB download.

## T+14-20  identity gate

```bash
python research/benchmarks/torchtpu_gate.py            # fast, no model
python research/benchmarks/torchtpu_gate.py --model    # downloads 1.5 GB
```

Both write `research/results/raw/gate.json`. If the fast gate fails, spend at
most **10 minutes** on this ordered list, then stop:

1. `python -c "import torch; print(torch.accelerator.is_available())"` - if
   False, the backend did not autoload: `import torch_tpu` explicitly.
2. `pip show torch torch_tpu libtpu` - confirm torch >= 2.11 and that libtpu
   came from `torch_tpu`, not a stale Colab pin.
3. Reinstall in one pass with `--force-reinstall` only for `torch_tpu`.
4. Do not install `torch_xla` alongside it and do not switch to it. A failed
   gate is a reportable result: pull `gate.json` and stop.

## T+20-78  correctness and matrix

```bash
python research/benchmarks/run_matrix.py --session v5e1 --resume
```

The first condition (64x16, treatments b, c, a) is the pilot. Defaults are
`--conditions 64x16,256x16,64x32,256x32`, `--reps 3`, `--timeout 180`.

After the first condition completes, read the JSONL and decide:

```bash
tail -n 20 research/results/raw/runs.jsonl | python -c "
import json,sys
for line in sys.stdin:
    r=json.loads(line)
    if r.get('status')=='ok':
        print(r['treatment'], r['prompt_len'], r['requested_new_tokens'],
              r['phase'], r['latency_s'], r['tokens_per_s'])
"
```

- Any `first` latency above ~90 s: drop to `--conditions 64x16,256x16`.
- Exit code 98 means a run hit the timeout and the process stopped. Re-run with
  `--resume` and the offending treatment removed from `--treatments`.
- A treatment that recompiles per token is a finding, not a bug to fix live.

## T+78-80  stop

Pull results, checksum, close the tab. Stop at T+80 regardless of what is
running.

## What the session must produce

- `env.json` and `gate.json` (or a precise blocker).
- `correctness.jsonl`: prompt records plus at least one parity comparison.
- `runs.jsonl`: first-call plus measured reps for as many cells as fit, each
  with token ids, latency, throughput, peak memory, and status.

## Recovery after a silent kill

1. New Colab runtime, rerun the cell, new share token, `zrok2 access private`.
2. If `/content/xla-bridge` is gone: re-clone and re-run the install block.
3. `python research/benchmarks/run_matrix.py --session v5e1 --resume` skips every
   cell already recorded `ok`. The fixed `--session` is what makes that work.
4. Results already on the Mac are the authoritative copy.

## Post-session

Aggregate `runs.jsonl` into `results/processed/summary.csv` (median, IQR,
min/max per cell), then write `reports/findings.md`. Do not claim a win from a
single prompt or a difference inside run-to-run spread.

## Known issues found before the session

- The legacy `xla_bridge.decode.greedy_decode` shifts the window with an
  overlapping in-place slice. Eager PyTorch rejects that; the package only works
  because XLA tensors are lazy. The research decoder clones, and the CPU test
  asserts equivalence against an independent `torch.cat` reference.
- Treatment A (default cache) may recompile per generated token on a backend
  that compiles per shape. It runs last in each condition and has a hard
  timeout.
- The prompt corpus is sized for the 256-token condition: `river` is 346 Qwen
  tokens, `workshop` is 401. Prefixes are sliced from these, so all treatments
  see identical ids. `--prompt workshop` is a drop-in second corpus if there is
  time for a second prompt.
- Pre-session CPU smoke test (random 2 MB Llama, `--device cpu`) passed for all
  four treatments with full token parity between A, B and C. This validates the
  driver, not the TPU.
