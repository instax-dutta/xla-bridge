# Session 3 Blocker Report: Colab TPU v5e-1 Locked by Kernel (`jaxlib`)

Status: Gate G0 blocked on hardware access (no TPU benchmark numbers collected)  
Date: 2026-12-05 (03:54-04:06 UTC)  
Runtime: Google Colab managed TPU `v5e-1`, host `a7ad94730b65`  
Stack: Python `3.13.18`, `torch 2.14.1+cpu`, `torch_tpu 0.2.0`, `libtpu 0.0.50`, `transformers 5.24.0`, `jax 0.11.2`, `jaxlib 0.11.2`  
Manifest: [`../results/raw/env_v5e1_s3_blocker.json`](../results/raw/env_v5e1_s3_blocker.json)

## Exact blocker

The Colab notebook kernel (`PID 356`, `/usr/bin/python3 -m colab_kernel_launcher`) loaded `jaxlib` and `/usr/local/lib/python3.13/dist-packages/libtpu/libtpu.so`, bound metrics port `*:8431`, and opened `/dev/vfio/0` and `/dev/vfio/vfio` exclusively before/during tunnel startup (`03:55 UTC`). There was no `localservice` listener on `localhost:51011`.

When an SSH shell initializes `torch_tpu`, allocating any `device="tpu"` tensor fails inside C++ PjRt setup with `SIGABRT`:

```text
F0000 00:00:1796443394.953636    3736 compilation.cc:533] Check failed: context.ok() Failed to create default compilation context: ABORTED: failed to initialize the PjRt plugin: The TPU is already in use by process with pid 356. Not attempting to load libtpu.so in this process.
```

Because `sshd` (`PID 1417`) and `zrok2` (`PID 1739`) are child processes of `PID 356`, killing `PID 356` destroys the SSH tunnel and notebook session (matching the Session 1 operational finding in [`findings.md`](findings.md)).

## What was completed without TPU hardware

While blocked on `a7ad94730b65`, all pre-session CPU engineering for Gates `G1` and `G3` was completed and verified locally:

- Wired `c_kv_compiled` into [`../benchmarks/run_matrix.py`](../benchmarks/run_matrix.py) and replaced per-step `torch.tensor(...)` position allocation in [`../benchmarks/full_kv_decoder.py`](../benchmarks/full_kv_decoder.py) with a pre-allocated device slice.
- Implemented [`../benchmarks/drift_probe.py`](../benchmarks/drift_probe.py) to separate pre-`lm_head` hidden-state drift from logit near-ties.
- Added [`../benchmarks/run_roofline_session.sh`](../benchmarks/run_roofline_session.sh) for `G0`-`G4` staged execution.
- Added CPU self-checks [`../validation/test_full_kv_decoder.py`](../validation/test_full_kv_decoder.py) and [`../validation/test_drift_probe.py`](../validation/test_drift_probe.py); all CPU validation suites passed.

## Resolution for next live Colab session

Ensure the Colab tunnel notebook cell does **not** import or initialize `jax` / `tpu_info` / `libtpu` in the kernel process before starting `sshd` and `zrok2` (or restart into a fresh Colab runtime where `fuser -v /dev/vfio/*` shows no holder).
