# Session 2: TPU crossover, last-token head, rescue, and recompile limits

Status: completed; tunnel or VM unreachable at 2026-11-29T01:43:17Z  
Runtime: Colab managed TPU v5e-1, host `1cc539e3153f`  
Start: 2026-11-28T23:47:10Z  
Model: `Qwen/Qwen3-0.6B`, revision `c1899de289a04d12100db370d81485cdf75e47ca`  
Stack: torch `2.14.1+cpu`, torch_tpu `0.2.0`, libtpu `0.0.50`, transformers `5.22.1`

This report records completed stages from the second live v5e-1 session. Batch
and HIGHEST diagnostics are appended when they finish. Raw JSONL remains
authoritative.

## 1. Numerical contract passed

Both isolated compiler-cache probes passed:

| Mode | Eager | Compiled | Expected | Result |
|---|---:|---:|---:|---|
| `medium` | 1.0 | 1.0 | 1.0 | PASS |
| `highest` | 1.0078277587890625 | 1.0078277587890625 | 1.0078277587890625 | PASS |

Records:

- `numerical_contract_v5e1-next_medium.json`
- `numerical_contract_v5e1-next_highest.json`

This is the first session in the repository where `HIGHEST` was explicitly
selected and verified instead of inferred from fp32 tensor dtype.

## 2. `c_rescue` runs on TPU

The first TPU pilot completed 50 successful records with no errors or timeouts.
It covered native, static KV, eager no-KV, compiled no-KV, and compiled rescue
at 64x16 and 256x16.

| Cell | Native a | Static b | Compiled c | Last-token c_last | Rescue c_rescue |
|---|---:|---:|---:|---:|---:|
| 64x16 tok/s | 8.60 | 39.37 | 262.86 | 366.50 | 344.06 |
| 256x16 tok/s | 10.53 | 48.25 | 199.53 | 245.13 | 240.96 |

Parity against native:

- 64x16: all treatments MATCH.
- 256x16: static KV diverges at token 4; eager no-KV, compiled no-KV,
  last-token, and rescue MATCH.

Raw: `runs_v5e1-next_pilot.jsonl`.

## 3. Last-token head is a separate optimization

The rescue wrapper computes the lm_head only for the final token, while the
original compiled no-KV path computes logits for every position. That made the
initial rescue timing unfairly optimistic.

Treatment `c_last` isolates this effect. In a matched process:

| Cell | c_compiled | c_last | c_rescue | c_last / c_compiled |
|---|---:|---:|---:|---:|
| 64x16 tok/s | 307.80 | 366.50 | 350.71 | 1.19x |
| 256x16 tok/s | 210.13 | 245.13 | 246.79 | 1.17x |

Rescue overhead relative to `c_last` is small and within run-to-run variation
in these cells. It does not explain the full speedup. Raw:
`runs_v5e1-next_last.jsonl`.

## 4. Rescue threshold changes the token decision

At 256x16, three thresholds produced two distinct greedy sequences:

| Threshold | Sequence relative to native |
|---:|---|
| 0.001 | diverges; follows the static-KV sequence |
| 0.125 | MATCH |
| 0.25 | MATCH |

The low threshold fires only on exact bf16 ties and selects token 13. The wider
gate also fires at the 0.125 near-tie and selects native token 11. This is direct
evidence that threshold calibration matters and that a tie-only repair can be
worse than a near-tie repair.

Raw:

- `runs_v5e1-next_rescue-0.001.jsonl`
- `runs_v5e1-next_rescue-0.125.jsonl`
- `runs_v5e1-next_rescue-0.25.jsonl`

## 5. Default Dynamo recompile limit caused eager fallback

The first crossover process used PyTorch's default per-function recompile limit
of 8. After several shapes, compiled treatments fell back to eager speed:

- `c_compiled` at 256x128: 8.48 tok/s.
- Static KV at 512x16: 9.95 tok/s.
- `c_compiled` at 1024x16: 7.55 tok/s.

The logs explicitly report `torch._dynamo hit config.recompile_limit (8)`.

The driver now sets and records a configurable limit, default 64. A fresh
process with `--recompile-limit 64` restored compiled performance:

| Cell | Static b | c_compiled | c_last | c_rescue |
|---|---:|---:|---:|---:|
| 256x128 tok/s | 50.56 | 176.13 | 223.21 | 222.71 |
| 512x16 tok/s | 39.70 | 137.70 | 162.51 | 156.91 |
| 512x64 tok/s | 46.33 | 127.63 | 144.36 | 143.20 |
| 1024x16 tok/s | 38.47 | 73.31 | 85.22 | 85.36 |
| 1024x64 tok/s | 46.64 | 70.98 | 82.76 | 82.60 |

Raw: `runs_v5e1-next_long64.jsonl`.

This is a major reproducibility requirement: a multi-shape TPU benchmark must
record the Dynamo recompile limit, not only dtype and cache path.

## 6. Crossover map so far

Using the controlled recompile-limit run:

| Prompt x tokens | Static KV | Last-token no-KV | Speedup |
|---|---:|---:|---:|
| 64x16 | 41.78 | 352.71 | 8.44x |
| 64x64 | 53.01 | 324.55 | 6.12x |
| 256x16 | 41.04 | 243.72 | 5.94x |
| 256x64 | 49.26 | 225.90 | 4.59x |
| 256x128 | 50.56 | 223.21 | 4.41x |
| 512x16 | 39.70 | 162.51 | 4.09x |
| 512x64 | 46.33 | 144.36 | 3.12x |
| 1024x16 | 38.47 | 85.22 | 2.22x |
| 1024x64 | 46.64 | 82.76 | 1.78x |

The advantage shrinks with context length but has not crossed zero by 1024
tokens. The next useful extension is 2K/4K on a larger or different TPU, where
quadratic recomputation should eventually lose.

## 7. Native parity map

The native-reference matrix completed 120 successful records:

| Cell | c_compiled | c_last | c_rescue |
|---|---|---|---|
| 64x16 | MATCH | MATCH | MATCH |
| 64x64 | MATCH | MATCH | MATCH |
| 256x16 | MATCH | MATCH | MATCH |
| 256x64 | div=29 | div=29 | div=29 |
| 512x16 | div=2 | div=2 | div=2 |
| 512x64 | div=2 | div=2 | div=2 |

Rescue at threshold 0.125 did not change parity relative to `c_last` in this
matrix. That is a negative repair result for these cells, not a hidden success.
The threshold sweep shows repair can help at 256x16, so the effect is
cell-specific.

Raw: `runs_v5e1-next_parity.jsonl`.

## 8. Current interpretation

- The compiled no-KV advantage is real and grows from about 1.8x to 8.4x over
  the tested static-KV baseline as context moves from 1024 to 64 tokens.
- Roughly 10-25% of the compiled no-KV speed comes from computing only the
  final-token lm_head, not from cache elimination itself.
- The top-K rescue adds little latency in the tested cells, but it is not a
  universal parity fix.
- A threshold that is too narrow can select the wrong side of a bf16 tie.
- Multi-shape studies must raise and record the Dynamo recompile limit or they
  silently measure eager fallback.

## 9. Batch 2 results

Batch 2 completed 55 successful records before static KV at 512x16 began
hitting the 240-second timeout. The timeout records are preserved.

| Cell | Native a | Static b | c_compiled | c_last | c_rescue |
|---|---:|---:|---:|---:|---:|
| 64x16 tok/s | 10.25 | 40.73 | 276.71 | 325.23 | 236.65 |
| 256x16 tok/s | 8.21 | 40.18 | 139.48 | 169.81 | 139.59 |
| 512x16 tok/s | 9.55 | timeout | 74.50 | 92.16 | 82.66 |

Parity against native:

- 64x16: every alternative diverges at token 13.
- 256x16: every alternative diverges at token 4.
- 512x16: native completed; static KV timed out. The compiled treatments
  completed in a separate file and match each other.

Rescue is slower than `c_last` at batch 2, especially at 64x16. This is a real
overhead result, unlike the near-zero batch-1 overhead.

Raw:

- `runs_v5e1-next_batch2.jsonl`
- `runs_v5e1-next_batch2_512.jsonl`

## 10. HIGHEST model diagnostic

A fresh process used fp32 tensors, `HIGHEST` matmul precision, excess precision
disabled, and an isolated compiler cache at 256x16.

| Treatment | Median tok/s | First call | Peak memory | Parity |
|---|---:|---:|---:|---|
| Native a | 9.97 | 5.90 s | 2.48 GB | reference |
| Compiled no-KV | 64.64 | 32.66 s | 3.15 GB | MATCH |

This is the first valid full-precision comparison in the project. It confirms
that `HIGHEST` can restore exact greedy parity in this cell, but the compiled
speedup falls from about 215 tok/s in bf16 to 65 tok/s. The earlier fp32-dtype
runs were not equivalent to this controlled configuration.

Raw:

- `runs_v5e1-next_highest_a.jsonl`
- `runs_v5e1-next_highest_c.jsonl`

## 11. Batch 4 partial result and session end

The final batch-4 64x16 command completed on the VM, but the tunnel dropped
before the full JSONL was pulled. The raw file contains complete native, static
KV, and compiled no-KV records. Last-token and rescue measurements survive only
in the SSH console capture.

| Treatment | Median tok/s | Evidence |
|---|---:|---|
| Native a | 8.43 | raw JSONL |
| Static b | 38.57 | raw JSONL |
| c_compiled | 182.70 | raw JSONL |
| c_last | 223.71 | console-only partial capture |
| c_rescue | 177.70 | console-only partial capture |

All alternatives diverged from native at token 13.

The tunnel or VM became unreachable at approximately `01:43:17Z`. The last
confirmed live VM response was `01:37:53Z`. Session duration was about **1 hour
56 minutes**, from `23:47:10Z`.

Raw and loss records:

- `runs_v5e1-next_batch4_64.jsonl` - partial raw pull
- `batch4_console_partial.txt` - remaining stdout evidence
- `connection_loss_notice_session2.txt` - loss timing and caveat
