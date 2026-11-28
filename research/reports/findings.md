# TorchTPU v5e-1: fixed-buffer no-KV decoder vs native generation

> Historical primary report. The current crossover and token-exactness phase is
> defined in [`../SPEC.md`](../SPEC.md).

## Verdict

**Negative result for the fixed-buffer, no-KV-cache decoder.** Across four
shape configurations it is 10-22% slower than native default generation, uses
2-6% more peak device memory, and does not reduce first-call latency in three
of four configurations. None of the handoff's continuation thresholds
(>=10% throughput, >=15% lower peak memory, meaningful first-call reduction)
is met. The recommendation is to stop this custom decoder line.

The strongest result in the session is the opposite direction: Transformers'
`cache_implementation="static"` is 4-5x faster at steady state than either
greedy path, but pays 19-21 s on its first call and changes one greedy token
on 256-token prompts.

## Runtime evidence

| Item | Value |
|---|---|
| Runtime type | Google Colab free-tier managed TPU runtime (not a TPU VM) |
| Accelerator | `v5e-1`, 1 exposed device |
| Host | `2a5a8da74f82`, x86_64, Python 3.13.18 |
| torch | 2.14.1+cpu |
| torch_tpu | 0.2.0 |
| libtpu | 0.0.50 |
| transformers / tokenizers | 5.22.1 / 0.23.3 |
| Model | `Qwen/Qwen3-0.6B`, revision `c1899de289a04d12100db370d81485cdf75e47ca`, bf16 |
| Benchmark code | `research/torchtpu-v5e1` at `fa3a389` |
| Batch / decoding | 1, greedy, no EOS stop |
| Gate | PASS, `research/results/raw/gate.json` |
| Manifest | `research/results/raw/env.json` |

Required runtime environment, not exported by the tunnel cell initially:
`TPU_SKIP_MDS_QUERY=1`, `TPU_CHIPS_PER_HOST_BOUNDS=2,2,1`,
`TPU_HOST_BOUNDS=1,1,1`, `XRT_TPU_CONFIG=localservice;0;localhost:51011`.
Without these, libtpu retries GCE metadata 30 times per key and then hangs at
the first tensor allocation. See `RUNBOOK.md`.

## Design

Treatments, all with identical token ids from the same prompt prefix:

- `a`: `model.generate()` with the default dynamic cache.
- `b`: `model.generate(cache_implementation="static")`.
- `c`: fixed-window decoder from `research/benchmarks/no_kv_decoder.py`; the
  prompt is right-aligned in a constant `prompt_len + new_tokens` buffer, the
  window shifts one column per step, and no KV cache is used.

Four conditions: 64/256 prompt tokens x 16/32 new tokens. Each treatment has
one `first` call, one `warm` call, and three measured reps. Per-run timeout
180 s. 60 `ok` records, 0 errors, 0 timeouts. First-call and warmed
measurements are reported separately.

## Steady-state throughput (median tokens/s, 3 reps)

| Cell | a: native default | b: static cache | c: no KV | c vs a |
|---|---:|---:|---:|---:|
| 64x16 | 8.68 | 40.50 | 7.76 | -10.6% |
| 64x32 | 9.64 | 45.83 | 7.52 | -22.0% |
| 256x16 | 10.84 | 48.25 | 9.60 | -11.4% |
| 256x32 | 8.89 | 46.79 | 7.87 | -11.5% |

## Peak device memory (median GB, `torch.accelerator.max_memory_allocated`)

| Cell | a | b | c | c vs a |
|---|---:|---:|---:|---:|
| 64x16 | 1.275 | 1.275 | 1.298 | +1.8% |
| 64x32 | 1.346 | 1.390 | 1.374 | +2.1% |
| 256x16 | 1.366 | 1.380 | 1.450 | +6.2% |
| 256x32 | 1.409 | 1.428 | 1.492 | +5.9% |

## First-call latency (s)

| Cell | a | b | c |
|---|---:|---:|---:|
| 64x16 | 3.54 | 21.51 | 3.30 |
| 64x32 | 4.78 | 0.76 | 5.89 |
| 256x16 | 3.27 | 20.82 | 4.57 |
| 256x32 | 5.10 | 19.14 | 6.39 |

`b` at 64x32 shows 0.76 s because a compiled program for that shape was
already resident from an earlier shape; treat that number as cache-dependent.
The other three `b` first calls show the real ~20 s compile cost.

## Token parity

From `research/results/raw/correctness.jsonl`, compared against `a`:

| Cell | b | c |
|---|---|---|
| 64x16 | MATCH | MATCH |
| 64x32 | MATCH | MATCH |
| 256x16 | divergence at generated token 4 | MATCH |
| 256x32 | divergence at generated token 4 | MATCH |

`c` is token-identical to native default generation in all four cells. `b`
differs at 256-token prompts only: token 4 is `.` in `b` and `,` in `a` and
`c`, after which the continuations differ. The static-cache path is therefore
not a drop-in replacement for exact greedy output at long prompts on this
software stack; the difference is plausibly compilation-induced numerics but
was not investigated further.

## Operational findings

- The tunnel cell's TPU env export list was incomplete; see above.
- Colab's kernel had jaxlib/libtpu mapped and, on the first runtime, held all
  `/dev/vfio*` handles. Killing that kernel to free the chip also killed sshd
  and zrok and destroyed the notebook. On the fresh runtime the chip was free.
  Do not kill the kernel; check vfio holders and remove a stale
  `/tmp/libtpu_lockfile` instead.
- `research/benchmarks/torchtpu_gate.py` originally shadowed the imported
  `torch` module with a local `None`; fixed in `6140589` before the gate ran.
- The legacy package decoder uses an overlapping in-place slice that eager
  PyTorch rejects. The research decoder clones before shifting.

## Limits

Single free-tier Colab `v5e-1` runtime, one prompt family (`river`), one model,
one precision, batch 1, three reps per cell. Compilation cache state is
shared across treatments in one process, so first-call numbers are sensitive
to cell order. These results do not transfer to other chips, larger batches,
other prompt distributions, or a TPU VM. No performance claim is made for any
hardware pairing other than the one in the table above.

## Reproduction

```bash
python research/benchmarks/probe_env.py
python research/benchmarks/torchtpu_gate.py
python research/benchmarks/run_matrix.py --session v5e1 --reps 3 --resume
python research/benchmarks/aggregate.py
```

Raw records: `research/results/raw/{env.json,gate.json,runs.jsonl,correctness.jsonl}`.
Derived table: `research/results/processed/summary.csv`.
