# Extended v5e-1 probes after the primary negative result

This report supplements `findings.md`. It records work done after the primary
matrix, while the same Colab `v5e-1` runtime was still alive. All numbers come
from raw JSONL under `research/results/raw/`; derived tables are under
`research/results/processed/`. No new hardware or model was used; batch,
precision, and prompt extensions are labeled in their sections.

## Headline

Wrapping the model in `torch.compile(backend="tpu", dynamic=False)` before
running the **same** fixed-window no-KV decoder changes the conclusion:

- Eager fixed-window decoder (`c`): 7-10 tok/s, no faster than native default.
- Compiled fixed-window decoder (`c_compiled`): 136-289 tok/s, roughly 3-6x
  faster than static-cache generation and 15-30x faster than native default.
- The cost is a 6.7-20.1 s first call, comparable to static cache, and higher
  peak memory.
- Token parity is not universal. Compiled paths flip a greedy token on some
  long-prompt cases. The flips are prompt- and length-dependent.

The practical next step is to determine whether the parity flips are near-ties
in bf16 argmax and whether they can be made deterministic without losing the
compile benefit. The speedup itself is reproducible across every shape and
both prose prompts tested.

## Datasets

| Session | Prompt | Conditions | Treatments | Reps | Runs |
|---|---|---|---|---:|---:|
| `v5e1` | river | 64/256 x 16/32 | a, b, c | 3 | 60 |
| `workshop` | workshop | 64/256 x 16/32 | a, b, c | 2 | 48 |
| `diag` | river | 256x16 | a, b, b_eager, c, c_compiled | 1 | 15 |
| `compiled_river` | river | 64/256 x 16/32 | a, b, c, c_compiled | 3 | 80 |
| `compiled_workshop` | workshop | 64/256 x 16/32 | a, b, c, c_compiled | 3 | 80 |
| `long64` | river | 64/256 x 64 | a, b, c, c_compiled | 2 | 32 |
| `longctx` | long (747 tokens) | 512 x 16/32 | a, b, c, c_compiled | 2 | 32 |

All runs: batch 1, greedy, no EOS stop, bf16, 180 s per-run timeout.
Totals: 347 `ok` records across the seven sessions, 0 errors, 0 timeouts.

## Throughput, median tok/s

| Cell | a native | b static | c eager | c compiled | c compiled / b |
|---|---:|---:|---:|---:|---:|
| river 64x16 | 10.5 | 40.2 | 7.5 | 261.3 | 6.5x |
| river 64x32 | 8.9 | 46.3 | 8.7 | 289.2 | 6.2x |
| river 256x16 | 8.4 | 40.7 | 7.8 | 200.1 | 4.9x |
| river 256x32 | 9.1 | 45.8 | 7.7 | 192.1 | 4.2x |
| workshop 64x16 | 8.5 | 40.2 | 6.0 | 265.1 | 6.6x |
| workshop 64x32 | 8.5 | 45.3 | 8.3 | 286.0 | 6.3x |
| workshop 256x16 | 8.6 | 40.7 | 9.5 | 218.9 | 5.4x |
| workshop 256x32 | 8.6 | 45.7 | 7.8 | 191.1 | 4.2x |
| river 64x64 | 8.8 | 49.1 | 8.0 | 249.4 | 5.1x |
| river 256x64 | 9.5 | 49.6 | 7.4 | 188.6 | 3.8x |
| long 512x16 | 7.2 | 40.6 | 7.5 | 136.5 | 3.4x |
| long 512x32 | 9.2 | 46.5 | 8.8 | 144.2 | 3.1x |

The speedup ratio falls as prompt length grows, but stays above 3x at 512
tokens. Generation length from 16 to 64 tokens does not erode it.

## First-call latency and peak memory

`c_compiled` pays 6.7-20.1 s on its first call, in the same range as `b`
(6.6-20.6 s); `a` and `c` pay 3.3-14.9 s. Exceptions where a compiled program
was already resident in the process are visible in the CSVs (for example
`b` at 64x32). Treat first-call values as cache-order dependent.

Peak device memory via `torch.accelerator.max_memory_allocated`:

| Cell | a | b | c eager | c compiled |
|---|---:|---:|---:|---:|
| river 64x16 | 1.212 GB | 1.280 GB | 1.300 GB | 1.325 GB |
| river 256x32 | 1.487 GB | 1.573 GB | 1.632 GB | 1.667 GB |
| long 512x16 | 1.287 GB | 1.447 GB | 1.560 GB | 1.584 GB |
| long 512x32 | 1.446 GB | 1.583 GB | 1.711 GB | 1.800 GB |

`c_compiled` uses 3-14% more peak memory than `b`. The device reports
16.9 GB total, so none of these is near a capacity limit.

## Token parity against native default (`a`)

`MATCH` means all generated token ids are identical. A number is the index of
the first differing generated token.

| Dataset | cell | b | c eager | c compiled |
|---|---|---:|---:|---:|
| river | 64x16 | MATCH | MATCH | MATCH |
| river | 64x32 | MATCH | MATCH | MATCH |
| river | 256x16 | 4 | MATCH | MATCH |
| river | 256x32 | 4 | MATCH | 4 |
| workshop | 64x16 | MATCH | MATCH | MATCH |
| workshop | 64x32 | MATCH | MATCH | MATCH |
| workshop | 256x16 | MATCH | MATCH | 13 |
| workshop | 256x32 | MATCH | 25 | 19 |
| river | 64x64 | MATCH | MATCH | MATCH |
| river | 256x64 | 4 | 52 | 29 |
| long | 512x16 | 2 | MATCH | 2 |
| long | 512x32 | 2 | 2 | 2 |
| diag | river 256x16 | 4 | MATCH | MATCH |

Every compiled divergence is on a 256- or 512-token prompt; every 64-token
prompt matched in all three treatments at both 16 and 64 new tokens. This
points to a collectives/reduction-order or attention-kernel difference that
only shows up at longer sequence lengths, not to a structural buffer bug. The
earlier river divergence at token 4 was `.` in compiled paths versus `,` in
native and eager paths.

The `diag` session isolates the cause of `b` divergence: `b_eager`
(`cache_implementation="static"` with `disable_compile=True`) matches native
exactly, while compiled `b` diverges. Compilation, not the static cache data
structure, produces the token flip.

### Logit probe: the flip is a tie-break

`research/benchmarks/logit_probe.py` reran river 256x32 with 32 new tokens and
recorded top-2 logits at every step (`research/results/raw/logit_probe32.json`).
At the first divergent step (index 4):

| Path | Generated token | top-1 | top-2 | logit gap |
|---|---:|---:|---:|---:|
| native default | 11 (`,`) | 13 | 11 | 0.0 |
| compiled decoder | 13 (`.`) | 13 | 11 | 0.125 |

The native `output_scores` show an exact tie between tokens 13 and 11; native
generation selects 11 while the compiled path selects 13. A separate probe with
16 new tokens found no divergence, consistent with the tie only being reached
on the longer continuation. Caveat: Transformers' `output_scores` are captured
before its final logits processing, so the native top-1 in that table is not
always the emitted token (`native_top1_matches_scores` is false); the tie
itself is still visible in the recorded logits.

The same probe on workshop 256x16 (`research/results/raw/logit_probe_workshop.json`)
finds the flip at step 13: the compiled path has an exact tie (gap 0.0) between
tokens 2677 and 21059 and emits 2677, while native emits 21059. Two independent
prompts therefore show the same mechanism: a zero or near-zero logit gap whose
tie is resolved differently by the compiled kernel.

## Batch-2 probe

`--batch 2` replicates the same prompt twice; the driver records latency for
the batch but reports tokens/s from the first sequence, so the effective
aggregate throughput is about twice the numbers below.

| Cell | a | b | c eager | c compiled |
|---|---:|---:|---:|---:|
| river 64x16 | 8.9 | 40.8 | 7.3 | 255.8 |
| river 256x16 | 8.5 | 40.0 | 7.5 | 136.4 |

The compiled decoder keeps its advantage at batch 2, but parity degrades for
every treatment: at 64x16 all three alternatives diverge from native at token
13, and at 256x16 all diverge at token 4. Because the same prompt is replicated,
this is a batch-kernel numerics effect rather than a prompt difference. It also
means batch shape must be treated as a separate correctness case, not an
extension of batch-1 results.

Raw data: `research/results/raw/runs_batch2.jsonl`,
`research/results/processed/summary_batch2.csv`. The CPU smoke test with the
same driver at batch 2 passed with full token parity, so the divergence is not
a driver bug.

At batch 4 on river 64x16 (`runs_batch4.jsonl`), compiled C records 174.7 tok/s
from the first sequence, down from 255.8 at batch 2, and both C variants still
diverge from native at token 13. The divergence does not get worse with a
larger replicated batch, but it does not disappear.

## 128-token generation

`runs_gen128.jsonl` extends generation to 128 new tokens at batch 1.

| Cell | a | c eager | c compiled |
|---|---:|---:|---:|
| river 64x128 | 9.8 tok/s | 7.6 | 235.9 |
| river 256x128 | 8.6 | 7.7 | 173.7 |

The compiled speedup survives long generation. Parity is non-monotonic: at
64x128 both C variants diverge at token 109; at 256x128 eager C diverges at
token 38 while compiled C matches native exactly. This rules out a simple
"longer generation always diverges more" explanation and reinforces the
near-tie mechanism, where a single tie determines whether any later divergence
appears.

## Technical-domain prompt

A fourth prompt (410 tokens, about compiler construction) gives the same
performance picture and another parity pattern. Raw data:
`research/results/raw/runs_technical.jsonl`.

| Cell | a | c eager | c compiled |
|---|---:|---:|---:|
| technical 64x16 | 9.0 tok/s | 7.2 | 299.1 |
| technical 64x32 | 9.7 | 6.8 | 272.3 |
| technical 256x16 | 8.7 | 7.4 | 199.3 |

Parity versus native: 64x16 eager MATCH, compiled div=1; 64x32 both MATCH;
256x16 eager div=6, compiled MATCH. Across four prompt families there is no
stable rule for which path flips first; each case appears to depend on whether
a particular tie is reached.

## Combined stress case

The largest configuration tried: 512-token prompt, 128 new tokens, batch 4
(`runs_stress.jsonl`). Native default takes 13.3 s for the batch (9.6 tok/s as
counted from the first sequence); compiled C takes 3.44 s (37.2 tok/s first
sequence, roughly 149 tok/s aggregate). Peak memory is 3.20 GB for compiled C
versus 1.57 GB for native, still far below the 16.9 GB device total. First call
costs 31.8 s native and 24.4 s compiled. Token parity diverges at index 41.

This is the practical envelope on this runtime: even at four times the batch
and eight times the prompt-plus-generation length of the pilot, the compiled
decoder keeps a roughly 4x first-sequence advantage without exhausting memory.

## A separate fp32-dtype process changed parity in the tested cells

`runs_fp32.jsonl` reruns river 256x16 and 256x32 with `--dtype float32`, the two
cells where bf16 compiled paths flipped a token. This section records a
process-level observation, not a verified full-fp32 mitigation.

| Cell | a | c eager | c compiled |
|---|---:|---:|---:|
| fp32 256x16 | 10.0 tok/s | 8.9 | 158.8 |
| fp32 256x32 | 10.0 | 8.9 | 155.3 |

All four comparisons are `MATCH`, including compiled C at 256x32 where bf16
diverged at token 4. Compiled C remains about 15x faster than native and about
4x faster than bf16 static cache, at the cost of 2.74-2.85 GB peak memory
versus 2.48-2.59 GB for native fp32. In these runs the fp32-dtype process
matched native while retaining much of the compiled speedup. That is a useful
lead, but it is not evidence that full fp32 arithmetic is required or
sufficient.

Replication on workshop (`runs_fp32_workshop.jsonl`) gives the same
process-level pattern: 256x16 and 256x32 both `MATCH` for eager and compiled C,
with compiled C at 161.8-169.1 tok/s versus native 10.1-12.5 tok/s and
2.74-2.85 GB peak memory. The observation now covers two prompt families at
both 256-token cells. It has not been tested at 512 tokens or batch >1, and
the numerical configuration was not controlled.

Later documentation review adds an important caveat: TorchTPU's default
`float32` matmul mode is `medium`, which uses bf16 inputs with fp32
accumulation, not full IEEE fp32 inputs. TorchTPU issue #6393 also reports that
this exact software stack can reuse a compiled program from another precision
when the compiler cache is shared. The fp32 runs did not isolate the cache or
set `HIGHEST`, so treat them as evidence that a separate fp32-dtype process
can change parity, not as proof that full fp32 arithmetic fixes it.

## Reproduce

```bash
python research/benchmarks/aggregate.py --runs research/results/raw/runs_compiled.jsonl --out research/results/processed/summary_compiled_river.csv
python research/benchmarks/aggregate.py --runs research/results/raw/runs_longctx.jsonl --out research/results/processed/summary_longctx.csv
```

The raw driver commands for each session are recoverable from the
`session` field in the JSONL records. `research/benchmarks/run_matrix.py`
supports `--prompt river|workshop|long|technical|crossover`, `--conditions`,
`--treatments a|b|b_eager|c|c_compiled|c_rescue`, `--reps`, `--timeout`,
`--session`, `--resume`, `--dtype`, and `--matmul-precision`.

## Limits

One free-tier Colab managed `v5e-1` runtime, one model, one precision, batch 1,
two prose prompt families plus a concatenation, at most 3 measured reps per
cell. Compilation cache state is shared inside a process, so first-call
measurements are order-dependent. The parity flips were counted and located,
not root-caused. No claim is made about other chips, batches, or TPU VMs.
