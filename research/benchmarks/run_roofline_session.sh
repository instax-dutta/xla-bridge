#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

SESSION="${1:?usage: run_roofline_session.sh SESSION [g0|g1|g2|g3|g4|all] [--dry-run]}"
STAGE="${2:-all}"
DRY_RUN="${3:-}"
ROOT="$(git rev-parse --show-toplevel)"
cd "$ROOT"
PYTHON="${PYTHON:-python}"
MAX_SECONDS="${MAX_SECONDS:-6000}"
SECONDS=0

run() {
  if [[ "$DRY_RUN" == "--dry-run" ]]; then
    printf '%q ' "$@"
    printf '\n'
  else
    "$@"
  fi
}

stage_guard() {
  local name="$1"
  if (( SECONDS > MAX_SECONDS )); then
    echo "SKIP $name: session budget ${MAX_SECONDS}s exhausted"
    return 1
  fi
  echo "START $name at ${SECONDS}s"
}

g0() {
  stage_guard g0 || return 0
  run "$PYTHON" research/benchmarks/probe_env.py "research/results/raw/env_${SESSION}.json"
  run "$PYTHON" research/benchmarks/torchtpu_gate.py --model --out "research/results/raw/gate_${SESSION}.json"
  local mode cache
  for mode in medium highest; do
    cache="/tmp/torchinductor-${SESSION}-g0-${mode}"
    run env \
      TORCHINDUCTOR_AUTOGRAD_CACHE=0 \
      TORCHINDUCTOR_CACHE_DIR="$cache" \
      "$PYTHON" research/benchmarks/verify_numerical_contract.py \
      --mode "$mode" \
      --out "research/results/raw/numerical_contract_${SESSION}_${mode}.json"
  done
}

g1() {
  stage_guard g1 || return 0
  local cache_b1="/tmp/torchinductor-${SESSION}-g1-b1-medium"
  run env \
    TORCHINDUCTOR_AUTOGRAD_CACHE=0 \
    TORCHINDUCTOR_CACHE_DIR="$cache_b1" \
    "$PYTHON" research/benchmarks/run_matrix.py \
    --session "${SESSION}-g1-b1" \
    --prompt crossover \
    --conditions "64x16,256x16,512x16,1024x16,256x64" \
    --treatments "a,b,c_kv,c_kv_compiled,c_last" \
    --batch 1 \
    --dtype bfloat16 \
    --matmul-precision medium \
    --recompile-limit 64 \
    --reps 3 \
    --timeout 240 \
    --resume \
    --out "research/results/raw/runs_${SESSION}_g1_b1.jsonl" \
    --correctness "research/results/raw/correctness_${SESSION}_g1_b1.jsonl"

  local cache_b2="/tmp/torchinductor-${SESSION}-g1-b2-medium"
  run env \
    TORCHINDUCTOR_AUTOGRAD_CACHE=0 \
    TORCHINDUCTOR_CACHE_DIR="$cache_b2" \
    "$PYTHON" research/benchmarks/run_matrix.py \
    --session "${SESSION}-g1-b2" \
    --prompt crossover \
    --conditions "64x16,256x16" \
    --treatments "a,b,c_kv_compiled,c_last" \
    --batch 2 \
    --dtype bfloat16 \
    --matmul-precision medium \
    --recompile-limit 64 \
    --reps 3 \
    --timeout 240 \
    --resume \
    --out "research/results/raw/runs_${SESSION}_g1_b2.jsonl" \
    --correctness "research/results/raw/correctness_${SESSION}_g1_b2.jsonl"
}

g2() {
  stage_guard g2 || return 0
  run "$PYTHON" research/benchmarks/reconstruction_verifier.py \
    --dtype bfloat16 \
    --device tpu \
    --prompt-name passkey \
    --out "research/results/raw/reconstruction_${SESSION}_passkey.jsonl"
}

g3() {
  stage_guard g3 || return 0
  local cache="/tmp/torchinductor-${SESSION}-g3-drift"
  run env \
    TORCHINDUCTOR_AUTOGRAD_CACHE=0 \
    TORCHINDUCTOR_CACHE_DIR="$cache" \
    "$PYTHON" research/benchmarks/drift_probe.py \
    --device tpu \
    --prompt crossover \
    --length 256 \
    --tokens 64 \
    --batch 1 \
    --treatments "c_kv_compiled,c_last" \
    --out "research/results/raw/drift_${SESSION}_b1_256x64.json"

  run env \
    TORCHINDUCTOR_AUTOGRAD_CACHE=0 \
    TORCHINDUCTOR_CACHE_DIR="$cache" \
    "$PYTHON" research/benchmarks/drift_probe.py \
    --device tpu \
    --prompt crossover \
    --length 256 \
    --tokens 16 \
    --batch 2 \
    --treatments "c_kv_compiled,c_last" \
    --out "research/results/raw/drift_${SESSION}_b2_256x16.json"

  local cache_hi="/tmp/torchinductor-${SESSION}-g3-highest"
  run env \
    TORCHINDUCTOR_AUTOGRAD_CACHE=0 \
    TORCHINDUCTOR_CACHE_DIR="$cache_hi" \
    "$PYTHON" research/benchmarks/run_matrix.py \
    --session "${SESSION}-g3-highest" \
    --prompt crossover \
    --conditions "256x16" \
    --treatments "a,c_kv_compiled,c_last" \
    --batch 1 \
    --dtype float32 \
    --matmul-precision highest \
    --recompile-limit 64 \
    --reps 3 \
    --timeout 240 \
    --resume \
    --out "research/results/raw/runs_${SESSION}_g3_highest.jsonl" \
    --correctness "research/results/raw/correctness_${SESSION}_g3_highest.jsonl"
}

g4() {
  stage_guard g4 || return 0
  local model="${SECOND_MODEL:-Qwen/Qwen3-1.7B}"
  local rev="${SECOND_REVISION:-}"
  local cache="/tmp/torchinductor-${SESSION}-g4-second-model"
  run env \
    TORCHINDUCTOR_AUTOGRAD_CACHE=0 \
    TORCHINDUCTOR_CACHE_DIR="$cache" \
    "$PYTHON" research/benchmarks/run_matrix.py \
    --session "${SESSION}-g4" \
    --model "$model" \
    --revision "$rev" \
    --prompt passkey \
    --conditions "64x16,256x16,512x16" \
    --treatments "a,b,c_kv_compiled,c_last" \
    --batch 1 \
    --dtype bfloat16 \
    --matmul-precision medium \
    --recompile-limit 64 \
    --reps 3 \
    --timeout 240 \
    --resume \
    --out "research/results/raw/runs_${SESSION}_g4.jsonl" \
    --correctness "research/results/raw/correctness_${SESSION}_g4.jsonl"
}

case "$STAGE" in
  g0) g0 ;;
  g1) g1 ;;
  g2) g2 ;;
  g3) g3 ;;
  g4) g4 ;;
  all)
    g0
    g1
    g2
    g3
    g4
    ;;
  *) echo "unknown stage: $STAGE" >&2; exit 2 ;;
esac

echo "DONE $STAGE at ${SECONDS}s"
