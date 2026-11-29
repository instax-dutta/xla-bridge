#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

SESSION="${1:?usage: run_next_session.sh SESSION [contract|pilot|rescue-sweep|crossover|parity|batch2|precision|batch4|all] [--dry-run]}"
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

contract() {
  stage_guard contract || return 0
  local mode cache
  for mode in medium highest; do
    cache="/tmp/torchinductor-${SESSION}-contract-${mode}"
    run env \
      TORCHINDUCTOR_AUTOGRAD_CACHE=0 \
      TORCHINDUCTOR_CACHE_DIR="$cache" \
      "$PYTHON" research/benchmarks/verify_numerical_contract.py \
      --mode "$mode" \
      --out "research/results/raw/numerical_contract_${SESSION}_${mode}.json"
  done
}

matrix() {
  local name="$1"
  local mode="$2"
  local dtype="$3"
  local batch="$4"
  local conditions="$5"
  local treatments="$6"
  local threshold="${7:-0.125}"
  local cache="/tmp/torchinductor-${SESSION}-${name}-${mode}"
  run env \
    TORCHINDUCTOR_AUTOGRAD_CACHE=0 \
    TORCHINDUCTOR_CACHE_DIR="$cache" \
    "$PYTHON" research/benchmarks/run_matrix.py \
    --session "${SESSION}-${name}" \
    --prompt crossover \
    --conditions "$conditions" \
    --treatments "$treatments" \
    --batch "$batch" \
    --dtype "$dtype" \
    --matmul-precision "$mode" \
    --rescue-threshold "$threshold" \
    --rescue-k 8 \
    --reps 3 \
    --timeout 240 \
    --resume \
    --out "research/results/raw/runs_${SESSION}_${name}.jsonl" \
    --correctness "research/results/raw/correctness_${SESSION}_${name}.jsonl"
}

pilot() {
  stage_guard pilot || return 0
  matrix pilot medium bfloat16 1 \
    "64x16,256x16" \
    "a,b,c,c_compiled,c_rescue"
}

rescue_sweep() {
  stage_guard rescue-sweep || return 0
  local threshold
  for threshold in 0.001 0.125 0.25; do
    matrix "rescue-${threshold}" medium bfloat16 1 \
      "256x16" \
      "c_rescue" \
      "$threshold"
  done
}

crossover() {
  stage_guard crossover || return 0
  matrix crossover medium bfloat16 1 \
    "64x16,64x64,256x16,256x64,256x128,512x16,512x64,1024x16,1024x64" \
    "b,c_compiled,c_last,c_rescue"
}

parity() {
  stage_guard parity || return 0
  matrix parity medium bfloat16 1 \
    "64x16,256x16,512x16,64x64,256x64,512x64" \
    "a,c_compiled,c_last,c_rescue"
}

batch2() {
  stage_guard batch2 || return 0
  matrix batch2 medium bfloat16 2 \
    "64x16,256x16,512x16" \
    "a,b,c_compiled,c_last,c_rescue"
}

precision() {
  stage_guard precision || return 0
  matrix precision-highest highest float32 1 \
    "256x16,512x16" \
    "a,b,c_compiled"
}

batch4() {
  stage_guard batch4 || return 0
  matrix batch4 medium bfloat16 4 \
    "64x16,256x16,512x16" \
    "a,b,c_compiled,c_last,c_rescue"
}

case "$STAGE" in
  contract) contract ;;
  pilot) pilot ;;
  rescue-sweep) rescue_sweep ;;
  crossover) crossover ;;
  parity) parity ;;
  batch2) batch2 ;;
  precision) precision ;;
  batch4) batch4 ;;
  all)
    contract
    pilot
    rescue_sweep
    crossover
    parity
    batch2
    precision
    batch4
    ;;
  *) echo "unknown stage: $STAGE" >&2; exit 2 ;;
esac

echo "DONE $STAGE at ${SECONDS}s"
