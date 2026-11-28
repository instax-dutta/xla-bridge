#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

SESSION="${1:?usage: run_crossover.sh SESSION [--dry-run]}"
DRY_RUN="${2:-}"
ROOT="$(git rev-parse --show-toplevel)"
cd "$ROOT"
PYTHON="${PYTHON:-python}"

run() {
  if [[ "$DRY_RUN" == "--dry-run" ]]; then
    printf '%q ' "$@"
    printf '\n'
  else
    "$@"
  fi
}

contract() {
  local mode="$1"
  local cache="/tmp/torchinductor-${SESSION}-${mode}"
  run env \
    TORCHINDUCTOR_AUTOGRAD_CACHE=0 \
    TORCHINDUCTOR_CACHE_DIR="$cache" \
    "$PYTHON" research/benchmarks/verify_numerical_contract.py \
    --mode "$mode" \
    --out "research/results/raw/numerical_contract_${SESSION}_${mode}.json"
}

matrix() {
  local name="$1"
  local mode="$2"
  local dtype="$3"
  local batch="$4"
  local conditions="$5"
  local treatments="$6"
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
    --rescue-threshold 0.125 \
    --rescue-k 8 \
    --reps 3 \
    --timeout 240 \
    --resume \
    --out "research/results/raw/runs_crossover_${name}.jsonl" \
    --correctness "research/results/raw/correctness_crossover_${name}.jsonl"
}

contract medium
contract highest

matrix core medium bfloat16 1 \
  "64x16,64x64,64x128,256x16,256x64,256x128,512x16,512x64,512x128,1024x16,1024x64,1024x128" \
  "a,b,c,c_compiled,c_rescue"

matrix batch2 medium bfloat16 2 \
  "64x16,64x64,256x16,256x64,512x16,512x64" \
  "a,b,c_compiled,c_rescue"

matrix batch4 medium bfloat16 4 \
  "64x16,64x64,256x16,256x64,512x16,512x64" \
  "a,b,c_compiled,c_rescue"

matrix precision-medium medium bfloat16 1 \
  "256x16,256x32,512x16,512x32" \
  "a,b,c_compiled"

matrix precision-highest highest float32 1 \
  "256x16,256x32,512x16,512x32" \
  "a,b,c_compiled"
