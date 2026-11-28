#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run on the Mac while a Colab zrok tunnel is active.
set -euo pipefail

ROOT="$(git rev-parse --show-toplevel)"
cd "$ROOT"
INTERVAL="${INTERVAL:-120}"
NOTICE="${NOTICE:-research/results/raw/connection_loss_notice_next.txt}"

while true; do
  if bash research/benchmarks/pull_results.sh; then
    date -u +%FT%TZ
    sleep "$INTERVAL"
  else
    {
      date -u +%FT%TZ
      echo "tunnel or VM unreachable"
    } > "$NOTICE"
    echo "CONNECTION_LOST $(date -u +%FT%TZ)"
    exit 1
  fi
done
