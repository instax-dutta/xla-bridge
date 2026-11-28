#!/usr/bin/env bash
# Pull research results from the Colab VM through the zrok tunnel.
# Run on the Mac while the tunnel is up. Safe to run repeatedly.
set -euo pipefail

DEST="${1:-research/results}"
REMOTE="${REMOTE:-/content/xla-bridge/research/results}"
SSH_PASS="${SSH_PASS:-colab}"

mkdir -p "$DEST"

SSH_OPTS=(
  -P 9191
  -o StrictHostKeyChecking=no
  -o UserKnownHostsFile=/dev/null
  -o PubkeyAuthentication=no
  -o PreferredAuthentications=password
  -o ConnectTimeout=10
)

if command -v sshpass >/dev/null 2>&1; then
  sshpass -p "$SSH_PASS" scp "${SSH_OPTS[@]}" -r "root@127.0.0.1:${REMOTE}/." "$DEST/"
else
  # sshpass absent: scp will prompt once per invocation.
  scp "${SSH_OPTS[@]}" -r "root@127.0.0.1:${REMOTE}/." "$DEST/"
fi

echo "pulled -> $DEST"
find "$DEST" -type f | sort | sed 's/^/  /'
