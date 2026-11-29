#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

ROOT="$(git rev-parse --show-toplevel)"
cd "$ROOT"

mode="${1:-staged}"
staged=()
if [[ "$mode" == "--tracked" ]]; then
  while IFS= read -r path; do staged+=("$path"); done < <(git ls-files)
elif [[ "$mode" == "--filenames-only" ]]; then
  while IFS= read -r path; do staged+=("$path"); done < <(git diff --cached --name-only)
else
  mode="staged"
  while IFS= read -r path; do staged+=("$path"); done < <(git diff --cached --name-only)
fi
if ((${#staged[@]} == 0)); then
  echo "no $mode files to scan"
  exit 0
fi

forbidden_re='(^|/)(\.env($|\.)|.*\.(pem|key|p12|pfx|keystore|jks)|id_(rsa|dsa|ecdsa|ed25519)|credentials(\.json)?|service\.account.*\.json|.*\.ipynb|share_token\.txt|ssh_tunnel_status\..*|zrok\.log|sshd\.log)$'
for path in "${staged[@]}"; do
  if [[ "$path" =~ $forbidden_re ]]; then
    echo "secret-bearing filename blocked: $path" >&2
    exit 1
  fi
done

if [[ "$mode" != "staged" ]]; then
  echo "$mode secret filename check passed"
  exit 0
fi

if ! command -v gitleaks >/dev/null 2>&1; then
  echo "gitleaks is required: https://github.com/gitleaks/gitleaks" >&2
  exit 1
fi

gitleaks git --staged --redact --verbose
echo "staged secret scan passed"
