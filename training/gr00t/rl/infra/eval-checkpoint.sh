#!/usr/bin/env bash
# Dry-run by default. --execute provisions paid compute and owns its teardown.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec python3 "${SCRIPT_DIR}/eval_checkpoint.py" "$@"
