#!/usr/bin/env bash
# Optional recovery monitor for an existing training RayCluster.
# Keep the training fleet's independent teardown deadline armed.
set -euo pipefail
exec python3 "$(dirname "${BASH_SOURCE[0]}")/auto_recover.py" "$@"
