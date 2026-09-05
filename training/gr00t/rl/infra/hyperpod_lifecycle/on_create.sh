#!/bin/bash
# HyperPod EKS-orchestrated node lifecycle hook (on_create).
# For EKS orchestration, node join to the control plane is handled by the
# HyperPod access entry (HYPERPOD_LINUX) — this script only needs to succeed.
# Kept intentionally minimal; extend with node bootstrap
# (mounts, sysctls, telemetry) for production if needed.
set -euxo pipefail
echo "[on_create] gr00t-rl HyperPod-EKS node lifecycle start: $(date -u)"
# (no-op bootstrap — EKS access entry handles kubelet/node registration)
echo "[on_create] complete"
exit 0
