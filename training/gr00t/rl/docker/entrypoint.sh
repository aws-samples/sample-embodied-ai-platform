#!/usr/bin/env bash
# Direct SageMaker Training entrypoint. EKS supplies its own RayCluster command.
set -euo pipefail
ulimit -n 65536
exec /isaac-sim/python.sh /workspace/sagemaker_runtime.py
