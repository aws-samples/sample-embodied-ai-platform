#!/usr/bin/env bash
#
# deploy-hyperpod-eks.sh — bring-up runbook-as-script for the SageMaker HyperPod
# (EKS-orchestrated) GR00T RL heterogeneous-training backend.
#
# The mandatory HyperPod dependencies Helm chart install lives HERE, deliberately
# NOT wired through CDK (the chart is auto-installed only by the CloudFormation/
# console path, not the CDK/API path). See the stack docstring in
# hyperpod_eks_stack.py. This script runs the correct, idempotent, FAIL-FAST
# sequence for a HyperPod-on-EKS bring-up.
#
# NOTE: this is an INITIAL-BRING-UP script. Do NOT re-run it against a cluster that
# already exists: its phase-1 pass deploys with create_hyperpod_cluster=false, which
# OMITS the CfnCluster from the template and would make CloudFormation DELETE the
# live HyperPod cluster (and every instance group with it). To switch an existing
# cluster between train and eval, run a single-phase
# `cdk deploy ... --context create_hyperpod_cluster=true --context mode=<train|eval>`
# instead, and diff the synthesized AWS::SageMaker::Cluster first to confirm no
# instance group changes.
#
# ─────────────────────────────────────────────────────────────────────────────
#  SAFETY MODEL — READ THIS FIRST
# ─────────────────────────────────────────────────────────────────────────────
# By DEFAULT this script runs in DRY-RUN mode: it performs ONLY read-only
# preflight checks and PRINTS every mutating command it *would* run, prefixed
# with "DRY-RUN >>". Nothing is created, deployed, or installed.
#
# To actually deploy, you must pass --execute AND you will still be asked to
# confirm. Every AWS/CDK/Helm/kubectl-mutating line is routed through the run()
# guard, so it is impossible to mutate anything without --execute.
#
#   Dry-run (default, safe):   ./deploy-hyperpod-eks.sh
#   Real deploy:               ./deploy-hyperpod-eks.sh --execute
#   Syntax check only:         bash -n ./deploy-hyperpod-eks.sh
#
# PREREQUISITES THAT ARE NOT AUTOMATED (see ../runbooks/hyperpod-eks.md):
#   - HyperPod "for cluster usage" quotas must cover the selected instance types
#     and counts. These are separate from EC2 quotas and are checked before deploy.
#   - A Flexible Training Plan for the p5 learner should be created out-of-band
#     (aws sagemaker create-training-plan) and its ARN exported as
#     TRAINING_PLAN_ARN. Optional — omit and the learner falls back to on-demand
#     (which then also needs the p5 "for cluster usage" quota > 0).
#   - CDK installs a matched KubeRay operator/CRD package. Existing unowned CRDs
#     require the explicit migration procedure before this runbook is used.
#
# Ordering rationale (what this script ACTUALLY does — steps 3-7 below):
#   1. Read-only preflight checks.
#   2. Fetch the PINNED HyperPod dependencies Helm chart and resolve its dependencies.
#   2b. Stage the MANDATORY on_create.sh LifeCycleConfig script to
#      s3://<S3_DATA_BUCKET>/hyperpod/lifecycle/. The CfnCluster hard-codes that URI and
#      LifeCycleConfig is required per instance group, so a missing object fails node
#      bootstrap ~30 min into the deploy. Nothing else creates it.
#   3. CDK phase 1: deploy EKS + FSx + add-ons + KubeRay + RayCluster with
#      create_hyperpod_cluster=false. The SageMaker CfnCluster is deliberately ABSENT.
#   4. Configure kubectl and install the mandatory HyperPod dependencies chart into
#      kube-system. SageMaker requires these to exist BEFORE cluster creation.
#   5. Confirm no separate eks-path NVIDIA device-plugin release is installed (the
#      DLAMI + HyperPod chart own the driver and plugins here).
#   6. Report the KubeRay version managed by CDK with its matched CRDs.
#   7. CDK phase 2: deploy with create_hyperpod_cluster=true, adding the SageMaker
#      CfnCluster only now that the mandatory Helm dependencies are present.
#   8. Read-only post-deploy verification.
#
# ─────────────────────────────────────────────────────────────────────────────

set -euo pipefail

# =============================================================================
#  Configuration (override via env vars before invoking)
# =============================================================================
REGION="${AWS_REGION:-}"   # REQUIRED — no baked default (fail-closed in preflight 1a)
ACCOUNT_ID="${CDK_DEFAULT_ACCOUNT:-}"   # REQUIRED — verified caller account

STACK_NAME="GR00TRLHyperPodEKSStack"
EKS_CLUSTER_NAME="gr00t-rl-hyperpod-eks"          # from hyperpod_eks_stack.py region 2
HYPERPOD_CLUSTER_NAME="gr00t-rl-hyperpod"         # from hyperpod_eks_stack.py region HP
ADMIN_ROLE_ARN="arn:aws:iam::${ACCOUNT_ID}:role/gr00t-rl-hyperpod-eks-admin-${REGION}"

# Required CDK context (MUST be provided by the operator — no safe defaults):
# The three compute pins FSX_SUBNET_ID/KUBERNETES_VERSION/HYPERPOD_AMI_ID below
# are required as well.
VPC_ID="${VPC_ID:-}"
S3_DATA_BUCKET="${S3_DATA_BUCKET:-}"
IMAGE_URI="${IMAGE_URI:-}"
# Optional: Flexible Training Plan ARN for the p5 learner (reserved capacity).
TRAINING_PLAN_ARN="${TRAINING_PLAN_ARN:-}"
LEARNER_LIFECYCLE="${LEARNER_LIFECYCLE:-always-on}"
CONTROL_NODE_AMI_RELEASE="${CONTROL_NODE_AMI_RELEASE:-}"
case "$LEARNER_LIFECYCLE" in
  always-on) ;;
  on-demand)
    [[ -n "$CONTROL_NODE_AMI_RELEASE" ]] || { echo "[FATAL] On-demand learning requires CONTROL_NODE_AMI_RELEASE." >&2; exit 2; }
    [[ -z "$TRAINING_PLAN_ARN" ]] || { echo "[FATAL] On-demand learning does not use a training plan." >&2; exit 2; }
    [[ "${MODE:-train}" == "train" ]] || { echo "[FATAL] On-demand learning requires MODE=train." >&2; exit 2; }
    ;;
  *) echo "[FATAL] LEARNER_LIFECYCLE must be always-on or on-demand." >&2; exit 2 ;;
esac

RESOURCE_PROFILE="${RESOURCE_PROFILE:-full}"
TRAIN_RUN_ID="${TRAIN_RUN_ID:-}"
MAX_EPOCHS="${MAX_EPOCHS:-}"
case "$RESOURCE_PROFILE" in
  full)
    LEARNER_GPUS=8
    LEARNER_INSTANCE_TYPE="${LEARNER_INSTANCE_TYPE:-ml.p5.48xlarge}"
    NUM_ROLLOUT_WORKERS="${NUM_ROLLOUT_WORKERS:-8}"
    ;;
  small-node)
    LEARNER_GPUS=4
    LEARNER_INSTANCE_TYPE="${LEARNER_INSTANCE_TYPE:-ml.g6e.12xlarge}"
    NUM_ROLLOUT_WORKERS="${NUM_ROLLOUT_WORKERS:-2}"
    ENVS_PER_WORKER="${ENVS_PER_WORKER:-2}"
    MAX_EPOCHS="${MAX_EPOCHS:-1}"
    ;;
  *) echo "[FATAL] RESOURCE_PROFILE must be full or small-node." >&2; exit 2 ;;
esac

# Deploy mode: "train" (default) or "eval". In eval mode there is NO p5 learner —
# the stack repurposes the head instance group as a single g6e "eval-learner"
# (hyperpod_eks_stack.py: is_eval branch), so eval is a cheap g6e-only deploy that
# needs NUM_ROLLOUT_WORKERS + 1 g6e (eval-learner + rollout) and zero p5.
MODE="${MODE:-train}"
[[ "$MODE" == "eval" ]] && LEARNER_GPUS=1
# Eval-only context (ignored in train mode). Provide MODEL_PATH (a /mnt/fsx model
# dir) OR EVAL_CKPT (a .pt actor checkpoint). EVAL_TOTAL_ENVS optionally shrinks the
# eval for a quick smoke (omit => yaml default 64).
MODEL_PATH="${MODEL_PATH:-}"
EVAL_CKPT="${EVAL_CKPT:-}"
EVAL_TOTAL_ENVS="${EVAL_TOTAL_ENVS:-}"
# Optional in-TB eval cadence for TRAIN mode (additive + default-off). Empty => no
# --context val_check_interval => entrypoint keeps it -1 (off) => byte-identical to
# today. When set to N, PPO runs an in-TensorBoard eval every N steps; SAVE_INTERVAL
# must be divisible by it.
VAL_CHECK_INTERVAL="${VAL_CHECK_INTERVAL:-}"
# Optional envs-per-rollout-worker (train). Unset => entrypoint default 32/worker,
# which CUDA-OOMs the 46 GiB g6e L40S at the Eagle-VLM lm_head on the first
# predict_action_batch (root cause of a real OOM). LOWER it (e.g. 8) to shrink the
# co-located rollout footprint: total_num_envs = NUM_ROLLOUT_WORKERS * ENVS_PER_WORKER.
ENVS_PER_WORKER="${ENVS_PER_WORKER:-}"
# Optional cross-AZ rollout placement (capacity resilience). Unset => the rollout
# instance group inherits the cluster-level FSx subnet. Set comma-separated private
# subnet IDs to place ONLY the rollout fleet in another AZ when the FSx AZ is
# g6e-capacity-dry; the learner + FSx remain in the FSx AZ and rollout reads FSx cross-AZ.
ROLLOUT_SUBNET_IDS="${ROLLOUT_SUBNET_IDS:-}"
# Required structural pins. Reuse them on every deploy, including both passes of
# initial bring-up. The FSx/learner subnet must match a training plan's reserved AZ;
# ROLLOUT_SUBNET_IDS can override only rollout placement.
FSX_SUBNET_ID="${FSX_SUBNET_ID:-}"
# Selects the control plane AND its kubectl Lambda layer. For an existing cluster,
# preserve its deployed minor; handle upgrades as a separate operation.
KUBERNETES_VERSION="${KUBERNETES_VERSION:-}"
# Use a regional HyperPod AMI verified with that minor and the Isaac Sim image.
# Presence of an AMI ID alone does not verify the driver or kubelet inside it.
HYPERPOD_AMI_ID="${HYPERPOD_AMI_ID:-}"
if [[ "$MODE" != "train" && "$MODE" != "eval" ]]; then
  echo "[FATAL] MODE=$MODE invalid — must be 'train' or 'eval'." >&2; exit 2
fi

# FAIL-FAST: in train mode ENVS_PER_WORKER must be an explicit small positive int.
# Unset => the entrypoint default 32/worker, which CUDA-OOMs the 46 GiB g6e L40S at
# the Eagle-VLM lm_head on the first predict_action_batch (root cause of a real OOM) —
# so refuse to launch a train run that would silently OOM. >16 is rejected for the
# same reason (validated safe at 8; 16 is the upper caution bound).
if [[ "$MODE" == "train" ]]; then
  if ! [[ "$ENVS_PER_WORKER" =~ ^[0-9]+$ ]] || [[ "$ENVS_PER_WORKER" -lt 1 ]]; then
    echo "[FATAL] train mode requires ENVS_PER_WORKER set to a positive integer (e.g. 8)." >&2
    echo "        Unset => entrypoint default 32/worker => known CUDA OOM on the g6e L40S." >&2
    exit 2
  fi
  if [[ "$ENVS_PER_WORKER" -gt 16 ]]; then
    echo "[FATAL] ENVS_PER_WORKER=$ENVS_PER_WORKER exceeds the L40S-safe ceiling (16); 32 OOMs. Use 8." >&2
    exit 2
  fi
fi

# Hardware and HyperPod quota checks below use the selected instance types.

# HyperPod Helm chart source (aws/sagemaker-hyperpod-cli).
HYPERPOD_CLI_REPO="https://github.com/aws/sagemaker-hyperpod-cli.git"
# PIN the dependencies chart. Previously this cloned the repo's MOVING default branch, so
# two deploys weeks apart installed different charts. This commit is the one this backend
# was actually validated against; it is NEWER than tag v3.10.0 and their charts differ in
# 13 files (incl. health-monitoring + deep-health-check templates), so the tag is NOT a
# drop-in substitute. Override HYPERPOD_CLI_COMMIT to move deliberately, then re-smoke-test.
HYPERPOD_CLI_COMMIT="${HYPERPOD_CLI_COMMIT:-2fef76865f50df9a522c73bd918cb1207eb7ccec}"
HYPERPOD_CHART_SUBPATH="helm_chart/HyperPodHelmChart"
HYPERPOD_HELM_RELEASE="hyperpod-dependencies"
HYPERPOD_HELM_NAMESPACE="kube-system"

# KubeRay >= 1.2.0 required for HyperPod node-recovery pod replacement.
KUBERAY_VERSION="${KUBERAY_VERSION:-}"
KUBERAY_NAMESPACE="kuberay-system"

# Where to clone the HyperPod CLI (temp).
WORKDIR="${WORKDIR:-$(mktemp -d -t hyperpod-deploy-XXXXXX)}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# =============================================================================
#  Flags + run() guard
# =============================================================================
EXECUTE=0
for arg in "$@"; do
  case "$arg" in
    --execute) EXECUTE=1 ;;
    -h|--help)
      grep -E '^# ' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *) echo "Unknown argument: $arg (use --execute or --help)"; exit 2 ;;
  esac
done

# Color-ish echo markers (plain text so logs stay grep-able).
say()  { echo ""; echo "==> $*"; }
ok()   { echo "    [OK]   $*"; }
warn() { echo "    [WARN] $*"; }
die()  { echo ""; echo "    [FATAL] $*" >&2; exit 1; }

# run(): the single choke point for every mutating command.
#   - Dry-run (default): prints the command, does NOT execute.
#   - --execute: executes it.
run() {
  if [[ "$EXECUTE" -eq 1 ]]; then
    echo "    RUN >> $*"
    "$@"
  else
    echo "    DRY-RUN >> $*"
  fi
}

# =============================================================================
#  Banner
# =============================================================================
echo "============================================================================"
echo " HyperPod-on-EKS deploy runbook — GR00T RL heterogeneous training"
echo " Stack: ${STACK_NAME}   EKS: ${EKS_CLUSTER_NAME}   HyperPod: ${HYPERPOD_CLUSTER_NAME}"
echo " Region: ${REGION}   Account: ${ACCOUNT_ID}   MODE: ${MODE}"
echo " Profile: ${RESOURCE_PROFILE}   learner: ${LEARNER_INSTANCE_TYPE} (${LEARNER_GPUS} GPUs)"
if [[ "$MODE" == "eval" ]]; then
  echo " Topology: g6e-only — 1x eval-learner + ${NUM_ROLLOUT_WORKERS}x rollout (NO p5)"
  echo " Model:    ${MODEL_PATH:-${EVAL_CKPT:-<entrypoint default RL model>}}"
fi
if [[ "$EXECUTE" -eq 1 ]]; then
  echo " MODE: *** EXECUTE — THIS DEPLOYS REAL AWS RESOURCES AND COSTS MONEY ***"
else
  echo " MODE: DRY-RUN (read-only preflight; mutating commands are printed only)"
  echo "       Pass --execute to actually deploy."
fi
echo "============================================================================"

if [[ "$EXECUTE" -eq 1 ]]; then
  read -r -p "Type 'deploy-hyperpod' to confirm a REAL deploy: " _confirm
  [[ "$_confirm" == "deploy-hyperpod" ]] || die "Confirmation mismatch — aborting."
fi

# =============================================================================
#  STEP 1 — Preflight checks (READ-ONLY; run in both dry-run and execute)
# =============================================================================
say "STEP 1 — Preflight checks (read-only)"

# 1a. AWS_REGION must be set explicitly. This script is region-AGNOSTIC, but the
#     region must be chosen deliberately: the AWS CLI/CDK silently default to
#     us-east-1, and a CDK VPC lookup against the wrong region fails with the
#     misleading 'Could not find any VPCs'. Everything below derives from $REGION.
[[ -n "$REGION" ]] || die "AWS_REGION is not set. Export AWS_REGION=<region> (all resources must live in ONE region)."
ok "Region is ${REGION}"

# 1b. The 4 CDK_/AWS_ env vars must be exported AND agree with each other.
for v in CDK_DEFAULT_REGION AWS_REGION AWS_DEFAULT_REGION CDK_DEFAULT_ACCOUNT; do
  if [[ -z "${!v:-}" ]]; then
    die "Env var $v is not exported. Required (the us-east-1-default gotcha):
       export CDK_DEFAULT_REGION=${REGION} AWS_REGION=${REGION} \\
              AWS_DEFAULT_REGION=${REGION} CDK_DEFAULT_ACCOUNT=<your-account-id>"
  fi
done
[[ "${CDK_DEFAULT_REGION}" == "${REGION}" ]] || die "CDK_DEFAULT_REGION (${CDK_DEFAULT_REGION}) must equal AWS_REGION (${REGION})."
[[ "${AWS_DEFAULT_REGION}" == "${REGION}" ]] || die "AWS_DEFAULT_REGION (${AWS_DEFAULT_REGION}) must equal AWS_REGION (${REGION})."
[[ "$ACCOUNT_ID" =~ ^[0-9]{12}$ ]] || die "CDK_DEFAULT_ACCOUNT must be your 12-digit account id (got '${ACCOUNT_ID}'). No default is baked in."
ok "CDK_/AWS_ region+account env vars are exported and consistent (${REGION})"

# 1c. Required CDK context values present.
[[ -n "$VPC_ID" ]]        || die "VPC_ID is empty. Export VPC_ID=<vpc-id> (a ${REGION} VPC whose private subnets have NAT egress)."
[[ -n "$S3_DATA_BUCKET" ]] || die "S3_DATA_BUCKET is empty. Export S3_DATA_BUCKET=<bucket> (same region as FSx)."
[[ -n "$IMAGE_URI" ]]     || die "IMAGE_URI is empty. Export IMAGE_URI=<account>.dkr.ecr.${REGION}.amazonaws.com/<repo>:<tag>."
[[ -n "${FSX_SUBNET_ID//[[:space:]]/}" ]] \
  || die "FSX_SUBNET_ID is empty. Pin a private subnet in the VPC; match the training plan's AZ when using reserved capacity."
[[ -n "${KUBERNETES_VERSION//[[:space:]]/}" ]] \
  || die "KUBERNETES_VERSION is empty. Set the intended minor explicitly and reuse it on subsequent deploys."
case "$KUBERNETES_VERSION" in
  1.31|1.32|1.33|1.34|1.35) ;;
  *) die "KUBERNETES_VERSION=$KUBERNETES_VERSION is unsupported. Choose 1.31, 1.32, 1.33, 1.34, or 1.35." ;;
esac
[[ -n "${HYPERPOD_AMI_ID//[[:space:]]/}" ]] \
  || die "HYPERPOD_AMI_ID is empty. Pin a regional HyperPod AMI verified with the Kubernetes minor and Isaac Sim image."
ok "Required CDK context present, including FSX_SUBNET_ID / KUBERNETES_VERSION / HYPERPOD_AMI_ID"
if [[ -z "$TRAINING_PLAN_ARN" ]]; then
  ok "No training plan selected; compute uses on-demand capacity."
else
  ok "TRAINING_PLAN_ARN set — learner uses the Flexible Training Plan."
fi

# 1d. Required CLIs present.
for bin in aws cdk kubectl helm git jq python3; do
  command -v "$bin" >/dev/null 2>&1 || die "Required CLI '$bin' not found on PATH."
done
ok "Required CLIs present (aws, cdk, kubectl, helm, git, jq, python3)"
KUBERAY_VERSION="$(python3 "${SCRIPT_DIR}/platform_config.py" kuberay)"
if [[ "$EXECUTE" -eq 1 ]]; then
  python3 "${SCRIPT_DIR}/runbook_preflight.py" --hyperpod
else
  # The CDK CLI/library compatibility check is local, so the preview runs it too.
  python3 "${SCRIPT_DIR}/runbook_preflight.py"
  echo "    DRY-RUN >> python3 ${SCRIPT_DIR}/runbook_preflight.py --hyperpod"
fi

# 1e. Caller identity matches the target account.
CALLER_ACCT="$(aws sts get-caller-identity --query Account --output text 2>/dev/null || true)"
[[ -n "$CALLER_ACCT" ]] || die "aws sts get-caller-identity failed — no valid credentials."
[[ "$CALLER_ACCT" == "$ACCOUNT_ID" ]] || die "Caller account $CALLER_ACCT != expected $ACCOUNT_ID."
ok "AWS caller identity = $ACCOUNT_ID"

# 1f. Read actual learner hardware and the quotas for the selected topology.
TRAINING_PREFLIGHT_ARGS=(
  --region "$REGION" --mode "$MODE" --profile "$RESOURCE_PROFILE"
  --learner "$LEARNER_INSTANCE_TYPE" --workers "$NUM_ROLLOUT_WORKERS"
  --training-plan "$TRAINING_PLAN_ARN" --run-id "$TRAIN_RUN_ID"
)
[[ -n "$MAX_EPOCHS" ]] && TRAINING_PREFLIGHT_ARGS+=( --max-epochs "$MAX_EPOCHS" )
python3 "${SCRIPT_DIR}/hyperpod_training_preflight.py" "${TRAINING_PREFLIGHT_ARGS[@]}"

# 1g. Initial bring-up requires confirmed HyperPod absence. An existing EKS
#     foundation must be ACTIVE; only an explicit not-found permits creation.
say "STEP 1g — HyperPod absence and EKS status preflight"
if [[ "$EXECUTE" -eq 1 ]]; then
  _hp_status="$(python3 "${SCRIPT_DIR}/hyperpod_readiness.py" --region "$REGION" \
    --cluster-name "$HYPERPOD_CLUSTER_NAME" --workers "$NUM_ROLLOUT_WORKERS" --hyperpod-state)"
  [[ "$_hp_status" == "ABSENT" ]] || die "HyperPod cluster already exists ($_hp_status). This two-pass runbook is for initial bring-up only."
  # Only ResourceNotFoundException means absent; permissions/network errors fail closed.
  STATUS="$(python3 "${SCRIPT_DIR}/hyperpod_readiness.py" --region "$REGION" \
    --eks-name "$EKS_CLUSTER_NAME" --workers "$NUM_ROLLOUT_WORKERS" --eks-state)"
  case "$STATUS" in
    ABSENT) ok "EKS cluster not created yet." ;;
    ACTIVE)
      python3 "${SCRIPT_DIR}/eks_preflight.py" --region "$REGION" --account "$ACCOUNT_ID" \
        --cluster "$EKS_CLUSTER_NAME" --stack "$STACK_NAME" --kubernetes-version "$KUBERNETES_VERSION" \
        --bucket "$S3_DATA_BUCKET" --fsx-subnet "$FSX_SUBNET_ID" --fsx-capacity "${FSX_CAPACITY_GIB:-1200}"
      ok "Existing EKS foundation pins and CRD ownership verified." ;;
    *) die "EKS cluster status=$STATUS; require ACTIVE or confirmed absence." ;;
  esac
else
  echo "    DRY-RUN >> verify EKS status; only explicit not-found permits initial creation"
fi

echo ""
ok "Preflight complete."

# =============================================================================
#  STEP 2 — Clone the HyperPod Helm chart (aws/sagemaker-hyperpod-cli)
# =============================================================================
# We clone up-front so a network/repo failure surfaces before cdk deploy spends
# ~25 min. The install itself happens in STEP 4 (after kubeconfig).
say "STEP 2 — Fetch the mandatory HyperPod Helm chart"
echo "    Chart: aws/sagemaker-hyperpod-cli -> ${HYPERPOD_CHART_SUBPATH}"
echo "    This chart is REQUIRED. It is auto-installed ONLY via the CloudFormation/"
echo "    console path; on the API/CDK path (ours) you MUST install it yourself, or"
echo "    HyperPod node registration has no device/EFA plugins + health agent."
# Fetch the PINNED commit (git clone --branch cannot take an arbitrary SHA), then resolve
# chart dependencies. NOTE: no `|| true` — a dependency-resolution failure must abort, not
# silently install an incomplete chart.
run git clone --filter=blob:none --no-checkout "$HYPERPOD_CLI_REPO" "${WORKDIR}/sagemaker-hyperpod-cli"
run git -C "${WORKDIR}/sagemaker-hyperpod-cli" fetch --depth 1 origin "$HYPERPOD_CLI_COMMIT"
run git -C "${WORKDIR}/sagemaker-hyperpod-cli" checkout --detach "$HYPERPOD_CLI_COMMIT"
run helm dependency update "${WORKDIR}/sagemaker-hyperpod-cli/${HYPERPOD_CHART_SUBPATH}"

# =============================================================================
#  STEP 2b — Stage the MANDATORY LifeCycleConfig script to S3
# =============================================================================
# hyperpod_eks_stack.py hard-codes the cluster's LifeCycleConfig as
#   source_s3_uri = s3://${S3_DATA_BUCKET}/hyperpod/lifecycle,  on_create = on_create.sh
# and LifeCycleConfig is MANDATORY on every instance group for EKS-orchestrated
# clusters. If that object is missing, node bootstrap fails fetching it and the
# instance groups never come up — after phase 2 has already spent ~30 min.
# Nothing else in this workflow creates it, so stage it here, BEFORE any cdk deploy.
say "STEP 2b — Stage the mandatory on_create.sh LifeCycleConfig script to S3"
LIFECYCLE_SCRIPT="${SCRIPT_DIR}/hyperpod_lifecycle/on_create.sh"
[[ -f "$LIFECYCLE_SCRIPT" ]] \
  || die "missing lifecycle script: ${LIFECYCLE_SCRIPT}. The HyperPod CfnCluster references s3://${S3_DATA_BUCKET}/hyperpod/lifecycle/on_create.sh and LifeCycleConfig is mandatory per instance group — without it, node bootstrap fails."
echo "    ${LIFECYCLE_SCRIPT}"
echo "    -> s3://${S3_DATA_BUCKET}/hyperpod/lifecycle/on_create.sh"
run aws s3 cp "$LIFECYCLE_SCRIPT" \
  "s3://${S3_DATA_BUCKET}/hyperpod/lifecycle/on_create.sh" --region "$REGION"

# =============================================================================
#  STEP 3 — cdk deploy PHASE 1 (EKS + FSx + KubeRay + RayCluster; NO CfnCluster)
# =============================================================================
# TWO-PHASE ORDERING (a real deploy): SageMaker validates that the HyperPod
# dependencies Helm chart is already installed in the EKS cluster BEFORE it will
# create the HyperPod CfnCluster (else CREATE fails "missing required dependencies
# ... install-packages-using-helm-chart" / NotStabilized). So we deploy the EKS
# control plane FIRST *without* the cluster (create_hyperpod_cluster=false), install
# the deps chart in STEP 4, then add the cluster in STEP 7 (phase 2).
say "STEP 3 — cdk deploy PHASE 1: ${STACK_NAME} (create_hyperpod_cluster=false)"
echo "    Creates: EKS control plane, FSx for Lustre + DRA, FSx CSI addon,"
echo "    Matched KubeRay operator/CRDs (${KUBERAY_VERSION}), training namespace,"
echo "    StorageClass/PV/PVC, entrypoint ConfigMap, and the RayCluster CR."
echo "    The SageMaker HyperPod CfnCluster is DEFERRED to phase 2 (STEP 7). ~25-30 min."

CDK_CONTEXT_ARGS=(
  --context "compute_backend=hyperpod-eks"
  --context "vpc_id=${VPC_ID}"
  --context "s3_data_bucket=${S3_DATA_BUCKET}"
  --context "image_uri=${IMAGE_URI}"
  --context "fsx_subnet_id=${FSX_SUBNET_ID}"
  --context "kubernetes_version=${KUBERNETES_VERSION}"
  --context "kuberay_version=${KUBERAY_VERSION}"
  --context "fsx_capacity_gib=${FSX_CAPACITY_GIB:-1200}"
  --context "hyperpod_ami_id=${HYPERPOD_AMI_ID}"
  --context "num_rollout_workers=${NUM_ROLLOUT_WORKERS}"
  --context "resource_profile=${RESOURCE_PROFILE}"
  --context "learner_instance_type=${LEARNER_INSTANCE_TYPE}"
  --context "mode=${MODE}"
)
if [[ "$LEARNER_LIFECYCLE" == "on-demand" ]]; then
  CDK_CONTEXT_ARGS+=( --context "learner_lifecycle=on-demand" )
  CDK_CONTEXT_ARGS+=( --context "control_node_ami_release=${CONTROL_NODE_AMI_RELEASE}" )
fi
if [[ -n "$ROLLOUT_SUBNET_IDS" ]]; then
  CDK_CONTEXT_ARGS+=( --context "rollout_subnet_ids=${ROLLOUT_SUBNET_IDS}" )
fi
if [[ "$MODE" == "eval" ]]; then
  # This placement assigns one GPU rank per node. Preserve its single-GPU profile.
  CDK_CONTEXT_ARGS+=( --context "rollout_instance_type=ml.g6e.8xlarge" )
  CDK_CONTEXT_ARGS+=( --context "eval_success_stage=${EVAL_SUCCESS_STAGE:-4}" )
  [[ -n "${EVAL_START_GATE_TIMEOUT:-}" ]] && CDK_CONTEXT_ARGS+=( --context "eval_start_gate_timeout=${EVAL_START_GATE_TIMEOUT}" )
  [[ -n "${EVAL_RUN_ID:-}" ]] && CDK_CONTEXT_ARGS+=( --context "eval_run_id=${EVAL_RUN_ID}" )
  [[ -n "${EVAL_ACTOR_GBS:-}" ]] && CDK_CONTEXT_ARGS+=( --context "eval_actor_gbs=${EVAL_ACTOR_GBS}" )
  # Eval: no p5 learner; head runs on a g6e eval-learner. Pass the model selector.
  CDK_CONTEXT_ARGS+=( --context "model_path=${MODEL_PATH}" )
  CDK_CONTEXT_ARGS+=( --context "eval_ckpt=${EVAL_CKPT}" )
  [[ -n "$EVAL_TOTAL_ENVS" ]]  && CDK_CONTEXT_ARGS+=( --context "eval_total_envs=${EVAL_TOTAL_ENVS}" )
else
  # Train: optionally point PPO at the SFT base per the the pinned training-config
  # decision (e.g. MODEL_PATH=/mnt/fsx/models/GR00T-N1.5-3B_Assemble_Trocar). Unset
  # MODEL_PATH => no context arg => the entrypoint falls back to its RL-checkpoint
  # default and the head env is byte-identical to today (additive + reversible).
  [[ -n "$MODEL_PATH" ]]         && CDK_CONTEXT_ARGS+=( --context "model_path=${MODEL_PATH}" )
  [[ -n "$TRAIN_RUN_ID" ]]       && CDK_CONTEXT_ARGS+=( --context "train_run_id=${TRAIN_RUN_ID}" )
  [[ -n "$MAX_EPOCHS" ]]         && CDK_CONTEXT_ARGS+=( --context "max_epochs=${MAX_EPOCHS}" )
  [[ -n "$VAL_CHECK_INTERVAL" ]] && CDK_CONTEXT_ARGS+=( --context "val_check_interval=${VAL_CHECK_INTERVAL}" )
  [[ -n "$ENVS_PER_WORKER" ]]    && CDK_CONTEXT_ARGS+=( --context "envs_per_worker=${ENVS_PER_WORKER}" )
  [[ -n "$TRAINING_PLAN_ARN" ]]  && CDK_CONTEXT_ARGS+=( --context "training_plan_arn=${TRAINING_PLAN_ARN}" )
fi

# NOTE: run from the infra dir so cdk finds cdk.json / app.py.
( cd "$SCRIPT_DIR" && run cdk deploy "$STACK_NAME" "${CDK_CONTEXT_ARGS[@]}" --context create_hyperpod_cluster=false --require-approval never )

# =============================================================================
#  STEP 4 — Configure kubectl + install the HyperPod Helm chart
# =============================================================================
say "STEP 4 — kubectl context + HyperPod Helm install (into ${HYPERPOD_HELM_NAMESPACE})"
run aws eks update-kubeconfig --name "$EKS_CLUSTER_NAME" --region "$REGION" --role-arn "$ADMIN_ROLE_ARN"

echo "    Installing HyperPod dependencies chart (idempotent: helm upgrade --install)."
echo "    Creates the immutable 'aws-hyperpod' namespace and installs device/EFA"
echo "    plugins, Kubeflow training operator, health-monitoring agent, deep-health-"
echo "    check RBAC, and the job-auto-restart controller. ADDITIVE to KubeRay."
# --set global.region: WITHOUT it the chart's global.region defaults to "" and the
# aws-efa-k8s-device-plugin subchart falls back to the us-west-2 EKS ECR
# (602401143452.dkr.ecr.us-west-2...) -> ImagePullBackOff ("no basic auth credentials")
# in any non-us-west-2 region, so g6e/p5 nodes join EKS but never become Schedulable.
# Passing the deploy region points the device-plugin images at the correct regional ECR.
# (learned from a real deploy)
run helm upgrade --install "$HYPERPOD_HELM_RELEASE" \
  "${WORKDIR}/sagemaker-hyperpod-cli/${HYPERPOD_CHART_SUBPATH}" \
  --namespace "$HYPERPOD_HELM_NAMESPACE" \
  --set global.region="$REGION"

# =============================================================================
#  STEP 5 — NVIDIA driver / device-plugin reconciliation
# =============================================================================
# The CDK stack (hyperpod_eks_stack.py region 7) DELIBERATELY OMITS the
# self-installed nvidia-device-plugin that the eks path ships. On HyperPod:
#   - the NVIDIA driver ships with the DLAMI, and
#   - the GPU/EFA device plugins are installed by the HyperPod Helm chart (STEP 4).
# So there is NOTHING to install here — this step ASSERTS the eks-path plugin is
# NOT present, to catch an accidental double-install.
say "STEP 5 — NVIDIA device-plugin reconciliation (assert no self-installed plugin)"
echo "    On the hyperpod-eks path the DLAMI owns the driver and the HyperPod Helm"
echo "    chart owns the GPU/EFA device plugins. The eks-path 'nvidia-device-plugin'"
echo "    Helm release MUST NOT be installed here (double-install => conflict)."
if [[ "$EXECUTE" -eq 1 ]]; then
  if helm list -n kube-system 2>/dev/null | grep -q "nvidia-device-plugin"; then
    warn "A 'nvidia-device-plugin' Helm release is present in kube-system."
    warn "This is the eks-path plugin and conflicts with the HyperPod-provided plugin."
    warn "Uninstall it: helm uninstall nvidia-device-plugin -n kube-system"
  else
    ok "No self-installed nvidia-device-plugin release found (correct for hyperpod-eks)."
  fi
else
  echo "    DRY-RUN >> helm list -n kube-system | grep nvidia-device-plugin  (expect: NONE)"
fi

# =============================================================================
#  STEP 6 — CDK owns the matched KubeRay operator and CRDs
# =============================================================================
say "STEP 6 — KubeRay ${KUBERAY_VERSION} operator and CRDs managed by CDK"
echo "    No out-of-band Helm upgrade is performed."

# =============================================================================
#  STEP 7 — cdk deploy PHASE 2 (add the HyperPod CfnCluster now that deps exist)
# =============================================================================
# The HyperPod dependencies Helm chart (STEP 4) is now installed in the EKS
# cluster, so SageMaker's create-time dependency validation will pass. Re-run cdk
# deploy with create_hyperpod_cluster=true to add the CfnCluster + instance groups.
# CDK sees no drift on the phase-1 resources; it only adds the cluster. Nodes then
# provision and join EKS (~a few min after InService).
say "STEP 7 — cdk deploy PHASE 2: add HyperPod CfnCluster (create_hyperpod_cluster=true)"
echo "    Adds the SageMaker HyperPod CfnCluster + instance groups. The EKS orchestrator"
echo "    now has the deps chart, so the cluster stabilizes instead of failing"
echo "    'missing required dependencies'. ~depends on node provisioning."
( cd "$SCRIPT_DIR" && run cdk deploy "$STACK_NAME" "${CDK_CONTEXT_ARGS[@]}" --context create_hyperpod_cluster=true --require-approval never )

# Report actual readiness, not just acceptance by CloudFormation. The evaluation
# controller performs the bounded wait and owns teardown when invoked through it.
say "STEP 8 — GPU readiness"
if [[ "$LEARNER_LIFECYCLE" == "on-demand" ]]; then
  echo "    On-demand mode starts with both GPU groups at zero."
  echo "    Training has not started. Preview the controller on the CPU head as described in:"
  echo "    runbooks/on-demand-ppo-learner.md"
elif [[ "$EXECUTE" -eq 1 && "${HYPERPOD_DEFER_READINESS:-0}" != "1" ]]; then
  _ready_rc=0
  python3 "${SCRIPT_DIR}/hyperpod_readiness.py" --region "$REGION" --mode "$MODE" \
    --head-gpus "$LEARNER_GPUS" \
    --workers "$NUM_ROLLOUT_WORKERS" --image-id "$HYPERPOD_AMI_ID" || _ready_rc=$?
  case "$_ready_rc" in
    0) ok "Requested GPU nodes are allocated and usable by Kubernetes." ;;
    2) warn "Infrastructure deployed; GPU readiness is pending. Continuous provisioning is still acquiring capacity."
       echo "    Use eval-checkpoint.sh for bounded waiting, automatic evaluation start and compute cleanup." ;;
    *) die "Could not verify readiness. Resources remain deployed; inspect the API error and release capacity if abandoning the run." ;;
  esac
elif [[ "$EXECUTE" -eq 1 ]]; then
  ok "Infrastructure deployed; the evaluation controller will verify capacity and release its start gate."
else
  echo "    DRY-RUN >> report actual HyperPod counts, provisioning events, and Kubernetes GPU readiness"
fi
say "Infrastructure runbook finished. GPU readiness is a separate checked state."
echo "    Temp workdir: ${WORKDIR} (contains the cloned HyperPod chart)."
