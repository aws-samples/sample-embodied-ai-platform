---
name: deploy-hyperpod-eks-training
description: Deploy and operate GR00T N1.5 PPO training and checkpoint evaluation on SageMaker HyperPod with EKS and S3-linked FSx. Covers image pins, initial two-pass deployment, capacity waiting, runtime checks and cleanup.
---

# GR00T training on HyperPod EKS

Use the [README](../../README.md) for commands and
[architecture](../../ARCHITECTURE.md) for placement and data flow. HyperPod
provisions the GPU nodes; EKS and KubeRay schedule the same unified image used by
standard EKS. A previous p5/L40S run executed PPO through 30 iterations, saved
checkpoints and evaluated one afterward. Convergence remains a separate claim.

## Inputs and prerequisites

Run commands from `training/gr00t/rl/infra` with its Python requirements installed.
Use matching `AWS_REGION`, `AWS_DEFAULT_REGION`, `CDK_DEFAULT_REGION` and
`CDK_DEFAULT_ACCOUNT`. Supply `VPC_ID`, `S3_DATA_BUCKET`, and a verified
`IMAGE_URI` digest from the persistent artifacts workflow.

| Required input | Selection |
|---|---|
| `FSX_SUBNET_ID` | Private subnet for FSx and learner; match a reserved learner's AZ |
| `KUBERNETES_VERSION` | 1.35 for new clusters; preserve the deployed minor on routine updates |
| `HYPERPOD_AMI_ID` | Available regional AL2023 HyperPod image verified with that minor and Isaac Sim |
| `ENVS_PER_WORKER` | Set 8 for the documented L40S training profile |

AMI selection is a runtime compatibility decision. Recorded 595-driver images
crashed Isaac Sim 5.1; the qualified Kubernetes 1.35 checkpoint sweep used kubelet
1.35.2 and driver 580.167.08. Check actual node versions and execute the simulator;
a branch number, image name or date is insufficient. See
[image selection and upgrades](../../infra/EKS-UPGRADES.md).

Check SageMaker cluster-usage quotas for the selected instance types, separately
from EC2 quotas. Quota approval does not establish capacity. The default training
fleet uses one ml.p5.48xlarge learner and eight ml.g6e.8xlarge rollout nodes.
`TRAINING_PLAN_ARN` supplies an already arranged learner reservation; leaving it
unset requests on-demand learner capacity. Purchasing a plan is separate from
deployment and creates a commitment that cluster deletion does not cancel.

## Initial deployment

Prepare artifacts with `compute_backend=hyperpod-eks`, `artifacts_only=true`,
then `prepare-artifacts.sh --backend hyperpod-eks`. It prints the verified image
and hands off to the HyperPod workflow; it does not deploy HyperPod itself.

```bash
export MODE=train NUM_ROLLOUT_WORKERS=8 ENVS_PER_WORKER=8
./deploy-hyperpod-eks.sh
./deploy-hyperpod-eks.sh --execute
```

The first invocation runs read-only preflight. Execution has two passes:

1. Stage the lifecycle script; deploy EKS, FSx, managed add-ons, matched KubeRay
   operator/CRDs and Kubernetes resources with `create_hyperpod_cluster=false`.
   Install the pinned HyperPod dependencies chart with the selected region.
2. Add the HyperPod cluster with `create_hyperpod_cluster=true` after dependencies
   exist. Wait for the requested capacity and usable GPU nodes.

Use this procedure only when the HyperPod cluster is absent. Its first pass
omits the resource and would request deletion on an existing deployment. For an
update, preserve inputs, inspect the instance-group diff and use one CDK pass
with `create_hyperpod_cluster=true`. Treat AMI/group replacement and Kubernetes
minor upgrades as migrations. Existing unowned KubeRay CRDs require the explicit
migration described in the version guide; do not upgrade the operator separately.

## Checkpoint evaluation

Unset `TRAINING_PLAN_ARN`. Both head and workers use single-GPU rollout-class
instances; this does not reuse a held p5 learner. A small check uses two nodes:

```bash
export HYPERPOD_NUM_ROLLOUT_WORKERS=1
export MODEL_PATH='/mnt/fsx/models/<matching-base-model>'
./eval-checkpoint.sh --backend hyperpod-eks \
  --ckpt "s3://${S3_DATA_BUCKET}/<checkpoint-key>/full_weights.pt" --n 8
# Add --execute after reviewing the preview.
```

For model-only evaluation, use `--model-path` instead of `--ckpt`. The controller
waits for the full requested GPU fleet and Ready Ray pods before opening a start
gate. Continuous provisioning retains partial allocations while seeking the
remaining capacity; those allocations are billable. Capacity errors and status
snapshots are saved in the local run directory. `InService` alone does not prove
that every requested node was allocated.

The controller verifies kubelets, actual Ray version, driver branch 580, image
digest and mounted payload before starting. Each stage passes its success
threshold as an input; it does not edit shared Python task files. Terminal S3
JSON identifies the run, stage, applied termination, checkpoint, image and
observed trajectory count. Stage transitions restart Ray pods on the held fleet.

From a prepared EKS/FSx foundation, a two-node Kubernetes 1.35 checkpoint sweep
completed stages 1–4 at N=8 with automatic compute release. A separate SIGTERM test
verified cleanup after partial allocation. Those checks supplement historical
PPO execution; they do not establish convergence or every topology's behavior.

## Non-obvious deployment constraints

- HyperPod nodes need a `HYPERPOD_LINUX` access entry and compatible EKS auth mode.
  Every group needs S3 `LifeCycleConfig`. The stack supplies these.
- The instance role needs ECR pull, VPC CNI and custom-VPC EC2 permissions in
  addition to the HyperPod managed policy. Grant lifecycle S3 access explicitly
  for a non-`sagemaker-` bucket. The stack includes these permissions.
- HyperPod's chart supplies GPU/EFA plugins and health agents. Do not install a
  second standard-EKS NVIDIA plugin on these nodes. The application still uses
  its configured TCP collectives; EFA hardware does not prove RDMA use.
- Deep health checks are disabled for single-GPU eval groups so a diagnostic pod
  cannot reserve their only GPU. Inspect health taints and plugin/CNI events if
  nodes remain unschedulable; do not blindly remove health protections.
- Core add-ons have explicit per-minor versions. EKS does not automatically
  update add-ons with the control plane. Inspect versions and running pods;
  add-on health can lag pod readiness, especially when starting from zero nodes.
- Keep cluster security-group egress and its dependency ordering. Kubectl
  provider Lambdas and nodes need network access during creation and deletion.
  Removing egress before Kubernetes-resource deletion can strand teardown.

## Observe and clean up

Use `kubectl get nodes -o wide`, pod events, actual `nvidia-smi`, head logs,
HyperPod instance-group counts and exported training/evaluation results. A
Running head can outlive a native simulator crash. For PPO, verify recorded
iterations and usable checkpoints rather than process state or file size.

The controller distinguishes setup, capacity, runtime verification, evaluation
and cleanup. Work has an overall deadline; cleanup has one separately bounded
budget shared by the controller and watchdog. Exit 0 requires every requested
stage and verified release. `--ref` adds an optional comparison, not a convergence
or operational verdict. Keep the host alive: its local watchdog cannot survive
host loss.

Normal completion, error and cancellation delete the owned HyperPod cluster and
verify release while retaining EKS/FSx. Check the final controller state and
actual service/instance state. A successful delete request is only the start of
asynchronous cleanup. For full teardown, wait for HyperPod absence, delete the
owned RayCluster while EKS is reachable, then destroy EKS/FSx with the original
pins. Follow the [README teardown](../../README.md#teardown) and inspect failures;
do not delete EKS first or count retained resources as deleted.

Checkpoint export through the FSx DRA is asynchronous. Verify S3 data before
removing FSx. EKS, FSx, logs, artifacts and any reservation commitment have
separate lifetimes from GPU compute.
