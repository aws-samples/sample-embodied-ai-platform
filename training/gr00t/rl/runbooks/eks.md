# Standard EKS operating notes

Use the [README prerequisites](../README.md#prerequisites) and
[artifact preparation](../README.md#prepare-the-shared-image-and-data) first.
These notes cover EKS managed node groups; [HyperPod](hyperpod-eks.md) has a
separate lifecycle. Run commands from `training/gr00t/rl/infra`.

## Preserve deployment inputs

Keep the region, account, VPC, bucket and image digest from setup. Retain these
EKS inputs for deployment, evaluation and teardown:

| Input | Use |
|---|---|
| `KUBERNETES_VERSION` | Selected control-plane minor |
| `EKS_NODE_AMI_RELEASE` | Verified AL2023 NVIDIA release matching that minor |
| `FSX_SUBNET_ID` | Private subnet for FSx and default GPU placement |
| `EKS_STACK_NAME`, `EKS_CLUSTER_NAME` | Defaults: `GR00TRLEKSStack`, `gr00t-rl-eks`; use distinct names for isolation |
| `NUM_ROLLOUT_WORKERS` | Direct deployment worker count |
| `EKS_NUM_ROLLOUT_WORKERS` | Evaluation-controller worker count |

Follow [image selection and upgrades](../infra/EKS-UPGRADES.md) when choosing an
image or changing a minor. Keep Ray and the matched KubeRay operator/CRDs aligned
with the repository's version declarations.

## Create an idle foundation

```bash
export MODE=eval RESOURCE_PROFILE=full
export NUM_ROLLOUT_WORKERS=1 EKS_NUM_ROLLOUT_WORKERS=1 EVAL_TOTAL_ENVS=8
./deploy-eks.sh
./deploy-eks.sh --execute
```

The first command previews deployment; execution creates node groups with desired
size zero. Operator and Ray pods can remain Pending until compute is requested.
Configure access using the stack's `KubeconfigCommand` output and verify the
selected Kubernetes context.

## Train or evaluate

Follow the [bounded training examples](../README.md#training), using
`./deploy-eks.sh --execute --provision-nodes --context mode=train` with an explicit
worker count, run ID and epoch limit. The full profile uses eight learner GPUs
and saves every two iterations; the small profile uses four GPUs, two workers
and saves every iteration. A step limit does not release compute; keep an
independent teardown deadline.

Training and evaluation use different learner node groups, and the wrapper
refuses to deploy while any node group holds instances. To change mode or start
another run, [release the nodes](#release-compute) first. A second training run
is then `--execute --provision-nodes` with a new `train_run_id`. Reusing an ID
does not restart training: for a finished run the head logs
`Training already completed`, and for a failed or interrupted one it logs
`TRAINING_RECOVERY_REQUIRED <log dir>` and waits for an explicit
[checkpoint resume](../README.md#application-checkpoint-recovery).

After a provisioning deploy the wrapper brings the live cluster in line with
the stack. It raises any node group left below the template's desired size (it
never lowers one), then deletes RayCluster pods whose node selector, GPU limit
or environment differs from the current RayCluster so the operator recreates
them. This is what lets an idle foundation switch from evaluation to training.
The step allows 600 seconds for node-group updates and 180 seconds for pods. If
it fails, the message starts with "The stack deployment succeeded" and names
what needs attention. For pods, run the printed
`kubectl -n training delete pod <names>` command; for a node group, check its
update status and health in EKS, then repeat the deploy or release the nodes.

For a checkpoint sweep on an idle foundation:

```bash
unset CAPACITY_RESERVATION_ID
export EKS_NUM_ROLLOUT_WORKERS=1
export MODEL_PATH='/mnt/fsx/models/<matching-base-model>'
./eval-checkpoint.sh --backend eks \
  --ckpt "s3://${S3_DATA_BUCKET}/<checkpoint-key>/full_weights.pt" --n 8
# Add --execute after reviewing the preview.
```

Use `--model-path <fsx-directory>` instead of `--ckpt` for model-only evaluation.
For the N=64 reference fleet, set `EKS_NUM_ROLLOUT_WORKERS=7`; both episode and
actor-batch counts must divide across the nodes. The controller refuses active
node groups, implicit upgrades, existing result keys and training reservations.
It acquires compute, evaluates the requested stages and verifies release.

## Verify operation

- Check Ready kubelets, the pinned managed-node release and
  `AL2023_x86_64_NVIDIA` image type. The controller checks driver branch, Ray
  version, image digest and payload access before its first start gate. A new
  driver patch still needs simulator execution.
- Check CoreDNS, VPC CNI, FSx CSI, KubeRay and the NVIDIA plugin, then confirm DNS,
  pod addresses and mounted data. Inspect pod events before retrying capacity,
  import or scheduling failures.
- Read the [terminal evaluation results](../CHECKPOINTS.md#read-the-result-separately-from-process-completion)
  with their applied stage, checkpoint, image and episode count. Keep the native
  configuration alongside them. For training, inspect optimizer metrics and
  checkpoint contents; a running process or large event file is insufficient.
- Use the [monitoring guide](../MONITORING.md) for CloudWatch and TensorBoard.
  Preserve failure logs and verify the result after any simulator or model crash.

## Release compute

For nodes started with `--provision-nodes`, release them with the wrapper. It
needs only the account, Region and stack and cluster names:

```bash
./deploy-eks.sh --release-nodes            # preview; changes nothing
./deploy-eks.sh --release-nodes --execute  # optional: --release-timeout <seconds>
```

Execution sets every node group of the cluster to desired size zero, which stops
running training or evaluation, and waits for the instances to terminate
(1800 seconds by default; system-pod disruption budgets usually make the node drain take about 20 minutes). It performs no stack deployment and keeps EKS, FSx
and stored results, which continue to bill. If release is not confirmed in
time, the error lists the remaining instances; repeat the command to check
again. Verify checkpoint export before releasing a training fleet. Deployments
with `learner_lifecycle=on-demand` are refused: their controller releases GPU
nodes itself.

The evaluation controller releases its own compute. Let it finish cleanup on
success, cancellation or failure. Its
default `TEARDOWN_TIMEOUT` is 3600 seconds, shared with the watchdog under one
cleanup lock/deadline. System-pod disruption budgets can delay managed-node
termination after desired counts reach zero; inspect actual EKS/Auto Scaling
instance state. Keep the controller host available because its local watchdog
cannot survive host loss. Exit 0 requires all requested stages and verified
release; `--ref` is an optional metric comparison.

EKS, FSx and retained logs outlive compute release. For full removal, follow
[README teardown](../README.md#teardown), preserving the deployment pins and
verifying S3 checkpoint exports before deleting FSx. Delete Kubernetes resources
while EKS is reachable. If deletion fails, inspect the failing resource's
network/IAM dependencies before retrying.
