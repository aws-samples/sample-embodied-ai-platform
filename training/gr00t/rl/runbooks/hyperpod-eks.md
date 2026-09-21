# HyperPod on EKS operating notes

Complete the [README prerequisites](../README.md#prerequisites) and
[artifact preparation](../README.md#prepare-the-shared-image-and-data) with
`--backend hyperpod-eks`. HyperPod provisions GPU nodes; EKS and KubeRay schedule
the shared image. Run commands from `training/gr00t/rl/infra`.

## Preserve deployment inputs

Keep the region, account, VPC, bucket and image digest from setup, plus these pins:

| Input | Selection |
|---|---|
| `FSX_SUBNET_ID` | Private FSx/learner subnet; match a reserved learner's AZ |
| `KUBERNETES_VERSION` | Preserve the deployed minor on routine updates |
| `HYPERPOD_AMI_ID` | Regional HyperPod AMI compatible with that minor and Isaac Sim |

Follow [image selection and upgrades](../infra/EKS-UPGRADES.md). Check actual
kubelet/driver versions and simulator execution; supplying an AMI ID does not
verify its contents. Treat AMI/group replacement and minor upgrades as migrations.
Existing unowned KubeRay CRDs require the version guide's migration procedure.

Check SageMaker cluster-usage quotas separately from EC2 quotas. Quota does not
guarantee capacity. `TRAINING_PLAN_ARN` selects an already arranged learner
reservation; leaving it unset requests on-demand capacity. Cluster deletion does
not cancel a training-plan commitment.

## Initial training deployment

**Use the two-pass wrapper only when the HyperPod cluster is absent.** It refuses
an existing cluster. Its first template omits that resource, so bypassing the
guard would request deletion. For updates, preserve deployment inputs, inspect
the instance-group diff and use one CDK pass with `create_hyperpod_cluster=true`.

The full-profile example below requests one p5 learner and eight L40S rollout
nodes. For four learner GPUs, use the [minimal example](../README.md#minimal-hyperpod-example).

```bash
export MODE=train RESOURCE_PROFILE=full LEARNER_INSTANCE_TYPE=ml.p5.48xlarge
export NUM_ROLLOUT_WORKERS=8 ENVS_PER_WORKER=8 MAX_EPOCHS=2
export TRAIN_RUN_ID="training-$(date -u +%Y%m%d-%H%M%S)"
./deploy-hyperpod-eks.sh
./deploy-hyperpod-eks.sh --execute
```

The first invocation runs read-only preflight. Execution stages the lifecycle
script, then deploys EKS/FSx/operators with `create_hyperpod_cluster=false`,
installs the HyperPod dependencies chart, and adds the cluster in a second pass.

After deployment the wrapper reports GPU readiness once; it can finish while
capacity is still pending. Inspect instance counts, Kubernetes GPUs and pod
readiness before treating the fleet as usable. The evaluation controller below
provides bounded waiting. `MAX_EPOCHS` limits training iterations, not resource
lifetime; keep an independent teardown deadline.

## Checkpoint evaluation

The controller requires the HyperPod cluster to be absent before it acquires
compute. Release the previous training fleet first. Evaluation uses single-GPU
rollout-class head/worker nodes; it does not reuse a reserved p5 learner.
Clear training-only settings before previewing a two-node sweep:

```bash
unset TRAINING_PLAN_ARN TRAIN_RUN_ID MAX_EPOCHS LEARNER_INSTANCE_TYPE
export RESOURCE_PROFILE=full HYPERPOD_NUM_ROLLOUT_WORKERS=1
export MODEL_PATH='/mnt/fsx/models/<matching-base-model>'
./eval-checkpoint.sh --backend hyperpod-eks \
  --ckpt "s3://${S3_DATA_BUCKET}/<checkpoint-key>/full_weights.pt" --n 8
# Add --execute after reviewing the preview.
```

Use `--model-path <fsx-directory>` instead of `--ckpt` for model-only evaluation.
For the N=64 reference fleet, set `HYPERPOD_NUM_ROLLOUT_WORKERS=7`.
The controller waits for the full GPU fleet and Ready Ray pods before opening
the start gate. Continuous provisioning retains billable partial allocations
while seeking capacity; `InService` alone is insufficient. Errors and status
snapshots are saved in the local run directory.

Before evaluation, the controller checks kubelets, Ray, driver branch, image
digest and mounted payload. Each stage has an explicit, runtime-checked success
threshold; transitions restart Ray pods on the held fleet. Read the
[terminal results](../CHECKPOINTS.md#read-the-result-separately-from-process-completion)
with their checkpoint, image, applied stage and observed episode count.

## Backend constraints

- The stack supplies the `HYPERPOD_LINUX` access entry, compatible EKS auth mode
  and each group's S3 `LifeCycleConfig`. Its instance role includes ECR, VPC CNI,
  custom-VPC EC2 and lifecycle-bucket access beyond the HyperPod managed policy.
- The HyperPod chart supplies GPU/EFA plugins and health agents. Do not install
  the standard-EKS NVIDIA plugin on the same nodes. Application collectives use
  TCP; EFA hardware alone does not establish RDMA use.
- Single-GPU evaluation groups disable deep health checks so diagnostic pods
  cannot reserve their only GPU. Inspect health taints and plugin/CNI events
  before changing protections.
- Preserve per-minor add-on pins and check running pods after upgrades. Add-ons
  do not automatically follow control-plane upgrades, and their reported health
  can lag pod readiness when starting from zero nodes.
- Preserve security-group egress and cleanup dependencies. Kubectl provider
  Lambdas and nodes need network/IAM access until Kubernetes resources are removed.

## Observe and release compute

Inspect `kubectl get nodes -o wide`, pod events, `nvidia-smi`, head logs and
HyperPod instance-group counts. Use the [monitoring guide](../MONITORING.md) for
training metrics and checkpoint exports. A Running head can outlive a simulator
crash; verify PPO iterations and usable checkpoints.

The evaluation controller deletes its owned HyperPod compute on completion,
error or cancellation and verifies release, retaining EKS/FSx. Its cleanup budget
is shared with the watchdog; keep the controller host alive. Exit 0 requires all
requested stages and verified release. `--ref` adds an optional metric comparison.
Check actual service/instance state after a delete request.

Follow [README teardown](../README.md#teardown) for full removal. Wait for
HyperPod absence before removing EKS, and verify S3 checkpoint exports before
deleting FSx. Retained storage, logs, artifacts and reservation commitments have
separate lifetimes from GPU compute.
