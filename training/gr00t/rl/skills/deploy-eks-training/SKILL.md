---
name: deploy-eks-training
description: Deploy and operate GR00T N1.5 PPO training and checkpoint evaluation on standard EKS managed node groups with KubeRay and S3-linked FSx. Use for bootstrap, version migration, runtime checks and teardown of the eks backend.
---

# GR00T training on standard EKS

Use the [README](../../README.md) for installation, artifact preparation and
commands. Use [architecture](../../ARCHITECTURE.md) for placement and training
behavior. This runbook covers the `eks` backend; HyperPod has a separate runbook.

## Deployment inputs

Run commands from `training/gr00t/rl/infra` with its Python requirements installed.
Export a consistent region in `AWS_REGION`, `AWS_DEFAULT_REGION` and
`CDK_DEFAULT_REGION`, plus `CDK_DEFAULT_ACCOUNT`, `VPC_ID`, `S3_DATA_BUCKET` and
the verified `IMAGE_URI` digest. Keep ECR, S3, VPC and FSx in that region.

Set these inputs explicitly and retain them for subsequent operations:

| Input | Use |
|---|---|
| `KUBERNETES_VERSION` | 1.35 for new clusters |
| `EKS_NODE_AMI_RELEASE` | Verified AL2023 NVIDIA release matching the minor |
| `FSX_SUBNET_ID` | Private subnet for FSx and default GPU placement |
| `EKS_STACK_NAME`, `EKS_CLUSTER_NAME` | Defaults are GR00TRLEKSStack and gr00t-rl-eks; use distinct names for isolation |
| `MODE` | train or eval; determines learner layout |
| `NUM_ROLLOUT_WORKERS` | Direct deployment worker count |
| `EKS_NUM_ROLLOUT_WORKERS` | Evaluation-controller worker count; set 1 for an N=8 check |

See [versions and upgrades](../../infra/EKS-UPGRADES.md) before selecting an image
or changing an existing minor. Ray and the KubeRay operator/CRDs have shared
version declarations. Do not independently upgrade Helm or node images.

## Bootstrap and run

1. Deploy `GR00TRLArtifactsStack` with `compute_backend=eks` and
   `artifacts_only=true`. Run `prepare-artifacts.sh` to build/stage and verify the
   image and bucket. Redeploy the artifacts stack before rebuilding changed local
   source: CodeBuild uses the source asset captured at synthesis.
2. Set `MODE=eval`, `NUM_ROLLOUT_WORKERS=1` and `EVAL_TOTAL_ENVS=8` for a small
   evaluation foundation. Preview `./deploy-eks.sh`, then use `--execute` within
   the authorized deployment scope. This creates desired-zero node groups.
   Pending operator/Ray pods are expected until GPU nodes join.
3. Configure Kubernetes access with the stack's `KubeconfigCommand` output.
   Check that the selected context is the intended cluster.
4. Run the bounded evaluation controller, or explicitly request a training fleet.

For checkpoint evaluation, retain the matching base model in `MODEL_PATH`:

```bash
export EKS_NUM_ROLLOUT_WORKERS=1
export MODEL_PATH='/mnt/fsx/models/<matching-base-model>'
./eval-checkpoint.sh --backend eks \
  --ckpt "s3://${S3_DATA_BUCKET}/<checkpoint-key>/full_weights.pt" --n 8
# Add --execute after reviewing the preview.
```

Use `--model-path <fsx-directory>` instead of `--ckpt` for model-only evaluation.
The controller validates the idle foundation and current API state, acquires
compute, runs the requested stages and verifies release. It refuses implicit
upgrades, active node groups, existing result keys and a training reservation.
An N=64 evaluation uses seven workers; N and the actor batch shape must be
compatible with the total node count.

For training, use `deploy-eks.sh --execute --provision-nodes --context mode=train`
with the intended worker count, `envs_per_worker=8` and a bounded `max_epochs`.
The default learner is an eight-GPU g6e.48xlarge. The default save interval is two
iterations. A step limit does not shut down capacity; use an independently
bounded teardown for unattended training. Changing mode changes the learner
node-group layout, so stop the previous workload first.

## Verify operation

Check actual state, not just successful CloudFormation or Running pods:

- Ready kubelets match the selected minor. Managed node groups report the pinned
  release and `AL2023_x86_64_NVIDIA` image type.
- GPU pods run `nvidia-smi` with the intended hardware and driver. The controller
  checks driver branch 580, Ray 2.47.0, image digest and payload access before its
  first start gate. A new driver patch still needs simulator execution.
- CoreDNS, VPC CNI, FSx CSI, KubeRay and the NVIDIA plugin run on the acquired
  nodes. Check DNS resolution, VPC pod addresses and mounted FSx data.
- For evaluation, verify the terminal S3 JSON's run, stage, applied termination,
  checkpoint, image and observed episode count. Keep the exported native config
  alongside it to confirm the model and checkpoint were loaded.
- For PPO, inspect recorded iteration metrics and checkpoint contents. A large
  TensorBoard file or a live process alone does not prove an optimizer update.

CloudWatch logs are under `/aws/containerinsights/<cluster>/application` and are
retained by default. FSx results export asynchronously to the linked S3 prefix;
verify export before deleting the filesystem.

## Lifecycle and troubleshooting

The controller reports setup, capacity, runtime verification, evaluation and
cleanup separately. Standard EKS defaults to a 3600-second cleanup budget,
overridable with `TEARDOWN_TIMEOUT`; managed termination and system-pod disruption
budgets can keep instances alive after desired counts become zero. Cleanup has
one shared deadline and a process lock. Exit 0
requires all requested stages and verified compute release. Reference comparison
is optional and does not define operational success or convergence.

On cancellation or failure, let the controller finish cleanup and inspect its
state plus EKS/Auto Scaling APIs. Desired size zero alone is insufficient while instances
remain. The local watchdog cannot survive loss of its host. The EKS control
plane, FSx and retained logs remain billable after compute release.

If a pod cannot start, inspect its events before retrying. Common causes include
GPU capacity, a missing CNI/plugin, FSx import lag or incompatible batch shape.
Do not treat an arbitrary model-import or simulator crash as harmless because a
pod restarted. Preserve logs and verify the next attempt's actual result.

For full teardown, follow the README: delete the owned RayCluster while EKS is
reachable, destroy the compute stack with its original pins, and verify stack,
node-group, EC2 and FSx removal. Do not delete the control plane ahead of its
Kubernetes resources. If deletion fails, inspect the failing resource and restore
its network/IAM prerequisites; retaining resources is not proof of cleanup.
