---
name: deploy-hyperpod-eks-training
description: Deploy and run GR00T N1.5 PPO RL post-training on SageMaker HyperPod with an EKS backend (heterogeneous ml.p5.48xlarge learner + ml.g6e.8xlarge rollout fleet, FSx for Lustre backed by S3, self-healing nodes). Covers the mandatory HyperPod Helm chart and LifeCycleConfig prerequisites, the hybrid Flexible-Training-Plan capacity model, train and eval modes, and teardown.
---

# Deploy GR00T RL Training on SageMaker HyperPod (EKS-orchestrated)

Deploy and run PPO training for GR00T N1.5 on **SageMaker HyperPod with an EKS
backend** (`compute_backend=hyperpod-eks`) using heterogeneous instance groups
(p5.48xlarge learner + g6e.8xlarge rollout), backed by FSx for Lustre. This is
the THIRD, additive compute backend alongside `batch-mnp`, `sagemaker`, and
`eks`. The plain `eks` path is byte-for-byte untouched.

> **STATUS — VALIDATED END TO END.** PPO training ran from an SFT base on a
> `ml.p5.48xlarge` learner + a cross-AZ `ml.g6e.8xlarge` rollout fleet, wrote periodic
> checkpoints to FSx (auto-exported to S3 via DRA), and a checkpoint was then evaluated
> in `mode=eval`. Earlier deploys surfaced several **deploy-time** failures that synth did
> NOT catch (custom-VPC IAM, mandatory LifeCycleConfig, S3 bucket-prefix scoping, an EFA
> self-referencing-egress requirement) — all now fixed in `hyperpod_eks_stack.py` and
> documented under **Known Hiccups / Gotchas**. Live deploy still requires the
> `ml.g6e.8xlarge for cluster usage` quota to be `> 0` in your region.
> **Validate at DEPLOY time, not just synth.**
>
> **READ THESE FOUR BEFORE YOU SPEND ANYTHING:**
>
> 1. **`deploy-hyperpod-eks.sh` is INITIAL-BRING-UP ONLY.** Its phase 1 deploys with
>    `create_hyperpod_cluster=false`, which OMITS the `CfnCluster` from the template — run
>    it against an existing stack and **CloudFormation will DELETE your live HyperPod
>    cluster and every instance group with it.** To switch an existing cluster between
>    train and eval, use a single-phase
>    `cdk deploy ... --context create_hyperpod_cluster=true --context mode=<train|eval>`,
>    and diff the synthesized `AWS::SageMaker::Cluster` first to confirm no instance-group
>    changes.
> 2. **`mode=eval` REQUESTS NEW CAPACITY.** In eval mode the head instance group is
>    repurposed from the p5 learner into a *new* on-demand `ml.g6e.8xlarge` "eval-learner"
>    in the FSx AZ. If g6e is capacity-dry there, that group never fills, eval stalls at
>    0/1 — **and you have already given up the p5.** Probe capacity first (see
>    `capacity-probe.sh`) and do not assume eval can reuse the fleet you are already
>    holding.
> 3. **An unattended eval burns GPUs forever.** RLinf's `only_eval` head runs once then
>    EXITS; KubeRay restarts it, so it re-runs the eval in a loop indefinitely. Capture
>    your metric, then **delete the RayCluster.**
> 4. **`--dry-run` cannot detect capacity.** `RunInstances`/`CreateFleet` `DryRun`
>    validates permissions and parameters ONLY and never attempts a launch, so it can
>    never surface `InsufficientInstanceCapacity`. Use `capacity-probe.sh`
>    (`create-fleet --type instant`) — it is the only trustworthy on-demand probe. Also
>    do not trust AWS's "try another AZ" hint: when capacity is tight every AZ recommends
>    the others while all of them are dry.

## Prerequisites — fill these in

This skill is written with placeholders so it is safe to reuse. Before running
anything, substitute your own values for the following (none of these are baked
into the doc):

| Placeholder | What it is | How to get it |
|-------------|-----------|---------------|
| `<AWS_ACCOUNT_ID>` | Your 12-digit AWS account id | `aws sts get-caller-identity --query Account --output text` |
| `<region>` | AWS region for all resources (e.g. `us-east-2`) | your choice; must be one region end-to-end |
| `<VPC_ID>` | Existing VPC (with NAT gateway; private subnets need egress) | `aws ec2 describe-vpcs` |
| `<S3_DATA_BUCKET>` | S3 bucket in `<region>` with staged training data (DRA-linked to FSx) | you create/stage it |
| `<repo>:<tag>` | ECR repo + image tag for the unified image | your ECR repo |
| `<IMAGE_URI>` | Full ECR URI: `<AWS_ACCOUNT_ID>.dkr.ecr.<region>.amazonaws.com/<repo>:<tag>` | composed from the above |
| `<FSX_SUBNET_ID>` | Required private subnet for FSx, learner and default rollout placement | Select in your VPC; match the plan's reserved AZ when using a training plan |
| `<KUBERNETES_VERSION>` | Required EKS minor and matching kubectl layer | Choose `1.31`, `1.32`, `1.33`, `1.34`, or `1.35`; preserve the deployed minor on existing stacks |
| `<HYPERPOD_AMI_ID>` | Required regional HyperPod AMI compatible with that minor and the Isaac Sim image | Use the AMI-selection procedure below; the Isaac Sim 5.1 validation used driver 580 |
| `<TRAINING_PLAN_ARN>` | (optional) SageMaker Flexible Training Plan ARN for the p5 learner | `aws sagemaker create-training-plan` (out-of-band); omit ⇒ on-demand learner |
| `<FSX_ID>` | FSx for Lustre filesystem id (only for post-deploy inspection) | stack output `FsxFileSystemId` |

Cluster/resource NAMES used below (`gr00t-rl-hyperpod-eks`, `gr00t-rl-hyperpod`)
are the defaults hard-coded in the CDK stack; they are project-specific but not
secret. Change them in `hyperpod_eks_stack.py` if you fork the stack.

Also required:

- **HyperPod "for cluster usage" quotas > 0** in `<region>` (the hard blocker):
  - `ml.p5.48xlarge for cluster usage` — quota code `L-8762A75F` (only needed if the learner runs on-demand; the training-plan path uses the reserved-capacity quota)
  - `ml.g6e.8xlarge for cluster usage` — quota code `L-69F95BD9` (need >= 8 for the rollout fleet)
- CDK deps: `pip install -r training/gr00t/rl/infra/requirements.txt` (aws-cdk-lib 2.254.0 already has `CfnCluster`; no bump needed)
- Local CLIs: `aws`, `cdk`, `kubectl`, `helm`, `git`, `jq` (note: `helm` may not be pre-installed on the deploy host — install it before the Helm step)

## S3 Data Layout

Identical to the eks path (the entrypoint + RayCluster manifest are reused):
```
s3://<S3_DATA_BUCKET>/
├── third_party/
│   ├── RLinf/          (commit 649e757)
│   ├── Isaac-GR00T/    (commit 4af2b62)
│   └── IsaacLab/
├── models/
│   └── GR00T-N1.5-RL-Rheo-AssembleTrocar/
├── hyperpod/
│   └── lifecycle/on_create.sh   (mandatory LifeCycleConfig script — staged by the deploy script)
└── workflows/
    └── rheo/scripts/simulation/rl/rlinf_ext/
```
These versions are pinned for compatibility — check them out at the pinned commits.

## Steps

The bring-up is codified as a FAIL-FAST, dry-run-by-default runbook script:
**`training/gr00t/rl/infra/deploy-hyperpod-eks.sh`**. Read that script — it
enforces the ordering below and guards every mutating command behind `--execute`.

### 0. Set the region and prepare artifacts

```bash
export CDK_DEFAULT_REGION=<region> AWS_REGION=<region> \
       AWS_DEFAULT_REGION=<region> CDK_DEFAULT_ACCOUNT=<AWS_ACCOUNT_ID>
export S3_DATA_BUCKET=<S3_DATA_BUCKET>

# From the repository root. This first deployment needs no image or compute pins.
cd training/gr00t/rl/infra
cdk deploy GR00TRLArtifactsStack --context compute_backend=hyperpod-eks \
    --context artifacts_only=true --context "s3_data_bucket=${S3_DATA_BUCKET}"
./prepare-artifacts.sh --backend hyperpod-eks --region "$AWS_REGION" \
    --bucket "$S3_DATA_BUCKET"

# Use the resolved image digest from the artifact wrapper.
export VPC_ID=<VPC_ID> S3_DATA_BUCKET=<S3_DATA_BUCKET> \
       IMAGE_URI=<resolved-image-uri>
export FSX_SUBNET_ID=<FSX_SUBNET_ID>
export KUBERNETES_VERSION=<KUBERNETES_VERSION>
export HYPERPOD_AMI_ID=<HYPERPOD_AMI_ID>
export TRAINING_PLAN_ARN=<TRAINING_PLAN_ARN>   # optional; omit => on-demand learner
export NUM_ROLLOUT_WORKERS=8
# REQUIRED in train mode — the deploy script refuses to launch without it. Unset falls
# back to the entrypoint default of 32 envs/worker, which CUDA-OOMs the 46 GiB L40S at
# the VLM lm_head on the first inference. 8 is the validated value; >16 is rejected.
export ENVS_PER_WORKER=8
```

The three compute pins are required by the wrapper and direct CDK synthesis,
including the infrastructure-only first pass. The AMI pin must be validated for
its driver and kubelet; accepting a non-empty ID does not establish compatibility.
Keep these variables exported for evaluation and preserve the corresponding
contexts on every update and teardown. Before updating an existing stack, recover
its deployed values rather than choosing new defaults.
If the existing instance groups have no explicit `ImageId`, plan their migration
separately: adding a pin changes the group configuration and must not be treated
as a routine in-place update.
The artifact wrapper's automatic `--deploy` and trailing CDK arguments are
EKS-only. For HyperPod it prepares the image/data and prints the handoff to
`deploy-hyperpod-eks.sh`.

Evaluation uses explicit stage inputs and terminal S3 JSON results. Run
`eval-checkpoint.sh --backend hyperpod-eks --ckpt <path> --stages "1 2 3 4"`
for a dry-run. The controller owns its newly created HyperPod compute, refuses an
existing cluster, and arms a local teardown watchdog before deployment. Keep the
same compute pins exported. The head's result-writer role is scoped to
`rl-eval-results/*`; configure KMS key permissions separately when applicable.
The controller holds the requested HyperPod fleet while continuous provisioning
retries allocation. It reports actual instance counts and provisioning events,
then opens the evaluation start gate only after the complete GPU fleet and Ray
pods are Ready. `InService` alone does not release evaluation. Partial capacity
is billable while waiting. Use `--capacity-wait` for the readiness window and
`--max-total-runtime` for the overall deployment/wait/sweep deadline (default
three hours); compute cleanup is separately bounded and retains EKS/FSx.
A two-node HyperPod SFT sweep has completed stages 1–4 at N=8 with validated stage
markers and S3 results. It used a controlled continuation after a host-controller
fix; fresh unattended execution of the final controller and other profiles remain
unverified.

> **Eval mode uses a different worker count.** In eval the head is a g6e eval-learner
> that RUNS environments, so the Ray node count is `1 + NUM_ROLLOUT_WORKERS` and
> `total_num_envs` must be divisible by it. For the default N=64 use `NUM_ROLLOUT_WORKERS=7`
> (8 nodes). `eval-checkpoint.sh` sets and validates this for you — see its
> `HYPERPOD_NUM_ROLLOUT_WORKERS` knob.

### 1. Dry-run the deploy script (safe — no mutations)

```bash
# Continue in training/gr00t/rl/infra.
./deploy-hyperpod-eks.sh          # read-only preflight + prints every mutating cmd
```
Preflight aborts if: region mismatch, any required env var missing, either
`for cluster usage` quota below required, or the EKS cluster exists but isn't ACTIVE.

### 2. Real deploy (only once quota clears)

```bash
./deploy-hyperpod-eks.sh --execute   # asks you to type 'deploy-hyperpod' to confirm
```
The script runs, in order:
1. **STEP 1 — Preflight** (region, env vars, quotas via `aws service-quotas get-service-quota`, EKS/add-on checks). Read-only.
2. **STEP 2 — Clone** the HyperPod Helm chart at a PINNED commit (`aws/sagemaker-hyperpod-cli` → `helm_chart/HyperPodHelmChart`) and resolve its dependencies. Done up-front so a repo/network failure surfaces before the deploy spends ~25 min.
3. **STEP 2b — Stage** the mandatory `on_create.sh` LifeCycleConfig script to `s3://<S3_DATA_BUCKET>/hyperpod/lifecycle/`. Required on **every** instance group, or cluster creation fails outright — and nothing else in the workflow creates that object.
4. **STEP 3 — `cdk deploy` PHASE 1** with `create_hyperpod_cluster=false`: EKS, FSx+DRA, FSx CSI addon, KubeRay operator, training ns, PV/PVC, entrypoint ConfigMap. The SageMaker `CfnCluster` is **deliberately absent** here. ~25-30 min.
5. **STEP 4 — `aws eks update-kubeconfig`** + **`helm upgrade --install`** the HyperPod chart into `kube-system` (creates the immutable `aws-hyperpod` ns; installs device/EFA plugins, Kubeflow training operator, health-monitoring agent, DHC RBAC, job-auto-restart). SageMaker requires these to exist **before** cluster creation — which is the whole reason the deploy is split in two.
6. **STEP 5 — NVIDIA reconciliation**: assert the eks-path `nvidia-device-plugin` is NOT installed (DLAMI + HyperPod chart own the driver/plugin).
7. **STEP 6 — KubeRay bump to >= 1.2.0** (needed for HyperPod node-recovery pod replacement).
8. **STEP 7 — `cdk deploy` PHASE 2** with `create_hyperpod_cluster=true`: the same stack **plus** the `CfnCluster`, now that the mandatory chart is present.
9. **STEP 8 — Post-deploy verification** commands (printed).

> **This script is INITIAL-BRING-UP ONLY.** Re-running it against a stack that already
> owns a live cluster makes CloudFormation read phase 1's missing `CfnCluster` as a
> *removal* and delete the cluster, instance groups and all. To switch an existing
> cluster between train and eval, run a **single-phase**
> `cdk deploy --context create_hyperpod_cluster=true --context mode=<train|eval>`, and
> diff the synthesized `AWS::SageMaker::Cluster` first to confirm no instance-group change.

The phase-1 `cdk deploy` (step 4), run directly, is:
```bash
cd training/gr00t/rl/infra

AWS_REGION=<region> AWS_DEFAULT_REGION=<region> CDK_DEFAULT_REGION=<region> \
  CDK_DEFAULT_ACCOUNT=<AWS_ACCOUNT_ID> cdk deploy GR00TRLHyperPodEKSStack \
  --context compute_backend=hyperpod-eks \
  --context vpc_id=<VPC_ID> \
  --context s3_data_bucket=<S3_DATA_BUCKET> \
  --context image_uri=<AWS_ACCOUNT_ID>.dkr.ecr.<region>.amazonaws.com/<repo>:<tag> \
  --context fsx_subnet_id=<FSX_SUBNET_ID> \
  --context kubernetes_version=<KUBERNETES_VERSION> \
  --context hyperpod_ami_id=<HYPERPOD_AMI_ID> \
  --context create_hyperpod_cluster=false \
  --context num_rollout_workers=8 \
  --context envs_per_worker=8 \
  --context training_plan_arn=<TRAINING_PLAN_ARN> \
  --require-approval never
```
Required `--context`: `compute_backend=hyperpod-eks`, `vpc_id`, `s3_data_bucket`,
`image_uri`, `fsx_subnet_id`, `kubernetes_version`, and `hyperpod_ami_id`.
The phase-1 command above deliberately omits the HyperPod cluster; use the deploy
script to install the dependencies and perform phase 2. Optional overrides (with defaults):
- `--context num_rollout_workers=8`
- `--context learner_instance_type=ml.p5.48xlarge`
- `--context rollout_instance_type=ml.g6e.8xlarge`
- `--context fsx_capacity_gib=1200`
- `--context training_plan_arn=<TRAINING_PLAN_ARN>` (omit ⇒ learner runs on-demand)

### 3. Post-deploy verification (read-only)

```bash
# HyperPod cluster InService
aws sagemaker describe-cluster --cluster-name gr00t-rl-hyperpod \
    --region <region> --query 'ClusterStatus'

# Nodes joined EKS with sagemaker.amazonaws.com/* labels + our node-role labels
kubectl get nodes -L sagemaker.amazonaws.com/node-health-status,node-role
#   expect: 1x node-role=learner, 8x node-role=rollout, health-status=Schedulable

# HyperPod chart landed
kubectl get ns aws-hyperpod
kubectl get pods -n kube-system | grep -Ei 'device-plugin|efa|health|training-operator'

# KubeRay >= 1.2.0
kubectl get deploy -n kuberay-system kuberay-operator \
  -o jsonpath='{.spec.template.spec.containers[0].image}'; echo

# RayCluster pods scheduled + FSx mount
kubectl get pods -n training -o wide
HEAD=$(kubectl get pods -n training -l ray-role=head -o name | head -1)
kubectl exec -n training "$HEAD" -- ls /mnt/fsx/third_party/
kubectl exec -n training "$HEAD" -- nvidia-smi
```

### 4. Create the entrypoint ConfigMap / monitor / teardown

The entrypoint ConfigMap is created by CDK (region 10b, byte-for-byte from the eks
path). Monitoring and teardown are IDENTICAL to the `deploy-eks-training` skill —
see its "Monitor Training" and "Teardown" sections. Additional teardown step:
`aws sagemaker delete-cluster --cluster-name gr00t-rl-hyperpod` before `cdk destroy`.

## Architecture

```
EKS Cluster (gr00t-rl-hyperpod-eks)  ← control plane / orchestrator (1:1 with HyperPod)
│  add-ons: VPC CNI (aws-node), CoreDNS  [standard EKS, still required]
│  HyperPod Helm chart in kube-system → aws-hyperpod ns
│    (device+EFA plugins, Kubeflow training operator, health agent, DHC RBAC, job-auto-restart)
│  KubeRay operator >= 1.2.0 (kuberay-system)
│
SageMaker HyperPod cluster (gr00t-rl-hyperpod)  ← contributes worker compute
├── Learner instance group: ml.p5.48xlarge ×1  [Flexible Training Plan]
│     label node-role=learner  → Ray Head + FSDP Actor (8× H100, 32× EFA)
└── Rollout instance group: ml.g6e.8xlarge ×8   [on-demand — g6e not plan-eligible]
      label node-role=rollout  → Ray Workers (Isaac Sim rollout)
│
NodeRecovery=Automatic + node_provisioning_mode=Continuous → self-healing nodes
Storage: FSx for Lustre (PERSISTENT_2) ←→ S3 via DRA, mounted /mnt/fsx via FSx CSI
```
HyperPod EC2 uses its own **DLAMI** (owns the NVIDIA driver). Nodes register as
ordinary EKS worker nodes; the RayCluster manifest schedules **unchanged** because
the instance groups carry the same `node-role` labels the manifest already selects
on. The single manifest delta vs the eks path is a toleration for the
`sagemaker.amazonaws.com/node-health-status` taint (no-op on healthy nodes).

## Timing Profile

| Phase | Duration |
|-------|----------|
| Quota increase (g6e, support case) | hours–days (human-gated) |
| create-training-plan reservation start | within ~30 min of window, subject to availability |
| cdk deploy (EKS + FSx + CfnCluster) | ~25-30 min |
| HyperPod node provisioning + join | a few min after Helm chart present |
| Per-PPO-iteration + eval timings | same as eks path (see `deploy-eks-training` SKILL) |

## Known Hiccups / Gotchas

**Read this section before deploying.** Captured from AWS docs + the phase-08 session.

### First-real-deploy findings (synth was clean each time — validate at DEPLOY, not just synth)

These were caught on the first real deploy. Every one passed `cdk synth`; the
`AWS::SageMaker::Cluster` resource failed at CREATE time (some as late as ~18 min
in). All are now fixed in `hyperpod_eks_stack.py`.

1. **Execution role needs custom-VPC EC2 permissions.** With `vpc_config` set
   (mandatory for EKS orchestration), `AmazonSageMakerClusterInstanceRolePolicy`
   alone (CloudWatch/S3/SSM, **no EC2**) causes `AWS::SageMaker::Cluster` CREATE to
   fail ~18 min in with *"Unable to retrieve subnets ... has all the permissions
   required to create a cluster"* — SageMaker uses the role to resolve the customer
   VPC's subnets/ENIs. **Fix:** add
   `ec2:CreateNetworkInterface`, `CreateNetworkInterfacePermission`,
   `DeleteNetworkInterface`, `DeleteNetworkInterfacePermission`,
   `DescribeNetworkInterfaces`, `DescribeVpcs`, `DescribeDhcpOptions`,
   `DescribeSubnets`, `DescribeSecurityGroups`, `DescribeAvailabilityZones` to the
   instance execution role (per AWS doc `sagemaker-hyperpod-prerequisites-iam.html`,
   *"Additional permissions for using SageMaker HyperPod with Amazon VPC"*).

2. **LifeCycleConfig is mandatory on EVERY instance group** for EKS-orchestrated
   (and `node_provisioning_mode=Continuous`) clusters — CREATE fails
   *"LifeCycleConfig is required for instance group `<name>`"*. Provide an
   S3-hosted `on_create.sh` (`SourceS3Uri` + `OnCreate`). For EKS orchestration,
   node-join is handled by the `HYPERPOD_LINUX` access entry, so a minimal
   succeed-and-exit `on_create.sh` suffices. This repo stages it to
   `s3://<S3_DATA_BUCKET>/hyperpod/lifecycle/on_create.sh` (deploy-script step 2).

3. **The instance role's managed policy only reads `sagemaker-`-prefixed S3
   buckets.** `AmazonSageMakerClusterInstanceRolePolicy` grants S3 read only to
   buckets named `sagemaker-*`. If your lifecycle script (or data) lives in a
   bucket NOT named `sagemaker-*`, node bootstrap fails fetching it. **Fix:** either
   host it in a `sagemaker-`-prefixed bucket, OR grant the role explicit
   `s3:GetObject`/`s3:ListBucket` for your bucket/prefix (the stack does the latter
   for `<S3_DATA_BUCKET>` + the `hyperpod/lifecycle/*` prefix).

4. **Proven working (not a blocker):** the mandatory HyperPod dependencies Helm
   chart installs into `kube-system` and creates the immutable `aws-hyperpod`
   namespace; the new EKS control plane comes up ACTIVE cleanly. Note that the
   `helm` CLI may not be pre-installed on the deploy host — install it before the
   Helm step.

**SMOKE TEST OUTCOME (after the three fixes above): CORE PASS.** The `CfnCluster`
reached `CREATE_COMPLETE` (~34 min), went `InService`, and — the key proof — the
8 `ml.g6e.8xlarge` HyperPod nodes **attached to the new EKS control plane as Ready
Kubernetes nodes** (`hyperpod-i-*`, labeled `node-role=rollout`). `node_recovery=
Automatic` confirmed in the deployed template. The following runtime gotchas were
then hit (nodes joined but stayed Unschedulable) — none is an attach failure:

5. **Device-plugin images need the chart's region (`--set global.region`).** The
   chart's `global.region` defaults to `""`, so the `aws-efa-k8s-device-plugin`
   subchart falls back to the **us-west-2** EKS ECR (`602401143452.dkr.ecr.us-west-2
   ...`) → `ImagePullBackOff` ("no basic auth credentials") in any other region.
   **Fix (applied to `deploy-hyperpod-eks.sh` step 4):** `helm upgrade --install ...
   --set global.region="$REGION"`. NOTE: fix is committed but **not yet re-validated
   on a live deploy** — confirm the EFA/GPU plugin pods reach Running on the next run.
6. **VPC CNI must run on HyperPod nodes or the GPU device-plugin can't start.**
   Observed `nvidia-device-plugin` `FailedCreatePodSandBox: failed to find plugin
   aws-cni in /opt/cni/bin` → `nvidia.com/gpu` never becomes allocatable → the
   `sagemaker.amazonaws.com/node-health-status=Unschedulable:NoSchedule` health taint
   never clears. Ensure `aws-node` (VPC CNI DaemonSet) schedules on the HyperPod nodes
   (tolerating that taint) so the CNI binary is installed. Needs live-deploy
   validation; exact remediation (toleration patch vs addon config) TBD.
7. **`ml.p5.48xlarge` on-demand capacity is scarce.** With `NodeProvisioningMode=
   Continuous`, the cluster reports **`InService` with the learner at 0/1** and keeps
   seeking p5 capacity silently (no `FailureMessage`). Quota `L-8762A75F=1` being
   granted does NOT guarantee capacity. **A Flexible Training Plan is the reliable p5
   path**; on-demand may never fill. (g6e rollout filled 8/8 fine.)
8. **Cluster deletion can hang 1h+ and time out CloudFormation.** `cdk destroy` may
   leave the stack `DELETE_FAILED` ("Exceeded attempts to wait" / NotStabilized),
   especially if Continuous provisioning was mid-flight. GPU instances terminate
   quickly (verify `describe-instances --instance-ids <ids>` → `InvalidInstanceID.
   NotFound`), but the SageMaker cluster resource lingers `Deleting`, blocking the
   EKS+FSx cleanup behind it. **Mitigation:** scale instance groups to 0 (or explicit
   `aws sagemaker delete-cluster`) BEFORE `cdk destroy`; re-issue `delete-stack` after
   the cluster clears; open a support case if it never leaves `Deleting`.
9. **SageMaker-managed HyperPod instances don't show in `describe-instances` by
   instance-type filter** — use `aws sagemaker list-cluster-nodes` (or
   `describe-instances --instance-ids <exact ids>`) for authoritative EC2 state.

10. **Teardown ENI-perm race (cluster hangs ~14h in Deleting).** On `cdk destroy`, CFN
   removed the execution role's EC2 policy BEFORE the cluster delete finished — but SageMaker
   deletes the cluster's VPC ENIs asynchronously with that role, so it lost
   `ec2:DeleteNetworkInterface` mid-teardown and hung ("Failed to delete Network Interfaces
   because ... does not have permission to perform ec2:DeleteNetworkInterface"). FIX (in-stack):
   the VPC/ENI perms are an explicit `iam.Policy` and the CfnCluster `add_dependency` on it, so
   CFN deletes the cluster (and its ENIs) first. HOTFIX for an already-stuck teardown: re-grant
   out-of-band — `aws iam put-role-policy --role-name <exec-role> --policy-name teardown-eni-unblock
   --policy-document '{...ec2:DeleteNetworkInterface/DeleteNetworkInterfacePermission...}'` — the
   in-flight Deleting retry then completes. Cluster may sit in `Failed` ("Instance group deletion
   failed, please retry") — that's transient; re-run `delete-cluster` and it proceeds.

   **Second-stage stall (stack `DELETE_FAILED` on kubectl custom resources).** Once the SageMaker
   cluster is gone, the CFN stack can still fail to delete if the EKS cluster was already removed
   out-of-band during the saga: the CDK `Custom::AWSCDK-EKS-KubernetesResource` / `-HelmChart`
   resources (RayCluster, PV/PVC, StorageClass, namespace, ConfigMap, KubeRay chart) run
   `aws eks update-kubeconfig` against a cluster that no longer exists → exit 255 → `DELETE_FAILED`.
   The underlying K8s objects already died with the cluster; only CFN bookkeeping is stuck. FIX:
   retry `delete-stack --retain-resources <ids>` and loop — CFN attempts these in dependency order,
   so retain each batch that flips to `DELETE_FAILED`, retry, repeat (RayCluster/ConfigMap/PVC →
   PV/namespace → StorageClass). Retained resources are marked `DELETE_SKIPPED` (safe — they're
   gone). After the last kubectl resource is skipped, the real resources (FSx ~5-10 min, then the
   VPC-attached kubectl-provider Lambda whose ENI cleanup takes ~15-20 min, then IAM/SGs) delete
   normally to `DELETE_COMPLETE`. The exec role + its temp inline ENI policy are deleted with the
   stack — no separate cleanup needed.

11. **Helm deps MUST exist BEFORE the HyperPod cluster is created (two-phase deploy).** On a
   redeploy (after the smoke test), the `CfnCluster` CREATE failed and rolled the whole stack back
   with: *"The Amazon EKS orchestrator cluster ... is missing one or more required dependencies.
   For guidance ... install-packages-using-helm-chart"* → `NotStabilized`. SageMaker now validates
   at cluster-CREATE time that the HyperPod **dependencies Helm chart** is already installed in the
   EKS cluster. Our original flow installed that chart in the deploy SCRIPT *after* `cdk deploy` —
   but `cdk deploy` blocks on the `CfnCluster`, so the chart install never ran in time. (The Phase
   08 smoke test only worked because the cluster then CREATE'd *without* the deps and the chart was
   added afterward; AWS has since tightened the precheck so that path now hard-fails.) **FIX
   (two-phase deploy):** the stack gates the `CfnCluster` behind a `create_hyperpod_cluster` context
   flag (default true). The deploy script now: (STEP 3) `cdk deploy --context
   create_hyperpod_cluster=false` → EKS + FSx + KubeRay + RayCluster, **no** cluster; (STEP 4)
   `helm upgrade --install` the HyperPod deps chart (`--set global.region`); (STEP 6) KubeRay bump;
   (STEP 7) `cdk deploy --context create_hyperpod_cluster=true` → adds the cluster, deps now present
   → it stabilizes. This matches AWS's documented order (EKS → deps chart → HyperPod cluster). The
   RayCluster CR does not depend on the cluster, so it applies in phase 1 (pods Pending until nodes
   join in phase 2). A rollback here is clean (the EKS cluster still exists, so the kubectl-managed
   resources delete normally — no dead-cluster `--retain-resources` loop needed).

12. **Instance role needs ECR pull — the REAL device-plugin blocker (supersedes #5).** Once nodes
   joined, `aws-node` (VPC CNI), the EFA plugin, and the nvidia plugin all `ImagePullBackOff` with
   *"no basic auth credentials"* — pulling from BOTH the EKS-managed `602401143452` registry (any
   region) AND our own app image. Cause: `AmazonSageMakerClusterInstanceRolePolicy` grants **zero
   `ecr:*` actions**, so the kubelet ECR credential provider has no token to present. Finding #5
   (`--set global.region`) was a **red herring** — the EFA image pulls fine from us-west-2 once ECR
   auth works cross-region. **FIX:** attach `AmazonEC2ContainerRegistryReadOnly` to the instance role
   (now in-stack). Live-validated: after adding it + restarting the stuck pods, EFA/nvidia plugins
   went `Running`.

13. **Instance role needs `AmazonEKS_CNI_Policy` or the CNI never starts.** With ECR fixed, `aws-node`
   still crash-looped at *"Checking for IPAM connectivity"* and every pod sandbox failed
   *"failed to find plugin aws-cni in /opt/cni/bin"* → `nvidia.com/gpu` never became allocatable.
   Cause: the ipamd needs EC2 ENI/IP-management perms (`AmazonEKS_CNI_Policy`), which standard EKS
   managed nodegroups attach to the node role but the HyperPod instance role lacks. **FIX:** attach
   `AmazonEKS_CNI_Policy` (now in-stack). Live-validated: `aws-node` reached `2/2`, `nvidia.com/gpu=1`.

14. **Deep health checks starve single-GPU eval nodes (disable for eval).** `on_start_deep_health_checks
   =["InstanceStress",...]` spawns a **DCGM diagnostic pod that reserves `nvidia.com/gpu=1`** — the
   only GPU on a g6e node — so the Ray head/worker stay `Pending` ("Insufficient nvidia.com/gpu"),
   and `InstanceConnectivity` has no peer to test. The health agent also holds the
   `sagemaker.amazonaws.com/node-health-status:NoSchedule` taint until checks pass; since this stack
   has **no untainted system nodegroup**, that also strands `coredns`/`fsx-csi`/`kuberay-operator`
   (all Pending → DNS + FSx + Ray operator down). **FIX:** `on_start_deep_health_checks=[]` in eval
   mode (in-stack); kept for train. Live workaround on the running cluster: `kubectl taint nodes …
   node-health-status:NoSchedule-` + delete the `dcgm-*` pods in `aws-hyperpod` to free the GPU.
   **Consider a small untainted system nodegroup** for coredns/operators on future train deploys.

   > **Eval outcome (this run):** with #12–#14 applied live, the RayCluster head+worker scheduled,
   > FSx mounted, and `rlinf_ext: Registration complete` logged on BOTH head and worker against the
   > **sync** RLinf checkout — validating the version-agnostic `rlinf_ext` fix. The eval episodes
   > themselves then hit an **unrelated Isaac Sim crash** (`omni.usd::newStage` fatal in the EnvWorker)
   > — a simulation/USD-stage issue, not a stack or rlinf_ext problem. **Caution:** the head pod stays
   > `Running` after such a crash, so a crashed eval will burn g6e indefinitely — add a liveness/log
   > watch or a max-runtime guard before leaving an eval unattended.

15. **HyperPod DLAMI driver (595.71.05) is too new for Isaac Sim 5.1 → RTX renderer crashes on the
   STOCK DLAMI (RESOLVED by pinning a ≤580 AMI — see #16).** After fixing #12–#14, the eval reached Isaac Sim and then
   crashed identically at `omni::usd::UsdContext::newStage → attachStage → rtx.scenedb` (native
   crash, no graceful error), ~300ms into stage creation, on the rollout (sim) worker. This is NOT a
   graphics-capability problem — live exec on the pod confirmed the graphics stack is fully healthy:
   `NVIDIA_DRIVER_CAPABILITIES=all` propagated, `VK_DRIVER_FILES=/etc/vulkan/icd.d/nvidia_icd.json`,
   `libGLX_nvidia`/`libEGL_nvidia`/`libnvidia-glcore` present, `nvidia-smi` = L40S driver 595.71.05.
   The Isaac Sim kit log itself prints: *"The recommended drivers: 535.161.07 … The latest driver
   version may also work but is not fully tested."* The DLAMI ships **595.71.05** — a huge jump beyond
   Isaac Sim 5.1's tested range — and the RTX renderer segfaults during scene/stage setup. The SAME
   image + byte-identical pod spec runs fine on the eks path (`AL2023_X86_64_NVIDIA` AMI, older/tested
   driver). Cameras have no CPU render fallback, so RTX is mandatory → the eval cannot complete on the
   current HyperPod DLAMI. **Options (none quick):** (a) run the eval on the eks path (works today,
   produced all prior results) and reserve HyperPod for compute-only training legs; (b) pin/downgrade
   the node driver to ~535 via a custom AMI or lifecycle script (fights the DLAMI; risky/unsupported);
   (c) an Isaac Sim build that supports driver 595 (requires an image rebuild). `NVIDIA_DRIVER_
   CAPABILITIES=all` is kept in the stack as correct practice but does NOT resolve this. **Confirm on
   a live pod** with: `nvidia-smi` (driver version), and the kit log at
   `/isaac-sim/kit/logs/Kit/Isaac-Sim/5.1/*.log` (grep `gpu.foundation.plugin` for the recommended-
   driver line + look for the native crash right after `rtx.scenedb.plugin` init).

16. **FIX for #15 — pin an Isaac-Sim-compatible AL2023 HyperPod AMI (driver ≤580) via `image_id`.**
   The stack exposes a `hyperpod_ami_id` context (→ `ImageId` on both instance groups; deploy script:
   `HYPERPOD_AMI_ID=…`). The known-good driver ceiling is **580** (the EKS-optimized `AL2023_NVIDIA`
   path runs 580.159.03 and renders fine; 595 crashes). HyperPod publishes **versioned public base
   AMIs** — an older AL2023 build predating the 595 bump ships driver **580.159.04** and is
   Isaac-Sim-compatible while staying on AL2023 (closest match to the working eks path). **This is
   repeatable for future users** — the procedure is generic, only the specific AMI id is ephemeral:

   1. **Find a compatible base AMI.** List HyperPod EKS AMIs for your K8s version across regions:
      `aws ec2 describe-images --region <R> --filters "Name=name,Values=*HyperPod*EKS*<k8s>*x86_64*Amazon Linux 2023*" --query "reverse(sort_by(Images,&CreationDate))[].[CreationDate,ImageId,Name]"`.
      Older AL2023 datestamps are deregistered from some regions over time but often survive in others.
      Confirm the driver is ≤580 by launching a cheap throwaway instance from it and reading
      `modinfo nvidia`/`dkms status`/`rpm -qa | grep nvidia` (serial console via
      `get-console-output --latest`), then terminate it. (The AL2 `2025080407` stock build is driver
      **550** and is the AWS-*documented* one, if AL2 is acceptable instead of AL2023.)
   2. **Get it into your region.** Direct cross-region `copy-image` of a HyperPod public AMI FAILS
      ("do not have permission to access the storage of this ami" — snapshots aren't copy-permitted).
      Workaround = HyperPod's supported "custom AMI from a base" flow: `run-instances` from the base
      AMI (any cheap type) → `create-image` (you now own the snapshots) → `copy-image` your owned AMI
      into the target region → terminate the throwaway instance.
   3. **Pin it.** Deploy with `--context hyperpod_ami_id=<your-region-ami>` (or `HYPERPOD_AMI_ID=…`
      env for the deploy script). Both instance groups launch on that AMI → driver 580 → Isaac Sim
      renders.

   **Caveat (durability):** specific AMI datestamps/ids get deprecated by AWS for CVEs, so a future
   user must re-run step 1 to find a *currently-available* ≤580 AL2023 build — do not hardcode an id.
   The durable facts are: driver ≤580 works / 595 crashes, and the launch→create-image→copy copy-perm
   workaround. Longer term this goes away if Isaac Sim gains driver-595 support or HyperPod exposes a
   driver/AMI choice on newer GPU families.

   **Durable fallback (when no ≤580 AL2023 base is left in any region):** don't depend on an old base
   surviving — instead build a custom AMI from the *current* AL2023 HyperPod base and replace its
   driver: launch it, `dnf remove` the 595 `kmod-nvidia*`/`nvidia-driver*` packages and install the
   580 branch (or `nvidia-ctk`-managed 580 dkms), rebuild the module, `create-image`, and pin that.
   Or, if AL2 is acceptable, use the AWS-*documented* AL2 `2025080407` stock build (driver 550). Keep
   the driver ≤580; that's the only hard requirement.

   **Status: VALIDATED.** With the driver-580 AL2023 AMI pinned, the full N=64 eval ran to completion
   on HyperPod (`eval/success_once=0.78125` over 64 trajectories, full 256-step episodes) — Isaac Sim
   rendered past `newStage` with no crash, confirming driver 580 as the fix.

### Standing gotchas

1. **QUOTA (the hard blocker).** Both `for cluster usage` quotas start at `0.0`.
   - `ml.p5.48xlarge for cluster usage` = code **`L-8762A75F`** — usually approved fast.
   - `ml.g6e.8xlarge for cluster usage` = code **`L-69F95BD9`** — typically needs a **support case** (GPU scarcity). **Deploy is blocked until g6e > 0.** The deploy script aborts in preflight if either is below required.

2. **REGION.** The CLI defaults to `us-east-1`, but all resources here live in
   `<region>`. You MUST export `CDK_DEFAULT_REGION` / `AWS_REGION` /
   `AWS_DEFAULT_REGION` = `<region>` AND `CDK_DEFAULT_ACCOUNT`, or CDK VPC lookup
   fails with **"Could not find any VPCs"**. This was the only "synth bug" — an env
   issue, not a code one.

3. **MANDATORY HyperPod Helm chart.** Cluster creation is useless (nodes have no
   device/EFA plugins or health agent) without the HyperPod Helm chart
   (`aws/sagemaker-hyperpod-cli` → `helm_chart/HyperPodHelmChart`) pre-installed into
   `kube-system`. It is auto-installed **only** via the CloudFormation/console path,
   **NOT** via the API/CDK path — so our CDK path REQUIRES the manual Helm step
   (in the deploy script, deliberately NOT wired through CDK). It creates the
   immutable `aws-hyperpod` namespace.

4. **CAPACITY (hybrid model).** `training_plan_arn` for the p5 learner (create
   out-of-band); **on-demand** for the g6e rollout fleet — g6e.8xlarge is **NOT**
   training-plan-eligible (only g6.xlarge/g6.4xlarge by request appear on the list;
   not g6e). The "single reservation for the whole heterogeneous cluster" ideal is
   not achievable today — documented limitation. The capacity-block rotation pain
   only ever applied to the p5 learner, which IS eligible, so that pain is solved.

5. **DLAMI OWNS THE NVIDIA DRIVER.** The HyperPod DLAMI (July 2026: driver
   580.159.04, max CUDA 13.0, EFA 1.47.0, Lustre 2.15.6) ships the driver, and the
   HyperPod Helm chart ships the GPU/EFA device plugins. The eks-path self-installed
   `nvidia-device-plugin` (eks_kuberay_stack.py region 7) is **omitted** on this path
   (hyperpod_eks_stack.py region 7). Do NOT re-add it — double-install conflicts.
   Container CUDA 12.8 ≤ DLAMI max 13.0 → PASS, no image rebuild.

6. **KubeRay >= 1.2.0.** The CDK stack pins 1.1.0 to mirror the eks path; HyperPod
   node-recovery pod replacement needs KubeRay >= 1.2.0 (evicts + reschedules Ray
   pods on a replaced node so they rejoin the RayCluster). The deploy script bumps
   the operator at the KubeRay step. **Caveat:** HyperPod `job-auto-restart` targets
   Kubeflow PyTorchJob, not RayCluster CRDs — mid-PPO clean rejoin leans on our FSx
   checkpoint/restore, not HyperPod (validate-in-execution).

7. **EKS access entry + auth mode.** The cluster uses
   `authentication_mode=API_AND_CONFIG_MAP` and a **`HYPERPOD_LINUX`** EKS access
   entry for the HyperPod execution role — required for HyperPod nodes to register
   as K8s workers (already wired in the CDK stack, region 2 + 5).

8. **EVAL-PARITY GOAL.** Once deployed, run **3× SFT-model eval + 3× RL-model eval**
   on HyperPod and compare to the eks-path numbers to prove backend parity:
   - SFT Stage 1 pooled ~**97.4%** (N=228)
   - RL Step A: **100 / 93.75 / 85.9 / 78.1** (4-stage)
   Same task/config/checkpoints; only the backend changes.

## Synth Recipe (verify the stack compiles)

Run the offline regression suite from `training/gr00t/rl/infra` after installing
`requirements.txt`. It uses synthetic VPC context and stubbed AWS commands:

```bash
python -m unittest discover -s tests -v
```

From `training/gr00t/rl/infra/` (all four region/account vars exported):
```bash
export CDK_DEFAULT_REGION=<region> AWS_REGION=<region> \
       AWS_DEFAULT_REGION=<region> CDK_DEFAULT_ACCOUNT=<AWS_ACCOUNT_ID>
cdk synth GR00TRLHyperPodEKSStack --context compute_backend=hyperpod-eks \
  --context vpc_id=<VPC_ID> --context s3_data_bucket=<S3_DATA_BUCKET> \
  --context fsx_subnet_id=<FSX_SUBNET_ID> \
  --context kubernetes_version=<KUBERNETES_VERSION> \
  --context hyperpod_ami_id=<HYPERPOD_AMI_ID> \
  --context image_uri=<AWS_ACCOUNT_ID>.dkr.ecr.<region>.amazonaws.com/<repo>:<tag>
# regression guard — the plain eks path must still synth:
cdk synth GR00TRLEKSStack --context compute_backend=eks \
  --context vpc_id=<VPC_ID> --context s3_data_bucket=<S3_DATA_BUCKET> \
  --context image_uri=<AWS_ACCOUNT_ID>.dkr.ecr.<region>.amazonaws.com/<repo>:<tag>
```

## Related Files

- **Deploy script (runbook):** `training/gr00t/rl/infra/deploy-hyperpod-eks.sh`
- CDK stack: `training/gr00t/rl/infra/hyperpod_eks_stack.py`
- App routing: `training/gr00t/rl/infra/app.py` (`elif compute_backend == "hyperpod-eks"`)
- Sibling eks stack (delta baseline): `training/gr00t/rl/infra/eks_kuberay_stack.py`
- EKS entrypoint (reused byte-for-byte): `training/gr00t/rl/docker/entrypoint-eks.sh`
- Sibling skill (monitoring/teardown reuse): `skills/deploy-eks-training/SKILL.md`
