# GR00T RL post-training on AWS

Run reinforcement learning post-training for NVIDIA GR00T N1.5 on the Assemble
Trocar task. The platform uses PPO through RLinf, Isaac Sim for simulation, and a
shared container image across its compute backends.

This guide covers setup and operation. [Architecture](ARCHITECTURE.md) explains
the system design, training flow, and trade-offs.

## Guide map

| Task | Guide |
|---|---|
| Run one small training job end to end | [Quick start](#quick-start) |
| Understand the platform | [Architecture and backend views](ARCHITECTURE.md#backend-architecture-views) |
| Prepare dependencies and assets | [Prerequisites](#prerequisites) and [shared image and data](#prepare-the-shared-image-and-data) |
| Deploy compute | [EKS](#eks-and-kuberay) or [HyperPod](#hyperpod-on-eks) |
| Operate or upgrade a backend | [EKS notes](runbooks/eks.md), [HyperPod notes](runbooks/hyperpod-eks.md), and [EKS versions and upgrades](runbooks/eks-upgrades.md) |
| Start with a small fleet | [Small PPO profile](#small-ppo-profile) on EKS or the [minimal HyperPod example](#minimal-hyperpod-example) |
| Train on one machine | [Single-node PPO profile](#single-node-ppo-profile) (EKS only) |
| Release the learner during rollout collection (experimental) | [HyperPod](runbooks/on-demand-ppo-learner.md) or [EKS with On-Demand or an existing Capacity Block](runbooks/eks-capacity-block-learner.md); read [when it pays off](runbooks/on-demand-ppo-learner.md#when-it-pays-off) first |
| Run rollouts and the learner in different Regions | [Cross-region PPO](runbooks/cross-region-ppo.md) (optional; EKS only) |
| Select or restore a checkpoint | [Checkpoint reference](CHECKPOINTS.md) |
| Monitor a run | [CloudWatch dashboard](MONITORING.md#cloudwatch-operator-dashboard) and [TensorBoard](MONITORING.md#tensorboard) |
| Evaluate and release resources | [Per-stage sweeps](#per-stage-sweeps) and [teardown](#teardown) |
| Look up a deployment setting | [Settings reference](infra/README.md) |
| Review the sample's security defaults | [Security considerations](ARCHITECTURE.md#security-considerations) |
| Diagnose a failure | [Troubleshooting](#troubleshooting) |

## Compute backends

| Backend | `compute_backend` | Compute model | Coverage |
|---|---|---|---|
| EKS + KubeRay | `eks` | Separate learner and rollout node groups | Reference workflow below |
| SageMaker HyperPod on EKS | `hyperpod-eks` | HyperPod instance groups joined to EKS | Managed node recovery and reserved learner capacity |

See the [standard-EKS and HyperPod architecture views](ARCHITECTURE.md#backend-architecture-views)
for preparation, compute, storage and monitoring connections.

The EKS training defaults are one `g6e.48xlarge` learner and four `g6e.8xlarge`
rollout nodes. HyperPod defaults to one `ml.p5.48xlarge` learner and eight
`ml.g6e.8xlarge` rollout nodes. Worker counts are configurable.

Each rollout pod requests 24 vCPUs, 200 GiB RAM, and one GPU. Choose instances
that fit those requests; the configured worker does not fit a `g6e.4xlarge`.

## Quick start

This path runs one PPO iteration on a small EKS fleet (one four-GPU
`g6e.12xlarge` learner and two `g6e.8xlarge` rollout nodes) and saves a
checkpoint. Allow about three hours, of which about one hour uses GPU nodes. A
run of this path cost roughly $40 at On-Demand prices, most of it for the GPU
nodes and the image build; prices vary by Region. It checks that the pipeline
works; one iteration does not improve the policy.

Read the [prerequisites](#prerequisites) first: tools, the CDK CLI version, GPU
quota and outbound access. Each step links to the section that explains it.

```bash
# 1. Environment, CDK bootstrap and data bucket (see Prerequisites)
cd training/gr00t/rl/infra
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
export AWS_REGION='<region>'
export AWS_DEFAULT_REGION="$AWS_REGION" CDK_DEFAULT_REGION="$AWS_REGION"
export CDK_DEFAULT_ACCOUNT="$(aws sts get-caller-identity --query Account --output text)"
export S3_DATA_BUCKET='<your-data-bucket>'
cdk bootstrap "aws://${CDK_DEFAULT_ACCOUNT}/${AWS_REGION}"
aws s3 mb "s3://${S3_DATA_BUCKET}" --region "$AWS_REGION"

# 2. Network, only if you have no suitable VPC (see Optional network bootstrap)
cdk deploy GR00TRLNetworkStack --context compute_backend=network
export VPC_ID='<VpcId output>'
export FSX_SUBNET_ID='<a PrivateSubnetId output in a zone with g6e capacity>'

# 3. Image and data, about 30 minutes (see Prepare the shared image and data)
cdk deploy GR00TRLArtifactsStack --context compute_backend=eks \
  --context artifacts_only=true --context "s3_data_bucket=${S3_DATA_BUCKET}"
./prepare-artifacts.sh --backend eks --region "$AWS_REGION" --bucket "$S3_DATA_BUCKET"
export IMAGE_URI='<image URI with sha256 digest printed by the command above>'

# 4. EKS and FSx without GPU nodes, about 30 minutes (see EKS and KubeRay)
export KUBERNETES_VERSION='1.35'
export EKS_NODE_AMI_RELEASE='<verified-1.35-node-release>'
export EKS_STACK_NAME='GR00TRLEKSStack' EKS_CLUSTER_NAME='gr00t-rl-eks'
export MODE=eval NUM_ROLLOUT_WORKERS=1 EKS_NUM_ROLLOUT_WORKERS=1 EVAL_TOTAL_ENVS=8
export EKS_ROLLOUT_INSTANCE_TYPE=g6e.8xlarge
export EKS_ROLLOUT_SUBNET_IDS="$FSX_SUBNET_ID" EKS_EVAL_LEARNER_SUBNET_IDS="$FSX_SUBNET_ID"
./deploy-eks.sh            # preview
./deploy-eks.sh --execute
# Run the KubeconfigCommand printed in the stack outputs.

# 5. Train: acquires three GPU nodes, about one hour (see Small PPO profile)
./deploy-eks.sh --execute --provision-nodes \
  --context resource_profile=small-node --context mode=train \
  --context num_rollout_workers=2 --context envs_per_worker=2 \
  --context max_epochs=1 \
  --context "train_run_id=quickstart-$(date -u +%Y%m%d-%H%M%S)"
kubectl logs -n training -l ray.io/node-type=head -f

# 6. Release the GPU nodes as soon as training has finished
./deploy-eks.sh --release-nodes --execute
```

Training has finished when the head log prints `TRAINING_RESULT` with
`"exit_code": 0`. The checkpoint is then exported to
`s3://<bucket>/rl-training/results/.../checkpoints/global_step_1/` (see
[training outputs](#training-outputs)). GPU nodes are billed until step 6
confirms that all node groups are empty; repeat the command if it reports nodes
still draining. EKS, FSx and the NAT gateway are billed until
[teardown](#teardown).

Step 4 creates the cluster in evaluation mode because that mode needs no run
settings; the training command in step 5 switches it. From here, run a
[longer training job](#training), [evaluate a checkpoint](#checkpoint-evaluation),
or use [HyperPod](#hyperpod-on-eks).

## Prerequisites

- Python 3.10+ in an isolated environment, AWS CLI v2, `kubectl`, `git`, and
  `jq`. HyperPod also needs `helm` for its dependencies chart; the KubeRay and
  NVIDIA device plugin charts install from [vendored, checksum-verified archives](infra/assets/README.md).
  Docker is needed only for a local image build.
- A current AWS CDK CLI (`npm install -g aws-cdk@latest`): at least 2.1148.0 for
  `aws-cdk-lib` 2.276.0, which a fresh install resolved when this was written.
  `python3 runbook_preflight.py` prints the minimum for your install, and the
  deploy wrappers run the same check at preview and execute time.
- AWS credentials with permissions to deploy the stacks, and sufficient GPU
  quotas for the chosen fleet. EKS uses EC2 quotas; HyperPod uses separate
  SageMaker cluster-usage quotas. Quota does not guarantee capacity.
- A VPC with private subnets and outbound access through NAT. EKS and HyperPod
  require subnets in at least two availability zones. Choose subnets that support
  the required services and instance types.
- An S3 data bucket in the same region as ECR, the VPC, and FSx.
- A Region where AWS CodeBuild supports Linux container builds, because the
  image and staged data are prepared there. Not every Region does; the
  artifacts stack fails at deployment if the Region lacks it.

For G-family EKS nodes, check **Running On-Demand G and VT instances**
(`L-DB2E81BA`). Eight `g6e.8xlarge` nodes need 256 vCPUs; include a G-family
learner in that quota total. Request increases before scheduling a run.

Commands run from `training/gr00t/rl/infra` unless a different directory is
shown. Step 1 of the [quick start](#quick-start) creates the Python
environment, exports the Region, account and bucket variables used throughout
this guide, bootstraps CDK once per account and Region, and creates the data
bucket. Without deployment context the app prints an expected "No stack
selected" note during bootstrap.

### Optional network bootstrap

If you need a VPC, deploy the separate network stack:

```bash
cdk deploy GR00TRLNetworkStack --context compute_backend=network
```

Its outputs include `VpcId` and private subnet IDs. Optional contexts are
`network_azs`, `vpc_cidr`, and `network_nat_gateways`. The default is one NAT
gateway across two AZs; use two for one per AZ. This stack is persistent and
termination-protected, and NAT charges continue independently of training.

### Runtime asset access

Simulation nodes need outbound HTTPS to:

- `omniverse-content-production.s3-us-west-2.amazonaws.com`
- `api.lightwheel.net`
- `api-s3-assets.lightwheel.net`

The trocar assets are marked CC-BY-NC-4.0; review their upstream terms before
reuse. The Lightwheel SDK and its hosted asset services are separate dependencies.

[`capacity-probe.sh`](infra/capacity-probe.sh) can check EC2 launch capacity in a
subnet. It launches short-lived instances; it is not a permission-only dry run.

## Prepare the shared image and data

Both backends share a persistent artifacts stack. It owns the ECR repository
and the `GR00T-RL-Pipeline` CodeBuild project. The compute stacks consume the
resulting image and staged bucket.

```bash
export BACKEND=eks  # or hyperpod-eks

cdk deploy GR00TRLArtifactsStack \
  --context "compute_backend=${BACKEND}" \
  --context artifacts_only=true \
  --context "s3_data_bucket=${S3_DATA_BUCKET}"

./prepare-artifacts.sh --backend "$BACKEND" --region "$AWS_REGION" \
  --bucket "$S3_DATA_BUCKET"

export IMAGE_URI='<resolved-image-uri-with-sha256-digest>'
```

`s3_data_bucket` is required for every `eks` and `hyperpod-eks`
synthesis, including `artifacts_only=true`, which skips compute construction
even when an image URI is set. The wrapper waits for CodeBuild, checks the image
and staging result, then prints the resolved image URI. Use that digest.

The staging pipeline clones pinned dependencies, applies the RLinf `_broadcast`
patch, downloads the model, and writes `_STAGING_COMPLETE` after successful upload.
It stages the RL model `GR00T-N1.5-RL-Rheo-AssembleTrocar` by default. For an
SFT-to-RL experiment, stage the SFT model separately and select its FSx directory
with `model_path` (or `MODEL_PATH` in the HyperPod deploy wrapper).

See [starting checkpoint files](CHECKPOINTS.md#starting-checkpoint-files) for the
task export's directory layout, a staging example, and the distinction between
SFT inputs and training checkpoints used for recovery.

To refresh data, rerun the wrapper with `--mode data`. After editing local pins,
patches, or workflows, redeploy `GR00TRLArtifactsStack` first: CodeBuild uses the
source asset captured at synthesis time.

For a local image build, run `scripts/build_unified_and_push.sh --region <region>`
from `training/gr00t/rl`, then use its image digest with the staging workflow.

Staging uses fixed Git commits of RLinf and i4h-workflows; see
[RLinf and workflow revisions](ARCHITECTURE.md#rlinf-and-workflow-revisions).

## Deploy

Use the matching backend workflow. Both consume the shared image and staged data.

### EKS and KubeRay

Use Kubernetes `1.35` for new deployments. Pin a matching AL2023 NVIDIA node
release after checking its regional availability and driver compatibility.
See [image selection and upgrades](runbooks/eks-upgrades.md).

Export the variables and run the two `deploy-eks.sh` commands shown in step 4
of the [quick start](#quick-start).

The first command previews deployment. The second verifies AWS identity, image,
add-on availability and any existing foundation, then deploys EKS, FSx and node
groups with desired size zero. EKS and FSx still incur charges. Use distinct
stack and cluster names for an isolated deployment.

Run the stack's `KubeconfigCommand` output to configure access. Operator and Ray
pods remain Pending until nodes are requested. The evaluation controller below
acquires compute, runs stages and releases it. `prepare-artifacts.sh --deploy`
uses the same workflow with its verified image: arguments after `--` go to
`deploy-eks.sh`; do not repeat `image_uri` or `compute_backend`. Add
`--provision-nodes` only to start the workload directly.

### HyperPod on EKS

HyperPod uses the same image and FSx data, with separate learner and rollout
instance groups. In training mode the learner can use a Flexible Training Plan;
the configured rollout fleet uses on-demand capacity.

Check these quotas before deployment; they may be zero in a new account.
A g6e increase can require a support case. Create a Flexible Training Plan
separately from CDK and set `TRAINING_PLAN_ARN` to its ARN. Without it, the p5
learner uses on-demand capacity and needs the quota below.

| Quota | Code | Required count |
|---|---|---|
| `ml.p5.48xlarge` cluster usage | `L-8762A75F` | 1 for an on-demand learner; a training plan uses reserved-capacity quota |
| `ml.g6e.8xlarge` cluster usage | `L-69F95BD9` | Rollout count in train mode; rollout count + 1 in eval mode |

The following pins are required for synthesis, dry-run, and execution:

| Environment variable | CDK context | Selection |
|---|---|---|
| `FSX_SUBNET_ID` | `fsx_subnet_id` | Private FSx/learner subnet; match the plan's reserved AZ when using a training plan |
| `KUBERNETES_VERSION` | `kubernetes_version` | Use `1.35` for new clusters (minimum `1.34`); preserve the deployed minor on routine updates |
| `HYPERPOD_AMI_ID` | `hyperpod_ami_id` | Regional AMI verified with that Kubernetes minor and the Isaac Sim image |

This backend was tested with EKS `1.35`, kubelet `1.35.2` and NVIDIA driver
branch 580 (`580.159.04` and `580.167.08`) on AL2023 HyperPod AMIs. AMI IDs
differ by Region and newer builds can carry a newer driver branch, so check
`nvidia-smi` on the first node. HyperPod quotas ("for cluster usage") are
separate per Region. The deploy script checks only that an AMI is pinned; verify
its driver and kubelet using the
[HyperPod runbook](runbooks/hyperpod-eks.md).
Upgrade existing clusters one minor at a time, aligning node images and add-ons
at each step.

```bash
export VPC_ID='<vpc-id>'
export FSX_SUBNET_ID='<private-subnet-id>'
export KUBERNETES_VERSION='1.35'  # New clusters; plan existing-cluster upgrades separately.
export HYPERPOD_AMI_ID='<compatible-regional-ami-id>'
export MODE=train NUM_ROLLOUT_WORKERS=8 ENVS_PER_WORKER=8
export TRAIN_RUN_ID="training-$(date -u +%Y%m%d-%H%M%S)" MAX_EPOCHS=2
# For a reserved learner:
# export TRAINING_PLAN_ARN='<training-plan-arn>'

./deploy-hyperpod-eks.sh
./deploy-hyperpod-eks.sh --execute
```

The first command runs preflight checks. The second asks for confirmation and
performs two deployment passes: EKS/FSx/operators first, then the HyperPod cluster
after its Helm dependencies are installed.

**Use this script only for initial creation.** Its first pass omits the HyperPod
resource; rerunning it against an existing cluster requests that cluster's
deletion. For updates, use a single CDK pass with `create_hyperpod_cluster=true`,
preserve the deployment contexts, and review the instance-group diff.
Groups created without an explicit `ImageId` need a separate migration plan.

`prepare-artifacts.sh` prepares HyperPod artifacts and hands off to this runbook.
Its automatic `--deploy` and trailing CDK arguments are EKS-only.

#### Minimal HyperPod example

With the prerequisites, artifacts and placement pins above prepared, configure
the four-GPU example and preview it:

```bash
export MODE=train RESOURCE_PROFILE=small-node LEARNER_INSTANCE_TYPE=ml.g6.24xlarge
export NUM_ROLLOUT_WORKERS=2 ENVS_PER_WORKER=2 MAX_EPOCHS=2
export MODEL_PATH='/mnt/fsx/models/<matching-SFT-model-directory>'
export TRAIN_RUN_ID="training-small-$(date -u +%Y%m%d-%H%M%S)"
unset TRAINING_PLAN_ARN
./deploy-hyperpod-eks.sh
```

This selects four L4 learner ranks, micro-batch size 4 and save interval 1.
After reviewing the preview, add `--execute` for initial creation only; use the
update procedure above for an existing HyperPod cluster. Omitting the learner
override selects four L40S GPUs on `ml.g6e.12xlarge` with micro-batch size 8;
both learners have completed this example on HyperPod.
By default the learner and the rollout nodes share the FSx subnet, so choose a
subnet in an Availability Zone that offers both instance types
(`aws ec2 describe-instance-type-offerings --location-type availability-zone`
lists them per zone); not every zone with L40S instances also has L4 instances.
Preflight checks the selected hardware and HyperPod quotas; a quota grant does
not establish capacity. `MAX_EPOCHS` bounds steps; keep a separate deadline for
releasing compute.

## Train and evaluate

The commands below retain the environment exported during deployment. HyperPod's
wrapper exposes `MODE=train|eval`; its evaluation lifecycle is described below.

### Training

Run a two-iteration pipeline check:

```bash
./deploy-eks.sh --execute --provision-nodes \
  --context mode=train \
  --context "train_run_id=ppo-check-$(date -u +%Y%m%d-%H%M%S)" \
  --context num_rollout_workers=4 \
  --context rollout_instance_type=g6e.8xlarge \
  --context envs_per_worker=8 \
  --context max_epochs=2
```

The default save interval is two iterations, so this produces `global_step_2`.
The run ID keeps outputs separate and makes the head wait for teardown after
training exits. `max_epochs` limits steps, not AWS capacity; set a separate
teardown deadline, for example with
[`watchdog-hard-deadline.sh`](infra/watchdog-hard-deadline.sh), which scales the
cluster's node groups to zero at a fixed time. Use `envs_per_worker=8` on L40S rollout nodes (the default of
32 exceeded memory); `--context "model_path=<fsx-model-dir>"` trains from SFT.

After a provisioning deploy, the wrapper reconciles node-group sizes with the
template and recreates RayCluster pods whose spec no longer matches, so an idle
foundation can switch from evaluation to training. It refuses to deploy over
running nodes. For another run, release them with
`./deploy-eks.sh --release-nodes --execute` (EKS and FSx keep billing), then
provision with a new `train_run_id`: a finished ID does not restart training,
and a failed or interrupted one reports `TRAINING_RECOVERY_REQUIRED`. See
[repeated runs](runbooks/eks.md#train-or-evaluate) for previews and timeouts.

The default learner is an on-demand `g6e.48xlarge`. A p5 Capacity Block needs
both `learner_instance_type=p5.48xlarge` and an existing
`capacity_reservation_id`; deployment does not purchase one. The wrapper checks
the learner's GPUs, CPU and memory against the profile, not its availability.

`--context learner_capacity_mode=spot` requests the learner node as a Spot
Instance, which can be available and cheaper when On-Demand capacity is not.
EC2 can reclaim a Spot node with a two-minute notice; training then stops and
the run reports `TRAINING_RECOVERY_REQUIRED` when its pod returns, so resume it
from the last exported checkpoint. Use Spot for short runs and save
checkpoints often. It applies to always-on training only; rollout nodes stay
On-Demand, and the account needs Spot quota for the learner's vCPUs.

The experimental [EKS learner lifecycle](runbooks/eks-capacity-block-learner.md)
releases the learner between updates, on On-Demand capacity or an existing
Capacity Block. It has run two PPO rounds across two Regions on standard EKS
with G-family instances, and has not been run on HyperPod, with P-instance
learners or with Capacity Block reacquisition.

### Small PPO profile

Use a four-L40S learner and two rollout nodes to exercise one PPO iteration and
save `global_step_1`:

```bash
./deploy-eks.sh --execute --provision-nodes \
  --context resource_profile=small-node --context mode=train \
  --context num_rollout_workers=2 --context envs_per_worker=2 \
  --context max_epochs=1 \
  --context "train_run_id=ppo-small-$(date -u +%Y%m%d-%H%M%S)" \
  --context "model_path=/mnt/fsx/models/<matching-SFT-model-directory>"
```

The default profile selects `g6e.12xlarge`, four learner ranks, micro-batch size 8,
two environments per rollout worker, and save interval 1; PPO rollout/update
counts and episode limits are unchanged. If L40S capacity is unavailable,
`--context learner_instance_type=g6.24xlarge` selects four L4 GPUs and
micro-batch size 4; rollout nodes remain `g6e.8xlarge`. Use a separate hard
teardown deadline and verify the checkpoint's S3 export before releasing
capacity. Evaluate it with the normal one-GPU-per-node evaluation fleet; unset
`RESOURCE_PROFILE` or select `full` for that deployment.

The head writes `training-result.json` into its run directory and waits for
teardown after success or failure, so a container restart cannot repeat
training. This profile checks the pipeline; it is too small to improve the
policy. It has run with the four-L4 learner and with the default four-L40S
learner (two `g6e.8xlarge` rollout nodes, EKS 1.35); check the model's memory
requirements before changing the learner.

### Single-node PPO profile

Run the learner and the rollout workers on the eight GPUs of one
`g6e.48xlarge`: four GPUs train the policy and four one-GPU rollout pods
simulate. Only the learner node group is provisioned; the rollout node group
stays at zero.

```bash
./deploy-eks.sh --execute --provision-nodes \
  --context resource_profile=single-node --context mode=train \
  --context envs_per_worker=8 --context max_epochs=2 \
  --context "train_run_id=ppo-single-$(date -u +%Y%m%d-%H%M%S)"
```

The profile fixes four learner ranks and four rollout workers, and keeps the
full profile's micro-batch size of 32. It defaults to `g6e.48xlarge`;
`--context learner_instance_type=g7e.48xlarge` selects eight RTX PRO 6000 GPUs
with the same pod layout. That instance type has not been run with this
profile: we could not obtain one. A two-GPU `g7e.12xlarge` ran the same pod
layout at a quarter of the workload on a Spot node. It supports an
always-on learner on EKS, On-Demand or Spot; it does not combine with a Capacity Block,
the on-demand learner lifecycle, cross-region PPO, evaluation or HyperPod.
Release the node and evaluate checkpoints as for any other training run.

Measured on the same workload (32 environments, 65,536 samples per iteration,
Seoul, On-Demand prices of November 2026, two iterations each):

| Layout | Time per iteration | Cost per iteration |
|---|---|---|
| `single-node`: one `g6e.48xlarge`, four learner and four rollout GPUs | 105 minutes | about $65 |
| `full`: `g6e.48xlarge` learner (eight GPUs) and four `g6e.8xlarge` | 89 minutes | about $88 |

Rollout collection took 32 minutes in both; sharing the machine did not slow
simulation. The eight-GPU learner shortened the update from 73 to 57 minutes.
Choose `single-node` for the lowest cost per iteration and one node to obtain;
choose separate node groups when you need more rollout workers or a larger
learner than one machine holds. The measured runs applied this pod layout to a
standard deployment by hand; the profile reproduces that layout.

### Checkpoint evaluation

Use the controller for a saved actor checkpoint. Supply both the weights and
the matching base model directory:

```bash
export MODEL_PATH='/mnt/fsx/models/<matching-model-directory>'
./eval-checkpoint.sh --backend eks \
  --ckpt "s3://${S3_DATA_BUCKET}/<checkpoint-key>/full_weights.pt" \
  --n 8
```

The command previews the run. Add `--execute` to run it on the idle foundation.
To evaluate a model directory directly, replace `--ckpt ...` with
`--model-path "$MODEL_PATH"`. The controller accepts
S3 URIs or FSx paths; direct CDK evaluation accepts FSx paths only.

Every eval node, including the head, runs environments. Choose the worker count
explicitly:

| Profile | Rollout workers | Total nodes | `eval_total_envs` |
|---|---:|---:|---:|
| Small pipeline check | 1 | 2 | 8 |
| Reference evaluation | 7 | 8 | 64 |

The episode count must be divisible by the node count. The configured actor
batch shape imposes a second divisibility check; see
[Evaluation](ARCHITECTURE.md#evaluation). The EKS default of four workers is
not valid with 64 eval environments.

### Per-stage sweeps

Both EKS backends support stages 1–4 in one invocation. For HyperPod, finish
[training teardown](#teardown), then clear the training-only settings and select
the evaluation fleet explicitly. Keep the image, model, VPC and AMI inputs from
deployment:

```bash
export RESOURCE_PROFILE=full HYPERPOD_NUM_ROLLOUT_WORKERS=7
unset TRAIN_RUN_ID MAX_EPOCHS TRAINING_PLAN_ARN LEARNER_INSTANCE_TYPE
./eval-checkpoint.sh --backend hyperpod-eks \
  --ckpt "s3://${S3_DATA_BUCKET}/<checkpoint-key>/full_weights.pt" --n 64
```

Read the [evaluation metric definitions](CHECKPOINTS.md#evaluation-metric-definitions)
before comparing results. They explain stage thresholds, separate episode
denominators and the known `success_at_end` limitation in the pinned adapter.

Use `--backend eks` for managed node groups, `--model-path` for a base/SFT model,
or `--stages "3 4"` for a subset. The command previews the run; add `--execute`
after reviewing the deployment inputs, and type `eval-checkpoint` when asked to
confirm. Install `infra/requirements.txt` in the
Python environment used by `python3`; the caller also needs ECR DescribeImages access.
Execution checks CDK CLI/library compatibility before deployment. HyperPod also
requires an AWS CLI v2 with the cluster event APIs and continuous-provisioning inputs.
For eight episodes on two nodes, set the selected backend's
`HYPERPOD_NUM_ROLLOUT_WORKERS=1` or `EKS_NUM_ROLLOUT_WORKERS=1` and use `--n 8`.
For 64 episodes on eight nodes, set that variable to `7`. Use the deployment
environment for the chosen backend; EKS stack/cluster overrides do not apply to
HyperPod.

Before the first stage starts, the controller checks the kubelet, Ray version,
GPU driver, image and mounted files on every node. Each stage writes its result
to `s3://<bucket>/rl-eval-results/<run-id>/stage-<N>.json`; the controller
validates it and reports the success rate with a Wilson interval. On HyperPod
the requested fleet is held, and billed, while capacity is still being
allocated. [Per-stage evaluation](ARCHITECTURE.md#per-stage-evaluation)
describes the start gate, result contract and cleanup in detail.

The controller deploys once, restarts its Ray pods between stages, and attempts
compute cleanup on completion, error or timeout. A separate local watchdog starts
before deployment. The limits are seconds:

| Option | Default | Bounds |
|---|---:|---|
| `--setup-timeout` | 5400 | Deployment |
| `--capacity-wait` | 3600 | GPU and Ray readiness before each stage |
| `--verify-timeout` | 900 | First-stage node and runtime checks |
| `--max-runtime` | 10800 | Evaluation per stage |
| `--max-total-runtime` | 10800 | Deployment, waiting and all stages combined |

The overall limit always wins; starting another stage never extends it.
`TEARDOWN_TIMEOUT` (3600 seconds for standard EKS, 1800 for HyperPod) bounds
the confirmation that compute was released. Exit code zero means every
requested stage completed and the release was verified. To compare against
known results, pass four reference success rates in percent for stages 1 to 4,
for example `--ref "100,92,85,82"`; the comparison is reported and does not
change the exit code. Results remain in S3 and in the printed local run
directory. Keep the controller host running: its watchdog cannot survive host
loss.

HyperPod execution requires the subnet, Kubernetes and AMI pins above and refuses
an existing HyperPod cluster. EKS execution requires an existing idle stack,
`EKS_NODE_AMI_RELEASE`, and matching stack/cluster names. It checks Kubernetes
access and refuses active capacity or implicit cluster upgrades.
Run one controller per stack. Set `FSX_SUBNET_ID` to the deployed
filesystem's subnet; cross-AZ placement uses `EKS_ROLLOUT_SUBNET_IDS` and
`EKS_EVAL_LEARNER_SUBNET_IDS`. Compute cleanup retains the EKS control plane,
FSx and other persistent resources.

The evaluation head's IAM role is limited to the bucket's `rl-eval-results/`
prefix; the operator needs read access to it, and a customer-managed KMS key
must allow the head role. Keep `/mnt/fsx/rl-eval-results/` reserved for results:
the bucket is linked to FSx, so other writers there can alter them.

Evaluation was tested on two L40S nodes with eight episodes:

| Backend | Kubernetes / kubelet | NVIDIA driver |
|---|---|---|
| Standard EKS (node release `1.35.7-20260903`) | 1.35 / 1.35.7 | 580.178.04 |
| HyperPod EKS | 1.35 / 1.35.2 | 580.159.04, 580.167.08 |

Check that a node image is available in your Region and compatible before
selecting it. After cleanup, confirm that the instances are gone; a desired
count of zero does not show that.

## Monitor and retrieve results

```bash
kubectl get pods -n training
kubectl logs -n training -l ray.io/node-type=head -f
kubectl exec -n training '<head-pod>' -- nvidia-smi
```

Follow the [TensorBoard guide](MONITORING.md#tensorboard) to select the exported
run, download its event files and open the return and loss curves locally.
For CloudWatch pod logs, use the appropriate cluster name:

```bash
LOG_CLUSTER_NAME=gr00t-rl-eks  # gr00t-rl-hyperpod-eks for HyperPod
aws logs tail "/aws/containerinsights/${LOG_CLUSTER_NAME}/application" \
  --region "$AWS_REGION" --follow
```

CloudWatch pod logging is enabled by default with 30-day retention. Its log groups
outlive the compute stack. Set `enable_cloudwatch_logs=false` to disable it.
See [Monitoring and recovery](ARCHITECTURE.md#monitoring-and-recovery) for metric
interpretation and checkpoint recovery.

For a combined CloudWatch view of rollout supply, learner activity, weight
synchronization, policy outcomes and checkpoint protection, use the optional
[operator dashboard](MONITORING.md). Its bounded operator-host collector reads
the named training head, publishes RLinf measurements and follows node
replacement. It reuses Container Insights and FSx telemetry for both EKS backends.

### Application checkpoint recovery

Start the recovery monitor separately from the CloudWatch collector, using the
same Python environment and Kubernetes context:

```bash
MAX_RECOVERIES=1 MAX_MONITOR_SECONDS=21600 \
  ../scripts/auto-recover.sh
```

The monitor runs on the operator host and resumes a named training run from a
checkpoint after a trainer failure or repeated collective errors. It needs a
run started with `train_run_id` as shown above, stops when the run succeeds, and
refuses evaluation pods and changed run settings. `MAX_RECOVERIES` and
`MAX_MONITOR_SECONDS` bound it; `RECOVERY_START_TIMEOUT` bounds the wait for a
replacement head. It does not allocate or release AWS capacity, so keep the
fleet teardown deadline. See
[checkpoints and failures](ARCHITECTURE.md#checkpoints-and-failures) for how a
run is recorded and resumed. Training with this recipe is not bitwise
repeatable; treat a resumed run as equivalent to a fresh one up to the measured
[run-to-run variation](runbooks/on-demand-ppo-learner.md#resume-equivalence).

## Teardown

Verify checkpoint export to S3 before deleting FSx. Preserve the image and
placement contexts: CDK synthesizes the app before destroying a stack.

For EKS:

```bash
export COMPUTE_STACK="$EKS_STACK_NAME"
kubectl delete raycluster gr00t-rl-training -n training --ignore-not-found
cdk destroy "$COMPUTE_STACK" \
  --context compute_backend=eks \
  --context "eks_stack_name=${EKS_STACK_NAME}" \
  --context "eks_cluster_name=${EKS_CLUSTER_NAME}" \
  --context "vpc_id=${VPC_ID}" \
  --context "s3_data_bucket=${S3_DATA_BUCKET}" \
  --context "image_uri=${IMAGE_URI}" \
  --context "fsx_subnet_id=${FSX_SUBNET_ID}" \
  --context "kubernetes_version=${KUBERNETES_VERSION}" \
  --context "node_ami_release=${EKS_NODE_AMI_RELEASE}"
```

For HyperPod, delete `gr00t-rl-hyperpod` with
`aws sagemaker delete-cluster --cluster-name gr00t-rl-hyperpod --region "$AWS_REGION"`
and repeat the status check until the service confirms the cluster is absent:

```bash
aws sagemaker describe-cluster --cluster-name gr00t-rl-hyperpod \
  --region "$AWS_REGION" --query ClusterStatus --output text
```

Then destroy its infrastructure:

```bash
export COMPUTE_STACK=GR00TRLHyperPodEKSStack
cdk destroy "$COMPUTE_STACK" \
  --context compute_backend=hyperpod-eks \
  --context "vpc_id=${VPC_ID}" \
  --context "s3_data_bucket=${S3_DATA_BUCKET}" \
  --context "image_uri=${IMAGE_URI}" \
  --context "fsx_subnet_id=${FSX_SUBNET_ID}" \
  --context "kubernetes_version=${KUBERNETES_VERSION}" \
  --context "hyperpod_ami_id=${HYPERPOD_AMI_ID}"
```

Cluster deletion is asynchronous. Verify the relevant stack and compute states;
a successful delete request alone is not proof that capacity has been released.
Deleting HyperPod does not cancel a training-plan commitment.

After stack destruction, wait for completion and inspect EC2-visible compute:

```bash
aws cloudformation wait stack-delete-complete \
  --stack-name "$COMPUTE_STACK" --region "$AWS_REGION"
aws ec2 describe-instances --region "$AWS_REGION" \
  --filters "Name=instance-state-name,Values=pending,running,stopping,shutting-down" \
  --query 'Reservations[].Instances[].[InstanceId,InstanceType,State.Name]' \
  --output table
```

Match returned instances to your deployment; other workloads may share the
account. Check HyperPod through SageMaker as well. Authentication or connection
errors are not proof of absence. If deletion fails, use the backend runbook;
deleting EKS independently can strand Kubernetes-resource cleanup.

Keep `GR00TRLArtifactsStack` for subsequent runs. Its ECR repository is retained
if the stack is deleted, so redeployment can encounter a name collision. The data
bucket, retained logs, and optional network stack also need separate cleanup.
Removing the network stack requires disabling its termination protection first.
Use the backend runbooks for failed-deletion recovery and full cleanup.

## Training configuration

These are container/configuration defaults for synchronous EKS-family training.
Only the context arguments exposed in `app.py` propagate through CDK.

| Setting | Default / guidance |
|---|---|
| Algorithm | PPO, with FSDP across eight learner GPUs |
| `MICRO_BATCH_SIZE` | 32; larger values need validation on the chosen GPU |
| `GRADIENT_CHECKPOINTING` | `True` |
| `ENVS_PER_WORKER` | Entrypoint default 32; set 8 for the documented L40S rollout configuration |
| Rollout / update epochs | 8 / 4 |
| `SAVE_INTERVAL` | 2 |
| `MAX_EPOCHS` | 1000; both EKS backends expose `max_epochs` as CDK context |
| `VAL_CHECK_INTERVAL` | Off (`-1`); when enabled, it must divide `SAVE_INTERVAL` |

Container settings include `RLINF_EXT_MODULE=rlinf_ext`,
`TORCHDYNAMO_DISABLE=1`, `NCCL_IB_DISABLE=1`, and
`NCCL_SOCKET_IFNAME=eth0`. The [entrypoint](docker/entrypoint-eks.sh) and
[configuration overlay](workflows/simulation/rl/rlinf_ext/config/) define the
complete runtime settings.

## Training outputs

EKS and HyperPod write to FSx; the DRA exports files to the matching S3 keys.

```text
/mnt/fsx/rl-training/results/<config>_<backend>_<mode>/<run-id-or-timestamp>/
├── training-result.json                # bounded training completion
├── tensorboard/events.out.tfevents.*
├── video/eval/                         # when enabled
└── gr00t_assemble_trocar/checkpoints/global_step_N/
    └── actor/model_state_dict/full_weights.pt
```

## Repository guide

| Path | Purpose |
|---|---|
| [`docker/Dockerfile.unified`](docker/Dockerfile.unified) | Shared container image |
| [`docker/entrypoint-eks.sh`](docker/entrypoint-eks.sh) | EKS/HyperPod runtime and mode selection |
| [`infra/app.py`](infra/app.py), [`infra/README.md`](infra/README.md) | CDK backend routing; reference for every context setting |
| [`infra/artifacts_stack.py`](infra/artifacts_stack.py) | Persistent image/staging pipeline |
| [`infra/stage-s3-eks.sh`](infra/stage-s3-eks.sh) | Dependency pins, patch application, and S3 staging |
| [`infra/eval-checkpoint.sh`](infra/eval-checkpoint.sh) | Evaluation lifecycle and per-stage metrics |
| [`infra/deploy-eks.sh`](infra/deploy-eks.sh), [`infra/deploy-hyperpod-eks.sh`](infra/deploy-hyperpod-eks.sh) | Deploy wrappers; preview unless `--execute` is given |
| [`infra/assets/`](infra/assets/README.md) | Vendored Helm chart archives with checksums and licenses |
| [`docker/on_demand/`](docker/on_demand/) | On-demand learner controller, cross-region coordinator and deadline guard |
| [`scripts/`](scripts/) | Local image build, recovery monitor and CloudWatch collector |
| [`runbooks/`](runbooks/) | [EKS](runbooks/eks.md), [HyperPod](runbooks/hyperpod-eks.md), [on-demand learner](runbooks/on-demand-ppo-learner.md), [EKS learner lifecycle](runbooks/eks-capacity-block-learner.md), [cross-region PPO](runbooks/cross-region-ppo.md), [EKS versions and upgrades](runbooks/eks-upgrades.md) |

The repository supplies a configuration overlay. Staging clones the complete
pinned upstream workflow tree before applying it; its simulation, policy,
teleoperation, and utility modules are interdependent.

## Troubleshooting

| Symptom | Check |
|---|---|
| CDK CLI too old or cloud-assembly schema mismatch | Upgrade the CLI (`npm install -g aws-cdk@latest`); `python3 runbook_preflight.py` in `infra` prints the minimum for the installed library |
| Model module import fails as training starts | Each training process uses a private Hugging Face module cache to avoid a concurrent-import race. Redeploy and recreate the pods to deliver the current entrypoint |
| Pods remain Pending | Node capacity, requested CPU/RAM/GPU resources, device-plugin health, and scheduling events |
| Rollout CUDA OOM | `ENVS_PER_WORKER`; use 8 for the documented L40S configuration |
| Training CUDA OOM | Micro-batch size and gradient checkpointing |
| Renderer exits during initialization | AMI driver compatibility with the Isaac Sim image |
| FSx files missing | `_STAGING_COMPLETE`, DRA state, mount status, and import progress |
| Evaluation emits no metric | Environment/node divisibility, actor-batch divisibility, checkpoint file path, and head logs |
| FSDP or compile hangs | Preserve the configured CPU-offload and `TORCHDYNAMO_DISABLE` workarounds |
