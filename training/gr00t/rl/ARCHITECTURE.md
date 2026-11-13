# GR00T RL post-training architecture

The platform runs GR00T N1.5 post-training with RLinf and Isaac Sim. It separates
image/data preparation from compute, and separates policy learning from
simulation rollout. The [README](README.md) contains deployment commands.

The default lifecycle keeps the learner allocated throughout training. An
experimental on-demand lifecycle uses a persistent CPU Ray head, durable rollout
batches and full-state checkpoint restoration to release the learner between
updates. It is available through [HyperPod](runbooks/on-demand-ppo-learner.md) or
[EKS managed node groups](runbooks/eks-capacity-block-learner.md). GPU groups start
at zero. On standard EKS, this lifecycle completed two PPO rounds with a
four-L40S `g6e.12xlarge` learner and two `g6e.8xlarge` rollout nodes. HyperPod,
P-instance learners and Capacity Block reacquisition were not tested with it.

## End-to-end workflow

```mermaid
flowchart TB
    Network["0. Create network if needed"] --> Artifacts["1. Deploy artifacts stack"]
    Artifacts --> Build["2a. Build unified image"]
    Build --> Stage["2b. Stage code and models in S3"]
    Build -->|"image digest"| Verify["3. Verify image digest and staging marker"]
    Stage -->|"staging marker"| Verify
    Verify -->|"image URI and bucket"| Foundation["4. Deploy selected backend foundation"]
    Foundation --> EKS["5a. EKS managed node groups"]
    Foundation --> HP["5b. Install HyperPod dependencies then create instance groups"]
    EKS --> Ready["6. Verify GPU hosts, Ray and FSx"]
    HP --> Ready
    Ready --> Train["7. PPO rollout and policy updates"]
    Train --> Checkpoint["8. Save checkpoint to FSx and verify S3 export"]
    Checkpoint -->|"S3 checkpoint"| Eval["9. Evaluate checkpoint on EKS or HyperPod"]
    Eval --> Results["10. Verify results and release compute"]
    Results --> Storage["11. Verify cleanup and retire owned foundation when finished"]
```

*Figure 1. Preparation, deployment, training, evaluation and cleanup.*

The numbered workflow in Figure 1 above shows execution order. Preparation builds
the image, then stages data when run in `all` mode. Image-only and data-only modes
are also available. The two backends share training and evaluation.

Keep the VPC, artifacts and any intentionally retained storage separate from the
run's compute lifecycle. Training-step limits do not themselves delete EKS nodes.

## System overview

Both backends use the unified container. Their provisioning and storage paths
differ:

| Backend | Provisioning | Runtime / storage |
|---|---|---|
| `eks` | EKS managed node groups | KubeRay; FSx for Lustre linked to S3 |
| `hyperpod-eks` | HyperPod instance groups joined to EKS | KubeRay; FSx for Lustre linked to S3 |

### Backend architecture views

#### Standard EKS

![Standard EKS architecture with CodeBuild, ECR, managed GPU node groups, S3, FSx, CloudWatch and the customer VPC subnet and NAT layout.](diagrams/eks-architecture.png)

*Figure 2. Standard EKS with managed GPU node groups and shared artifact storage. [Full-size SVG](diagrams/eks-architecture.svg).*

In Figure 2 above, EKS and KubeRay schedule the learner and simulation workers
on managed node groups. The default fleet has one `g6e.48xlarge` learner and four
`g6e.8xlarge` rollout nodes. A p5 learner can instead use a supplied Capacity Block
reservation. CodeBuild prepares the image and data, while ECR, S3 and FSx support
the runtime. The VPC view shows private compute placement and outbound access.
The GPU fleet and FSx use the selected Availability Zone; the second AZ supplies
an additional EKS subnet, and the reference layout uses one NAT gateway.

For the opt-in EKS lifecycle, the runtime uses `backend=eks` with
`learner_capacity_mode=on-demand|capacity-block`. An omitted mode selects block
capacity when a reservation ID is supplied, otherwise ordinary On-Demand;
`eks-capacity-block` remains a compatibility alias. The same checkpoint protocol
supports known four- and eight-GPU G profiles and an existing block reservation,
without purchasing capacity. The G-family test above does not establish
H100/H200 performance or Capacity Block release and reacquisition.

#### HyperPod with EKS orchestration

![HyperPod architecture from CodeBuild and ECR preparation through learner and rollout instance groups, FSx/S3 DRA storage and CloudWatch monitoring.](diagrams/hyperpod-architecture.png)

*Figure 3. HyperPod instance groups with EKS orchestration, shared artifacts and monitoring. [Full-size SVG](diagrams/hyperpod-architecture.svg).*

In Figure 3 above, HyperPod manages the learner and rollout instance groups.
CodeBuild builds the shared image and stages inputs. Both groups consume the ECR
image and use FSx for shared files. The DRA imports from and exports to S3.
Node/pod telemetry and filesystem metrics reach CloudWatch; the optional
operator-host collector publishes the RL application measurements.
The HyperPod cluster box denotes managed compute, while the customer subnet
contains its network attachments and FSx. Connections show the logical workflow.

Editable sources, vector exports, AWS icon provenance and rendering instructions
for both views are in [diagrams/](diagrams/).

### Resource ownership

| Resource | Owner | Lifecycle |
|---|---|---|
| ECR repository and build/staging pipeline | `GR00TRLArtifactsStack` | Shared across compute backends; ECR is retained if the stack is deleted |
| S3 data bucket | Supplied by the operator | Holds staged dependencies, models, and exported results |
| EKS, compute, FSx, DRA, and Kubernetes resources | Backend compute stack | Created and removed with that backend's infrastructure |
| Optional VPC and NAT gateways | `GR00TRLNetworkStack` | Separate, termination-protected stack |
| Application log groups | CloudWatch logging integration | Retained beyond compute teardown |

The artifacts stack breaks the image bootstrap dependency: compute needs an
image URI, while building that image must not require a compute cluster.
`artifacts_only=true` therefore constructs only the artifacts stack. The
preparation wrapper waits for CodeBuild, verifies its outputs, and returns a
digest for the compute deployment.

CodeBuild runs an immutable source asset captured by CDK. After changing local
dependency pins, patches, or workflows, redeploy the artifacts stack before
rerunning staging.

## Platform versions

Both EKS backends use the same version declarations. `infra/platform-versions.json`
pins Kubernetes `1.35`, KubeRay `1.2.2`, EKS add-ons and the standard-EKS GPU plugin.
`docker/runtime-versions.json` pins Ray `2.47.0` for the image and RayCluster specs,
and records driver branch `580` for runtime checks. Matching a branch is a
precondition, not proof that every driver patch works with Isaac Sim.

The kubectl Lambda layer follows the selected Kubernetes minor. Standard EKS
requires an explicit NVIDIA node AMI release; HyperPod requires a regional AMI ID.
Add-on versions are explicit CloudFormation properties, so changing a minor also
changes the applicable add-on pins. The deployment preflight checks availability;
runtime checks verify the actual node and container versions.

KubeRay's CRDs are bundled unchanged from upstream in a companion Helm chart.
CDK installs that chart before the operator, whose built-in CRD installation is
skipped. Both have an explicit lifecycle. Existing unowned CRDs require an
[inspected migration](infra/EKS-UPGRADES.md), because deleting CRDs also removes
their custom resources. The companion package includes source hashes and license.

The KubeRay operator chart and, on standard EKS, the NVIDIA device plugin chart
are also installed from vendored archives under
[`infra/assets/`](infra/assets/README.md). Synthesis verifies each archive's
recorded checksum, and no public chart repository is contacted during
deployment. `helm` on the operator host is needed only for the HyperPod
dependencies chart.

`deploy-eks.sh` creates an idle foundation by default. The evaluation controller
updates it with the requested configuration before scaling its node groups.
Cleanup scales them back to zero and checks actual Auto Scaling instances.
System-pod disruption budgets can delay the last managed node's termination;
standard EKS therefore defaults to a one-hour cleanup budget, separately from
the work limit. HyperPod defaults to 30 minutes. Explicit `TEARDOWN_TIMEOUT`
values override either default without resetting an active cleanup deadline.
Control-plane and FSx charges continue until the foundation is destroyed.

### RLinf and workflow revisions

The default staging workflow uses fixed Git commits for reproducibility:

| Component | Commit | Usage |
|---|---|---|
| RLinf, synchronous PPO | `649e7579775997ade74efff33a7c23e90c61e60a` | Default checkout at `third_party/RLinf/` |
| i4h-workflows, `v0.5.0` | `fb7727ef12e980022997fccb6cbca5621e4616e4` | Workflow source, with this repository's RL configuration overlay |
| RLinf, asynchronous PPO | `fbc72dd6eef6c6ecf69b26a67d13325fcf4de74c` | Optional, separately staged checkout at `third_party/RLinf-async/` |

The [staging script](infra/stage-s3-eks.sh) defines the default revisions and
applies the [broadcast error-propagation patch](patches/RLinf-649e7579-broadcast-raise.patch)
to synchronous RLinf. The i4h-workflows commit is fixed; the version tag is
informational.

Async RLinf and its matching task configuration are not staged by the default
preparation workflow. The [entrypoint](docker/entrypoint-eks.sh) selects that
separate checkout when `PPO_MODE=async` reaches the container environment;
exporting it in the operator shell alone does not configure the pods.
The deployment and evaluation commands in this guide use synchronous PPO.

## HyperPod on EKS

HyperPod replaces the EKS managed GPU node groups with SageMaker-managed instance
groups. The container entrypoint, KubeRay orchestration, and FSx data layout are
shared with EKS. The two backends maintain separate stack and manifest definitions.
Figure 3 above shows training mode.

The learner can draw from a Flexible Training Plan; this configuration leaves
rollout on-demand. Without a plan, the learner also uses on-demand capacity and
needs the corresponding cluster-usage quota. Check actual provisioned node counts
and GPU resources as well as the cluster's reported status.

### Deployment lifecycle

The HyperPod dependencies must exist before the cluster is created. After staging
`on_create.sh` in S3, the script uses two passes:

1. **Infrastructure** (`create_hyperpod_cluster=false`): create EKS, FSx, operators,
   and Kubernetes resources, then install the HyperPod dependencies.
2. **Compute** (`create_hyperpod_cluster=true`): add the HyperPod cluster and instance groups.

This sequence is for initial creation. Running its first pass against an existing
HyperPod stack removes the cluster from the template and requests deletion.
Updates use a single pass with `create_hyperpod_cluster=true`, preserved contexts,
and an inspected instance-group diff.

Three explicit inputs are required, including for the first infrastructure pass:

| Context | Purpose |
|---|---|
| `fsx_subnet_id` | Pins FSx, learner, and default rollout placement; use the plan's AZ for a reserved learner |
| `kubernetes_version` | Selects the control plane and matching kubectl layer; use `1.35` for new clusters (minimum `1.34`) |
| `hyperpod_ami_id` | Pins a regional AMI verified with that Kubernetes minor and the Isaac Sim image |

This backend was tested with EKS `1.35`, kubelet `1.35.2` and
L40S driver `580.167.08`. Verify the allocated nodes against that baseline;
supplying an AMI ID does not verify its contents.
Existing groups without an explicit `ImageId` need a separate migration
assessment before adding a pin. Kubernetes and add-on
upgrades also require their own plan: advance one minor at a time and align
node images, kubectl and add-ons at each step. The stack retains older minor
versions for these staged upgrades.

The HyperPod AMI supplies the driver, and the dependencies chart supplies its
device plugins. The ordinary EKS GPU plugin must not be installed over the same
HyperPod nodes. CDK manages the matched KubeRay operator and CRDs for both backends.
Node replacement alone does not restore PPO training state.

## Training

```mermaid
sequenceDiagram
    participant R as Rollout workers
    participant L as Learner / FSDP
    participant F as FSx
    participant S as S3
    loop PPO iteration
        R->>R: Reset environments and capture observations
        R->>R: Policy inference, actions, simulation, rewards
        R->>L: CPU trajectories over Gloo/TCP
        L->>L: Advantages and PPO optimizer updates
        L->>R: GPU policy weights over NCCL/TCP
        opt Checkpoint interval
            L->>F: Sharded state and consolidated actor weights
            F->>S: DRA export
        end
    end
```

*Figure 4. A synchronous PPO iteration and checkpoint export.*

As shown in Figure 4 above, rollout collection and learner updates alternate.
The Ray head hosts the FSDP learner on four or eight GPUs, depending on the
resource profile. Each rollout node runs Isaac Sim environments and policy
inference. The learner distributes updated weights for the next collection.

At startup, each training process uses a private Hugging Face module cache.
This avoids a race in which one process imports a model module that another is
still writing to a shared cache. On EKS and HyperPod the entrypoint is delivered
through the stack as a ConfigMap, so redeploying and recreating the pods picks
up an entrypoint change.

The task supplies camera observations and robot state to GR00T. The configuration
uses 640×480 images, four diffusion inference timesteps, an action horizon of 16,
and episodes of up to 256 steps. See the
[model and environment configuration](workflows/simulation/rl/rlinf_ext/config/)
for action-chunk and reset settings.

Synchronous training defaults to eight rollout epochs, four update epochs,
micro-batch size 32, and gradient checkpointing enabled. The entrypoint computes
the training environment count as:

```text
total_num_envs = num_rollout_workers × ENVS_PER_WORKER
```

For the documented L40S configuration, set `ENVS_PER_WORKER=8`; the entrypoint's
default of 32 exceeded memory with simulation and policy inference on the same
GPU. Eight rollout nodes at eight environments each give the 64-environment
reference profile.

Size fleets against peak GPU and host memory during both rollout and learning.
Parameter count alone does not account for simulator memory, activations, logits,
or temporary collective buffers. `MICRO_BATCH_SIZE` and gradient checkpointing
are explicit configuration choices. The small profile selects micro-batch size 8
for a four-L40S learner or 4 for a four-L4 learner; container overrides take
precedence over those defaults.

### Transport

| Path | Data | Transport in this configuration |
|---|---|---|
| Rollout → learner | CPU trajectory tensors | Gloo/TCP |
| Learner → rollout | GPU policy weights | NCCL/TCP |
| FSDP within the learner | Sharded parameters and gradients | NCCL over available intra-node GPU links |
| Runtime ↔ FSx | Code, models, metrics, checkpoints | Lustre filesystem I/O |

The stack sets `NCCL_IB_DISABLE=1` and `NCCL_SOCKET_IFNAME=eth0` for cross-node
communication. EFA-capable hardware or an installed EFA plugin does not establish
that the workload uses RDMA. HyperPod's EFA health requirements are separate from
the application's transport settings.

Mixed H100/L40S hardware does not force all communication onto Gloo: both are
NVIDIA accelerators, and the pinned RLinf implementation routes CPU and GPU
payloads differently. See
[`multi_channel_pg.py`](https://github.com/RLinf/RLinf/blob/649e7579/rlinf/scheduler/collective/multi_channel_pg.py).
An EFA change would need validation of the node configuration, libraries, and
collective paths. It would not change the single-node layout of the learner.

## Evaluation

```mermaid
sequenceDiagram
    participant E as Engineer
    participant R as Eval head and workers
    participant F as FSx
    participant S as S3
    E->>R: Deploy mode=eval with explicit node count
    R->>F: Load model directory or actor full_weights.pt
    R->>R: Run fixed-reset, full-length episodes
    R->>F: Write eval metrics
    opt Video enabled
        R->>F: Write MP4 rollouts
    end
    F->>S: DRA export
    R-->>E: eval/success_once
```

*Figure 5. Standalone checkpoint evaluation and optional rollout video export.*

Figure 5 above follows evaluation from checkpoint loading to metric export.
Standalone evaluation runs inference without constructing the FSDP trainer.
The head and workers all run environments on rollout-class GPUs. Evaluation
uses only the eval head and rollout groups; the managed-node workflow rejects
a training Capacity Block reservation in this mode.

Direct CDK evaluation expects an FSx-visible `eval_ckpt` file. With it omitted,
the entrypoint evaluates `model_path` directly. The sweep helper translates an
S3 URI from the configured bucket to its FSx path.

The entrypoint runs one evaluation rollout epoch, uses fixed reset-state IDs,
ignores early terminations, and sets the episode limit to 256 steps. Videos are
off by default; the EKS `save_video` context enables them.

Two checks constrain the topology:

```text
eval_total_envs % (1 + rollout_workers) == 0
actor.global_batch_size % (actor.micro_batch_size × node_count) == 0
```

With the evaluation validator's default batch shape of 2048/128, supported
nonzero worker counts for 64 episodes include 1, 3, 7, and 15. The reference
evaluation uses seven workers plus a head; the small pipeline check uses one
worker, one head, and eight episodes. A default EKS fleet of four workers does
not divide 64 episodes.

### Per-stage evaluation

`eval_success_stage` (1–4, default 4) becomes a Hydra input to each environment
process. The evaluation extension sets the threshold on a fresh IsaacLab config
before `gym.make`; it does not edit the Python task file on FSx. Each simulator
step reports the termination manager’s applied stage; the worker checks it before
recording metrics. Missing or incorrect stage evidence fails evaluation.

`eval-checkpoint.sh` generates a unique `eval_run_id`, deploys once, and advances
stages by updating the owned RayCluster's head environment and restarting its
pods. Both backends use this flow. The head stays alive after completion so
KubeRay does not repeatedly run a finished evaluation.

A separate head-only ConfigMap carries one atomic `{run_id, stage}` start signal.
The controller leaves it closed while HyperPod retries the active capacity
request. Readiness requires the requested service instance counts, matching
Kubernetes nodes with allocatable GPUs, and Ready Ray pods. Only then does the
controller release that stage. Ray starts before the gate; model and simulator
loading start after it. The gate closes before each stage transition.

Deployment, capacity waiting and evaluation have separate time limits, all capped
by one overall deadline. The watchdog uses the same limits. Partial allocations
stay held during capacity waiting; EKS and storage also remain provisioned.

The first-party driver calls `EmbodiedEvalRunner.evaluate()` and preserves native
metric logging. It publishes a versioned JSON document directly to S3, containing
the request identity, terminal status, metrics and completion time. Conditional
writes (`IfNoneMatch=*`) preserve the producer’s first terminal result. Because
the results bucket is DRA-linked, other writers with FSx access can still alter
these objects; this is not write-once storage enforced against all principals. The controller polls
the exact run/stage key and rejects mismatched requests, missing metrics and
trajectory counts different from the requested N. Access errors fail the run.

Simulator queue reads detect child exit and time out after 900 seconds without a
response. Transient S3 transport/service errors are retried within the run deadline;
authentication and permission errors remain fatal. A failed delivery retains the
computed terminal candidate for the shell fallback instead of replacing it with
a failure result.

An evaluation-only ConfigMap distributes the driver and extension to head and
workers. A head-only service account grants S3 Get/Put on `rl-eval-results/*`
and prefix-scoped listing; workers receive no result-writer role. The operator
must configure key permissions separately for buckets using customer-managed KMS.

A local watchdog is armed before deployment. Cleanup waits for CloudFormation
to settle, then deletes owned HyperPod compute or scales EKS eval/rollout groups
to zero and checks their instances. Failure to confirm release returns an error;
EKS/FSx remain. HyperPod refuses existing compute, and EKS refuses active training
or evaluation groups before acquiring lifecycle ownership. Keep the controller
host available for the sweep and teardown.

Controller and watchdog serialize cleanup through a shared lock and share one
cleanup deadline. During cleanup, the work deadline no longer raises an alarm.
Completion requires verified release; the watchdog can take over if the controller exits.

Switching HyperPod from train to eval changes the head group from the training
learner to a rollout-class instance. This requests a different capacity layout;
it does not imply reuse of a held p5 allocation.

## Monitoring and recovery

```mermaid
sequenceDiagram
    participant T as Training
    participant F as FSx
    participant S as S3
    participant E as Engineer
    participant V as Evaluation controller
    participant H as Evaluation head
    T->>F: TensorBoard training metrics
    opt val_check_interval enabled
        T->>F: Aggregate eval metrics
    end
    F->>S: DRA export
    E->>S: Sync TensorBoard files
    E->>E: Inspect curves locally
    E->>V: Evaluate a saved checkpoint
    V->>H: Explicit stage and run ID
    H->>S: Conditional write of terminal result JSON
    V->>S: Read and validate exact run/stage key
    V->>V: Compute Wilson intervals
    V-->>E: Comparison against configured reference
```

*Figure 6. Inspect training metrics, then evaluate a saved checkpoint.*

Figure 6 above separates training-time monitoring from a standalone checkpoint
comparison. Follow the [TensorBoard guide](MONITORING.md#tensorboard) to download
and inspect a run's event files.

The optional [CloudWatch operator dashboard](MONITORING.md) combines these
application signals with learner/rollout GPU telemetry, network traffic, FSx
export health and checkpoint verification. Its operator-host collector follows
the named run across head replacement and does not control training or capacity.

| Signal | Use |
|---|---|
| Training `env/success_once` and `env/return` | Follow task performance during stochastic rollout |
| Policy/value loss, gradient norm, clip ratio | Diagnose optimizer behavior alongside task performance |
| Episode length and trajectory count | Check that results cover the intended evaluation workload |
| In-training `eval/*` | Observe periodic aggregate evaluation on the same cluster |
| Per-stage sweep | Compare checkpoints using a consistent task setup and episode count |

`VAL_CHECK_INTERVAL` enables evaluation during training; it must divide
`SAVE_INTERVAL`. This adds work to the running cluster. Standalone evaluation
uses a different deployment mode.

Reference comparisons are opt-in with `--ref`. Keep model revision, stage,
reset settings, episode count and configuration with each result. Confidence
intervals describe sampling uncertainty; they do not establish convergence.
Operational success requires all requested stages and verified compute release,
independently of the optional reference comparison.

### Checkpoints and failures

- Training saves sharded state and consolidated actor weights to FSx every two
  iterations by default. The container variable `RESUME_DIR` selects a saved state;
  `RESUME_LOG_DIR` can preserve the run's logging directory. Training is not
  bitwise repeatable: a resumed run differs from a fresh one by the same amount
  as two fresh runs differ from each other (see
  [resume equivalence](runbooks/on-demand-ppo-learner.md#resume-equivalence)).
- For named training runs, the optional [recovery monitor](scripts/auto-recover.sh)
  runs on the operator host, selects a checkpoint after a trainer failure, and
  recreates the Ray pods with the resume settings. It stops monitoring after
  successful completion; capacity management and teardown remain separate.
- A named run's launch record survives head replacement on FSx. A later launch
  waits for explicit checkpoint resume; a recorded successful run stays stopped.
  Success requires an explicit successful return from the training command.
  The monitor binds the run and training configuration across pod generations
  and verifies that a replacement head received its requested resume settings.
- S3 durability depends on completed DRA export. Verify exported checkpoints
  before destroying FSx.
- Staging applies the included `_broadcast` exception patch to pinned RLinf.
  It improves failure visibility; recovery still needs monitoring and restart
  from a usable checkpoint.
- Result-enabled eval heads remain alive after their terminal result. The controller
  handles stage transitions and compute cleanup; direct deployments need an
  operator-managed deadline and cleanup.
- Capacity Block rotation requires updating the reservation configuration.
  HyperPod node recovery restores capacity, while application-state recovery
  remains a checkpoint concern.

The HyperPod stack orders managed-resource deletion ahead of the network and IAM
permissions needed for cleanup. Preserve those dependencies when editing
security groups, kubectl resources, or the HyperPod execution role.

## Security considerations

This is a sample. Its defaults favour a short path to a working deployment, and
several should be tightened before production use:

| Default | Why it is this way | Consider for production |
|---|---|---|
| The EKS API endpoint is reachable from the internet (CDK default, protected by IAM authentication) | The deploy wrappers and controllers run `kubectl` from the operator host | Restrict the endpoint to known CIDR ranges or make it private and run the operator host inside the VPC |
| The cluster admin role trusts the account root, so any principal in the account that is allowed `sts:AssumeRole` on it can administer the cluster | One role works for every operator without listing identities | Narrow the trust policy to the operators' roles |
| The FSx CSI driver role uses the `AmazonFSxFullAccess` managed policy | Matches the driver's documented installation | Replace it with a policy limited to this filesystem |
| FSx is linked to the root of the data bucket, so every pod that mounts FSx can read and write everything in that bucket | Staged inputs, checkpoints and results share one filesystem | Use a bucket dedicated to this workload; do not link a bucket that holds other data |
| Pods receive AWS permissions through their node or service-account roles: evaluation results, on-demand lifecycle and cross-Region roles are limited to their prefixes and node groups | Least privilege where the sample defines its own roles | Review these roles against your organization's policies |
| The container image starts from `nvcr.io/nvidia/isaac-sim:5.1.0` by tag, installs one prebuilt wheel from a GitHub release URL without a checksum, and leaves some Python packages with lower bounds only | Follows the upstream workflow's build | Pin the base image by digest, verify the wheel's checksum, and build from a lock file |
| Logs and S3 objects use service-default encryption | No key management is needed to start | Use customer-managed KMS keys where required; the evaluation head role then needs access to the key |
| Simulation nodes download assets from public endpoints at run time ([runtime asset access](README.md#runtime-asset-access)) | The task assets are hosted by their publishers | Mirror the assets or restrict egress to those hosts |

The deployed image is always referenced by digest, the Helm charts are installed
from vendored archives with verified checksums, and RLinf and the workflows are
staged from fixed commits.

## Design choices

| Choice | Reason | Trade-off |
|---|---|---|
| One container image | Keeps simulation and policy dependencies consistent across roles | Larger image and slower cold pulls |
| Separate learner and rollout fleets | Allows rollout count and GPU type to be selected independently | Requires trajectory transfer and weight synchronization |
| One learner node with four or eight GPUs | Keeps FSDP within one node | Learner size is set by the selected resource profile |
| KubeRay | Declares Ray scheduling and pod lifecycle through Kubernetes | Restarted heads and workers require coordinated recovery |
| Separate EKS and HyperPod stacks | Allows backend-specific provisioning and lifecycle rules | Shared behavior needs regression checks to prevent drift |
| FSx for EKS-family runs | Shared model/checkpoint access and S3 integration | Persistent storage and export lifecycle need management |
| FSx `PERSISTENT_2` | Persistence for shared working state during runs | Storage remains billable when GPUs are idle |
| S3-backed artifacts and results | Separates retained data from compute lifetime | Exports are asynchronous |
| Pinned RLinf with a local patch | Keeps the tested integration reproducible | Upgrades require compatibility and algorithm validation |
| Synchronous PPO | Provides the documented baseline | Rollout and learning do not overlap |
| TCP collectives | Preserves the configured communication paths | EFA hardware is not used by those cross-node paths |
| Explicit HyperPod pins | Prevents implicit placement/version/image changes | Operators must preserve inputs and plan migrations |

The shipped configuration keeps CPU offload and `torch.compile` disabled because
of previously observed integration hangs. The complete workflow tree is cloned
at staging time, with this repository's configuration overlay applied afterward;
copying only selected upstream modules can omit import dependencies.

Changing instance families, PPO mode or rollout capacity also changes memory,
placement and lifecycle requirements. Review the relevant configuration and
compatibility checks before deploying a different profile.

## Performance and cost boundaries

Use the [monitoring guide](MONITORING.md) to measure collection time, PPO iteration
time, weight synchronization and GPU memory for the selected fleet. Keep the
model, PPO settings, environment counts and starting checkpoint consistent when
comparing configurations. Hardware timings alone do not establish policy quality.

Budget separately for learner capacity, rollout capacity, build/staging jobs,
FSx, the EKS control plane, NAT, retained storage/logs, and data transfer.
Use current rates for the chosen region and support tier; historical hourly
prices are not deployment estimates.
Use an independent teardown deadline for unattended runs.

Scaling down on-demand compute reduces its instance charges. It does not cancel
a prepaid reservation or training-plan commitment. Running an eval on separate
g6e nodes does not itself use an idle p5 learner.

For full compute teardown, delete HyperPod and wait for completion before
destroying its EKS/FSx stack. Routine teardown retains the artifacts stack.
Other retained resources have separate lifecycles; see
[Teardown](README.md#teardown).
