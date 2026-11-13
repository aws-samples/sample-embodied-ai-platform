# Cross-region PPO (optional)

This option runs rollout collection in one AWS Region and the PPO learner in
another. Use it when the learner's GPU instance type and the rollout instance
type cannot both be obtained in a single Region. It builds on the
[EKS learner lifecycle](eks-capacity-block-learner.md): the learner node is
released while rollouts are collected and reacquired for each PPO update.

## When to use it

Use it only when capacity forces the split. If one Region can supply both
instance types, use the default single-Region deployment.

- **It costs more and takes longer than an always-on learner on short rounds.**
  In a two-round test on standard EKS (a four-L40S
  `g6e.12xlarge` learner in one Region, two single-L40S `g6e.8xlarge` rollout
  nodes in another, learner released and reacquired between rounds), the
  lifecycle cost about 20 to 24% more and took about 30% longer than keeping the
  learner running would have.
- **It pays off only when collecting one round of rollouts takes long relative
  to releasing and reacquiring the learner** (node start, image pull, checkpoint
  restore, artifact transfer). See the break-even estimate in
  [when it pays off](on-demand-ppo-learner.md#when-it-pays-off).
- **It never pays off on prepaid capacity.** Releasing a Capacity Block instance
  refunds nothing.

## How it works

```mermaid
flowchart LR
    O["Operator host<br/>coordinator + two deadline guards"]
    subgraph L["Learner Region"]
        LH["CPU Ray head"] --- LG["Learner node group (0 or 1)"]
        LB[("S3 bucket")]
    end
    subgraph R["Rollout Region"]
        RH["CPU Ray head"] --- RG["Rollout node group (0 or N)"]
        RB[("S3 bucket")]
    end
    O -- "scale node groups, create Jobs" --> L
    O -- "scale node groups, create Jobs" --> R
    LB -- "policy weights" --> RH
    RB -- "rollout batches" --> LH
```

There are two independent deployments of the EKS stack, one per **role**
(`learner` or `rollout`). Each has its own VPC, EKS cluster, FSx filesystem, S3
bucket, always-on CPU node running the Ray head, and one GPU node group that
starts at zero. Nothing connects the two clusters: there is no cross-region
training cluster and no cross-region GPU communication. Only files move, through
S3, under one shared key prefix:

| Step | Runs in | Produces | Moves to the other Region |
|---|---|---|---|
| Bootstrap | Learner | Checkpoint `C0` (full training state) | Policy weights of `C0` |
| Collect round *n* | Rollout | Batch `Bn` (trajectories) | All of `Bn` |
| Learn round *n* | Learner | Checkpoint `Cn+1` | Policy weights of `Cn+1` |

Two rounds therefore produce `C0, B0, C1, B1, C2`. The full checkpoint
(optimizer and random-number state included) stays on the learner's FSx and is
also exported to the learner's bucket.

The **coordinator** (`on_demand.cross_region`) is a process you run on an
**operator host**: a Linux machine that stays up for the whole run, with
`kubectl` access to both clusters and AWS credentials for both Regions. For each
step it scales the right node group, waits until its nodes and Ray worker pods
are Ready, creates a short Kubernetes Job in that Region to run the step on the
local Ray cluster, and waits for the result that the Job publishes to S3. Its
**journal** is a local directory holding the run's requests and results so the
same command can resume after an interruption. A **deadline guard**
(`on_demand.deadline_guard`) is a second, independent process per Region that
scales that Region's GPU node group to zero at a fixed time even if the
coordinator has died.

The learner node is released during collection. Rollout nodes are acquired for
the first collection and stay allocated until the run ends. Each collection
starts only after the learner release has finished, which took seven to nine
minutes in testing; the rollout nodes wait during that time.

## Prerequisites

- Everything in the [README prerequisites](../README.md#prerequisites), in both
  Regions: a VPC with a private subnet, GPU quota for that Region's role, and an
  S3 bucket. The two buckets must be different.
- The [shared image and data](../README.md#prepare-the-shared-image-and-data)
  staged into **each** Region's bucket from the same revisions, so both FSx
  filesystems hold identical code and model files.
- One image, available in both Regions **with the same digest**. Build it once
  and copy it; a rebuild produces a different digest and is rejected. With
  Amazon ECR cross-Region replication, deploy `GR00TRLArtifactsStack` in both
  Regions and add the replication rule **before** the build, because replication
  copies only images pushed after the rule exists. Then run
  `prepare-artifacts.sh` in the build Region and
  `prepare-artifacts.sh --mode data` in the other Region.
- On the operator host: `kubectl`, `jq`, the AWS CDK, and Python with
  `pip install -r infra/requirements.txt`. Its AWS identity needs, in each
  Region, the node-group permissions listed in the
  [EKS learner lifecycle](eks-capacity-block-learner.md) runbook, plus read and
  write access to the shared prefix in both buckets.

## Deploy both Regions

Run from `training/gr00t/rl/infra`, once per Region. Use the same values in both
deployments for everything except the Region-specific inputs and the role.
Deploy one Region after the other, or give each `cdk` command its own
`--output <directory>`: two CDK commands cannot share one `cdk.out`.

```bash
# Shared by both deployments
export PREFIX=ppo/cross-region                 # shared S3 key prefix
export RESOURCE_PROFILE=small-node LEARNER_INSTANCE_TYPE=g6e.12xlarge
export NUM_ROLLOUT_WORKERS=2 ENVS_PER_WORKER=2
export KUBERNETES_VERSION='<minor>'
export EKS_NODE_AMI_RELEASE='<AL2023 NVIDIA release>'
export CONTROL_NODE_AMI_RELEASE='<AL2023 STANDARD release>'

# Per Region: set these for the learner Region, deploy, then repeat for rollout
export ROLE=learner                            # then: rollout
export AWS_REGION='<region>' CDK_DEFAULT_REGION="$AWS_REGION"
export VPC_ID='<vpc>' FSX_SUBNET_ID='<private subnet>'
export S3_DATA_BUCKET='<this region bucket>' PEER_BUCKET='<other region bucket>'
export IMAGE_URI='<this region registry>/gr00t-rl-unified@sha256:<same digest>'

cdk deploy GR00TRLEKSStack --require-approval never \
  --context compute_backend=eks --context learner_lifecycle=on-demand \
  --context "cross_region_role=${ROLE}" \
  --context "cross_region_peer_bucket=${PEER_BUCKET}" \
  --context "cross_region_peer_prefix=${PREFIX}" \
  --context "vpc_id=${VPC_ID}" --context "fsx_subnet_id=${FSX_SUBNET_ID}" \
  --context "s3_data_bucket=${S3_DATA_BUCKET}" --context "image_uri=${IMAGE_URI}" \
  --context "kubernetes_version=${KUBERNETES_VERSION}" \
  --context "node_ami_release=${EKS_NODE_AMI_RELEASE}" \
  --context "control_node_ami_release=${CONTROL_NODE_AMI_RELEASE}" \
  --context "resource_profile=${RESOURCE_PROFILE}" \
  --context "learner_instance_type=${LEARNER_INSTANCE_TYPE}" \
  --context "num_rollout_workers=${NUM_ROLLOUT_WORKERS}" \
  --context "envs_per_worker=${ENVS_PER_WORKER}"
```

Each deployment creates only its own role's GPU node group, at zero nodes, and
grants its pods write access to its own bucket and read access to the other
bucket, both limited to the shared prefix. The learner can instead use an
existing Capacity Block by adding `--context capacity_reservation_id=<id>` to
the learner deployment only. The CPU node, EKS, FSx and networking are billed in
both Regions from deployment until teardown.

Run each stack's `KubeconfigCommand` output with `--alias learner` or
`--alias rollout` appended, then confirm each CPU head is Ready:

```bash
for ROLE in learner rollout; do
  kubectl --context "$ROLE" -n training wait --for=condition=Ready pod \
    -l ray.io/cluster=gr00t-rl-training,ray.io/node-type=head --timeout=600s
done
```

## Start a run

Run from `training/gr00t/rl` on the operator host. Keep the working directory;
it holds the configuration and journal needed to resume.

```bash
export PYTHONPATH="$PWD/docker${PYTHONPATH:+:$PYTHONPATH}"
WORK="$HOME/cross-region-$(date -u +%Y%m%d-%H%M%S)"; mkdir -p "$WORK"
HARD_DEADLINE="$(( $(date +%s) + 21600 ))"     # all GPU work stops here

# 1. Save each deployment's generated settings.
for ROLE in learner rollout; do
  kubectl --context "$ROLE" -n training get configmap gr00t-on-demand-runtime \
    -o json | jq -r '.data["deployment.json"]' > "$WORK/$ROLE-deployment.json"
done

# 2. Prepare the training specification once, on the learner's CPU head.
HEAD="$(kubectl --context learner -n training get pods \
  -l ray.io/cluster=gr00t-rl-training,ray.io/node-type=head \
  -o jsonpath='{.items[0].metadata.name}')"
kubectl --context learner -n training exec "$HEAD" -c ray-head -- \
  /isaac-sim/python.sh -m on_demand.cli run --run-id "$(basename "$WORK")" \
  --steps 2 --rollout-rounds 2 --hard-deadline-epoch "$HARD_DEADLINE" \
  > "$WORK/spec.txt"

# 3. Write the coordinator configuration (refuses to overwrite an existing one).
python -m on_demand.cross_region --config "$WORK/cross-region.json" --init \
  --spec "$WORK/spec.txt" --journal "$WORK/journal" \
  --learner-deployment "$WORK/learner-deployment.json" --learner-context learner \
  --rollout-deployment "$WORK/rollout-deployment.json" --rollout-context rollout

# 4. Arm one deadline guard per Region and check both receipts.
for ROLE in learner rollout; do
  nohup python -m on_demand.deadline_guard \
    --settings "$WORK/$ROLE-deployment.json" --deadline-epoch "$HARD_DEADLINE" \
    --receipt "$WORK/$ROLE-guard.json" --execute \
    > "$WORK/$ROLE-guard.log" 2>&1 < /dev/null &
done
sleep 30; cat "$WORK"/*-guard.json

# 5. Preview (no AWS or Kubernetes access), then run.
python -m on_demand.cross_region --config "$WORK/cross-region.json"
nohup python -m on_demand.cross_region --config "$WORK/cross-region.json" \
  --execute > "$WORK/coordinator.log" 2>&1 < /dev/null &
```

Step 2 reads the staged code and model metadata from FSx to record what the
run was prepared with. On a new filesystem this took about eight minutes with no
output; later runs take about a minute.

`--steps` is the number of PPO rounds; `--rollout-rounds 2` is the short
collection used with this four-environment example. Step 2 acquires no GPUs. The
specification is prepared once and used unchanged in both Regions, which is why
both filesystems must hold identical inputs. The time limits in it (`on_demand.cli
run --help`) apply per step and include node acquisition; GPU release must finish
within the cleanup limit (one hour by default) after `HARD_DEADLINE`.

To use capacity other than EKS managed node groups, add
`"capacity_factory": "module:function"` to `cross-region.json` before the first
`--execute`. The function receives the configuration and returns an object whose
`wait(role, count, deadline_epoch)` returns only once `count` nodes of that role
are ready, or all are gone when `count` is zero, and raises at the deadline.

## Monitor

| What | Where |
|---|---|
| Coordinator errors and the final result (empty while the run is healthy) | `$WORK/coordinator.log` |
| Progress: requests per step and their deadlines | `$WORK/journal/phases/` |
| Verified result of each finished step | `$WORK/journal/results/` |
| Final outcome and whether GPUs were released | `$WORK/journal/coordinator-result.json` |
| The Job for a step | `kubectl --context <role> -n training get jobs` |
| Training output of a step | `/mnt/fsx/rl-training/on-demand/<run-id>/regional-requests/<request-id>/phase.log` on that Region's FSx |
| Published results and artifacts | `s3://<role bucket>/<prefix>/<run-hash>/` |
| Node group size | EKS console, or `aws eks describe-nodegroup` in that Region |

## Stop and clean up

The run ends when the last checkpoint is published or a step fails. Either way
the coordinator scales both GPU node groups to zero and confirms the instances
are gone; `coordinator-result.json` then shows `"compute_released": true`.

To stop early, send the coordinator `SIGINT` (`kill -INT <pid>`): it releases
both node groups before exiting. Kubernetes Jobs already running stop at their own deadline. If
the coordinator is killed outright, each guard releases its Region's GPUs at
`HARD_DEADLINE`.

After a run, check each guard's `<role>-guard.json.result.json`, or confirm both
node groups are at zero and stop the guard processes. Never leave an old guard
running into a later run.

GPU release does not remove the foundations. Before deleting them, confirm the
checkpoints you need are in the learner bucket. Then, in each Region, follow the
README's [EKS teardown](../README.md#teardown) with that Region's values and add
the three `cross_region_*` context values and
`--context learner_lifecycle=on-demand` plus
`--context control_node_ami_release=...` used at deployment.

## Failure and recovery

- **Coordinator stopped or operator host rebooted:** rerun the same `--execute`
  command on the same host with the same configuration and journal. Finished
  steps are reused from their published results; a step still running is
  observed, not restarted. Another host or a copied journal is refused: run
  ownership is recorded in the learner bucket and cannot be taken over.
- **Lost connection to a cluster:** the coordinator retries until the step's
  deadline. Jobs in the Region keep running; they do not depend on the operator.
- **A step's Job failed:** after it has terminated, and within the step's
  original deadline, retry it explicitly, for example
  `python -m on_demand.cross_region --config "$WORK/cross-region.json" --execute --retry learn:0`.
  Deadlines are not extended. A step whose deadline has passed cannot be
  retried; start a new run.
- **Capacity unavailable:** the coordinator waits within the acquisition limit
  while EKS retries, then fails the run and releases everything. During a failed
  learner reacquisition the rollout nodes stay allocated and billed.
- **Never** delete the journal, the Jobs or objects under the run's S3 prefix to
  force a retry, and never edit `cross-region.json` after the first `--execute`.

## Limits

- Tested for two rounds on standard EKS with G-family instances as described
  above, including one run that followed this runbook as written with the
  default capacity adapter, the `--init` helper and both deadline guards. It
  took 3 hours 12 minutes: about 37 minutes per learn step, and 20 minutes for
  the first collection and 9 for the second. HyperPod and P-instance learners
  have not been run with this option, and the default capacity adapter supports
  EKS managed node groups only. Run the two-round example before committing to
  a long run.
- The standard deployment wrapper (`deploy-eks.sh`) does not accept the
  `cross_region_*` settings, so its preflight checks are not applied; deploy
  with `cdk` as shown and verify the image digest and node releases yourself.
- Synchronous PPO only, one learner node with four or eight GPUs, up to 16
  single-GPU rollout nodes; the same restrictions as the single-Region
  [on-demand learner](on-demand-ppo-learner.md).
- Each collection starts new episodes. Training is not bitwise repeatable; see
  [resume equivalence](on-demand-ppo-learner.md#resume-equivalence).
- Two foundations are billed for the whole run, and S3 transfer between Regions
  is charged. Artifacts are never deleted automatically from FSx or S3.
- One operator host owns a run from start to finish; there is no failover.
