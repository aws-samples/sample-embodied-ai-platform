# Experimental on-demand PPO learner

This opt-in HyperPod path releases the learner during synchronous rollout
collection. A CPU Ray head stays available, trajectories are committed to FSx,
and a newly allocated learner restores full training state to consume the batch.
The default training path remains always on.

For the same application workflow on EKS managed node groups, see
[EKS learner lifecycle](eks-capacity-block-learner.md), using ordinary On-Demand
capacity or an existing Capacity Block. Its canonical runtime backend is `eks`,
with `learner_capacity_mode=on-demand|capacity-block`; the old
`eks-capacity-block` backend name remains an alias. Omitting the mode infers
block capacity only when a reservation ID is supplied. To place rollouts and
the learner in different Regions, see [cross-region PPO](cross-region-ppo.md).

**What was tested:** a two-Region run on standard EKS completed two PPO rounds
with a four-L40S `g6e.12xlarge` learner and two single-L40S `g6e.8xlarge`
rollout nodes. The learner was released after each update and a new instance was acquired for
the next; it restored policy, optimizer and training state from the published
checkpoint each time. On HyperPod, only the CPU head, empty GPU groups,
rollout-node allocation and release, and FSx/S3 commits of test artifacts were
checked; a learner was never released and reacquired there. P-instance learners
and Capacity Block reacquisition were not tested. Read
[when it pays off](#when-it-pays-off) before choosing this mode, and start
with a bounded small-profile run.

## Lifecycle

```mermaid
flowchart LR
    B["Bootstrap full training state"] --> R["Release learner"]
    R --> C["Collect with committed policy"]
    C --> D["Commit trajectories on FSx"]
    D --> A["Acquire learner"]
    A --> L["Restore and run native PPO"]
    L --> S["Commit next full checkpoint"]
    S --> R
```

Bootstrap is required once, including the value head and optimizer state. Each
subsequent update restores model, optimizer, scheduler and per-rank random state.
The payload retains actions, old log probabilities, bootstrap values, exact
policy inputs and termination information. Native RLinf code computes masks,
advantages and PPO updates.

An interrupted update can be recomputed from its parent checkpoint. Immutable
records prevent two committed state advances for one batch; they do not guarantee
that an interrupted computation executes only once. Each collection starts new
episodes. This is not mid-episode environment recovery, and a restored update
matches an uninterrupted one only up to the run-to-run variation described in
[resume equivalence](#resume-equivalence).

The initial implementation supports synchronous GR00T FSDP, one learner with
four or eight GPUs, and up to 16 single-GPU rollout nodes. The HyperPod path rejects training
plans, asynchronous PPO, actor CPU offload and in-training evaluation. Preserve
the learner GPU count, image digest, model directory and configuration for a run.
Build the unified image with its pinned Boto3/Botocore 1.43.123 dependencies.
Older images can lack HyperPod scaling and AMI fields even when training works.
Preview validates those API capabilities, and the run records the SDK versions.

## Prepare a dedicated deployment

Follow [HyperPod setup](../README.md#hyperpod-on-eks), including image and
code/model staging, compatible GPU AMI, EKS version and subnet pins. The controller
owns both `learner` and `rollout` groups. Do not switch the lifecycle of an active
training deployment.

```bash
# From training/gr00t/rl/infra, with standard HyperPod inputs configured.
export LEARNER_LIFECYCLE=on-demand
export CONTROL_NODE_AMI_RELEASE='<verified EKS AL2023 STANDARD release>'
export RESOURCE_PROFILE=small-node
export LEARNER_INSTANCE_TYPE=ml.g6.24xlarge
export NUM_ROLLOUT_WORKERS=2 ENVS_PER_WORKER=2
unset TRAINING_PLAN_ARN
./deploy-hyperpod-eks.sh
```

Review before adding `--execute`. This adds one `m7i.2xlarge` CPU node with an
explicit EKS AMI release, Lustre client and a 200 GiB volume. Both GPU groups start
at zero; deployment does not start PPO. The unified image is reused with the
runtime mounted from a ConfigMap on every Ray pod.

The CPU node, EKS, FSx and networking incur charges while retained. Zero GPU
targets do not mean zero infrastructure cost. Verify the CPU image, Lustre mount
and pod readiness before allocating GPUs.

## Preview and arm the independent deadline

Use the infrastructure Python environment on an operator host that remains
available. Select the CPU head:

```bash
HEAD="$(kubectl get pods -n training \
  -l ray.io/cluster=gr00t-rl-training,ray.io/node-type=head \
  -o jsonpath='{.items[0].metadata.name}')"
kubectl wait -n training --for=condition=Ready "pod/${HEAD}" --timeout=600s
RUN_ID="ondemand-$(date -u +%Y%m%d-%H%M%S)"
HARD_DEADLINE="$(( $(date +%s) + 21600 ))"
kubectl exec -n training "$HEAD" -c ray-head -- \
  /isaac-sim/python.sh -m on_demand.cli run \
  --run-id "$RUN_ID" --steps 2 --hard-deadline-epoch "$HARD_DEADLINE"
```

The preview validates staged configuration without acquiring capacity. It
requires the pinned synchronous RLinf interfaces. Shared RLinf/GR00T/workflow
source and model metadata are hashed; changes during a run fail validation.

Before execution, export the exact deployment identity and arm the external
guard. Its credentials need SageMaker `DescribeCluster`, `ListClusterNodes`
and `UpdateCluster`, plus `eks:DescribeCluster` on the associated EKS cluster
and permission to pass the existing execution role to SageMaker. HyperPod
validates the EKS association when processing an update.

```bash
GUARD_DIR="$(mktemp -d)"
kubectl get configmap gr00t-on-demand-runtime -n training -o json \
  | jq -r '.data["deployment.json"]' > "$GUARD_DIR/deployment.json"
PYTHONPATH="$(cd ../docker && pwd)${PYTHONPATH:+:$PYTHONPATH}" \
  nohup python3 -m on_demand.deadline_guard \
    --settings "$GUARD_DIR/deployment.json" \
    --deadline-epoch "$HARD_DEADLINE" --cleanup-seconds 3600 \
    --receipt "$GUARD_DIR/armed.json" --execute \
    > "$GUARD_DIR/guard.log" 2>&1 < /dev/null &
GUARD_PID=$!
for attempt in $(seq 1 30); do
  test -s "$GUARD_DIR/armed.json" && break
  kill -0 "$GUARD_PID" || break
  sleep 1
done
test -s "$GUARD_DIR/armed.json" && cat "$GUARD_DIR/armed.json"
```

Continue only after the receipt identifies the intended cluster and deadline.
The guard only releases the two GPU groups. It can operate without Ray or FSx;
it does not delete the cluster, CPU node or storage.

## Run and inspect

```bash
kubectl exec -n training "$HEAD" -c ray-head -- \
  /isaac-sim/python.sh -m on_demand.cli run \
  --run-id "$RUN_ID" --steps 2 --hard-deadline-epoch "$HARD_DEADLINE" --execute
```

The controller also arms a separate deadline process on the CPU head before
allocation. It checks HyperPod counts, node status and Ray membership before each
phase. Collection requires the learner to be absent. Pending capacity consumes
the existing budget. Default work/acquisition/phase/cleanup limits are
six/one/three/one hours.

For a shorter functional check on this four-environment profile, add
`--rollout-rounds 2` to both preview and execution. This reduces collection from
eight rounds to two while retaining a complete 2,048-sample optimizer batch.
The selected workload is frozen in the run specification; it is not directly
comparable with the default eight-round run.

Artifacts live at `/mnt/fsx/rl-training/on-demand/<run-id>/`:

| Path | Contents |
|---|---|
| `run.json` | Frozen configuration, source/metadata hashes, image and cluster identity |
| `batches/`, `checkpoints/` | Immutable version records and parent linkage |
| `objects/` | Trajectory parts, full checkpoints and phase metrics |
| `attempts/` | Incomplete work retained for inspection |
| `events.jsonl`, `logs/` | Controller transitions and native phase logs |
| `result.json` | Completed steps, final artifact and release status |

If the `kubectl exec` connection closes, reconnect and check the native process,
`result.json` and the phase logs. A lost connection does not establish that the
controller stopped. Wait for its terminal result before checking exports and
removing the foundation while the work window remains open. Keep the original
deadline guards active; a missing result file must not extend cleanup deadlines.

On success or failure, the controller attempts to release both GPU groups.
Success requires the requested updates to be committed and release confirmed.
`compute_released` refers to GPU groups, not the foundation. After a controller
process loss, restart the same command with identical settings and deadline.
A terminal failed run does not resume training; repeating it can only retry
unconfirmed cleanup within the original cleanup budget.

Do not start another run while the previous operator guard is armed. Let it
finish at the deadline and check its `.result.json`, or, after independently
confirming zero current/target nodes in both groups, stop that specific guard
PID. An old guard must never be left to stop a later run.

Keep FSx until required artifacts have exported to S3 and sizes/hashes have been
checked. GPU release does not establish S3 export completion. All versions and
failed attempts remain on FSx; there is no automatic retention cleanup. The
per-artifact size limit rejects oversized publication after writing and is not
a filesystem quota.

## When it pays off

Releasing the learner saves its cost during rollout collection, but each round
adds release and reacquisition time during which the rollout fleet is also
billed. In a short two-round test (rollout collection of 4.5 to 7 minutes per
round), the lifecycle cost about 20 to 24% more and took about 30% longer than
keeping the learner running would have. Each round added roughly 18 to 20
minutes. Restoring training state takes about one minute of that; the rest is
node provisioning, image pull and orchestration.

It breaks even when rollout collection time per round exceeds:

```text
(whole-fleet hourly price / learner hourly price) x added minutes per round
```

With an on-demand `p5.48xlarge` learner and eight `g6e.8xlarge` rollout nodes
that is roughly 31 to 43 minutes. Rollouts of about 165 minutes per iteration
have been measured for that fleet, so a saving of about 40% per iteration is
projected there. It is not measured: that fleet has not run with this lifecycle.

It never pays off when the learner's time is prepaid through a Capacity Block
or a training plan, because the idle time is already bought. Capacity can also
be unavailable after collection, which extends billed rollout-node time.

## Resume equivalence

Training with this recipe (bf16, four ranks) is not bitwise repeatable. Three
fresh executions of the same learn phase from the same checkpoint and batch
differed from each other by 8 to 9% of the update's L2 norm (0.082 to 0.089). A
run resumed from a checkpoint differs from a fresh one by the same amount.
Restored parameters, inputs and the first forward loss are bit-identical;
differences begin at the first backward pass. Treat a resumed run as equivalent
to a fresh run up to this run-to-run variation, and do not expect
bitwise-identical checkpoints.

## Limits

- Tested once, for two PPO rounds, on standard EKS with the G-family fleet
  described at the top. On HyperPod the learner release-and-reacquire cycle
  was not tested; P-instance learners and Capacity Block reacquisition were
  not tested on either backend.
- No cost saving has been measured; see [when it pays off](#when-it-pays-off).

Run `python -m unittest discover -s tests -v` from `infra` with its requirements
and the test dependency `PyYAML` installed. For native CPU adapter checks, also install the runtime's pinned Ray,
PyTorch, Hydra and OmegaConf versions and set `RLINF_SOURCE` to the pinned
synchronous RLinf checkout. These checks do not allocate AWS resources.
