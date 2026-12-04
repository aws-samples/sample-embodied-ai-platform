# Experimental EKS learner lifecycle

This path runs the [on-demand PPO workflow](on-demand-ppo-learner.md) on standard
EKS managed node groups. A persistent CPU Ray head controls a separate learner
node group using ordinary On-Demand EC2 or an existing Capacity Block. Rollout
nodes use On-Demand EC2. The controller exercises the shared durable batch and
full-checkpoint protocol.

**What was tested:** a two-Region run on standard EKS completed two PPO rounds
with a four-L40S `g6e.12xlarge` learner and two single-L40S `g6e.8xlarge`
rollout nodes. The learner was released after each update and a new instance was acquired for
the next; it restored policy, optimizer and training state from the published
checkpoint each time. P-instance learners and Capacity Block allocation and
reacquisition were not tested, and the G-family run does not establish
H100/H200 performance.

Releasing the learner between updates is not automatically cheaper. In that
short test it cost about 20 to 24% more and took about 30% longer than keeping
the learner running would have. With a Capacity Block it never pays off,
because the learner's idle time is already bought. See
[when it pays off](on-demand-ppo-learner.md#when-it-pays-off).

## Capacity selection

Set `learner_lifecycle=on-demand` in CDK, or `LEARNER_LIFECYCLE=on-demand` in the
deployment wrapper. The runtime's canonical `backend` is `eks`;
`learner_capacity_mode` selects `on-demand` or `capacity-block`. If that mode is
omitted, a supplied `capacity_reservation_id` selects `capacity-block`; otherwise
it selects `on-demand`. The legacy `backend=eks-capacity-block` remains an
accepted alias. Retain the generated deployment settings for the controller
and guard.

For plain On-Demand, omit the reservation ID. For a block, supply an existing
reservation and its matching instance type and Availability Zone. Neither CDK
nor the runtime purchases capacity. A Capacity Block is prepaid; releasing its
instance does not refund the reserved interval.

## Prepare

Use an isolated EKS cluster and an explicit private GPU/FSx subnet. Follow the
standard EKS prerequisites for S3/FSx staging, the unified image and pinned
Kubernetes/node-image releases. A Capacity Block requires its own Availability
Zone; ordinary On-Demand requires no block reservation.

Known G-family learner profiles use one instance with four or eight GPUs:

| Learner instance | GPUs | Resource profile |
|---|---|---|
| `g6.24xlarge` | 4 L4 | `small-node` |
| `g6e.12xlarge` | 4 L40S | `small-node` |
| `g6e.48xlarge` | 8 L40S | `full` |

These are configuration choices, not capacity-availability claims. Rollout nodes
remain single-GPU `g6e.8xlarge`. Preserve GPU count, image, model and runtime pins
throughout a run, including the shared runbook's AWS SDK dependencies.

```bash
# From training/gr00t/rl/infra, after configuring the standard EKS inputs.
export LEARNER_LIFECYCLE=on-demand MODE=train
export CONTROL_NODE_AMI_RELEASE='<matching AL2023 STANDARD release>'
export EKS_NODE_AMI_RELEASE='<verified AL2023 NVIDIA release>'
export RESOURCE_PROFILE=small-node LEARNER_INSTANCE_TYPE=g6.24xlarge
export NUM_ROLLOUT_WORKERS=2 ENVS_PER_WORKER=2
unset CAPACITY_RESERVATION_ID
./deploy-eks.sh
```

The preview describes a CPU node group and GPU node groups starting at zero;
deployment does not start PPO. Do not pass `--provision-nodes`; the controller
owns GPU allocation. Confirm CPU-head readiness and the FSx mount before any
GPU acquisition. Quota and instance-type checks do not guarantee allocation.

For an existing eight-GPU block, use `RESOURCE_PROFILE=full`, its matching
`LEARNER_INSTANCE_TYPE` and `CAPACITY_RESERVATION_ID` instead. Verify the
reservation's region, Availability Zone, start/end times and ownership before
deployment.

After review, use the wrapper's `--execute` option. The regular wrapper refuses
updates while any node group has active instances, including the CPU head.
For an existing deployment, stop the controller and guards and release all
nodes before a deployment update. Do not redeploy over a running experiment.

## Run a bounded test

Follow the shared runbook's preview, independent operator guard, and execution
steps. The mounted `deployment.json` selects the EKS adapter automatically.
For the four-environment G example, add `--rollout-rounds 2 --steps 2` to both
preview and execution for a complete 2,048-sample batch and two updates.
With eight environments, use `--rollout-rounds 1 --steps 2`.

Use fixed work, GPU-release and foundation-cleanup deadlines in either mode,
including time to verify filesystem export. With a Capacity Block, end work at
least one hour before its expiry. The block deployment adds a scheduled action
to scale the group to zero 40 minutes before expiry; do not modify it. Ordinary
On-Demand has no block-expiry action and still needs independent deadline guards.

The adapter verifies EKS/node-group identities, pinned releases, the selected
capacity mode and actual EC2/Auto Scaling membership. Block mode additionally
checks the reservation binding and window. Ray membership must match before a
training phase begins. Zero desired count alone is not proof of release.

The operator guard needs `eks:DescribeCluster`, `eks:DescribeNodegroup` and
`eks:UpdateNodegroupConfig` scoped to the owned cluster/node groups, plus
`ec2:DescribeInstances`, `ec2:DescribeCapacityReservations`,
`ec2:DescribeLaunchTemplateVersions` and `autoscaling:DescribeAutoScalingGroups`.
The in-cluster controller receives these permissions from the stack.

Retain the exported full training state and model metadata. Verify S3 export
completion before deleting FSx, then remove all owned foundation resources.
The guard releases GPU groups only; it does not remove the CPU node, EKS or FSx.
The CPU head, control plane, storage and networking remain billable until removed.
