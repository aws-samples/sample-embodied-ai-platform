# Experimental learner lifecycle on EKS Capacity Blocks

This path runs the [on-demand PPO workflow](on-demand-ppo-learner.md) on standard
EKS managed node groups. A persistent CPU Ray head controls a separate learner
node group backed by one EC2 Capacity Block. Rollout nodes use On-Demand EC2.
It exercises the shared durable batch/checkpoint protocol; it does not validate
HyperPod's instance-group management.

**Qualification:** backend contracts and infrastructure templates have local
tests. Native GPU PPO execution, state equivalence and live node reacquisition
on this backend remain unqualified.

A Capacity Block is prepaid. Scaling its learner to zero releases the running
instance but does not refund the reserved interval. Use this path for functional
qualification or reliable reserved capacity, not as evidence of cost savings.

## Prepare

Use an isolated EKS cluster and a private subnet in the Capacity Block's
Availability Zone. Follow the standard EKS prerequisites for S3/FSx staging,
the unified image and pinned Kubernetes/node-image releases.

The initial implementation supports one eight-GPU Capacity Block learner and
single-GPU `g6e.8xlarge` rollout nodes. Keep the same image, model and runtime
pins throughout a run. The image needs the AWS SDK dependencies documented in
the shared learner runbook.

```bash
# From training/gr00t/rl/infra, after configuring the standard EKS inputs.
export LEARNER_LIFECYCLE=on-demand
export CONTROL_NODE_AMI_RELEASE='<matching AL2023 STANDARD release>'
export EKS_NODE_AMI_RELEASE='<verified AL2023 NVIDIA release>'
export RESOURCE_PROFILE=full
export LEARNER_INSTANCE_TYPE=p5en.48xlarge
export CAPACITY_RESERVATION_ID='<purchased-capacity-block-reservation-id>'
export NUM_ROLLOUT_WORKERS=2 ENVS_PER_WORKER=4
./deploy-eks.sh
```

The preview adds a CPU node group and keeps the GPU node groups at zero. Do not
pass `--provision-nodes`; the controller owns their lifecycle. Review the
Capacity Block's actual instance type, Availability Zone, start/end times and
total price before purchasing it. A returned offering is not a held reservation.

After review, use the wrapper's `--execute` option. The regular wrapper refuses
updates while any node group has active instances, including the CPU head.
For an existing deployment, stop the controller and guards and release all
nodes before a deployment update. Do not redeploy over a running experiment.

## Run a bounded qualification

Follow the shared runbook's preview, independent operator guard, and execution
steps. The mounted `deployment.json` selects the EKS adapter automatically.
For eight environments, one collection round contains a full 2,048-step batch:
add `--rollout-rounds 1 --steps 2` to both preview and execution for a short test.

Choose an explicit work deadline at least one hour before the reservation end,
and leave additional time for filesystem export and full foundation cleanup.
EKS creates a scheduled action to scale the group to zero 40 minutes before
the Capacity Block ends. Do not modify that action.

The adapter verifies the EKS/node-group identities, pinned release, Capacity Block
binding and actual EC2/Auto Scaling membership. Ray membership must also match
before a training phase begins. Zero desired count alone is not proof of release.

The operator guard needs `eks:DescribeCluster`, `eks:DescribeNodegroup` and
`eks:UpdateNodegroupConfig` scoped to the owned cluster/node groups, plus
`ec2:DescribeInstances`, `ec2:DescribeCapacityReservations`,
`ec2:DescribeLaunchTemplateVersions` and `autoscaling:DescribeAutoScalingGroups`.
The in-cluster controller receives these permissions from the stack.

Retain the exported full training state and model metadata. Verify S3 export
completion before deleting FSx, then remove all owned foundation resources.
The guard releases GPU groups only; it does not remove the CPU node, EKS or FSx.
