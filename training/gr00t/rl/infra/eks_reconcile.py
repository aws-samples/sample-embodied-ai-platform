"""Node-group operations for the standard-EKS wrapper."""
import time

import eks_preflight


def owned(a, aws):
    """Return the outputs of a settled stack that owns the selected cluster."""
    cluster = eks_preflight.optional(aws["eks"], "describe_cluster", {"ResourceNotFoundException"}, name=a.cluster)
    stack = eks_preflight.optional(aws["cloudformation"], "describe_stacks", {"ValidationError"}, StackName=a.stack)
    if not cluster or not stack:
        raise RuntimeError("EKS cluster and stack must both exist; check EKS_STACK_NAME and EKS_CLUSTER_NAME")
    detail = stack["Stacks"][0]
    if detail["StackStatus"].endswith("_IN_PROGRESS"):
        raise RuntimeError(f"Stack is {detail['StackStatus']}; wait for the stack operation to finish")
    outputs = {item["OutputKey"]: item["OutputValue"] for item in detail.get("Outputs", [])}
    if outputs.get("ClusterName") != a.cluster:
        raise RuntimeError("EKS_STACK_NAME does not own the selected EKS_CLUSTER_NAME")
    return outputs


def nodegroup(a, aws, name):
    return aws["eks"].describe_nodegroup(clusterName=a.cluster, nodegroupName=name)["nodegroup"]


def remaining(a, aws, name):
    """Describe the capacity a node group still holds; None once verifiably empty."""
    group = nodegroup(a, aws, name)
    names = [item["name"] for item in group.get("resources", {}).get("autoScalingGroups", [])]
    scaling = aws["autoscaling"].describe_auto_scaling_groups(AutoScalingGroupNames=names)["AutoScalingGroups"] if names else []
    if not names or len(scaling) != len(names):
        raise RuntimeError(f"Cannot verify Auto Scaling resources for {name}")
    desired = max([group["scalingConfig"]["desiredSize"], *(item["DesiredCapacity"] for item in scaling)])
    instances = sorted(instance["InstanceId"] for item in scaling for instance in item["Instances"])
    if desired or instances:
        return f"{name}: desired size {desired}, instances {', '.join(instances) or 'none'}"


def release(a, aws):
    """Scale every node group of the owned cluster to zero; EKS and FSx are kept."""
    from eval_checkpoint import resize
    owned(a, aws)
    names = [name for page in aws["eks"].get_paginator("list_nodegroups").paginate(clusterName=a.cluster)
             for name in page["nodegroups"]]
    groups = {name: nodegroup(a, aws, name) for name in names}
    if any(group.get("labels", {}).get("node-role") == "on-demand-control" for group in groups.values()):
        # Its controller resizes the GPU groups and runs on a group that must keep one node.
        raise RuntimeError("This cluster uses learner_lifecycle=on-demand: its controller owns GPU allocation "
                           "and releases GPU nodes itself. --release-nodes supports always-on deployments only.")
    deadline = time.monotonic() + a.release_timeout
    for name, group in groups.items():
        desired = group["scalingConfig"]["desiredSize"]
        if not desired:
            print(f"Node group {name}: desired size already 0", flush=True)
            continue
        print(f"Node group {name}: desired size {desired} -> 0", flush=True)
        try:
            resize(a, aws, name, 0, deadline)
        except TimeoutError:
            break  # The final check below reports what is still running.
    while True:
        active = [text for text in (remaining(a, aws, name) for name in names) if text]
        if not active:
            print("All node groups are empty. The EKS control plane and FSx are retained and still incur charges.", flush=True)
            return
        if time.monotonic() >= deadline:
            raise RuntimeError(f"Node release was not confirmed within {a.release_timeout}s; still present: "
                               + "; ".join(active) + ". Repeat --release-nodes --execute to check again.")
        time.sleep(10)
