"""Node-group and RayCluster pod reconciliation for the standard-EKS wrapper."""
import json
import subprocess
import time

import eks_preflight

NAMESPACE = "training"
RAY_CLUSTER = "gr00t-rl-training"
GPU = "nvidia.com/gpu"
SIZE_TIMEOUT = 600
POD_TIMEOUT = 180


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
        time.sleep(10)  # intentional poll or retry interval. nosemgrep: arbitrary-sleep


def intended_sizes(a, aws):
    """Desired size of each node group as declared by the deployed template."""
    body = aws["cloudformation"].get_template(StackName=a.stack, TemplateStage="Processed")["TemplateBody"]
    resources = (json.loads(body) if isinstance(body, str) else body)["Resources"]
    physical = {}
    for page in aws["cloudformation"].get_paginator("list_stack_resources").paginate(StackName=a.stack):
        for item in page["StackResourceSummaries"]:
            if item["ResourceType"] == "AWS::EKS::Nodegroup":
                physical[item["LogicalResourceId"]] = item.get("PhysicalResourceId", "")
    sizes = {}
    for logical, resource in resources.items():
        if resource["Type"] != "AWS::EKS::Nodegroup":
            continue
        desired = resource["Properties"].get("ScalingConfig", {}).get("DesiredSize")
        if desired is None:
            continue
        # The physical ID is the node group name, optionally prefixed by its cluster.
        cluster, _, name = physical.get(logical, "").rpartition("/")
        if type(desired) is not int or not name or cluster not in ("", a.cluster):
            raise RuntimeError(f"Cannot determine the deployed size of node group {logical}")
        sizes[name] = desired
    return sizes


def reconcile_sizes(a, aws, timeout=SIZE_TIMEOUT):
    """Raise node groups left below the template's desired size; never lower one.

    CloudFormation compares a template with the previous template, not with the
    live group, so a group scaled outside the stack keeps its size on redeploy.
    """
    from eval_checkpoint import resize
    deadline = time.monotonic() + timeout
    for name, intended in sorted(intended_sizes(a, aws).items()):
        scaling = nodegroup(a, aws, name)["scalingConfig"]
        if scaling["desiredSize"] >= intended:
            print(f"Node group {name}: desired size {scaling['desiredSize']} satisfies the template ({intended})", flush=True)
            continue
        if intended > scaling["maxSize"]:
            raise RuntimeError(f"Node group {name} allows at most {scaling['maxSize']} nodes; the template requests {intended}")
        print(f"Node group {name}: desired size {scaling['desiredSize']} -> {intended} (template value was not applied by the stack update)", flush=True)
        resize(a, aws, name, intended, deadline)


def kubectl(kubeconfig, environment, *args):
    command = ["kubectl", "--kubeconfig", str(kubeconfig), "--request-timeout=20s", "-n", NAMESPACE, *args]
    result = subprocess.run(command, env=environment, text=True, capture_output=True, timeout=30)  # argument list, no shell. nosemgrep: dangerous-subprocess-use-audit
    if result.returncode:
        raise RuntimeError(f"kubectl {args[0]} failed: {result.stderr.strip()}")
    return result.stdout


def env_value(item):
    return item.get("valueFrom") or item.get("value") or ""


def pod_difference(spec, pod):
    """Say how a pod departs from its RayCluster group template; None if it agrees.

    Only fields the template defines are compared, because the operator and the
    API server add environment variables, selectors and defaults of their own.
    """
    labels = pod["metadata"].get("labels", {})
    if labels.get("ray.io/node-type") == "head":
        group = spec["headGroupSpec"]
    elif labels.get("ray.io/node-type") == "worker":
        group = next((item for item in spec.get("workerGroupSpecs", [])
                      if item["groupName"] == labels.get("ray.io/group")), None)
        if group is None:
            return f"worker group {labels.get('ray.io/group')} is not defined by the RayCluster"
    else:
        return None
    template, actual = group["template"]["spec"], pod["spec"]
    for key, value in template.get("nodeSelector", {}).items():
        found = actual.get("nodeSelector", {}).get(key)
        if found != value:
            return f"nodeSelector {key}={found} (RayCluster: {value})"
    wanted = template["containers"][0]
    container = next((item for item in actual["containers"] if item["name"] == wanted["name"]), None)
    if container is None:
        return f"container {wanted['name']} is missing"
    found, value = (str(item.get("resources", {}).get("limits", {}).get(GPU, 0)) for item in (container, wanted))
    if found != value:
        return f"{GPU} limit {found} (RayCluster: {value})"
    env = {item["name"]: item for item in container.get("env", [])}
    for item in wanted.get("env", []):
        found = env_value(env[item["name"]]) if item["name"] in env else None
        if found != env_value(item):
            return f"env {item['name']}={found} (RayCluster: {env_value(item)})"
    return None


def reconcile_pods(kubeconfig, environment, timeout=POD_TIMEOUT):
    """Delete RayCluster pods created from a superseded spec.

    The operator never recreates a pod when the RayCluster template changes, so
    an outdated Pending head pod would block the run indefinitely. Pods that
    agree with the template are never touched. Replacements are not awaited:
    the operator itself may still be waiting for the first node.
    """
    deadline = time.monotonic() + timeout
    deleted = {}
    while True:
        problem = None
        try:
            raw = kubectl(kubeconfig, environment, "get", "raycluster", RAY_CLUSTER, "--ignore-not-found", "-o", "json")
            if not raw.strip():
                print(f"RayCluster {RAY_CLUSTER} is absent; no pods to reconcile.", flush=True)
                return
            spec = json.loads(raw)["spec"]
            pods = json.loads(kubectl(kubeconfig, environment, "get", "pods", "-l", f"ray.io/cluster={RAY_CLUSTER}",
                                      "-o", "json"))["items"]
            outdated = {}
            terminating = []
            for pod in pods:
                reason = pod_difference(spec, pod)
                if not reason:
                    continue
                if pod["metadata"].get("deletionTimestamp"):
                    # Deletion is already accepted. A pod whose node is still pulling
                    # the image only terminates after the pull, which can take minutes;
                    # the operator replaces it then, so it is not a failure here.
                    terminating.append(pod["metadata"]["name"])
                    continue
                outdated[pod["metadata"]["name"]] = reason
                if pod["metadata"]["uid"] not in deleted:
                    print(f"Deleting outdated pod {pod['metadata']['name']}: {reason}", flush=True)
                    kubectl(kubeconfig, environment, "delete", "pod", pod["metadata"]["name"],
                            "--wait=false", "--ignore-not-found")
                    deleted[pod["metadata"]["uid"]] = pod["metadata"]["name"]
            if not outdated:
                note = f"; still terminating: {', '.join(sorted(terminating))}" if terminating else ""
                print(f"RayCluster pods agree with the current spec ({len(pods)} present, "
                      f"{len(deleted)} outdated deleted{note}).", flush=True)
                return
            problem = (f"{len(outdated)} RayCluster pod(s) still differ from the current spec: "
                       + "; ".join(f"{name} ({reason})" for name, reason in sorted(outdated.items()))
                       + f". Run: kubectl -n {NAMESPACE} delete pod " + " ".join(sorted(outdated)))
        except (RuntimeError, subprocess.TimeoutExpired) as exc:
            problem = f"RayCluster pods could not be checked: {exc}"
        if time.monotonic() >= deadline:
            raise RuntimeError(f"{problem} (after {timeout}s)")
        time.sleep(5)  # intentional poll or retry interval. nosemgrep: arbitrary-sleep


def after_provision(a, aws, kubeconfig):
    """Make the live node groups and pods agree with the stack just deployed."""
    reconcile_sizes(a, aws)
    # A first deployment had no outputs to read before the stack existed.
    outputs = owned(a, aws)
    subprocess.run(eks_preflight.configure_kubectl(a, outputs, kubeconfig), env=a.env, check=True, timeout=45)  # argument list, no shell. nosemgrep: dangerous-subprocess-use-audit
    reconcile_pods(kubeconfig, a.env)
