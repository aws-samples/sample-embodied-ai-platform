"""Bounded instance-group scaling for an explicitly owned HyperPod cluster."""
import copy
import time

from botocore.exceptions import ConnectionClosedError, ConnectTimeoutError, EndpointConnectionError, ReadTimeoutError

from .store import StoreError


GROUP_FIELDS = {
    "InstanceGroupName", "InstanceType", "InstanceRequirements", "LifeCycleConfig",
    "ExecutionRole", "ThreadsPerCore", "InstanceStorageConfigs", "OnStartDeepHealthChecks",
    "TrainingPlanArn", "OverrideVpcConfig", "ScheduledUpdateConfig", "KubernetesConfig",
    "SlurmConfig", "CapacityRequirements", "NetworkInterface",
    "AutoPatchConfig", "ImageReleaseVersion",
}
RETRYABLE = {
    "Throttling", "ThrottlingException", "TooManyRequestsException",
    "InternalFailure", "InternalServerError", "ServiceUnavailable",
}
TRANSPORT_ERRORS = (ConnectionClosedError, ConnectTimeoutError, EndpointConnectionError, ReadTimeoutError)


def group_request(detail, count):
    """Translate DescribeCluster fields to UpdateCluster without losing settings."""
    request = {key: copy.deepcopy(value) for key, value in detail.items() if key in GROUP_FIELDS}
    if not all(request.get(key) for key in ("InstanceGroupName", "ExecutionRole", "InstanceType")):
        raise StoreError("Only explicit instance-type groups are supported")
    if request.get("InstanceRequirements"):
        raise StoreError("Flexible instance groups need separate GPU qualification")
    request["InstanceCount"] = count
    if detail.get("MinCount") is not None:
        request["MinInstanceCount"] = detail["MinCount"]
    image = detail.get("DesiredImageId") or detail.get("CurrentImageId")
    if image:
        request["ImageId"] = image
    kubernetes = detail.get("KubernetesConfig")
    if kubernetes is not None:
        request["KubernetesConfig"] = {
            name: copy.deepcopy(kubernetes.get("Desired" + name, kubernetes.get("Current" + name, default)))
            for name, default in (("Labels", {}), ("Taints", []))
        }
    return request


class HyperPod:
    def __init__(self, client, settings, *, clock=time.monotonic, sleep=time.sleep, emit=None):
        self.client = client
        self.settings = settings
        self.arn = settings["cluster_arn"]
        self.clock, self.sleep = clock, sleep
        self.emit = emit or (lambda event: None)
        self.group_names = {"learner", "rollout"}

    def describe(self):
        response = self.client.describe_cluster(ClusterName=self.arn)
        if (response.get("ClusterArn") != self.arn
                or response.get("ClusterName") != self.settings["cluster_name"]
                or response.get("Orchestrator", {}).get("Eks", {}).get("ClusterArn")
                != self.settings["eks_cluster_arn"]):
            raise StoreError("HyperPod cluster identity does not match the owned deployment")
        if response.get("NodeProvisioningMode") != "Continuous":
            raise StoreError("The configured cluster must use Continuous provisioning")
        groups = response.get("InstanceGroups", [])
        if {g["InstanceGroupName"] for g in groups} != self.group_names or len(groups) != 2:
            raise StoreError("The on-demand controller requires its dedicated two-group cluster")
        return response

    def nodes(self, group, deadline):
        result, token, seen = [], None, set()
        while True:
            self.check_deadline(deadline)
            params = {"ClusterName": self.arn, "InstanceGroupNameContains": group, "MaxResults": 100}
            if token:
                params["NextToken"] = token
            page = self.client.list_cluster_nodes(**params)
            result.extend(n for n in page.get("ClusterNodeSummaries", [])
                          if n.get("InstanceGroupName") == group
                          and n.get("InstanceStatus", {}).get("Status") != "NotFound")
            token = page.get("NextToken")
            if not token:
                return result
            if token in seen:
                raise StoreError("Repeated HyperPod pagination token")
            seen.add(token)

    def check_deadline(self, deadline):
        if self.clock() >= deadline:
            raise TimeoutError("HyperPod capacity deadline expired")

    def compatible(self, detail, group):
        expected_type = self.settings["learner_instance_type"] if group == "learner" else self.settings["rollout_instance_type"]
        if detail.get("InstanceType") != expected_type or detail.get("InstanceRequirements"):
            raise StoreError("Instance-group hardware differs from the pinned deployment")
        current, desired = detail.get("CurrentImageId"), detail.get("DesiredImageId")
        # A newly created empty group may not have a current image yet.
        if ((current is not None and current != self.settings["image_id"])
                or (desired or current) != self.settings["image_id"]
                or (detail["CurrentCount"] > 0 and current is None)):
            raise StoreError("Instance-group AMI differs from the pinned deployment")
        if detail.get("TrainingPlanArn") or detail.get("CapacityRequirements"):
            raise StoreError("This mode supports on-demand capacity, not reserved training plans")
        if detail.get("MinCount", 0) != 0:
            raise StoreError("Instance-group minimum must allow scale-to-zero")
        kubernetes = detail.get("KubernetesConfig", {})
        current_labels = kubernetes.get("CurrentLabels", {})
        desired_labels = kubernetes.get("DesiredLabels", current_labels)
        if (desired_labels.get("node-role") != group
                or (detail["CurrentCount"] and current_labels.get("node-role") != group)):
            raise StoreError("Instance-group role labels do not match the deployment")

    def wait(self, group, count, deadline, *, ready=None, aborted=None):
        if group not in self.group_names:
            raise StoreError("Unknown owned instance group")
        expected_count = 1 if group == "learner" else self.settings["rollout_workers"]
        if type(count) is not int or count not in (0, expected_count):
            raise StoreError("Only the declared instance count or zero is permitted")
        while True:
            self.check_deadline(deadline)
            if count and aborted and aborted():
                raise InterruptedError("The run was stopped before acquiring capacity")
            try:
                cluster = self.describe()
                detail = next(g for g in cluster["InstanceGroups"] if g["InstanceGroupName"] == group)
                if count:
                    self.compatible(detail, group)
                    if cluster.get("AutoScaling"):
                        raise StoreError("An external autoscaling policy conflicts with this controller")
                state = cluster["ClusterStatus"]
                if state in {"Deleting", "Failed", "RollingBack"}:
                    raise StoreError(f"HyperPod cluster cannot scale in state {state}")
                if state == "InService" and detail["TargetCount"] != count:
                    self.check_deadline(deadline)
                    request = {"ClusterName": self.arn, "InstanceGroups": [group_request(detail, count)]}
                    response = self.client.update_cluster(**request)
                    if response.get("ClusterArn") != self.arn:
                        raise StoreError("UpdateCluster returned a different cluster")
                    self.emit({"group": group, "event": "target_requested", "count": count})
                elif state == "InService" and detail["TargetCount"] == count:
                    nodes = self.nodes(group, deadline)
                    running = [n for n in nodes if n.get("InstanceStatus", {}).get("Status") == "Running"]
                    service_ready = (detail["CurrentCount"] == count and len(nodes) == count
                                     and len(running) == count)
                    if service_ready and (ready is None or ready(group, count)):
                        self.emit({"group": group, "event": "capacity_confirmed", "count": count})
                        return {"group": group, "count": count,
                                "instance_ids": [n["InstanceId"] for n in nodes]}
            except Exception as exc:
                code = getattr(exc, "response", {}).get("Error", {}).get("Code")
                if code not in RETRYABLE and not isinstance(exc, TRANSPORT_ERRORS):
                    raise
                self.emit({"group": group, "event": "retry", "code": code or type(exc).__name__})
            delay = min(self.settings.get("poll_seconds", 10), max(0, deadline - self.clock()))
            if delay:
                self.sleep(delay)
