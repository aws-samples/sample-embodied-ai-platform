"""Bounded EKS scaling with ordinary On-Demand or Capacity Block learners."""
import re
import time

from .hyperpod import RETRYABLE, TRANSPORT_ERRORS
from .store import StoreError


def capacity_shortage(group):
    """Recognize the actual EKS health report for transient EC2 capacity loss."""
    issues = (group.get("health") or {}).get("issues") or []
    return bool(issues) and all(
        issue.get("code") == "AsgInstanceLaunchFailures"
        and re.search(r"\bInsufficientInstanceCapacity\b", issue.get("message") or "")
        for issue in issues
    )


def learner_capacity_mode(settings):
    """Resolve a capacity source without coupling it to a GPU family."""
    reservation = settings.get("capacity_reservation_id")
    legacy = settings.get("backend") == "eks-capacity-block"
    mode = settings.get("learner_capacity_mode")
    if mode is None:
        mode = "capacity-block" if reservation or legacy else "on-demand"
    if mode not in ("on-demand", "capacity-block"):
        raise StoreError("learner_capacity_mode must be on-demand or capacity-block")
    if legacy and mode != "capacity-block":
        raise StoreError("The legacy eks-capacity-block backend requires capacity-block mode")
    if mode == "on-demand" and reservation:
        raise StoreError("An On-Demand learner must not specify a Capacity Block reservation")
    has_learner = "learner" in settings.get("nodegroups", {})
    if mode == "capacity-block" and has_learner and (
            not isinstance(reservation, str) or not reservation):
        raise StoreError("Capacity Block learners require an explicit reservation ID")
    return mode


class EksCapacity:
    def __init__(self, clients, settings, *, clock=time.monotonic, wall=time.time,
                 sleep=time.sleep, emit=None):
        self.clients, self.settings = clients, settings
        self.arn = settings["cluster_arn"]
        self.clock, self.wall, self.sleep = clock, wall, sleep
        self.emit = emit or (lambda value: None)
        self.learner_capacity_mode = learner_capacity_mode(settings)

    def describe(self, *, for_allocation=True):
        cluster = self.clients["eks"].describe_cluster(
            name=self.settings["cluster_name"])["cluster"]
        if cluster["arn"] != self.arn or cluster["name"] != self.settings["cluster_name"]:
            raise StoreError("EKS cluster identity differs from the deployment")
        if for_allocation:
            if cluster["version"] != self.settings["kubernetes_version"]:
                raise StoreError("EKS cluster version differs from the deployment")
            if cluster["status"] != "ACTIVE":
                raise StoreError("The EKS control plane is not active")
        return cluster

    def group(self, role):
        identity = self.settings["nodegroups"][role]
        group = self.clients["eks"].describe_nodegroup(
            clusterName=self.settings["cluster_name"],
            nodegroupName=identity["name"])["nodegroup"]
        if (group["nodegroupArn"] != identity["arn"]
                or group["nodegroupName"] != identity["name"]
                or group["clusterName"] != self.settings["cluster_name"]):
            raise StoreError("EKS node-group identity differs from the deployment")
        return group

    def expected_count(self, role):
        return 1 if role == "learner" else self.settings["rollout_workers"]

    def compatible(self, group, role):
        expected_type = self.settings[role + "_instance_type"]
        block = role == "learner" and self.learner_capacity_mode == "capacity-block"
        expected_capacity = "CAPACITY_BLOCK" if block else "ON_DEMAND"
        scaling = group["scalingConfig"]
        if (scaling["minSize"] != 0 or scaling["maxSize"] != self.expected_count(role)
                or group.get("capacityType") != expected_capacity
                or group.get("releaseVersion") != self.settings["node_ami_release"]
                or group.get("version") != self.settings["kubernetes_version"]
                or group.get("labels", {}).get("node-role") != role):
            raise StoreError("EKS node-group capacity, image, labels or bounds differ")
        template = group.get("launchTemplate", {})
        data = {}
        if template:
            if not template.get("id") or not template.get("version"):
                raise StoreError("An explicit EKS launch template must include its version")
            versions = self.clients["ec2"].describe_launch_template_versions(
                LaunchTemplateId=template["id"], Versions=[str(template["version"])])["LaunchTemplateVersions"]
            if len(versions) != 1:
                raise StoreError("Ambiguous EKS launch-template version")
            data = versions[0]["LaunchTemplateData"]
        if block:
            if not template.get("id") or not template.get("version"):
                raise StoreError("The Capacity Block learner requires an explicit launch template")
            reservation = data.get("CapacityReservationSpecification", {}).get("CapacityReservationTarget", {})
            if (data.get("InstanceType") != expected_type
                    or data.get("InstanceMarketOptions", {}).get("MarketType") != "capacity-block"
                    or reservation.get("CapacityReservationId") != self.settings["capacity_reservation_id"]):
                raise StoreError("Learner launch template differs from the purchased Capacity Block")
        else:
            if (group.get("instanceTypes") not in (None, [], [expected_type])
                    or (not group.get("instanceTypes") and data.get("InstanceType") != expected_type)
                    or data.get("InstanceType", expected_type) != expected_type):
                raise StoreError("On-Demand instance type differs from the deployment")
            if (data.get("InstanceMarketOptions") or
                    data.get("CapacityReservationSpecification", {}).get("CapacityReservationTarget")):
                raise StoreError("On-Demand launch template must not select Spot or a targeted reservation")

    def block_ready(self):
        rows = self.clients["ec2"].describe_capacity_reservations(
            CapacityReservationIds=[self.settings["capacity_reservation_id"]])["CapacityReservations"]
        if len(rows) != 1:
            raise StoreError("Capacity Block not found")
        block = rows[0]
        if (block["CapacityReservationId"] != self.settings["capacity_reservation_id"]
                or block.get("InstanceType") != self.settings["learner_instance_type"]
                or block.get("TotalInstanceCount") not in (0, 1)
                or block.get("ReservationType") != "capacity-block"):
            raise StoreError("Capacity reservation does not match the single-node learner")
        deadline = self.settings.get("hard_deadline_epoch")
        if deadline is None or float(deadline) > block["EndDate"].timestamp() - 3600:
            raise StoreError("The work deadline must precede Capacity Block end by at least one hour")
        if self.wall() >= block["EndDate"].timestamp() - 3600:
            raise StoreError("The Capacity Block is too close to its managed shutdown")
        if block["State"] not in ("active", "scheduled", "pending", "payment-pending"):
            raise StoreError("Capacity Block is unavailable: " + block["State"])
        # A purchased, scheduled block can report zero instances until activation.
        # Do not request a node until EC2 confirms the single-instance capacity.
        return (block["State"] == "active" and block["TotalInstanceCount"] == 1
                and self.wall() >= block["StartDate"].timestamp())

    def instances(self, group, deadline):
        names = [value["name"] for value in group.get("resources", {}).get("autoScalingGroups", [])]
        if len(names) != 1:
            raise StoreError("Expected one dedicated Auto Scaling group per EKS node group")
        groups = self.clients["autoscaling"].describe_auto_scaling_groups(
            AutoScalingGroupNames=names)["AutoScalingGroups"]
        if len(groups) != 1 or groups[0]["AutoScalingGroupName"] != names[0]:
            raise StoreError("Owned Auto Scaling group could not be identified")
        instances, token, seen = [], None, set()
        while True:
            if self.clock() >= deadline:
                raise TimeoutError("EKS instance enumeration deadline expired")
            args = {"Filters": [
                {"Name": "tag:aws:autoscaling:groupName", "Values": names},
                {"Name": "instance-state-name",
                 "Values": ["pending", "running", "stopping", "stopped", "shutting-down"]},
            ]}
            if token:
                args["NextToken"] = token
            response = self.clients["ec2"].describe_instances(**args)
            instances.extend(i for reservation in response["Reservations"] for i in reservation["Instances"])
            token = response.get("NextToken")
            if not token:
                return groups[0], instances
            if token in seen:
                raise StoreError("Repeated EC2 pagination token")
            seen.add(token)

    def wait(self, role, count, deadline, *, ready=None, aborted=None):
        if role not in ("learner", "rollout") or type(count) is not int:
            raise StoreError("Unknown EKS group or invalid target")
        if count not in (0, self.expected_count(role)):
            raise StoreError("Only the declared count or zero is permitted")
        while self.clock() < deadline:
            if count and aborted and aborted():
                raise InterruptedError("Stopped before EKS allocation")
            try:
                self.describe(for_allocation=bool(count))
                group = self.group(role)
                if count:
                    self.compatible(group, role)
                scaling = group["scalingConfig"]
                # EKS can mark a correctly configured group DEGRADED while its
                # ASG retries InsufficientInstanceCapacity. Continue observing
                # that existing target within the same deadline. Other health
                # failures still stop allocation, and this exception never
                # permits changing the target of a degraded group.
                waiting_for_capacity = (
                    count and group["status"] == "DEGRADED"
                    and scaling["desiredSize"] == count and scaling["minSize"] == 0
                    and capacity_shortage(group)
                )
                allowed = ("ACTIVE", "UPDATING", "DEGRADED") if (
                    not count or waiting_for_capacity) else ("ACTIVE", "UPDATING")
                if group["status"] not in allowed:
                    codes = [i.get("code", "unknown")
                             for i in (group.get("health") or {}).get("issues") or []]
                    raise StoreError(
                        f"EKS node group cannot scale in state {group['status']}; health: {codes}")
                block = role == "learner" and self.learner_capacity_mode == "capacity-block"
                eligible = not count or not block or self.block_ready()
                settled = group["status"] in ("ACTIVE", "DEGRADED")
                if (eligible and settled
                        and (scaling["desiredSize"] != count or scaling["minSize"] != 0)):
                    if self.clock() >= deadline:
                        raise TimeoutError("EKS capacity deadline expired before update")
                    if count and aborted and aborted():
                        raise InterruptedError("Stopped before EKS node-group update")
                    if self.clock() >= deadline:
                        raise TimeoutError("EKS capacity deadline expired during stop check")
                    self.clients["eks"].update_nodegroup_config(
                        clusterName=self.settings["cluster_name"],
                        nodegroupName=group["nodegroupName"],
                        scalingConfig={"minSize": 0, "desiredSize": count})
                    self.emit({"group": role, "event": "target_requested", "count": count})
                elif eligible and settled and scaling["desiredSize"] == count:
                    asg, nodes = self.instances(group, deadline)
                    if self.clock() >= deadline:
                        raise TimeoutError("EKS instance observation exceeded the original deadline")
                    ids = {node["InstanceId"] for node in nodes}
                    asg_ids = {node["InstanceId"] for node in asg["Instances"]}
                    converged = (asg["DesiredCapacity"] == count and len(nodes) == count
                                 and ids == asg_ids
                                 and all(node["State"]["Name"] == "running" for node in nodes)
                                 and all(node["LifecycleState"] == "InService" for node in asg["Instances"]))
                    if count:
                        converged = converged and all(
                            node["InstanceType"] == self.settings[role + "_instance_type"] for node in nodes)
                        if block:
                            converged = converged and all(
                                node.get("CapacityReservationId") == self.settings["capacity_reservation_id"]
                                for node in nodes)
                        elif any(node.get("InstanceLifecycle") for node in nodes):
                            raise StoreError("On-Demand node group contains a non-On-Demand instance")
                    if converged and (ready is None or ready(role, count)):
                        if self.clock() >= deadline:
                            raise TimeoutError("EKS capacity was observed after the original deadline")
                        self.emit({"group": role, "event": "capacity_confirmed", "count": count})
                        if self.clock() >= deadline:
                            raise TimeoutError("EKS capacity confirmation exceeded the original deadline")
                        return {"group": role, "count": count, "instance_ids": sorted(ids)}
            except Exception as exc:
                code = (getattr(exc, "response", None) or {}).get("Error", {}).get("Code")
                if code not in RETRYABLE | {"ResourceInUseException"} and not isinstance(exc, TRANSPORT_ERRORS):
                    raise
                self.emit({"group": role, "event": "retry", "code": code or type(exc).__name__})
            self.sleep(min(self.settings.get("poll_seconds", 10), max(0, deadline - self.clock())))
        raise TimeoutError("EKS capacity deadline expired")


# Preserve existing callers and saved Capacity Block configurations.
EksCapacityBlock = EksCapacity
