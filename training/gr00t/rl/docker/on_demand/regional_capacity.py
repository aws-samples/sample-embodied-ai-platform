"""Default cross-region capacity adapter for standard EKS managed node groups.

Each role's node group is scaled by the same bounded EKS adapter as the
single-region lifecycle, in that role's own cluster and region. Kubernetes
readiness is observed from the operator host with short kubectl calls.
"""
import subprocess
import time

from .cli import capacity_backend
from .cross_region import Kubectl, KubectlUnavailable
from .store import StoreError


def is_ready(item):
    return any(c.get("type") == "Ready" and c.get("status") == "True"
               for c in item.get("status", {}).get("conditions", []))


class RegionalCapacity:
    def __init__(self, backends, kubectl, *, wall=time.time, clock=time.monotonic):
        self.backends, self.kubectl = backends, kubectl
        self.wall, self.clock = wall, clock

    def ready(self, role, count):
        """Nodes are registered and Ready with one Ready Ray worker pod each, or all are gone."""
        try:
            nodes = self.kubectl.call(
                role, ["get", "nodes", "-l", "node-role=" + role, "-o", "json"])["items"]
            pods = self.kubectl.call(
                role, ["get", "pods", "-l", f"ray.io/group={role}-workers", "-o", "json"])["items"]
        except (KubectlUnavailable, subprocess.TimeoutExpired):
            # An unavailable API says nothing; observe again within the same deadline.
            return False
        if not count:
            return not nodes and not any(pod.get("spec", {}).get("nodeName") for pod in pods)
        ready_nodes = {node["metadata"]["name"] for node in nodes if is_ready(node)}
        workers = [pod["spec"].get("nodeName") for pod in pods
                   if is_ready(pod) and not pod["metadata"].get("deletionTimestamp")]
        return (len(nodes) == count and len(ready_nodes) == count
                and len(workers) == count and set(workers) == ready_nodes)

    def wait(self, role, count, deadline_epoch):
        if role not in self.backends:
            raise StoreError("Unknown regional capacity role")
        # The EKS adapter measures its bound on the monotonic clock.
        deadline = self.clock() + (deadline_epoch - self.wall())
        return self.backends[role].wait(role, count, deadline, ready=self.ready)


def make_capacity(config, *, backend=capacity_backend, kubectl=None):
    backends = {}
    for role in ("learner", "rollout"):
        deployment = config[role]["deployment"]
        if (deployment.get("backend") not in ("eks", "eks-capacity-block")
                or role not in deployment.get("nodegroups", {})):
            raise StoreError(
                f"The default capacity adapter requires an EKS managed {role} node group; "
                "set capacity_factory for other capacity")
        backends[role] = backend({
            **deployment, "poll_seconds": config["spec"]["limits"]["poll_seconds"],
            "hard_deadline_epoch": config[role]["deadline_epoch"]})
    return RegionalCapacity(backends, kubectl or Kubectl(config))
