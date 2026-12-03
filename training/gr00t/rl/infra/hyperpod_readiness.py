"""Read HyperPod allocation/events and match its nodes to usable Kubernetes GPUs."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import time


class ApiError(RuntimeError):
    def __init__(self, message, code=None):
        super().__init__(message)
        self.code = code


class TransientApiError(ApiError):
    pass


def run_json(argv, timeout=45, environment=None):
    env = {**(os.environ if environment is None else environment),
           "AWS_MAX_ATTEMPTS": "2", "AWS_RETRY_MODE": "standard", "AWS_PAGER": ""}
    try:
        proc = subprocess.run(argv, env=env, capture_output=True, text=True, timeout=max(0.1, min(45, timeout)))  # argument list, no shell. nosemgrep: dangerous-subprocess-use-audit
    except subprocess.TimeoutExpired as exc:
        raise TransientApiError(f"API command timed out: {argv[:3]}") from exc
    if proc.returncode:
        match = re.search(r"(?:An error occurred|Error from server) \(([^)]+)\)", proc.stderr)
        code = match[1] if match else None
        message = proc.stderr.strip() or f"Command failed: {argv[:3]}"
        transient = code in {"Throttling", "ThrottlingException", "TooManyRequestsException",
                             "ServiceUnavailable", "InternalFailure", "RequestTimeout",
                             "InternalError", "ServerTimeout", "Timeout", "TooManyRequests"}
        # Text matching is only for transport errors without a service error code.
        # In particular, never retry Forbidden/Unauthorized or other explicit
        # permanent errors just because their explanatory text mentions a timeout.
        if code is None:
            transient |= any(text in message.lower() for text in (
                "could not connect to the endpoint", "read timeout", "connection was closed",
                "tls handshake timeout", "timeout awaiting response headers",
                "timeout exceeded while awaiting headers", "i/o timeout",
                "connection reset by peer", "connection refused",
                "the server has received too many requests"))
        raise (TransientApiError if transient else ApiError)(message, code)
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise ApiError(f"Invalid JSON from {argv[:3]}") from exc


def aws_json(region, service, operation, *args, timeout=45):
    return run_json(["aws", service, operation, *args, "--region", region, "--output", "json",
                     "--no-cli-pager", "--cli-connect-timeout", "5", "--cli-read-timeout", "15"], timeout=timeout)


def hyperpod_state(region, name):
    try:
        return aws_json(region, "sagemaker", "describe-cluster", "--cluster-name", name)["ClusterStatus"]
    except ApiError as exc:
        if exc.code == "ResourceNotFound":
            return "ABSENT"
        raise


def eks_state(region, name):
    try:
        return aws_json(region, "eks", "describe-cluster", "--name", name)["cluster"]["status"]
    except ApiError as exc:
        if exc.code == "ResourceNotFoundException":
            return "ABSENT"
        raise


def readiness(cluster, service_nodes, kube_nodes, expected, head_gpus=1):
    if cluster.get("ClusterStatus") in ("Failed", "Deleting"):
        raise ApiError(f"HyperPod is {cluster['ClusterStatus']}: {cluster.get('FailureMessage', '')}")
    groups = {g["InstanceGroupName"]: g for g in cluster.get("InstanceGroups", [])}
    if set(groups) - set(expected):
        raise ApiError("HyperPod contains unexpected instance groups; refusing to infer ownership")
    kubernetes = {}
    dns_nodes = {}
    for node in kube_nodes.get("items", []):
        provider_id = node.get("spec", {}).get("providerID", "")
        instance_id = provider_id.rsplit("/", 1)[-1]
        # HyperPod reports aws:///<zone-id>/sagemaker/cluster/
        # hyperpod-<cluster-id>-i-<instance-id>, unlike the EKS EC2 provider.
        # Keep matching against the real instance IDs from ListClusterNodes.
        if provider_id.startswith("aws:///") and "/sagemaker/cluster/" in provider_id:
            match = re.fullmatch(r"hyperpod-[^/]+-(i-[0-9a-f]{8}(?:[0-9a-f]{9})?)", instance_id)
            instance_id = match[1] if match else ""
        if instance_id:
            kubernetes[instance_id] = node
        dns_nodes[node.get("metadata", {}).get("name", "")] = node
        for address in node.get("status", {}).get("addresses", []):
            if address.get("type") in ("Hostname", "InternalDNS"):
                dns_nodes[address["address"]] = node
    report = {}
    for name, desired in expected.items():
        group = groups.get(name, {})
        target = group.get("TargetCount")
        if target is not None and target != desired:
            raise ApiError(f"{name}: target count changed to {target}, expected {desired}")
        gpu_min = 1 if name == "rollout" else head_gpus
        usable = []
        for service_node in service_nodes.get("ClusterNodeSummaries", []):
            if service_node.get("InstanceGroupName") != name:
                continue
            if service_node.get("InstanceStatus", {}).get("Status") != "Running":
                continue
            node = kubernetes.get(service_node.get("InstanceId")) or dns_nodes.get(service_node.get("PrivateDnsHostname"))
            if not node or node.get("metadata", {}).get("deletionTimestamp"):
                continue
            spec, status = node.get("spec", {}), node.get("status", {})
            labels = node.get("metadata", {}).get("labels", {})
            if spec.get("unschedulable") or labels.get("node-role") != name:
                continue
            if any(t.get("effect") in ("NoSchedule", "NoExecute") for t in spec.get("taints", [])):
                continue
            if labels.get("sagemaker.amazonaws.com/node-health-status", "Schedulable") != "Schedulable":
                continue
            if not any(c.get("type") == "Ready" and c.get("status") == "True" for c in status.get("conditions", [])):
                continue
            try:
                gpus = int(status.get("allocatable", {}).get("nvidia.com/gpu", "0"))
            except ValueError:
                gpus = 0
            if gpus >= gpu_min:
                usable.append(node["metadata"]["name"])
        report[name] = {"allocated": group.get("CurrentCount", 0), "target": desired, "usable": sorted(set(usable)),
                        "operations": group.get("ActiveOperations", {}), "image": group.get("CurrentImageId")}
    ready = cluster.get("ClusterStatus") == "InService" and all(
        g["allocated"] >= g["target"] and len(g["usable"]) >= g["target"] for g in report.values())
    return {"ready": ready, "cluster_arn": cluster.get("ClusterArn"), "status": cluster.get("ClusterStatus"), "groups": report}


def failure_messages(value):
    if isinstance(value, dict):
        for key, item in value.items():
            if key in ("FailureMessage", "ErrorMessage") and isinstance(item, str) and item:
                yield item
            else:
                yield from failure_messages(item)
    elif isinstance(value, list):
        for item in value:
            yield from failure_messages(item)


class Monitor:
    def __init__(self, *, region, cluster_name, eks_name, kubeconfig, expected, head_gpus=1, image_id=None, evidence=None):
        self.region, self.cluster_name, self.eks_name = region, cluster_name, eks_name
        self.kubeconfig, self.expected, self.head_gpus = kubeconfig, expected, head_gpus
        self.image_id, self.evidence = image_id, Path(evidence) if evidence else None
        self.seen = set()
        self.last_failure = ""
        self.cluster_arn = None
        self.deadline = None
        if self.evidence:
            self.evidence.mkdir(parents=True, exist_ok=True)

    def remaining(self):
        if self.deadline is None:
            return 45
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("HyperPod readiness deadline reached. " + self.last_failure)
        return min(45, remaining)

    def aws(self, operation, *args):
        return aws_json(self.region, "sagemaker", operation, "--cluster-name", self.cluster_name, *args, timeout=self.remaining())

    def snapshot(self):
        cluster = self.aws("describe-cluster")
        arn = cluster["ClusterArn"]
        if self.cluster_arn and self.cluster_arn != arn:
            raise ApiError("HyperPod cluster identity changed while waiting")
        self.cluster_arn = arn
        orchestrator = cluster.get("Orchestrator", {}).get("Eks", {}).get("ClusterArn", "")
        if not orchestrator.endswith("/" + self.eks_name):
            raise ApiError("HyperPod orchestrator does not match the intended EKS cluster")
        for group in cluster.get("InstanceGroups", []):
            desired_image = group.get("DesiredImageId")
            if self.image_id and desired_image is not None and desired_image != self.image_id:
                raise ApiError(f"{group['InstanceGroupName']}: requested AMI pin does not match service configuration")
        service_nodes = self.aws("list-cluster-nodes")
        nodes = run_json(["kubectl", "--kubeconfig", self.kubeconfig, "--request-timeout=20s", "get", "nodes", "-o", "json"], timeout=self.remaining())
        result = readiness(cluster, service_nodes, nodes, self.expected, self.head_gpus)
        if self.image_id:
            result["ready"] &= all(g.get("DesiredImageId") == self.image_id and g.get("CurrentImageId") == self.image_id
                                   for g in cluster.get("InstanceGroups", []))
        # Bound diagnostics to recent events. Allocation/readiness itself never
        # depends on an error disappearing from event history.
        events = self.aws("list-cluster-events", "--max-results", "100", "--no-paginate")
        for event in reversed(events.get("Events", [])):
            event_id = event["EventId"]
            if event_id in self.seen or event.get("EventLevel") != "Error":
                continue
            detail = self.aws("describe-cluster-event", "--event-id", event_id)
            reasons = list(failure_messages(detail))
            reason = "; ".join(dict.fromkeys(reasons)) or event.get("Description", "Provisioning error")
            self.last_failure = f"{event.get('InstanceGroupName', 'cluster')}: {reason}"
            print(f"HyperPod event {event.get('EventTime', '')}: {self.last_failure}", flush=True)
            self.seen.add(event_id)
            if self.evidence:
                with (self.evidence / "provisioning-events.jsonl").open("a") as stream:
                    stream.write(json.dumps(detail) + "\n")
        if len(self.seen) > 2000:
            self.seen = {e["EventId"] for e in events.get("Events", [])}
        result["last_failure"] = self.last_failure
        result["observed_at"] = datetime.now(timezone.utc).isoformat()
        if self.evidence:
            (self.evidence / "readiness-latest.json").write_text(json.dumps({**result, "cluster": cluster, "service_nodes": service_nodes, "kubernetes_nodes": nodes}, indent=2))
        # CurrentCount can remain zero while provisioned instances bootstrap.
        counts = "; ".join(f"{name}: CurrentCount {g['allocated']}/{g['target']}, GPU-ready nodes {len(g['usable'])}/{g['target']}" for name, g in result["groups"].items())
        print(f"HyperPod {result['status']}; {counts}", flush=True)
        return result

    def wait(self, deadline, interval=15):
        self.deadline = deadline
        while time.monotonic() < deadline:
            try:
                result = self.snapshot()
                if result["ready"]:
                    print("Requested HyperPod fleet is allocated and Kubernetes GPUs are usable.", flush=True)
                    return result
            except TransientApiError as exc:
                print(f"Readiness API retry: {exc}", flush=True)
            time.sleep(min(interval, max(0, deadline - time.monotonic())))
        raise TimeoutError("HyperPod capacity/readiness deadline reached. " + (self.last_failure or "The requested fleet did not become usable."))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--region", required=True)
    parser.add_argument("--cluster-name", default="gr00t-rl-hyperpod")
    parser.add_argument("--eks-name", default="gr00t-rl-hyperpod-eks")
    parser.add_argument("--kubeconfig", default=os.getenv("KUBECONFIG", str(Path.home() / ".kube/config")))
    parser.add_argument("--mode", choices=("train", "eval"), default="eval")
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--head-gpus", type=int, help="Training head GPU count; defaults to 8 (1 in eval)")
    parser.add_argument("--image-id")
    parser.add_argument("--timeout", type=int, default=0, help="0 reports one snapshot; positive seconds wait for readiness")
    parser.add_argument("--evidence")
    parser.add_argument("--hyperpod-state", action="store_true", help="Read only HyperPod existence/status")
    parser.add_argument("--eks-state", action="store_true", help="Read only the EKS cluster existence/status")
    args = parser.parse_args()
    if args.hyperpod_state:
        print(hyperpod_state(args.region, args.cluster_name)); return 0
    if args.eks_state:
        print(eks_state(args.region, args.eks_name)); return 0
    if args.workers < 1 or args.timeout < 0 or (args.head_gpus is not None and args.head_gpus < 1):
        parser.error("workers and head-gpus must be positive; timeout must be non-negative")
    monitor = Monitor(region=args.region, cluster_name=args.cluster_name, eks_name=args.eks_name, kubeconfig=args.kubeconfig,
                      expected={"eval-learner" if args.mode == "eval" else "learner": 1, "rollout": args.workers},
                      head_gpus=(args.head_gpus if args.head_gpus is not None else
                                 (1 if args.mode == "eval" else 8)),
                      image_id=args.image_id, evidence=args.evidence)
    if args.timeout:
        monitor.wait(time.monotonic() + args.timeout); return 0
    return 0 if monitor.snapshot()["ready"] else 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ApiError, TimeoutError) as exc:
        raise SystemExit(f"Readiness check failed: {exc}")
