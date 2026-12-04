"""Operator-side durable PPO coordination; preview unless --execute is supplied."""
import argparse
from contextlib import contextmanager
import importlib
import json
import math
from pathlib import Path
import subprocess
import time
import uuid

from .controller import exclusive, replace_json
from .regional_job import (authority_key, image_digest, put_json, read_json, request_key,
                          result_key, run_prefix, s3_client, validate_deployment,
                          validate_request, validate_result)
from .store import Conflict, StoreError, canonical, digest, publish_json


def shared_spec(prepared_spec):
    """Extract one native spec, retaining all worker inputs and training settings."""
    return {k: v for k, v in prepared_spec.items() if k not in ("cluster_arn", "capacity", "image_uri")}


# Scales each role's EKS managed node group; set capacity_factory to replace it.
DEFAULT_CAPACITY_FACTORY = "on_demand.regional_capacity:make_capacity"


def prepared_spec(text):
    """Read a prepared spec or the single-region preview, ignoring surrounding log lines."""
    try:
        value = json.loads(text)
    except ValueError:
        lines = text.splitlines()
        try:
            value = json.loads("\n".join(
                lines[lines.index("{"):len(lines) - lines[::-1].index("}")]))
        except ValueError:
            raise StoreError("No prepared specification found in the saved preview") from None
    return shared_spec(value.get("specification", value))


def build_config(spec, deployments, contexts, journal, *, kubeconfigs=None):
    """One coordinator configuration; every deadline derives from the prepared spec."""
    deadline = spec["hard_deadline_epoch"]
    config = {"schema": 1, "spec": spec, "journal_directory": str(journal),
              "cleanup_deadline_epoch": deadline + spec["limits"].get("cleanup_seconds", 3600)}
    for role in ("learner", "rollout"):
        deployment = deployments[role]
        config[role] = {"context": contexts[role], "deployment": deployment,
                        "bucket": deployment.get("bucket"), "prefix": deployment.get("prefix"),
                        "deadline_epoch": deadline}
        if (kubeconfigs or {}).get(role):
            config[role]["kubeconfig"] = str(kubeconfigs[role])
    return validate_config(config)


def init_config(args):
    required = ("spec", "journal", "learner_deployment", "rollout_deployment",
                "learner_context", "rollout_context")
    if any(getattr(args, name) is None for name in required):
        raise StoreError("--init requires --spec, --journal and both deployments and contexts")
    roles = ("learner", "rollout")
    config = build_config(
        prepared_spec(args.spec.read_text()),
        {role: json.loads(getattr(args, role + "_deployment").read_text()) for role in roles},
        {role: getattr(args, role + "_context") for role in roles}, args.journal,
        kubeconfigs={role: getattr(args, role + "_kubeconfig") for role in roles})
    # Deadlines are fixed here; an existing configuration is never regenerated.
    with args.config.open("x") as stream:
        stream.write(json.dumps(config, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"config": str(args.config), "run_hash": digest(config["spec"]),
                      "hard_deadline_epoch": config["spec"]["hard_deadline_epoch"],
                      "cleanup_deadline_epoch": config["cleanup_deadline_epoch"]},
                     indent=2, sort_keys=True))
    return 0


def validate_config(config):
    if config.get("schema") != 1:
        raise StoreError("Unsupported coordinator configuration")
    spec = config["spec"]
    required = ("run_id", "run_directory", "training", "inputs", "steps", "learner_gpus",
                "rollout_workers", "limits", "hard_deadline_epoch")
    if any(k not in spec for k in required):
        raise StoreError("Incomplete native specification")
    if any(k in spec for k in ("capacity", "cluster_arn", "image_uri", "role")):
        raise StoreError("Deployment-specific settings must be outside the shared spec")
    if not str(spec["run_directory"]).startswith("/mnt/fsx/"):
        raise StoreError("Both regional filesystems must use the same logical /mnt/fsx path")
    for key in ("steps", "learner_gpus", "rollout_workers"):
        if type(spec[key]) is not int or spec[key] < 1:
            raise StoreError("Invalid native count: " + key)
    for key in ("phase_seconds", "acquire_seconds", "poll_seconds"):
        if type(spec["limits"].get(key)) not in (int, float) or spec["limits"][key] <= 0:
            raise StoreError("Invalid phase/acquisition/poll limit")
    deadline, cleanup = spec["hard_deadline_epoch"], config["cleanup_deadline_epoch"]
    if (not all(type(x) in (int, float) and math.isfinite(x) for x in (deadline, cleanup))
            or cleanup < deadline):
        raise StoreError("Invalid fixed run deadlines")
    for role in ("learner", "rollout"):
        location = config[role]
        validate_deployment(location["deployment"], role)
        if not location.get("context") or not location.get("bucket"):
            raise StoreError("An explicit kubectl context and bucket are required per role")
        if location.get("kubeconfig") and not Path(location["kubeconfig"]).is_absolute():
            raise StoreError("A regional kubeconfig must use an absolute path")
        if location.get("region", location["deployment"]["region"]) != location["deployment"]["region"]:
            raise StoreError("S3 and deployment region mismatch")
        if any(location.get(key) != location["deployment"][key] for key in ("bucket", "prefix")):
            raise StoreError("Outer artifact location differs from the canonical deployment")
        cutoff = location["deadline_epoch"]
        if type(cutoff) not in (int, float) or not math.isfinite(cutoff) or cutoff > deadline:
            raise StoreError("Role cutoff must not exceed the run deadline")
        run_prefix(location, digest(spec))
    for role, peer in (("learner", "rollout"), ("rollout", "learner")):
        deployed, other = config[role]["deployment"], config[peer]["deployment"]
        if (deployed["peer_bucket"] != other["bucket"] or deployed["peer_prefix"] != other["prefix"]):
            raise StoreError("Regional deployments disagree on the canonical peer location")
    if config["learner"]["deployment"]["region"] == config["rollout"]["deployment"]["region"]:
        raise StoreError("Cross-region coordination requires distinct regions")
    if image_digest(config["learner"]["deployment"]["image_uri"]) != image_digest(
            config["rollout"]["deployment"]["image_uri"]):
        raise StoreError("Regional images must have the same digest")
    if not Path(config["journal_directory"]).is_absolute():
        raise StoreError("An absolute persistent local journal directory is required")
    return config


def machine_identity():
    # Deliberately excludes boot_id: an original-host reboot may resume this journal.
    machine = Path("/etc/machine-id").read_text().strip()
    if not machine:
        raise StoreError("No persistent machine identity; refusing run ownership")
    return digest({"machine_id": machine})


def location(config, role):
    deployed = config[role]["deployment"]
    if any(config[role].get(k) != deployed[k] for k in ("bucket", "prefix")):
        raise StoreError("Outer artifact location differs from the canonical deployment")
    return {k: deployed[k] for k in ("bucket", "prefix", "region")}


class Authority:
    def __init__(self, config, clients, *, machine=machine_identity):
        self.config = config
        self.journal = Path(config["journal_directory"]).resolve()
        self.machine = machine
        self.location = location(config, "learner")
        self.s3 = clients(self.location["region"])

    @contextmanager
    def acquire(self):
        self.journal.mkdir(parents=True, exist_ok=True)
        with exclusive(self.journal / "coordinator.lock"):
            path = self.journal / "authority.json"
            expected = {"schema": 1, "run_hash": digest(self.config["spec"]),
                        "config_hash": digest(self.config),
                        "machine_id": self.machine(), "journal": str(self.journal),
                        "deadline_epoch": self.config["spec"]["hard_deadline_epoch"],
                        "cleanup_deadline_epoch": self.config["cleanup_deadline_epoch"]}
            if not path.exists():
                publish_json(path, {**expected, "authority_id": uuid.uuid4().hex})
            owner = json.loads(path.read_text())
            if any(owner.get(k) != v for k, v in expected.items()):
                raise Conflict("Original host, journal, configuration or deadlines changed")
            put_json(self.s3, self.location["bucket"],
                     authority_key(self.location, expected["run_hash"]), owner)
            yield owner


def job_name(request):
    return "gr00t-" + request["request_id"][:52]


def render_job(request, *, now):
    validate_request(request)
    remaining = request["deadline_epoch"] - now
    if remaining <= 0:
        raise TimeoutError("Cannot dispatch an expired request")
    deployment = request["deployment"]
    name = job_name(request)
    annotation = {"gr00t.aws/request-id": request["request_id"]}
    config_map = {
        "apiVersion": "v1", "kind": "ConfigMap", "immutable": True,
        "metadata": {"name": name, "namespace": deployment["namespace"], "annotations": annotation},
        "data": {"request.json": canonical(request).decode()},
    }
    # A pod may be scheduled late. The driver separately checks the absolute epoch.
    seconds = max(1, math.ceil(min(remaining + 10, request["cleanup_deadline_epoch"] - now)))
    job = {
        "apiVersion": "batch/v1", "kind": "Job",
        "metadata": {"name": name, "namespace": deployment["namespace"], "annotations": annotation},
        "spec": {
            "backoffLimit": 0, "completions": 1, "parallelism": 1, "activeDeadlineSeconds": seconds,
            "template": {"metadata": {"annotations": annotation}, "spec": {
                "restartPolicy": "Never", "terminationGracePeriodSeconds": 10,
                "serviceAccountName": deployment["service_account"],
                "nodeSelector": {"node-role": "on-demand-control"},
                "containers": [{
                    "name": "phase", "image": deployment["image_uri"],
                    "command": [deployment["python_executable"], "-m", "on_demand.regional_job"],
                    "args": ["--request", "/etc/gr00t-request/request.json"],
                    "env": [{"name": "RAY_ADDRESS", "value": deployment["ray_address"]},
                            {"name": "RAY_JOBS_ADDRESS", "value": deployment["ray_jobs_address"]},
                            {"name": "PYTHONPATH", "value": deployment["python_path"]},
                            {"name": "NODE_ROLE", "value": "control"},
                            {"name": "AWS_REGION", "value": deployment["region"]},
                            {"name": "AWS_DEFAULT_REGION", "value": deployment["region"]}],
                    "resources": {"requests": {"cpu": "1", "memory": "2Gi"},
                                  "limits": {"cpu": "2", "memory": "8Gi"}},
                    "volumeMounts": [
                        {"name": "runtime", "mountPath": "/opt/gr00t-runtime/on_demand", "readOnly": True},
                        {"name": "fsx", "mountPath": "/mnt/fsx"},
                        {"name": "request", "mountPath": "/etc/gr00t-request", "readOnly": True}],
                }],
                "volumes": [
                    {"name": "runtime", "configMap": {"name": deployment["runtime_config_map"]}},
                    {"name": "fsx", "persistentVolumeClaim": {"claimName": deployment["pvc_name"]}},
                    {"name": "request", "configMap": {"name": name}}],
            }},
        },
    }
    return config_map, job


class KubectlUnavailable(StoreError):
    """The API observation failed; it says nothing about a Job's execution."""


class Kubectl:
    """No log streaming or long-lived exec; every call has two short timeouts."""
    def __init__(self, config, *, run=subprocess.run):
        self.config, self.run = config, run

    def call(self, role, arguments, body=None):
        regional = self.config[role]
        command = ["kubectl", "--context", regional["context"], "--namespace",
                   regional["deployment"]["namespace"], "--request-timeout=10s", *arguments]
        if regional.get("kubeconfig"):
            command[1:1] = ["--kubeconfig", regional["kubeconfig"]]
        result = self.run(command, input=None if body is None else canonical(body).decode(),
                          capture_output=True, text=True, timeout=15, check=False)
        if result.returncode:
            raise KubectlUnavailable("kubectl failed: " + result.stderr.strip()[:1000])
        return json.loads(result.stdout) if result.stdout.strip() else None

    def get(self, role, kind, name):
        return self.call(role, ["get", kind, name, "--ignore-not-found", "-o", "json"])

    def reconcile(self, request):
        role, name = request["role"], job_name(request)
        job = self.get(role, "job", name)
        config_map = self.get(role, "configmap", name)
        if config_map is not None:
            if (config_map.get("immutable") is not True or
                    config_map.get("data", {}).get("request.json") != canonical(request).decode()):
                raise Conflict("Existing request ConfigMap has a different full request identity")
        if job is not None:
            if (config_map is None or job["metadata"].get("annotations", {}).get(
                    "gr00t.aws/request-id") != request["request_id"]):
                raise Conflict("Existing Job is not the authorized request")
            expected = render_job(request, now=request["deadline_epoch"] - 1)[1]
            saved = Path(self.config["journal_directory"]) / "manifests" / (request["request_id"] + ".json")
            if saved.exists():
                expected = json.loads(saved.read_text())[1]
            else:
                raise Conflict("Existing Job has no original rendered manifest in this journal")
            actual_pod, expected_pod = job["spec"]["template"]["spec"], expected["spec"]["template"]["spec"]
            # API defaults are harmless, but every dispatched field must match.
            def contains(actual, wanted):
                if isinstance(wanted, dict):
                    return isinstance(actual, dict) and all(
                        k in actual and contains(actual[k], v) for k, v in wanted.items())
                if isinstance(wanted, list):
                    return isinstance(actual, list) and len(actual) == len(wanted) and all(
                        contains(a, b) for a, b in zip(actual, wanted))
                return actual == wanted
            if (not contains(actual_pod, expected_pod) or job["spec"].get("backoffLimit") != 0
                    or job["spec"].get("parallelism") != 1 or job["spec"].get("completions") != 1
                    or job["spec"].get("activeDeadlineSeconds") != expected["spec"]["activeDeadlineSeconds"]):
                raise Conflict("Existing Job execution envelope differs")
        return job, config_map

    def submit(self, request, manifests):
        job, config_map = self.reconcile(request)
        for existing, manifest in ((config_map, manifests[0]), (job, manifests[1])):
            if existing is None:
                try:
                    self.call(request["role"], ["create", "-f", "-", "-o", "json"], manifest)
                except (StoreError, subprocess.TimeoutExpired):
                    # Includes AlreadyExists and an accepted create whose response was lost.
                    reconciled = self.reconcile(request)
                    found = reconciled[0] if manifest["kind"] == "Job" else reconciled[1]
                    if found is None:
                        raise
        return self.reconcile(request)[0]


class Coordinator:
    def __init__(self, config, capacity, *, clients=s3_client, kubectl=None,
                 wall=time.time, sleep=time.sleep, machine=machine_identity):
        self.config = validate_config(config)
        self.capacity, self.clients = capacity, clients
        self.kubectl = kubectl or Kubectl(config)
        self.wall, self.sleep = wall, sleep
        self.authority = Authority(config, clients, machine=machine)
        self.journal = self.authority.journal
        self.owner = None

    def remote_result(self, request):
        result = read_json(self.clients(request["output"]["region"]),
                           request["output"]["bucket"], result_key(request))
        if result is not None:
            validate_result(request, result)
            if result["status"] == "succeeded":
                from .cross_region_store import profile_files, validate_manifest
                ref = result["artifact_ref"]
                # Regional driver verified native bytes; require its receipt to remain present.
                receipt = read_json(self.clients(ref["region"]), ref["bucket"], ref["publication_key"])
                if (not isinstance(receipt, dict) or receipt.get("schema") != 1
                        or receipt.get("ref") != ref
                        or receipt.get("record") != {"schema": 1, "artifact": ref["artifact_id"]}):
                    raise StoreError("Success result has no matching durable publication receipt")
                manifest = receipt["manifest"]
                validate_manifest(manifest, run_hash=request["run_hash"], kind=ref["kind"],
                                  version=ref["version"], artifact_id=ref["artifact_id"],
                                  max_bytes=request["spec"].get("max_artifact_bytes", 1024**4))
                if (manifest["parent"] != request["parent_id"]
                        or manifest["batch"] != request["batch_id"]
                        or receipt.get("files") != profile_files(manifest, ref["profile"])):
                    raise StoreError("Publication receipt lineage or inventory mismatch")
                if ref["kind"] == "checkpoint":
                    full_ref = {**ref, "profile": "full",
                                "publication_key": ref["publication_key"].removesuffix("policy.json") + "full.json"}
                    full = read_json(self.clients(ref["region"]), ref["bucket"], full_ref["publication_key"])
                    if (not isinstance(full, dict) or full.get("schema") != 1
                            or full.get("ref") != full_ref or full.get("manifest") != manifest
                            or full.get("record") != receipt["record"] or full.get("files") != manifest["files"]):
                        raise StoreError("Learner success lacks its full regional checkpoint export")
            publish_json(self.journal / "results" / (request["request_id"] + ".json"), result)
        return result

    def make_request(self, phase, version, parent, batch, *, attempt=0, deadline=None):
        role = "rollout" if phase == "collect" else "learner"
        regional = self.config[role]
        if deadline is None:
            deadline = min(self.config["spec"]["hard_deadline_epoch"], regional["deadline_epoch"],
                           self.wall() + self.config["spec"]["limits"]["phase_seconds"])
        request = {
            "schema": 1, "run_hash": digest(self.config["spec"]), "spec": self.config["spec"],
            "role": role, "phase": phase, "version": version, "attempt": attempt,
            "parent_id": parent["artifact_id"] if parent else None,
            "batch_id": batch["artifact_id"] if batch else None,
            "inputs": [parent] if phase == "collect" else ([batch] if phase == "learn" else []),
            "output": {**location(self.config, role), "profile": "full" if phase == "collect" else "policy"},
            "deadline_epoch": deadline, "cleanup_deadline_epoch": self.config["cleanup_deadline_epoch"],
            "deployment": regional["deployment"], "authority": self.owner,
            "authority_location": location(self.config, "learner"),
        }
        request["request_id"] = digest(request)
        validate_request(request)
        return request

    def request(self, phase, version, parent, batch):
        directory = self.journal / "phases" / f"{phase}-{version:08d}"
        directory.mkdir(parents=True, exist_ok=True)
        paths = sorted(directory.glob("request-*.json"))
        if paths:
            request = json.loads(paths[-1].read_text())
            expected = self.make_request(phase, version, parent, batch, attempt=request["attempt"],
                                         deadline=request["deadline_epoch"])
            if request != expected:
                raise Conflict("Persisted phase inputs or envelope changed")
        else:
            request = self.make_request(phase, version, parent, batch)
            publish_json(directory / "request-00000000.json", request)
        return request

    def wait_capacity(self, role, count, deadline):
        if count and self.wall() >= deadline:
            raise TimeoutError("Capacity deadline expired before dispatch")
        self.capacity.wait(role, count, deadline)
        if count and self.wall() >= deadline:
            raise TimeoutError("Capacity readiness returned after the deadline")

    def observe(self, request, operation):
        # A brief broken operator connection must not terminate remote workers.
        # Each observation is still a short call and all retries share one cutoff.
        while True:
            if self.wall() >= request["deadline_epoch"]:
                raise TimeoutError("Original phase deadline expired before API operation")
            try:
                return operation()
            except (KubectlUnavailable, subprocess.TimeoutExpired):
                if self.wall() >= request["deadline_epoch"]:
                    raise TimeoutError("API unavailable through the original phase deadline") from None
                self.sleep(min(self.config["spec"]["limits"]["poll_seconds"],
                               request["deadline_epoch"] - self.wall()))

    def phase(self, phase, version, parent=None, batch=None):
        request = self.request(phase, version, parent, batch)
        result = self.remote_result(request)
        if result is not None:
            return self.require_success(result)
        # Reconcile before capacity operations or any possible redispatch.
        job, _ = self.observe(request, lambda: self.kubectl.reconcile(request))
        completed = self.result_after_terminal(request, job)
        if completed is not None:
            return completed
        if self.wall() >= request["deadline_epoch"]:
            raise TimeoutError("Original phase deadline expired")
        if job is None:
            capacity_path = self.journal / "phases" / f"{phase}-{version:08d}" / "capacity.json"
            if not capacity_path.exists():
                publish_json(capacity_path, {"deadline_epoch": min(
                    request["deadline_epoch"], self.wall() + self.config["spec"]["limits"]["acquire_seconds"])})
            capacity_deadline = json.loads(capacity_path.read_text())["deadline_epoch"]
            if phase == "collect":
                self.wait_capacity("learner", 0, capacity_deadline)
                self.wait_capacity("rollout", self.config["spec"]["rollout_workers"], capacity_deadline)
            else:
                self.wait_capacity("learner", 1, capacity_deadline)
            manifests_path = self.journal / "manifests" / (request["request_id"] + ".json")
            if manifests_path.exists():
                manifests = json.loads(manifests_path.read_text())
            else:
                manifests = render_job(request, now=self.wall())
                publish_json(manifests_path, manifests)
            auth = request["authority_location"]
            put_json(self.clients(auth["region"]), auth["bucket"], request_key(request), request)
            self.observe(request, lambda: self.kubectl.submit(request, manifests))
        while True:
            result = self.remote_result(request)
            if result is not None:
                return self.require_success(result)
            if self.wall() >= request["deadline_epoch"]:
                raise TimeoutError("Original phase deadline expired; result remains unknown")
            job, _ = self.observe(request, lambda: self.kubectl.reconcile(request))
            completed = self.result_after_terminal(request, job)
            if completed is not None:
                return completed
            self.sleep(min(self.config["spec"]["limits"]["poll_seconds"],
                           max(0, request["deadline_epoch"] - self.wall())))

    @staticmethod
    def require_success(result):
        if result["status"] != "succeeded":
            raise StoreError(f'Regional phase {result["status"]}: {result["error"]}')
        return result["artifact_ref"]

    def result_after_terminal(self, request, job):
        if job and any(c.get("status") == "True" and c.get("type") in ("Failed", "Complete")
                       for c in job.get("status", {}).get("conditions", [])):
            # Publication can finish between the preceding S3 read and this
            # Kubernetes observation. Read again before declaring it missing.
            result = self.remote_result(request)
            if result is not None:
                return self.require_success(result)
            raise StoreError("Terminal Job has no verified durable result; explicit reconciliation required")
        return None

    def retry(self, phase, version):
        """Explicit operator retry only; same input, authority and original deadline."""
        directory = self.journal / "phases" / f"{phase}-{version:08d}"
        paths = sorted(directory.glob("request-*.json"))
        if not paths:
            raise StoreError("No original phase request to retry")
        request = json.loads(paths[-1].read_text())
        job, _ = self.kubectl.reconcile(request)
        result = self.remote_result(request)
        if result is not None and result["status"] == "succeeded":
            raise StoreError("A committed successful phase must not be retried")
        terminal = job and any(c.get("status") == "True" and c.get("type") == "Failed"
                               for c in job.get("status", {}).get("conditions", []))
        if not terminal:
            raise StoreError("Retry requires a confirmed terminated failed Job")
        if self.wall() >= request["deadline_epoch"]:
            raise TimeoutError("Retry cannot extend the original phase deadline")
        request["attempt"] += 1
        request["request_id"] = digest({k: v for k, v in request.items() if k != "request_id"})
        publish_json(directory / f'request-{request["attempt"]:08d}.json', request)

    def run(self, *, retry=None):
        if self.capacity is None or not callable(getattr(self.capacity, "wait", None)):
            raise StoreError("Execution requires an injected capacity.wait(role,count,deadline_epoch)")
        with self.authority.acquire() as self.owner:
            error, current, released = None, None, False
            failure_observation, observation_error = None, None
            try:
                if retry is not None:
                    self.retry(*retry)
                current = self.phase("bootstrap", 0)
                for version in range(self.config["spec"]["steps"]):
                    batch = self.phase("collect", version, current)
                    current = self.phase("learn", version, current, batch)
            except BaseException as exc:
                error = f"{type(exc).__name__}: {exc}"
                # Cleanup can outlive this process. Persist the actual exception
                # first, as an immutable nonterminal observation, not a result.
                # A journal failure must never block either role's cleanup.
                try:
                    path = self.journal / "failure-observations" / (uuid.uuid4().hex + ".json")
                    publish_json(path, {
                        "schema": 1, "event": "coordinator_failure", "terminal": False,
                        "run_hash": self.owner["run_hash"],
                        "authority_id": self.owner["authority_id"],
                        "reason": error, "observed_at_epoch": self.wall(),
                        "deadline_epoch": self.owner["deadline_epoch"],
                        "cleanup_deadline_epoch": self.owner["cleanup_deadline_epoch"],
                        "role_deadline_epochs": {
                            role: self.config[role]["deadline_epoch"] for role in ("learner", "rollout")},
                        "cleanup_pending": True,
                    })
                    failure_observation = str(path.relative_to(self.journal))
                except BaseException as write_error:
                    observation_error = f"{type(write_error).__name__}: {write_error}"
            finally:
                errors = []
                for role in ("learner", "rollout"):
                    try:
                        self.wait_capacity(role, 0, self.config["cleanup_deadline_epoch"])
                    except BaseException as exc:
                        errors.append(f"{role}: {type(exc).__name__}: {exc}")
                released = not errors
                if errors:
                    error = "; ".join(filter(None, [error, *errors]))
            result = {"schema": 1, "run_hash": digest(self.config["spec"]),
                      "status": "succeeded" if error is None and released else "failed",
                      "checkpoint": current, "compute_released": released, "error": error,
                      "deadline_epoch": self.config["spec"]["hard_deadline_epoch"],
                      "cleanup_deadline_epoch": self.config["cleanup_deadline_epoch"]}
            if failure_observation is not None:
                result["failure_observation"] = failure_observation
            if observation_error is not None:
                result["failure_observation_error"] = observation_error
            replace_json(self.journal / "coordinator-result.json", result)
            return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--retry", help="Explicit failed-job retry: PHASE:VERSION (original deadlines)")
    parser.add_argument("--init", action="store_true",
                        help="Write --config from a prepared spec and both deployment files, then exit")
    parser.add_argument("--spec", type=Path, help="Saved output of the on_demand.cli run preview")
    parser.add_argument("--journal", type=Path, help="Persistent local directory owned by this run")
    for role in ("learner", "rollout"):
        parser.add_argument(f"--{role}-deployment", type=Path, help=f"The {role} region's deployment.json")
        parser.add_argument(f"--{role}-context", help=f"kubectl context of the {role} cluster")
        parser.add_argument(f"--{role}-kubeconfig", type=Path)
    args = parser.parse_args(argv)
    if args.init:
        return init_config(args)
    config = validate_config(json.loads(args.config.read_text()))
    if not args.execute:
        # Preview is entirely local and never creates even an S3 client.
        owner = {"schema": 1, "run_hash": digest(config["spec"]), "authority_id": "PREVIEW",
                 "deadline_epoch": config["spec"]["hard_deadline_epoch"],
                 "cleanup_deadline_epoch": config["cleanup_deadline_epoch"]}
        coordinator = object.__new__(Coordinator)
        coordinator.config, coordinator.owner, coordinator.wall = config, owner, time.time
        request = coordinator.make_request("bootstrap", 0, None, None)
        print(json.dumps({"mode": "preview", "run_hash": digest(config["spec"]),
                          "bootstrap": render_job(request, now=time.time()),
                          "capacity_factory": config.get("capacity_factory")
                          or DEFAULT_CAPACITY_FACTORY}, indent=2, sort_keys=True))
        return 0
    factory = config.get("capacity_factory") or DEFAULT_CAPACITY_FACTORY
    if ":" not in factory:
        raise StoreError("capacity_factory must be module:function")
    module, name = factory.split(":", 1)
    capacity = getattr(importlib.import_module(module), name)(config)
    retry = None
    if args.retry:
        phase, version = args.retry.split(":")
        if phase not in ("bootstrap", "collect", "learn"):
            raise StoreError("Invalid retry phase")
        retry = phase, int(version)
    result = Coordinator(config, capacity).run(retry=retry)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["status"] == "succeeded" else 1


if __name__ == "__main__":
    raise SystemExit(main())
