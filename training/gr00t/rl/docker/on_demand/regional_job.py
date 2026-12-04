"""A persistent regional phase driver. Only published native commits succeed."""
import argparse
import json
import math
import os
from pathlib import Path
import re
import shlex
import signal
import time
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

from .checkpoint import required_native_files
from .controller import exclusive
from .store import Conflict, StoreError, canonical, digest, publish_json, relative_path


def s3_client(region):
    import boto3
    from botocore.config import Config
    return boto3.client("s3", region_name=region, config=Config(
        connect_timeout=3, read_timeout=10,
        retries={"mode": "standard", "total_max_attempts": 2}))


def read_json(s3, bucket, key):
    try:
        response = s3.get_object(Bucket=bucket, Key=key)
    except Exception as exc:
        if str(getattr(exc, "response", {}).get("Error", {}).get("Code")) in (
                "NoSuchKey", "404", "NotFound"):
            return None
        raise
    stream = response["Body"]
    try:
        data = stream.read(16 * 1024 * 1024 + 1)
        if len(data) > 16 * 1024 * 1024:
            raise StoreError("Oversized protocol record")
        return json.loads(data)
    finally:
        stream.close()


def put_json(s3, bucket, key, value):
    """An ambiguous PUT is accepted only after reading back identical bytes."""
    try:
        s3.put_object(Bucket=bucket, Key=key, Body=canonical(value),
                      ContentType="application/json", IfNoneMatch="*")
    except Exception:
        existing = read_json(s3, bucket, key)
        if existing is None:
            raise
        if existing != value:
            raise Conflict("Conflicting immutable S3 record: " + key) from None


def run_prefix(location, run_hash):
    prefix = location["prefix"]
    relative_path(prefix)
    return f"{prefix}/{run_hash}"


def result_key(request):
    return f'{run_prefix(request["output"], request["run_hash"])}/requests/{request["request_id"]}/result.json'


def authority_key(location, run_hash):
    return run_prefix(location, run_hash) + "/authority.json"


def request_key(request):
    return f'{run_prefix(request["authority_location"], request["run_hash"])}/requests/{request["request_id"]}/request.json'


def image_digest(image):
    match = re.fullmatch(r"[^@\s]+@sha256:([0-9a-f]{64})", image or "")
    if not match:
        raise StoreError("A digest-pinned image is required")
    return match[1]


def validate_deployment(deployment, role):
    for field in ("region", "cluster_name", "cluster_arn", "namespace", "head_service",
                  "ray_address", "ray_jobs_address", "service_account", "runtime_config_map", "pvc_name",
                  "image_uri", "python_executable", "python_path",
                  "bucket", "prefix", "peer_bucket", "peer_prefix"):
        if not isinstance(deployment.get(field), str) or not deployment[field]:
            raise StoreError("Missing deployment field: " + field)
    if deployment.get("role") != role:
        raise StoreError("Deployment role mismatch")
    arn = deployment["cluster_arn"].split(":")
    if (len(arn) != 6 or arn[2] != "eks" or arn[3] != deployment["region"]
            or arn[5] != "cluster/" + deployment["cluster_name"]):
        raise StoreError("Regional EKS identity mismatch")
    head = deployment["head_service"]
    namespace = deployment["namespace"]
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", namespace):
        raise StoreError("Invalid namespace")
    # Permit a bare local service or its explicitly namespace-qualified DNS name.
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]*(?:\." + re.escape(namespace)
                        + r"(?:\.svc(?:\.cluster\.local)?)?)?", head):
        raise StoreError("Ray head must be a service in this namespace")
    if deployment["ray_address"] != head + ":6379":
        raise StoreError("RAY_ADDRESS must match the explicit local head service")
    if deployment["ray_jobs_address"] != "http://" + head + ":8265":
        raise StoreError("Ray Jobs must use the explicit local head dashboard on port 8265")
    if deployment["python_executable"] != "/isaac-sim/python.sh":
        raise StoreError("The unified Isaac Sim interpreter is required")
    if "/opt/gr00t-runtime" not in deployment["python_path"].split(":"):
        raise StoreError("Python path must include the mounted runtime")
    for field in ("service_account", "runtime_config_map", "pvc_name"):
        if not re.fullmatch(r"[a-z0-9][a-z0-9.-]*", deployment[field]):
            raise StoreError("Invalid deployment resource name: " + field)
    for field in ("prefix", "peer_prefix"):
        relative_path(deployment[field])
    for field in ("bucket", "peer_bucket"):
        if "/" in deployment[field]:
            raise StoreError("Invalid deployed bucket")
    image_digest(deployment["image_uri"])


def output_identity(request):
    if request["phase"] == "collect":
        return "batch", request["version"]
    return "checkpoint", 0 if request["phase"] == "bootstrap" else request["version"] + 1


def validate_request(request):
    if request.get("schema") != 1:
        raise StoreError("Unsupported request schema")
    if request.get("request_id") != digest({k: v for k, v in request.items() if k != "request_id"}):
        raise StoreError("Request digest mismatch")
    if len(canonical(request)) > 900 * 1024:
        raise StoreError("Request exceeds the bounded ConfigMap payload limit")
    spec = request["spec"]
    if request["run_hash"] != digest(spec):
        raise StoreError("Native run hash mismatch")
    role, phase = request["role"], request["phase"]
    if (role, phase) not in (("learner", "bootstrap"), ("learner", "learn"), ("rollout", "collect")):
        raise StoreError("Phase is not allowed in this region")
    validate_deployment(request["deployment"], role)
    for key in ("version", "attempt"):
        if type(request[key]) is not int or request[key] < 0:
            raise StoreError("Invalid " + key)
    if phase == "bootstrap" and (request["version"] != 0 or request["parent_id"] is not None
                                  or request["batch_id"] is not None or request["inputs"]):
        raise StoreError("Bootstrap cannot consume a parent or batch")
    if phase != "bootstrap" and not re.fullmatch(r"[0-9a-f]{64}", request["parent_id"] or ""):
        raise StoreError("Missing native parent checkpoint ID")
    if phase == "learn" and not re.fullmatch(r"[0-9a-f]{64}", request["batch_id"] or ""):
        raise StoreError("Missing native batch ID")
    if phase == "collect" and request["batch_id"] is not None:
        raise StoreError("Collect cannot consume a batch")
    expected_inputs = [] if phase == "bootstrap" else [
        ("checkpoint", request["version"], request["parent_id"], "policy")
        if phase == "collect" else ("batch", request["version"], request["batch_id"], "full")]
    if len(request["inputs"]) != len(expected_inputs):
        raise StoreError("Unexpected phase input inventory")
    for ref, expected in zip(request["inputs"], expected_inputs):
        if (ref.get("run_hash") != request["run_hash"] or
                tuple(ref.get(k) for k in ("kind", "version", "artifact_id", "profile")) != expected):
            raise StoreError("Input reference does not match the native phase lineage")
    output = request["output"]
    deployment = request["deployment"]
    if (any(output.get(key) != deployment[key] for key in ("bucket", "prefix", "region")) or
            output["profile"] != ("full" if phase == "collect" else "policy")):
        raise StoreError("Output differs from the canonical deployed artifact location/profile")
    authority_location = request["authority_location"]
    if role == "learner":
        if any(authority_location.get(key) != deployment[key] for key in ("bucket", "prefix", "region")):
            raise StoreError("Authority differs from the canonical learner deployment")
    elif (authority_location.get("bucket") != deployment["peer_bucket"]
          or authority_location.get("prefix") != deployment["peer_prefix"]
          or authority_location.get("region") == deployment["region"]):
        raise StoreError("Authority differs from the deployed learner peer location")
    for ref in request["inputs"]:
        if (ref.get("bucket") != deployment["peer_bucket"] or
                ref.get("prefix") != deployment["peer_prefix"] or
                not ref.get("region") or ref["region"] == deployment["region"]):
            raise StoreError("Input differs from the canonical deployed peer location")
    for location in (output, request["authority_location"]):
        if not location.get("bucket") or not location.get("region"):
            raise StoreError("Missing S3 location")
        run_prefix(location, request["run_hash"])
    work, cleanup = request["deadline_epoch"], request["cleanup_deadline_epoch"]
    if (not all(type(x) in (int, float) and math.isfinite(x) for x in (work, cleanup))
            or work > spec["hard_deadline_epoch"] or cleanup < work):
        raise StoreError("Invalid absolute phase or cleanup deadline")
    owner = request["authority"]
    if (owner["run_hash"] != request["run_hash"] or work > owner["deadline_epoch"]
            or cleanup != owner["cleanup_deadline_epoch"]):
        raise StoreError("Request exceeds its original authority deadlines")


def validate_result(request, result):
    expected = {k: request[k] for k in ("request_id", "run_hash", "role", "phase", "version")}
    if result.get("schema") != 1 or any(result.get(k) != v for k, v in expected.items()):
        raise StoreError("Terminal result identity mismatch")
    if result.get("status") not in ("succeeded", "failed", "expired"):
        raise StoreError("Unknown terminal status")
    if result["status"] == "succeeded":
        ref = result.get("artifact_ref") or {}
        kind, version = output_identity(request)
        expected_ref = {"schema": 1, "run_hash": request["run_hash"], "kind": kind,
                        "version": version, **request["output"]}
        if (any(ref.get(k) != v for k, v in expected_ref.items()) or
                not re.fullmatch(r"[0-9a-f]{64}", ref.get("artifact_id", "")) or
                ref.get("publication_key") !=
                f'{run_prefix(ref, request["run_hash"])}/publications/{kind}/{version:08d}/{ref["profile"]}.json'
                or result.get("error") is not None):
            raise StoreError("Success lacks the expected published artifact")
    elif result.get("artifact_ref") is not None:
        raise StoreError("Failed result cannot advertise success")
    return result


def check_runtime(request, deployment_path="/opt/gr00t-runtime/on_demand/deployment.json",
                  *, head_driver=False):
    actual = json.loads(Path(deployment_path).read_text())
    for key, value in request["deployment"].items():
        if actual.get(key) != value:
            raise StoreError("Mounted deployment mismatch: " + key)
    address = os.environ.get("RAY_ADDRESS")
    if head_driver:
        # Ray 2.47 JobSupervisor supplies the local GCS IP rather than service DNS.
        # Require its existing local session; never initialize an extra Ray node.
        from ray._private.services import find_bootstrap_address
        if not address or address != find_bootstrap_address(None):
            raise StoreError("Ray Jobs driver is not attached to the head's local Ray session")
    elif address != request["deployment"]["ray_address"]:
        raise StoreError("Missing or mismatched local RAY_ADDRESS")


class RayJobsUnavailable(StoreError):
    pass


class RayJobs:
    """Ray 2.47 HTTP protocol; no local Ray session or long-lived connection."""
    def __init__(self, address, *, wall=time.time, opener=None):
        self.address, self.wall = address, wall
        self.opener = opener or build_opener(ProxyHandler({}))

    def call(self, method, path, *, deadline, body=None):
        remaining = deadline - self.wall()
        if remaining <= 0:
            raise TimeoutError("Ray Jobs HTTP deadline expired")
        request = Request(self.address + path, method=method,
                          data=canonical(body) if body is not None else None,
                          headers={"Content-Type": "application/json"})
        try:
            with self.opener.open(request, timeout=min(5, remaining)) as response:
                data = response.read(2 * 1024 * 1024 + 1)
        except HTTPError as exc:
            try:
                if exc.code == 404 and method == "GET":
                    return None
                message = exc.read(1024).decode(errors="replace")
                raise RayJobsUnavailable(f"Ray Jobs HTTP {exc.code}: {message}") from exc
            finally:
                exc.close()
        except (URLError, OSError) as exc:
            raise RayJobsUnavailable(f"Ray Jobs connection failed: {exc}") from exc
        if len(data) > 2 * 1024 * 1024:
            raise StoreError("Oversized Ray Jobs response")
        return json.loads(data)


def ray_submission(request, attempt):
    """Resource fields MUST be absent: Ray 2.47 then pins the driver to the head."""
    request_path = attempt.parent.parent / "regional-requests" / request["request_id"] / "request.json"
    command = [request["deployment"]["python_executable"], "-m", "on_demand.regional_job",
               "--request", str(request_path), "--phase-child", "--attempt", str(attempt)]
    return {
        "submission_id": "gr00t-" + request["request_id"],
        "entrypoint": shlex.join(command) + " >> " + shlex.quote(str(request_path.parent / "phase.log")) + " 2>&1",
        "runtime_env": {"env_vars": {
            # Do not propagate NODE_ROLE=control to GPU actors through the
            # job-wide runtime environment. The head already has its own role.
            "PYTHONPATH": request["deployment"]["python_path"],
            "RAY_JOB_STOP_SIGNAL": "SIGTERM", "RAY_JOB_STOP_WAIT_TIME_S": "5"}},
        "metadata": {"gr00t_request_id": request["request_id"], "gr00t_run_hash": request["run_hash"],
                     "gr00t_deadline_epoch": str(request["deadline_epoch"])},
    }


def execute_child(request, attempt, *, wall=time.time, sleep=time.sleep, jobs=None):
    """Submit the native driver to the existing head, not the Kubernetes Job pod."""
    client = jobs or RayJobs(request["deployment"]["ray_jobs_address"], wall=wall)
    payload = ray_submission(request, Path(attempt))
    directory = Path(attempt).parent.parent / "regional-requests" / request["request_id"]
    publish_json(directory / "ray-submission.json", payload)
    path = "/api/jobs/" + payload["submission_id"]
    terminal, submitted, acknowledged, owned = False, False, False, False

    def observe(info):
        nonlocal owned
        if info is None:
            return None
        if (info.get("submission_id") != payload["submission_id"]
                or info.get("entrypoint") != payload["entrypoint"]
                or info.get("runtime_env") != payload["runtime_env"]
                or any((info.get("metadata") or {}).get(k) != v for k, v in payload["metadata"].items())):
            raise Conflict("Ray submission ID already has a different full request identity")
        if info.get("status") not in ("PENDING", "RUNNING", "SUCCEEDED", "FAILED", "STOPPED"):
            raise StoreError("Unknown Ray Jobs state")
        owned = True
        return info["status"]

    try:
        version_checked = False
        while True:
            if wall() >= request["deadline_epoch"]:
                raise TimeoutError("Native Ray job exceeded its original deadline")
            try:
                if not version_checked:
                    version = client.call("GET", "/api/version", deadline=request["deadline_epoch"])
                    if not version or version.get("ray_version") != "2.47.0":
                        raise StoreError("The local Ray Jobs dashboard must serve pinned Ray 2.47.0")
                    version_checked = True
                info = client.call("GET", path, deadline=request["deadline_epoch"])
                status = observe(info)
                if status in ("SUCCEEDED", "FAILED", "STOPPED"):
                    terminal = True
                    publish_json(directory / "ray-result.json", info)
                    if status != "SUCCEEDED":
                        raise StoreError(f"Native Ray job {status}: {info.get('message', '')}")
                    return
                if info is None and not (acknowledged or owned):
                    # Retry an unacknowledged request only after GET reports
                    # absence, retaining the exact submission ID and payload.
                    # Ray 2.47 conditionally creates that ID (overwrite=False),
                    # so concurrent/lost POST responses cannot start a second
                    # supervisor. Once accepted or observed, never resubmit.
                    submitted = True
                    answer = client.call("POST", "/api/jobs/", deadline=request["deadline_epoch"], body=payload)
                    if not answer or answer.get("submission_id") != payload["submission_id"]:
                        raise StoreError("Ray Jobs returned a different submission ID")
                    acknowledged = True
            except RayJobsUnavailable:
                pass  # short observation retries, bounded by the same absolute deadline
            sleep(min(1, max(0, request["deadline_epoch"] - wall())))
    finally:
        if not terminal and (submitted or owned):
            # A disconnected Kubernetes client does not own the native process.
            # Stop only the matching submission, with bounded confirmation.
            stop_deadline = min(request["cleanup_deadline_epoch"], wall() + 10)
            stopped = False
            while wall() < stop_deadline:
                try:
                    info = client.call("GET", path, deadline=stop_deadline)
                    status = observe(info)
                    if info is None or status in ("SUCCEEDED", "FAILED", "STOPPED"):
                        break
                    if not stopped:
                        client.call("POST", path + "/stop", deadline=stop_deadline, body={})
                        stopped = True
                except RayJobsUnavailable:
                    pass
                sleep(min(0.5, max(0, stop_deadline - wall())))
            else:
                raise StoreError("Native Ray job stop unconfirmed; independent GPU guard remains required")


def arm_deadline(deadline_epoch, wall, *, hard_stop_epoch=None):
    """Also bound synchronous native inventory checks, not just network calls.

    Regional Jobs run this on their main thread. Kubernetes is the independent
    hard backstop for uninterruptible native code or a killed Python process.
    """
    remaining = deadline_epoch - wall()
    if remaining <= 0:
        raise TimeoutError("Request arrived after its absolute deadline")
    previous = signal.getsignal(signal.SIGALRM)
    previous_timer = signal.getitimer(signal.ITIMER_REAL)
    if previous_timer != (0.0, 0.0):
        raise StoreError("Regional driver already has a deadline timer")

    def expired(signum, frame):
        if hard_stop_epoch is not None:
            # If native finally/cleanup hangs after the soft timeout, kill this
            # head-side driver even when its Kubernetes supervisor is disconnected.
            signal.signal(signal.SIGALRM, signal.SIG_DFL)
            signal.setitimer(signal.ITIMER_REAL, max(0.01, min(5, hard_stop_epoch - wall())))
        raise TimeoutError("Regional work deadline expired")

    signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, remaining)
    return previous


def transient_publication_error(error):
    """Retry transport/service interruptions, never permissions or local I/O."""
    from botocore.exceptions import (
        ConnectionClosedError, ConnectTimeoutError, EndpointConnectionError,
        IncompleteReadError, ReadTimeoutError, ResponseStreamingError,
    )
    if isinstance(error, (
        ConnectionClosedError, ConnectTimeoutError, EndpointConnectionError,
        IncompleteReadError, ReadTimeoutError, ResponseStreamingError,
    )):
        return True
    response = getattr(error, "response", {})
    return (response.get("Error", {}).get("Code") in {
        "SlowDown", "Throttling", "ThrottlingException", "TooManyRequestsException",
        "RequestTimeout", "RequestTimeoutException", "InternalError",
        "InternalFailure", "InternalServerError", "ServiceUnavailable",
    } or response.get("ResponseMetadata", {}).get("HTTPStatusCode") in {
        429, 500, 502, 503, 504,
    })


def run_job(request, *, clients=s3_client, store_factory=None, transport_factory=None,
            execute=execute_child, runtime_check=check_runtime, wall=time.time, sleep=time.sleep):
    """Dependency injection is for offline checks; the entrypoint uses real adapters."""
    validate_request(request)
    runtime_check(request)
    if store_factory is None:
        from .cross_region_store import regional_store
        store_factory = regional_store
    if transport_factory is None:
        from .transport import ArtifactTransport
        transport_factory = ArtifactTransport
    auth_loc = request["authority_location"]
    auth_s3 = clients(auth_loc["region"])
    if read_json(auth_s3, auth_loc["bucket"], authority_key(auth_loc, request["run_hash"])) != request["authority"]:
        raise Conflict("This request has no matching immutable run authority")
    if read_json(auth_s3, auth_loc["bucket"], request_key(request)) != request:
        raise Conflict("This request was not authorized by the coordinator")
    output = request["output"]
    s3 = clients(output["region"])
    store = store_factory(request["spec"], role=request["role"])
    directory = store.root / "regional-requests" / request["request_id"]
    with store.lock():
        directory.mkdir(parents=True, exist_ok=True)
        publish_json(directory / "request.json", request)
        local_result = directory / "result.json"
        if local_result.exists():
            result = validate_result(request, json.loads(local_result.read_text()))
            put_json(s3, output["bucket"], result_key(request), result)
            return result
        remote = read_json(s3, output["bucket"], result_key(request))
        if remote is not None:
            validate_result(request, remote)
            publish_json(local_result, remote)
            return remote
        fence = store.root / "regional-attempts" / f'{request["phase"]}-{request["version"]:08d}'
        fence.mkdir(parents=True, exist_ok=True)
        previous = list(fence.glob("*.json"))
        if any(int(p.stem) > request["attempt"] for p in previous):
            raise Conflict("A newer explicit attempt fences this late job")
        attempt_record = fence / f'{request["attempt"]:08d}.json'
        if attempt_record.exists() and json.loads(attempt_record.read_text()) != {"request_id": request["request_id"]}:
            raise Conflict("Attempt number already belongs to another request")
        publish_json(attempt_record, {"request_id": request["request_id"]})
        if (directory / "started.json").exists():
            raise Conflict("Duplicate started request without a terminal result; reconcile before explicit retry")
        publish_json(directory / "started.json", {"request_id": request["request_id"]})
        ref, error, status = None, None, "succeeded"
        alarm = None
        try:
            alarm = arm_deadline(request["deadline_epoch"], wall)
            for item in request["inputs"]:
                transport_factory(s3=clients(item["region"]), bucket=item["bucket"],
                                  prefix=item["prefix"], region=item["region"]).fetch(
                                      store, item, deadline_epoch=request["deadline_epoch"])
            if request["phase"] != "bootstrap":
                parent = store.load("checkpoint", request["version"])
                if parent is None or parent["id"] != request["parent_id"]:
                    raise StoreError("Local native parent checkpoint mismatch")
                if request["role"] == "learner":
                    if parent.get("policy_only"):
                        raise StoreError("Learner cannot restore a policy cache")
                    required_native_files(parent["directory"], request["spec"]["learner_gpus"])
                    batch = store.load("batch", request["version"])
                    if (batch is None or batch["id"] != request["batch_id"]
                            or batch["manifest"]["parent"] != parent["id"]):
                        raise StoreError("Imported batch does not match the full local parent")
            kind, version = output_identity(request)
            committed = store.load(kind, version)
            if committed is None:
                execute(request, store.new_attempt())
                # Only identity/lineage is consumed here. Publication below must
                # verify the complete output before any receipt can be accepted.
                committed = store.load(kind, version, verify=False)
            if (committed is None or committed["manifest"]["parent"] != request["parent_id"]
                    or committed["manifest"]["batch"] != request["batch_id"]):
                raise StoreError("Native output was not committed with the requested lineage")
            publisher = transport_factory(s3=s3, bucket=output["bucket"],
                                          prefix=output["prefix"], region=output["region"])
            # A transfer interruption after commit must never repeat native training.
            while True:
                if wall() >= request["deadline_epoch"]:
                    raise TimeoutError("Output publication deadline expired")
                try:
                    publish_checkpoint = getattr(publisher, "publish_checkpoint", None)
                    if (kind == "checkpoint" and output["profile"] == "policy"
                            and callable(publish_checkpoint)):
                        ref = publish_checkpoint(store, version,
                                                 deadline_epoch=request["deadline_epoch"])
                    else:
                        # Full optimizer/RNG state is durable in the learner's own
                        # bucket before its collection-only policy is advertised.
                        if kind == "checkpoint":
                            publisher.publish(store, kind, version, profile="full",
                                              deadline_epoch=request["deadline_epoch"])
                        ref = publisher.publish(store, kind, version, profile=output["profile"],
                                                deadline_epoch=request["deadline_epoch"])
                    break
                except (StoreError, ValueError, TimeoutError):
                    raise
                except Exception as publication_error:
                    if not transient_publication_error(publication_error):
                        raise
                    if wall() >= request["deadline_epoch"]:
                        raise TimeoutError("Output publication deadline expired") from None
                    sleep(min(1, max(0, request["deadline_epoch"] - wall())))
            if wall() >= request["deadline_epoch"]:
                raise TimeoutError("Publication completed after the absolute deadline")
        except Exception as exc:
            status = "expired" if isinstance(exc, TimeoutError) else "failed"
            error, ref = f"{type(exc).__name__}: {exc}", None
        finally:
            if alarm is not None:
                signal.setitimer(signal.ITIMER_REAL, 0)
                signal.signal(signal.SIGALRM, alarm)
        result = {"schema": 1, **{k: request[k] for k in
                  ("request_id", "run_hash", "role", "phase", "version")},
                  "status": status, "artifact_ref": ref, "error": error}
        validate_result(request, result)
        # Write locally before remote PUT so a lost PUT response cannot change status.
        publish_json(local_result, result)
        put_json(s3, output["bucket"], result_key(request), result)
        return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", required=True, type=Path)
    parser.add_argument("--phase-child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--attempt", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    request = json.loads(args.request.read_text())

    def interrupted(signum, frame):
        if args.phase_child:
            signal.signal(signal.SIGALRM, signal.SIG_DFL)
            signal.setitimer(signal.ITIMER_REAL, max(
                0.01, min(5, request["cleanup_deadline_epoch"] - time.time())))
        raise InterruptedError(f"Regional driver received signal {signum}")

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    if args.phase_child:
        validate_request(request)
        check_runtime(request, head_driver=True)
        if time.time() >= request["deadline_epoch"]:
            raise TimeoutError("Late native phase")
        from .phase import execute
        alarm = arm_deadline(request["deadline_epoch"], time.time,
                             hard_stop_epoch=request["cleanup_deadline_epoch"])
        try:
            # This survives loss of the Kubernetes supervisor's Store lock and
            # prevents an explicit retry from overlapping an older native driver.
            with exclusive(Path(request["spec"]["run_directory"]) / "regional-driver.lock"):
                execute(request["spec"], request["phase"], request["version"], args.attempt,
                        role=request["role"])
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, alarm)
        return 0
    result = run_job(request)
    print(json.dumps(result, sort_keys=True), flush=True)
    return 0 if result["status"] == "succeeded" else 1


if __name__ == "__main__":
    raise SystemExit(main())
