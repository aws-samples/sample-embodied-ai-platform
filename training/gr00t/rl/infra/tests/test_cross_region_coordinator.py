"""Offline protocol qualification using native Store and the real artifact transport."""
import copy
from contextlib import redirect_stdout
import io
import json
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "docker"))
from on_demand.cross_region import (Coordinator, Kubectl, KubectlUnavailable, main,
                                   render_job, shared_spec, validate_config)
from on_demand.cross_region_store import RolloutStore
from on_demand.regional_job import (RayJobs, RayJobsUnavailable, check_runtime, execute_child,
                                   put_json, ray_submission, request_key, result_key,
                                   run_job, validate_request)
from on_demand.store import Conflict, Store, StoreError, canonical, digest, publish_json
from on_demand.transport import ArtifactTransport


class S3Error(Exception):
    def __init__(self, code):
        self.response = {"Error": {"Code": code}}


class MemoryS3:
    def __init__(self):
        self.objects = {}

    def put_object(self, Bucket, Key, Body, IfNoneMatch=None, **kwargs):
        if IfNoneMatch == "*" and (Bucket, Key) in self.objects:
            raise S3Error("PreconditionFailed")
        self.objects[Bucket, Key] = Body.read() if hasattr(Body, "read") else bytes(Body)
        return {}

    def get_object(self, Bucket, Key, **kwargs):
        if (Bucket, Key) not in self.objects:
            raise S3Error("NoSuchKey")
        value = self.objects[Bucket, Key]
        return {"Body": io.BytesIO(value), "ContentLength": len(value)}


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


def deployment(role):
    region = "us-west-2" if role == "learner" else "us-east-1"
    return {
        "role": role, "region": region, "cluster_name": role,
        "cluster_arn": f"arn:aws:eks:{region}:111111111111:cluster/{role}",
        "namespace": "training", "head_service": "gr00t-rl-training-head-svc",
        "ray_address": "gr00t-rl-training-head-svc:6379",
        "ray_jobs_address": "http://gr00t-rl-training-head-svc:8265",
        "service_account": "gr00t-on-demand-controller",
        "runtime_config_map": "gr00t-on-demand-runtime", "pvc_name": "fsx-training-pvc",
        "image_uri": f"111111111111.dkr.ecr.{region}.amazonaws.com/example@sha256:" + "a" * 64,
        "python_executable": "/isaac-sim/python.sh", "python_path": "/opt/gr00t-runtime",
        "bucket": role + "-artifacts", "prefix": "ppo",
        "peer_bucket": ("rollout" if role == "learner" else "learner") + "-artifacts",
        "peer_prefix": "ppo",
    }


def configuration(root):
    return {
        "schema": 1, "journal_directory": str(root / "journal"),
        "spec": {
            "run_id": "offline-cross-region", "run_directory": "/mnt/fsx/runs/offline-cross-region",
            "training": {"native_fixture": True}, "inputs": [], "steps": 2,
            "learner_gpus": 2, "rollout_workers": 2, "hard_deadline_epoch": 2000,
            "limits": {"phase_seconds": 200, "acquire_seconds": 50, "poll_seconds": 1},
        },
        "cleanup_deadline_epoch": 2100,
        **{role: {"context": role + "-context", "deployment": deployment(role),
                  "bucket": role + "-artifacts", "prefix": "ppo", "deadline_epoch": 2000}
           for role in ("learner", "rollout")},
    }


class Capacity:
    def __init__(self):
        self.calls = []
        self.fail = None

    def wait(self, role, count, deadline_epoch):
        self.calls.append((role, count, deadline_epoch))
        if self.fail == (role, count):
            raise RuntimeError("capacity fixture failure")


class FakeKubectl(Kubectl):
    """Use the production create/get/reconcile logic against an in-memory API."""
    def __init__(self, config, execute):
        super().__init__(config)
        self.objects = {}
        self.execute = execute
        self.created = []
        self.disconnect = None
        self.disconnect_used = False
        self.lose_create_response = False

    def call(self, role, arguments, body=None):
        if arguments[0] == "get":
            return copy.deepcopy(self.objects.get((role, arguments[1].lower(), arguments[2])))
        kind, name = body["kind"].lower(), body["metadata"]["name"]
        key = role, kind, name
        if key in self.objects:
            raise StoreError("AlreadyExists")
        self.objects[key] = copy.deepcopy(body)
        if kind == "job":
            request = json.loads(self.objects[role, "configmap", name]["data"]["request.json"])
            self.created.append(request)
            result = self.execute(request)
            self.objects[key]["status"] = {"conditions": [{
                "type": "Complete" if result["status"] == "succeeded" else "Failed", "status": "True"}]}
            if self.disconnect == (request["phase"], request["version"]) and not self.disconnect_used:
                self.disconnect_used = True
                raise RuntimeError("operator process interrupted after remote completion")
        if self.lose_create_response:
            raise subprocess.TimeoutExpired("kubectl", 15)
        return copy.deepcopy(self.objects[key])


class FakeRayJobs:
    def __init__(self):
        self.payload = None
        self.status = "SUCCEEDED"
        self.calls = []
        self.lose_submit = False
        self.reject_submit_once = False

    def call(self, method, path, *, deadline, body=None):
        self.calls.append((method, path, deadline, body))
        if path == "/api/version":
            return {"ray_version": "2.47.0"}
        if method == "GET":
            return None if self.payload is None else {**self.payload, "status": self.status}
        if path.endswith("/stop"):
            self.status = "STOPPED"
            return {"stopped": True}
        if self.reject_submit_once:
            self.reject_submit_once = False
            raise RayJobsUnavailable("request did not reach Ray")
        self.payload = copy.deepcopy(body)
        if self.lose_submit:
            raise RayJobsUnavailable("accepted submission; response lost")
        return {"submission_id": self.payload["submission_id"]}


class CoordinatorContracts(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.config = configuration(self.root)
        self.clock, self.s3, self.capacity = Clock(), MemoryS3(), Capacity()
        self.executions = []
        self.transfers = []
        self.publish_error = None
        self.kubectl = FakeKubectl(self.config, self.job)

    def store(self, spec, *, role):
        cls = Store if role == "learner" else RolloutStore
        return cls(self.root / role, spec)

    def transport(self, **kwargs):
        transport = ArtifactTransport(**kwargs, clock=self.clock)
        original = transport.publish

        def publish(store, kind, version, *, profile, deadline_epoch):
            self.transfers.append((kind, version, profile, kwargs["bucket"]))
            if self.publish_error:
                exc, self.publish_error = self.publish_error, None
                raise exc
            return original(store, kind, version, profile=profile, deadline_epoch=deadline_epoch)

        transport.publish = publish
        original_checkpoint = transport.publish_checkpoint

        def publish_checkpoint(store, version, *, deadline_epoch):
            self.transfers.append(("checkpoint", version, "full", kwargs["bucket"]))
            if self.publish_error:
                exc, self.publish_error = self.publish_error, None
                raise exc
            result = original_checkpoint(store, version, deadline_epoch=deadline_epoch)
            self.transfers.append(("checkpoint", version, "policy", kwargs["bucket"]))
            return result

        transport.publish_checkpoint = publish_checkpoint
        return transport

    def native(self, request, attempt):
        self.executions.append((request["phase"], request["version"]))
        store = self.store(request["spec"], role=request["role"])
        phase, version = request["phase"], request["version"]
        if phase == "collect":
            names = ["trajectories/rank-0000.bin", "metrics.json"]
            kind, output_version = "batch", version
        else:
            names = ["actor/dcp_checkpoint/.metadata", "actor/model_state_dict/full_weights.pt",
                     "actor/dcp_checkpoint/__0_0.distcp", "actor/dcp_checkpoint/__1_0.distcp",
                     "rng/rank-0000.pt", "rng/rank-0001.pt", "metrics.json"]
            kind, output_version = "checkpoint", 0 if phase == "bootstrap" else version + 1
        for name in names:
            path = attempt / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(f"{phase}-{version}-{name}".encode())
        store.commit(kind, output_version, attempt, required=names)

    def job(self, request):
        return run_job(request, clients=lambda _: self.s3, store_factory=self.store,
                       transport_factory=self.transport, execute=self.native,
                       runtime_check=lambda _: None, wall=self.clock, sleep=self.clock.sleep)

    def coordinator(self, config=None, machine="original-machine"):
        return Coordinator(config or self.config, self.capacity, clients=lambda _: self.s3,
                           kubectl=self.kubectl, wall=self.clock, sleep=self.clock.sleep,
                           machine=lambda: machine)

    def authorized_request(self):
        coordinator = self.coordinator()
        with coordinator.authority.acquire() as owner:
            coordinator.owner = owner
            request = coordinator.request("bootstrap", 0, None, None)
            put_json(self.s3, request["authority_location"]["bucket"], request_key(request), request)
        return request

    def test_two_updates_native_lineage_full_exports_policy_only_rollout_and_restart(self):
        result = self.coordinator().run()
        self.assertEqual(result["status"], "succeeded", result)
        self.assertTrue(result["compute_released"])
        self.assertEqual(self.executions, [
            ("bootstrap", 0), ("collect", 0), ("learn", 0), ("collect", 1), ("learn", 1)])
        learner = self.store(self.config["spec"], role="learner")
        rollout = self.store(self.config["spec"], role="rollout")
        latest = learner.latest_checkpoint()
        self.assertEqual(latest["manifest"]["version"], 2)
        self.assertEqual(latest["id"], result["checkpoint"]["artifact_id"])
        for version in (0, 1):
            policy = rollout.load("checkpoint", version)
            self.assertTrue(policy["policy_only"])
            self.assertEqual(policy["id"], learner.load("checkpoint", version)["id"])
            self.assertEqual(rollout.load("batch", version)["id"], learner.load("batch", version)["id"])
            self.assertFalse((policy["directory"] / "actor/dcp_checkpoint").exists())
            self.assertIsNone(Store(rollout.root, self.config["spec"]).load("checkpoint", version))
        for version in (0, 1, 2):
            self.assertIn(("checkpoint", version, "full", "learner-artifacts"), self.transfers)
            self.assertIn(("checkpoint", version, "policy", "learner-artifacts"), self.transfers)
        before = list(self.executions)
        self.assertEqual(self.coordinator().run()["status"], "succeeded")
        self.assertEqual(self.executions, before)
        self.assertEqual([(r, n) for r, n, _ in self.capacity.calls[:9]], [
            ("learner", 1), ("learner", 0), ("rollout", 2),
            ("learner", 1), ("learner", 0), ("rollout", 2),
            ("learner", 1), ("learner", 0), ("rollout", 0)])
        self.assertEqual(self.capacity.calls[-2:], [("learner", 0, 2100), ("rollout", 0, 2100)])

    def test_original_host_restart_but_other_journal_host_or_deadline_rejected(self):
        original = self.coordinator()
        with original.authority.acquire() as owner:
            identity = owner["authority_id"]
            with self.assertRaises(Conflict):
                with self.coordinator().authority.acquire():
                    pass
        with self.coordinator().authority.acquire() as owner:
            self.assertEqual(identity, owner["authority_id"])
        variants = []
        other_journal = copy.deepcopy(self.config)
        other_journal["journal_directory"] = str(self.root / "other-journal")
        variants.append((other_journal, "original-machine"))
        variants.append((self.config, "other-machine"))
        later = copy.deepcopy(self.config)
        later["cleanup_deadline_epoch"] += 1
        variants.append((later, "original-machine"))
        for config, machine in variants:
            with self.subTest(machine=machine, journal=config["journal_directory"]):
                with self.assertRaises(Conflict):
                    with self.coordinator(config, machine).authority.acquire():
                        pass
        self.assertEqual(self.capacity.calls, [])

    def test_alternate_outer_bucket_or_prefix_cannot_fork_active_authority(self):
        with self.coordinator().authority.acquire():
            before = copy.deepcopy(self.s3.objects)
            for role in ("learner", "rollout"):
                for field, alternate in (("prefix", "ppo/fork"), ("bucket", "alternate-bucket")):
                    fork = copy.deepcopy(self.config)
                    fork["journal_directory"] = str(self.root / "fork")
                    fork[role][field] = alternate
                    with self.subTest(role=role, field=field), self.assertRaises(StoreError):
                        self.coordinator(fork, machine="other-machine").run()
            self.assertEqual(self.s3.objects, before)
        self.assertEqual(self.capacity.calls, [])

    def test_requests_cannot_override_deployed_output_authority_or_peer_location(self):
        self.assertEqual(self.coordinator().run()["status"], "succeeded")
        for original in self.kubectl.created[:3]:
            for field in ("output", "authority_location", "input"):
                if field == "input" and not original["inputs"]:
                    continue
                request = copy.deepcopy(original)
                location = request["inputs"][0] if field == "input" else request[field]
                location["prefix"] += "/fork"
                request["request_id"] = digest({k: v for k, v in request.items() if k != "request_id"})
                with self.subTest(phase=original["phase"], field=field), self.assertRaises(StoreError):
                    validate_request(request)

    def test_short_kubectl_calls_and_lost_create_responses(self):
        seen = []

        def run(command, **kwargs):
            seen.append((command, kwargs))
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        Kubectl(self.config, run=run).get("rollout", "job", "example")
        command, kwargs = seen[0]
        self.assertIn("--request-timeout=10s", command)
        self.assertIn("rollout-context", command)
        self.assertEqual(kwargs["timeout"], 15)
        self.kubectl.lose_create_response = True
        self.assertEqual(self.coordinator().run()["status"], "succeeded")
        self.assertEqual(len(self.kubectl.created), 5)
        self.assertEqual(len(self.executions), 5)

    def test_operator_api_outage_preserves_request_and_does_not_release_early(self):
        original = self.kubectl.reconcile
        failures = [True, True]

        def unavailable(request):
            if failures:
                failures.pop()
                raise KubectlUnavailable("operator network interrupted")
            return original(request)

        self.kubectl.reconcile = unavailable
        self.assertEqual(self.coordinator().run()["status"], "succeeded")
        self.assertEqual(len(self.kubectl.created), 5)
        self.assertTrue(all(r["attempt"] == 0 for r in self.kubectl.created))
        self.assertEqual(self.capacity.calls[0][:2], ("learner", 1))

    def test_restart_at_every_remote_completion_reuses_request_and_commit(self):
        for phase in [("bootstrap", 0), ("collect", 0), ("learn", 0), ("collect", 1), ("learn", 1)]:
            with self.subTest(phase=phase), tempfile.TemporaryDirectory() as directory:
                self.root = Path(directory)
                self.config = configuration(self.root)
                self.s3, self.capacity, self.executions = MemoryS3(), Capacity(), []
                self.kubectl = FakeKubectl(self.config, self.job)
                self.kubectl.disconnect = phase
                first = self.coordinator().run()
                self.assertEqual(first["status"], "failed")
                request = copy.deepcopy(self.kubectl.created[-1])
                self.clock.sleep(5)
                resumed = self.coordinator().run()
                self.assertEqual(resumed["status"], "succeeded", resumed)
                self.assertEqual(len(self.executions), 5)
                self.assertEqual(len(self.kubectl.created), 5)
                self.assertIn(request, self.kubectl.created)

    def test_restart_during_active_learn_zero_and_one_reconciles_before_release(self):
        for active_version in (0, 1):
            with self.subTest(version=active_version), tempfile.TemporaryDirectory() as directory:
                self.root = Path(directory)
                self.config = configuration(self.root)
                self.s3, self.capacity, self.executions = MemoryS3(), Capacity(), []
                self.kubectl = FakeKubectl(self.config, self.job)
                coordinator = self.coordinator()
                # Stage a crash after dispatch but before native execution/result.
                # No run() finally path is invoked by this simulated hard crash.
                with coordinator.authority.acquire() as owner:
                    coordinator.owner = owner
                    current = coordinator.phase("bootstrap", 0)
                    for version in range(active_version + 1):
                        batch = coordinator.phase("collect", version, current)
                        if version < active_version:
                            current = coordinator.phase("learn", version, current, batch)
                    request = coordinator.request("learn", active_version, current, batch)
                    objects = render_job(request, now=self.clock())
                    publish_json(coordinator.journal / "manifests" / (request["request_id"] + ".json"), objects)
                    put_json(self.s3, request["authority_location"]["bucket"], request_key(request), request)
                    for obj in objects:
                        key = ("learner", obj["kind"].lower(), obj["metadata"]["name"])
                        self.kubectl.objects[key] = copy.deepcopy(obj)
                    self.kubectl.created.append(request)
                self.capacity.calls.clear()
                original_reconcile, original_wait = self.kubectl.reconcile, self.capacity.wait
                observed = []

                def reconcile(item):
                    if item["request_id"] == request["request_id"]:
                        observed.append(item["request_id"])
                        if len(observed) == 2:
                            result = self.job(item)
                            self.assertEqual(result["status"], "succeeded")
                            self.kubectl.objects["learner", "job", objects[1]["metadata"]["name"]]["status"] = {
                                "conditions": [{"type": "Complete", "status": "True"}]}
                    return original_reconcile(item)

                def wait(role, count, deadline):
                    if role == "learner" and count == 0:
                        self.assertGreaterEqual(len(observed), 2, "active learner was released before completion")
                    return original_wait(role, count, deadline)

                self.kubectl.reconcile, self.capacity.wait = reconcile, wait
                result = self.coordinator().run()
                self.assertEqual(result["status"], "succeeded", result)
                self.assertEqual(len(self.executions), 5)
                self.assertEqual(len(self.kubectl.created), 5)

    def test_result_arriving_between_s3_and_terminal_observation_succeeds(self):
        self.assertEqual(self.coordinator().run()["status"], "succeeded")
        request = self.kubectl.created[0]
        result_address = request["output"]["bucket"], result_key(request)
        job_key = next(k for k in self.kubectl.objects if k[1] == "job")
        original_reconcile = self.kubectl.reconcile
        for terminal_observation in (1, 2):
            with self.subTest(terminal_observation=terminal_observation):
                saved = self.s3.objects.pop(result_address)
                self.kubectl.objects[job_key]["status"] = {}
                observed = []

                def reconcile(item):
                    if item["request_id"] == request["request_id"]:
                        observed.append(True)
                        if len(observed) == terminal_observation:
                            self.s3.objects[result_address] = saved
                            self.kubectl.objects[job_key]["status"] = {
                                "conditions": [{"type": "Complete", "status": "True"}]}
                    return original_reconcile(item)

                self.kubectl.reconcile = reconcile
                result = self.coordinator().run()
                self.assertEqual(result["status"], "succeeded", result)
                self.assertEqual(len(self.executions), 5)
                self.assertEqual(len(self.kubectl.created), 5)

    def test_publication_failure_after_commit_retries_without_training_again(self):
        from botocore.exceptions import ConnectionClosedError
        self.publish_error = ConnectionClosedError(endpoint_url="https://s3.example")
        result = self.coordinator().run()
        self.assertEqual(result["status"], "succeeded", result)
        self.assertEqual(self.executions.count(("bootstrap", 0)), 1)

    def test_corrupt_new_output_fails_mandatory_publish_validation(self):
        request = self.authorized_request()
        native = self.native

        def corrupt_after_commit(item, attempt):
            native(item, attempt)
            store = self.store(item["spec"], role=item["role"])
            artifact = store.load("checkpoint", 0, verify=False)
            (artifact["directory"] / "actor/model_state_dict/full_weights.pt").write_bytes(b"bad")

        self.native = corrupt_after_commit
        result = self.job(request)
        self.assertEqual(result["status"], "failed")
        self.assertIsNone(result["artifact_ref"])
        self.assertEqual(self.executions, [("bootstrap", 0)])
        self.assertFalse(any("/publications/" in key or "/objects/" in key
                             for _, key in self.s3.objects))

    def test_permanent_publication_error_fails_without_waiting_or_retraining(self):
        for error in (S3Error("AccessDenied"), S3Error("NoSuchBucket"),
                      PermissionError("local artifact unreadable")):
            with self.subTest(error=type(error).__name__, detail=str(error)):
                self.setUp()
                self.publish_error = error
                started = self.clock()
                result = self.coordinator().run()
                self.assertEqual(result["status"], "failed", result)
                self.assertIn(type(error).__name__, result["error"])
                self.assertEqual(self.clock(), started)
                self.assertEqual(self.executions, [("bootstrap", 0)])
                self.assertEqual(len(self.transfers), 1)
                self.assertTrue(result["compute_released"])

    def test_s3_slowdown_publication_retries_committed_output(self):
        self.publish_error = S3Error("SlowDown")
        result = self.coordinator().run()
        self.assertEqual(result["status"], "succeeded", result)
        self.assertEqual(self.executions.count(("bootstrap", 0)), 1)

    def test_explicit_failed_job_retry_keeps_deadline_and_reuses_native_commit(self):
        self.publish_error = StoreError("publication rejected")
        first = self.coordinator().run()
        self.assertEqual(first["status"], "failed")
        original = copy.deepcopy(self.kubectl.created[0])
        self.clock.sleep(5)
        second = self.coordinator().run(retry=("bootstrap", 0))
        self.assertEqual(second["status"], "succeeded", second)
        retried = self.kubectl.created[1]
        self.assertEqual(retried["attempt"], 1)
        self.assertNotEqual(retried["request_id"], original["request_id"])
        self.assertEqual(retried["deadline_epoch"], original["deadline_epoch"])
        self.assertEqual(self.executions.count(("bootstrap", 0)), 1)
        with self.assertRaises(Conflict):
            # Remove terminal evidence to exercise the local late-attempt fence.
            (self.root / "learner/regional-requests" / original["request_id"] / "result.json").unlink()
            del self.s3.objects[original["output"]["bucket"], result_key(original)]
            self.job(original)

    def test_late_job_expires_without_phase_even_with_disconnected_operator(self):
        request = self.authorized_request()
        self.clock.now = request["deadline_epoch"] + 1
        result = self.job(request)
        self.assertEqual(result["status"], "expired")
        self.assertEqual(self.executions, [])
        self.assertIn((request["output"]["bucket"], result_key(request)), self.s3.objects)

    def test_duplicate_regional_job_returns_same_terminal_result_without_execution(self):
        request = self.authorized_request()
        first = self.job(request)
        self.assertEqual(first, self.job(request))
        self.assertEqual(len(self.executions), 1)
        with self.store(request["spec"], role="learner").lock():
            with self.assertRaises(Conflict):
                self.job(request)

    def test_capacity_failure_and_cleanup_failure_still_release_both_roles(self):
        self.capacity.fail = ("learner", 1)
        result = self.coordinator().run()
        self.assertEqual(result["status"], "failed")
        self.assertEqual(self.kubectl.created, [])
        self.assertEqual(self.capacity.calls[-2:], [("learner", 0, 2100), ("rollout", 0, 2100)])
        self.capacity.fail = ("learner", 0)
        result = self.coordinator().run()
        self.assertFalse(result["compute_released"])
        self.assertEqual(self.capacity.calls[-1], ("rollout", 0, 2100))

    def test_failure_observation_precedes_release_even_when_cleanup_process_exits(self):
        journal = Path(self.config["journal_directory"])
        marker = self.root / "first-release.json"
        reason = "RuntimeError: injected prewarm verification failure"

        def interrupted_coordinator():
            def wait(role, count, deadline):
                if count:
                    raise RuntimeError("injected prewarm verification failure")
                observations = list((journal / "failure-observations").glob("*.json"))
                self.assertEqual(len(observations), 1)
                observed = json.loads(observations[0].read_text())
                self.assertEqual(observed["reason"], reason)
                publish_json(marker, {"role": role, "count": count, "deadline": deadline,
                                      "observation": observed})
                # Simulate the outer guard killing cleanup before a result write.
                os._exit(73)

            self.capacity.wait = wait
            self.coordinator().run()

        process = multiprocessing.get_context("fork").Process(target=interrupted_coordinator)
        process.start()
        try:
            process.join(timeout=10)
            self.assertEqual(process.exitcode, 73)
        finally:
            if process.is_alive():
                process.kill()
                process.join(timeout=5)
        first_release = json.loads(marker.read_text())
        self.assertEqual((first_release["role"], first_release["count"]), ("learner", 0))
        self.assertEqual(first_release["deadline"], 2100)
        observed = first_release["observation"]
        self.assertEqual(observed["run_hash"], digest(self.config["spec"]))
        self.assertEqual(observed["deadline_epoch"], 2000)
        self.assertEqual(observed["cleanup_deadline_epoch"], 2100)
        self.assertEqual(observed["role_deadline_epochs"], {"learner": 2000, "rollout": 2000})
        self.assertEqual(observed["observed_at_epoch"], 1000)
        self.assertFalse(observed["terminal"])
        self.assertTrue(observed["cleanup_pending"])
        self.assertFalse((journal / "coordinator-result.json").exists())

    def test_failure_observation_write_error_does_not_prevent_cleanup(self):
        self.capacity.fail = ("learner", 1)

        def failing_publish(path, value):
            if Path(path).parent.name == "failure-observations":
                raise OSError("injected journal write failure")
            return publish_json(path, value)

        with patch("on_demand.cross_region.publish_json", side_effect=failing_publish):
            result = self.coordinator().run()
        self.assertEqual(self.capacity.calls[-2:], [("learner", 0, 2100), ("rollout", 0, 2100)])
        self.assertTrue(result["compute_released"])
        self.assertEqual(result["error"], "RuntimeError: capacity fixture failure")
        self.assertEqual(result["failure_observation_error"], "OSError: injected journal write failure")
        self.assertNotIn("failure_observation", result)

    def test_new_failures_preserve_prior_nonterminal_observations(self):
        self.capacity.fail = ("learner", 1)
        first = self.coordinator().run()
        path = Path(self.config["journal_directory"]) / first["failure_observation"]
        original_bytes = path.read_bytes()
        self.clock.sleep(5)
        second = self.coordinator().run()
        self.assertNotEqual(first["failure_observation"], second["failure_observation"])
        self.assertEqual(path.read_bytes(), original_bytes)
        latest = Path(self.config["journal_directory"]) / second["failure_observation"]
        self.assertEqual(json.loads(latest.read_text())["observed_at_epoch"], 1005)

    def test_acquisition_deadline_does_not_reset_on_restart(self):
        self.capacity.fail = ("learner", 1)
        self.assertEqual(self.coordinator().run()["status"], "failed")
        first = next(deadline for role, count, deadline in self.capacity.calls if count == 1)
        self.clock.sleep(20)
        self.capacity.fail = None
        self.assertEqual(self.coordinator().run()["status"], "succeeded")
        acquisitions = [deadline for role, count, deadline in self.capacity.calls if count == 1]
        self.assertEqual(acquisitions[:2], [first, first])

    def test_readiness_after_deadline_never_dispatches(self):
        original = self.capacity.wait

        def late(role, count, deadline_epoch):
            original(role, count, deadline_epoch)
            if count:
                self.clock.now = deadline_epoch + 1

        self.capacity.wait = late
        result = self.coordinator().run()
        self.assertEqual(result["status"], "failed")
        self.assertEqual(self.kubectl.created, [])
        self.assertEqual(self.capacity.calls[-2:], [("learner", 0, 2100), ("rollout", 0, 2100)])

    def test_terminal_kubernetes_job_without_result_remains_unknown(self):
        self.kubectl.disconnect = ("bootstrap", 0)
        self.coordinator().run()
        request = self.kubectl.created[0]
        del self.s3.objects[request["output"]["bucket"], result_key(request)]
        result = self.coordinator().run()
        self.assertEqual(result["status"], "failed")
        self.assertIn("no verified durable result", result["error"])
        self.assertEqual(len(self.executions), 1)
        self.assertEqual(len(self.kubectl.created), 1)

    def test_envelope_digest_endpoint_mounts_and_runtime_validation(self):
        request = self.authorized_request()
        config_map, job = render_job(request, now=self.clock())
        pod = job["spec"]["template"]["spec"]
        self.assertEqual(job["spec"]["backoffLimit"], 0)
        self.assertEqual(pod["restartPolicy"], "Never")
        self.assertEqual(pod["nodeSelector"], {"node-role": "on-demand-control"})
        self.assertEqual(pod["serviceAccountName"], request["deployment"]["service_account"])
        self.assertEqual(pod["containers"][0]["command"][0], "/isaac-sim/python.sh")
        self.assertIn({"name": "RAY_ADDRESS", "value": request["deployment"]["ray_address"]},
                      pod["containers"][0]["env"])
        self.assertEqual(json.loads(config_map["data"]["request.json"]), request)
        path = self.root / "deployment.json"
        path.write_text(json.dumps(request["deployment"]))
        with patch.dict(os.environ, {"RAY_ADDRESS": request["deployment"]["ray_address"]}):
            check_runtime(request, path)
        with patch.dict(os.environ, {"RAY_ADDRESS": "auto"}), self.assertRaises(StoreError):
            check_runtime(request, path)
        for field, value in [("service_account", ""), ("ray_address", "remote-head:6379"),
                             ("image_uri", "image:latest")]:
            changed = copy.deepcopy(self.config)
            changed["learner"]["deployment"][field] = value
            with self.assertRaises(StoreError):
                validate_config(changed)
        changed = copy.deepcopy(self.config)
        changed["rollout"]["deployment"]["image_uri"] = "image@sha256:" + "b" * 64
        with self.assertRaises(StoreError):
            validate_config(changed)

    def test_changed_request_or_rendered_job_rejected(self):
        self.assertEqual(self.coordinator().run()["status"], "succeeded")
        original = self.kubectl.created[0]
        modified = copy.deepcopy(original)
        modified["deadline_epoch"] += 1
        with self.assertRaises(StoreError):
            validate_request(modified)
        key = next(k for k in self.kubectl.objects if k[1] == "job")
        self.kubectl.objects[key]["spec"]["activeDeadlineSeconds"] += 10
        with self.assertRaises(Conflict):
            self.kubectl.reconcile(original)

    def test_missing_corrupt_receipt_never_infers_success(self):
        self.assertEqual(self.coordinator().run()["status"], "succeeded")
        request = self.kubectl.created[0]
        result = json.loads(self.s3.objects[request["output"]["bucket"], result_key(request)])
        ref = result["artifact_ref"]
        key = ref["bucket"], ref["publication_key"]
        self.s3.objects[key] = b'{"schema":1}'
        with self.assertRaises(StoreError):
            self.coordinator().remote_result(request)

    def test_learner_success_requires_full_regional_export(self):
        self.assertEqual(self.coordinator().run()["status"], "succeeded")
        request = self.kubectl.created[0]
        result = json.loads(self.s3.objects[request["output"]["bucket"], result_key(request)])
        ref = result["artifact_ref"]
        del self.s3.objects[ref["bucket"], ref["publication_key"].replace("policy.json", "full.json")]
        with self.assertRaisesRegex(StoreError, "full regional checkpoint"):
            self.coordinator().remote_result(request)

    def test_learner_refuses_policy_input_and_corrupt_full_parent(self):
        self.kubectl.disconnect = ("collect", 0)
        self.coordinator().run()
        learner = self.store(self.config["spec"], role="learner")
        parent = learner.load("checkpoint", 0)
        (parent["directory"] / "actor/dcp_checkpoint/__0_0.distcp").write_bytes(b"corrupt")
        result = self.coordinator().run()
        self.assertEqual(result["status"], "failed")
        self.assertNotIn(("learn", 0), self.executions)
        request = copy.deepcopy(self.kubectl.created[-1])
        self.assertEqual(request["phase"], "learn")
        request["inputs"][0]["profile"] = "policy"
        request["request_id"] = digest({k: v for k, v in request.items() if k != "request_id"})
        with self.assertRaises(StoreError):
            validate_request(request)

    def test_absolute_alarm_bounds_synchronous_work_without_operator(self):
        request = self.authorized_request()
        request["deadline_epoch"] = self.clock() + 0.04
        request["request_id"] = digest({k: v for k, v in request.items() if k != "request_id"})
        put_json(self.s3, request["authority_location"]["bucket"], request_key(request), request)
        started = time.monotonic()
        result = run_job(request, clients=lambda _: self.s3, store_factory=self.store,
                         transport_factory=self.transport, execute=lambda *_: time.sleep(0.5),
                         runtime_check=lambda _: None, wall=self.clock, sleep=self.clock.sleep)
        self.assertEqual(result["status"], "expired")
        self.assertLess(time.monotonic() - started, 0.4)

    def test_preview_has_no_s3_or_capacity_side_effects(self):
        path = self.root / "config.json"
        path.write_text(json.dumps(self.config))
        output = io.StringIO()
        with patch("on_demand.cross_region.s3_client", side_effect=AssertionError("AWS accessed")):
            with patch("on_demand.cross_region.time.time", return_value=self.clock()):
                with redirect_stdout(output):
                    self.assertEqual(main(["--config", str(path)]), 0)
        self.assertEqual(json.loads(output.getvalue())["mode"], "preview")
        self.assertFalse((self.root / "journal").exists())

    def test_shared_spec_retains_native_worker_fields_without_deployment_fields(self):
        prepared = {**self.config["spec"], "cluster_arn": "region-only",
                    "capacity": {"region": "local"}, "image_uri": "regional"}
        self.assertEqual(shared_spec(prepared), self.config["spec"])

    def ray_attempt(self, request):
        attempt = self.root / "learner" / "attempts" / ("f" * 32)
        attempt.mkdir(parents=True)
        directory = self.root / "learner" / "regional-requests" / request["request_id"]
        directory.mkdir(parents=True)
        return attempt

    def test_native_ray_job_timeout_stops_only_matching_submission(self):
        request = self.authorized_request()
        attempt = self.ray_attempt(request)
        jobs = FakeRayJobs()
        jobs.status = "RUNNING"
        def advance(seconds):
            self.clock.now = max(self.clock.now + seconds, request["deadline_epoch"] + 1)
        with self.assertRaises(TimeoutError):
            execute_child(request, attempt, wall=self.clock, sleep=advance, jobs=jobs)
        stops = [c for c in jobs.calls if c[0] == "POST" and c[1].endswith("/stop")]
        self.assertEqual(len(stops), 1)
        self.assertEqual(stops[0][1], "/api/jobs/gr00t-" + request["request_id"] + "/stop")
        self.assertLessEqual(stops[0][2], request["cleanup_deadline_epoch"])

    def test_ray_jobs_submission_omits_all_resources_and_reconciles_lost_response(self):
        request = self.authorized_request()
        attempt = self.ray_attempt(request)
        jobs = FakeRayJobs()
        jobs.lose_submit = True
        execute_child(request, attempt, jobs=jobs, wall=self.clock, sleep=self.clock.sleep)
        posts = [c for c in jobs.calls if c[0] == "POST"]
        self.assertEqual(len(posts), 1)
        self.assertEqual(set(jobs.payload), {"submission_id", "entrypoint", "runtime_env", "metadata"})
        self.assertNotIn("RAY_ADDRESS", jobs.payload["runtime_env"]["env_vars"])
        self.assertNotIn("NODE_ROLE", jobs.payload["runtime_env"]["env_vars"])
        self.assertIn("--phase-child", jobs.payload["entrypoint"])
        self.assertIn(str(attempt.parent.parent / "regional-requests"), jobs.payload["entrypoint"])
        self.assertNotIn("/etc/gr00t-request", jobs.payload["entrypoint"])
        # Repeated observation of the same submitted job never submits again.
        execute_child(request, attempt, jobs=jobs, wall=self.clock, sleep=self.clock.sleep)
        self.assertEqual(len([c for c in jobs.calls if c[0] == "POST"]), 1)

    def test_ray_jobs_rejects_foreign_submission_without_stopping_it(self):
        request = self.authorized_request()
        attempt = self.ray_attempt(request)
        jobs = FakeRayJobs()
        jobs.payload = ray_submission(request, attempt)
        jobs.payload["metadata"]["gr00t_request_id"] = "foreign"
        with self.assertRaises(Conflict):
            execute_child(request, attempt, jobs=jobs, wall=self.clock, sleep=self.clock.sleep)
        self.assertFalse(any(c[0] == "POST" for c in jobs.calls))

    def test_ray_jobs_retries_unaccepted_submission_with_identical_payload(self):
        request = self.authorized_request()
        attempt = self.ray_attempt(request)
        jobs = FakeRayJobs()
        jobs.reject_submit_once = True
        execute_child(request, attempt, jobs=jobs, wall=self.clock, sleep=self.clock.sleep)
        posts = [call for call in jobs.calls if call[0] == "POST"]
        self.assertEqual(len(posts), 2)
        self.assertEqual(posts[0][3], posts[1][3])
        self.assertLess(self.clock(), request["deadline_epoch"])

    def test_ray_jobs_does_not_resubmit_acknowledged_job_after_missing_get(self):
        request = self.authorized_request()
        attempt = self.ray_attempt(request)
        jobs = FakeRayJobs()
        original_call = jobs.call
        missing_reads = []
        def call(method, path, **kwargs):
            if method == "GET" and path != "/api/version" and jobs.payload is not None:
                missing_reads.append(path)
                return None
            return original_call(method, path, **kwargs)
        jobs.call = call
        with self.assertRaises(TimeoutError):
            execute_child(request, attempt, jobs=jobs, wall=self.clock, sleep=self.clock.sleep)
        self.assertTrue(missing_reads)
        self.assertEqual(len([c for c in jobs.calls if c[0] == "POST"]), 1)

    def test_ray_jobs_unaccepted_retries_keep_original_deadline(self):
        request = self.authorized_request()
        attempt = self.ray_attempt(request)
        jobs = FakeRayJobs()
        original_call = jobs.call
        def call(method, path, **kwargs):
            if method == "POST" and path == "/api/jobs/":
                jobs.reject_submit_once = True
            return original_call(method, path, **kwargs)
        jobs.call = call
        with self.assertRaises(TimeoutError):
            execute_child(request, attempt, jobs=jobs, wall=self.clock, sleep=self.clock.sleep)
        posts = [c for c in jobs.calls if c[0] == "POST"]
        self.assertGreater(len(posts), 1)
        self.assertTrue(all(c[2] == request["deadline_epoch"] for c in posts))
        self.assertTrue(all(c[3] == posts[0][3] for c in posts))
        self.assertIsNone(jobs.payload)

    def test_ray_jobs_http_calls_have_short_explicit_timeouts(self):
        class Reply(io.BytesIO):
            pass
        calls = []
        class Opener:
            def open(self, request, timeout):
                calls.append((request, timeout))
                return Reply(b'{"ray_version":"2.47.0"}')
        client = RayJobs("http://local-head:8265", wall=self.clock, opener=Opener())
        client.call("GET", "/api/version", deadline=self.clock() + 100)
        client.call("GET", "/api/version", deadline=self.clock() + 2)
        self.assertEqual([timeout for _, timeout in calls], [5, 2])

    def test_ray_jobs_version_probe_retries_connection_loss_before_dispatch(self):
        request = self.authorized_request()
        attempt = self.ray_attempt(request)
        jobs = FakeRayJobs()
        original_call = jobs.call
        version_calls = []
        def call(method, path, **kwargs):
            if path == "/api/version":
                version_calls.append(kwargs["deadline"])
                if len(version_calls) == 1:
                    raise RayJobsUnavailable("dashboard temporarily unreachable")
            return original_call(method, path, **kwargs)
        jobs.call = call
        execute_child(request, attempt, jobs=jobs, wall=self.clock, sleep=self.clock.sleep)
        self.assertEqual(version_calls, [request["deadline_epoch"]] * 2)
        self.assertEqual(len([c for c in jobs.calls if c[0] == "POST"]), 1)

    def test_ray_jobs_rejects_incompatible_version_without_dispatch(self):
        request = self.authorized_request()
        attempt = self.ray_attempt(request)
        jobs = FakeRayJobs()
        jobs.call = lambda *args, **kwargs: {"ray_version": "2.48.0"}
        with self.assertRaisesRegex(StoreError, "pinned Ray 2.47.0"):
            execute_child(request, attempt, jobs=jobs, wall=self.clock, sleep=self.clock.sleep)
        self.assertEqual(self.clock(), 1000)
        self.assertIsNone(jobs.payload)

    def test_ray_jobs_version_unavailable_is_bounded_without_dispatch(self):
        request = self.authorized_request()
        attempt = self.ray_attempt(request)
        calls = []
        class Unavailable:
            def call(self, method, path, **kwargs):
                calls.append((method, path, kwargs["deadline"]))
                raise RayJobsUnavailable("dashboard unavailable")
        with self.assertRaises(TimeoutError):
            execute_child(request, attempt, jobs=Unavailable(),
                          wall=self.clock, sleep=self.clock.sleep)
        self.assertEqual(self.clock(), request["deadline_epoch"])
        self.assertTrue(calls)
        self.assertTrue(all(c == ("GET", "/api/version", request["deadline_epoch"]) for c in calls))

    def test_head_driver_requires_its_local_ray_session_address(self):
        request = self.authorized_request()
        path = self.root / "deployment.json"
        path.write_text(json.dumps(request["deployment"]))
        local = "10.0.1.2:6379"
        calls = []
        services = SimpleNamespace(find_bootstrap_address=lambda temp: calls.append(temp) or local)
        with patch.dict(sys.modules, {"ray._private.services": services}):
            with patch.dict(os.environ, {"RAY_ADDRESS": local}):
                check_runtime(request, path, head_driver=True)
            with patch.dict(os.environ, {"RAY_ADDRESS": "foreign:6379"}):
                with self.assertRaises(StoreError):
                    check_runtime(request, path, head_driver=True)
        self.assertEqual(calls, [None, None])

    def test_explicit_regional_kubeconfig_reaches_every_short_call(self):
        self.config["learner"]["kubeconfig"] = "/tmp/example-learner-kubeconfig"
        seen = []
        def run(command, **kwargs):
            seen.append(command)
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        Kubectl(self.config, run=run).get("learner", "job", "example")
        self.assertEqual(seen[0][1:3], ["--kubeconfig", "/tmp/example-learner-kubeconfig"])


class SynthesizedEnvelopeContract(unittest.TestCase):
    def test_rendered_jobs_use_synthesized_regional_settings(self):
        from test_cross_region_roles import context
        from test_on_demand_runtime import manifests, run_app
        for role in ("learner", "rollout"):
            with self.subTest(role=role), tempfile.TemporaryDirectory() as directory:
                process, templates, missing = run_app(context(role))
                self.assertEqual(process.returncode, 0, process.stderr)
                self.assertFalse(missing)
                objects = list(manifests(templates["GR00TRLEKSStack"]["Resources"]))
                cm = next(m for m in objects if m["kind"] == "ConfigMap"
                          and m["metadata"]["name"] == "gr00t-on-demand-runtime")
                envelope = json.loads(cm["data"]["deployment.json"])
                # CDK test helper renders unresolved CFN references as TOKEN.
                # Resolve only cluster identity; all runtime binding fields are exact.
                resolved = {**envelope, "cluster_name": role,
                            "cluster_arn": f'arn:aws:eks:{envelope["region"]}:111111111111:cluster/{role}'}
                config = configuration(Path(directory))
                config[role]["deployment"] = resolved
                config[role]["bucket"], config[role]["prefix"] = resolved["bucket"], resolved["prefix"]
                peer = "rollout" if role == "learner" else "learner"
                config[peer]["bucket"], config[peer]["prefix"] = resolved["peer_bucket"], resolved["peer_prefix"]
                config[peer]["deployment"]["bucket"] = resolved["peer_bucket"]
                config[peer]["deployment"]["prefix"] = resolved["peer_prefix"]
                config[role]["deadline_epoch"] = 2000
                coordinator = object.__new__(Coordinator)
                coordinator.config, coordinator.wall = config, Clock()
                coordinator.owner = {"run_hash": digest(config["spec"]), "deadline_epoch": 2000,
                                     "cleanup_deadline_epoch": 2100}
                parent = {"artifact_id": "b" * 64, "run_hash": digest(config["spec"]),
                          "kind": "checkpoint", "version": 0, "profile": "policy",
                          "bucket": resolved["peer_bucket"], "prefix": resolved["peer_prefix"],
                          "region": config[peer]["deployment"]["region"]}
                request = coordinator.make_request("bootstrap" if role == "learner" else "collect",
                                                   0, None if role == "learner" else parent, None)
                _, job = render_job(request, now=1000)
                pod = job["spec"]["template"]["spec"]
                self.assertEqual(pod["serviceAccountName"], envelope["service_account"])
                self.assertEqual(pod["containers"][0]["image"], envelope["image_uri"])
                self.assertEqual(pod["containers"][0]["command"][0], envelope["python_executable"])
                self.assertEqual(pod["volumes"][0]["configMap"]["name"], envelope["runtime_config_map"])
                self.assertEqual(pod["volumes"][1]["persistentVolumeClaim"]["claimName"], envelope["pvc_name"])
                self.assertIn({"name": "RAY_ADDRESS", "value": envelope["ray_address"]},
                              pod["containers"][0]["env"])


if __name__ == "__main__":
    unittest.main()
