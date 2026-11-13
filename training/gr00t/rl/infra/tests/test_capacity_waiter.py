"""Capacity/readiness and start-gate tests. All cloud responses are fixtures."""

import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

INFRA = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(INFRA))
sys.path.insert(0, str(INFRA.parent / "docker/eval_runtime"))
import eval_checkpoint as controller
import eval_gate
import hyperpod_readiness as hp
import runbook_preflight as preflight


def cluster(current=1):
    return {
        "ClusterStatus": "InService",
        "ClusterArn": "arn:example:cluster/test",
        "Orchestrator": {"Eks": {"ClusterArn": "arn:example:cluster/gr00t-rl-hyperpod-eks"}},
        "InstanceGroups": [
            {
                "InstanceGroupName": role,
                "CurrentCount": current,
                "TargetCount": 1,
                "CurrentImageId": "ami-example",
                "DesiredImageId": "ami-example",
                "ActiveOperations": {},
            }
            for role in ("eval-learner", "rollout")
        ],
    }


def nodes():
    service = {"ClusterNodeSummaries": []}
    kube = {"items": []}
    for index, role in enumerate(("eval-learner", "rollout")):
        instance = f"i-example{index}"
        service["ClusterNodeSummaries"].append(
            {
                "InstanceId": instance,
                "InstanceGroupName": role,
                "InstanceStatus": {"Status": "Running"},
                "PrivateDnsHostname": f"node-{index}",
            }
        )
        kube["items"].append(
            {
                "metadata": {"name": f"node-{index}", "labels": {"node-role": role}},
                "spec": {"providerID": f"aws:///example-zone/{instance}"},
                "status": {
                    "conditions": [{"type": "Ready", "status": "True"}],
                    "allocatable": {"nvidia.com/gpu": "1"},
                },
            }
        )
    return service, kube


class ReadinessTests(unittest.TestCase):
    def test_inservice_zero_nodes_is_not_ready(self):
        result = hp.readiness(
            cluster(0), {"ClusterNodeSummaries": []}, {"items": []}, {"eval-learner": 1, "rollout": 1}
        )
        self.assertFalse(result["ready"])
        self.assertEqual(result["groups"]["rollout"]["allocated"], 0)

    def test_service_allocation_alone_does_not_release_evaluation(self):
        service, kube = nodes()
        self.assertTrue(hp.readiness(cluster(), service, kube, {"eval-learner": 1, "rollout": 1})["ready"])
        for change in (
            "notready",
            "unschedulable",
            "taint",
            "nogpu",
            "wrongrole",
            "otherinstance",
            "shutdown",
        ):
            k = copy.deepcopy(kube)
            sm = copy.deepcopy(service)
            node = k["items"][1]
            if change == "notready":
                node["status"]["conditions"][0]["status"] = "False"
            elif change == "unschedulable":
                node["spec"]["unschedulable"] = True
            elif change == "taint":
                node["spec"]["taints"] = [{"key": "node.kubernetes.io/not-ready", "effect": "NoSchedule"}]
            elif change == "nogpu":
                node["status"]["allocatable"]["nvidia.com/gpu"] = "0"
            elif change == "wrongrole":
                node["metadata"]["labels"]["node-role"] = "learner"
            elif change == "otherinstance":
                node["spec"]["providerID"] = "aws:///zone/i-unrelated"
                sm["ClusterNodeSummaries"][1].pop("PrivateDnsHostname")
            elif change == "shutdown":
                sm["ClusterNodeSummaries"][1]["InstanceStatus"]["Status"] = "ShuttingDown"
            with self.subTest(change=change):
                self.assertFalse(hp.readiness(cluster(), sm, k, {"eval-learner": 1, "rollout": 1})["ready"])

    def test_private_dns_identity_can_match_node_without_provider_id(self):
        service, kube = nodes()
        for n in kube["items"]:
            n["spec"].pop("providerID")
        self.assertTrue(hp.readiness(cluster(), service, kube, {"eval-learner": 1, "rollout": 1})["ready"])

    def test_hyperpod_provider_ids_match_real_service_instance_ids(self):
        service, kube = nodes()
        for index, (entry, node) in enumerate(zip(service["ClusterNodeSummaries"], kube["items"])):
            instance = "i-" + format(index + 1, "017x")
            entry["InstanceId"] = instance
            entry.pop("PrivateDnsHostname")
            node["metadata"]["name"] = "hyperpod-" + instance
            node["spec"]["providerID"] = (
                "aws:///example-zone-id/sagemaker/cluster/hyperpod-example-" + instance
            )
        self.assertTrue(hp.readiness(cluster(), service, kube, {"eval-learner": 1, "rollout": 1})["ready"])
        kube["items"][1]["spec"]["providerID"] += "-invalid"
        self.assertFalse(hp.readiness(cluster(), service, kube, {"eval-learner": 1, "rollout": 1})["ready"])

    def test_unexpected_target_fails_closed(self):
        service, kube = nodes()
        c = cluster()
        c["InstanceGroups"][0]["TargetCount"] = 2
        with self.assertRaisesRegex(hp.ApiError, "target count changed"):
            hp.readiness(c, service, kube, {"eval-learner": 1, "rollout": 1})

    def test_capacity_errors_reported_once_then_success_can_arrive(self):
        sm, kube = nodes()
        event = {
            "EventId": "event-1",
            "EventLevel": "Error",
            "InstanceGroupName": "rollout",
            "EventTime": "2026-01-01",
            "Description": "Instance failed",
        }
        detail = {
            "EventDetails": {"EventMetadata": {"Instance": {"FailureMessage": "insufficient capacity"}}}
        }
        monitor = hp.Monitor(
            region="us-east-2",
            cluster_name="test",
            eks_name="gr00t-rl-hyperpod-eks",
            kubeconfig="/tmp/test",
            expected={"eval-learner": 1, "rollout": 1},
            image_id="ami-example",
        )

        def aws(operation, *args):
            if operation == "describe-cluster":
                return cluster()
            if operation == "list-cluster-nodes":
                return sm
            if operation == "list-cluster-events":
                return {"Events": [event]}
            if operation == "describe-cluster-event":
                return detail
            raise AssertionError(operation)

        with patch.object(monitor, "aws", side_effect=aws) as call, patch.object(
            hp, "run_json", return_value=kube
        ):
            self.assertTrue(monitor.snapshot()["ready"])
            self.assertTrue(monitor.snapshot()["ready"])
            self.assertEqual(sum(c.args[0] == "describe-cluster-event" for c in call.call_args_list), 1)
            self.assertIn("insufficient capacity", monitor.last_failure)

    def test_wait_has_deadline_and_auth_is_not_retried(self):
        monitor = hp.Monitor(
            region="us-east-2",
            cluster_name="test",
            eks_name="test",
            kubeconfig="/tmp/test",
            expected={"rollout": 1},
        )
        monitor.last_failure = "rollout: insufficient capacity"
        with patch.object(hp.time, "monotonic", return_value=5):
            with self.assertRaisesRegex(TimeoutError, "insufficient capacity"):
                monitor.wait(4)
        with patch.object(monitor, "snapshot", side_effect=hp.ApiError("AccessDenied")):
            with self.assertRaisesRegex(hp.ApiError, "AccessDenied"):
                monitor.wait(float("inf"))

    def test_existence_reads_fail_closed(self):
        for operation, code in (
            (hp.eks_state, "ResourceNotFoundException"),
            (hp.hyperpod_state, "ResourceNotFound"),
        ):
            with patch.object(hp, "aws_json", side_effect=hp.ApiError("missing", code)):
                self.assertEqual(operation("us-east-2", "test"), "ABSENT")
            with patch.object(hp, "aws_json", side_effect=hp.ApiError("denied", "AccessDeniedException")):
                with self.assertRaises(hp.ApiError):
                    operation("us-east-2", "test")

    def test_wait_rechecks_pending_allocation_until_full_fleet_is_ready(self):
        monitor = hp.Monitor(
            region="us-east-2",
            cluster_name="test",
            eks_name="test",
            kubeconfig="/tmp/test",
            expected={"rollout": 1},
        )
        with patch.object(
            monitor, "snapshot", side_effect=[{"ready": False}, {"ready": False}, {"ready": True}]
        ) as snapshot, patch.object(hp.time, "sleep") as sleep:
            self.assertTrue(monitor.wait(hp.time.monotonic() + 10)["ready"])
        self.assertEqual(snapshot.call_count, 3)
        self.assertEqual(sleep.call_count, 2)

    def test_kubectl_transport_and_throttle_errors_retry_but_permissions_do_not(self):
        for message, transient in [
            ("Unable to connect to the server: net/http: TLS handshake timeout", True),
            ("error: Timeout exceeded while awaiting headers", True),
            ("Error from server (TooManyRequests): slow down", True),
            ("Error from server (ServiceUnavailable): restarting", True),
            ("Error from server (Forbidden): cannot list nodes; timeout is irrelevant", False),
            ("error: You must be logged in to the server (Unauthorized)", False),
            ('error: the server does not have a resource type "nodes"', False),
            ("Unable to connect to the server: x509: certificate signed by unknown authority", False),
        ]:
            with self.subTest(message=message), patch.object(
                hp.subprocess, "run", return_value=NS(returncode=1, stderr=message, stdout="")
            ):
                with self.assertRaises(hp.ApiError) as caught:
                    hp.run_json(["kubectl", "get", "nodes"])
                self.assertEqual(isinstance(caught.exception, hp.TransientApiError), transient)

    def test_missing_ami_metadata_waits_but_a_conflicting_pin_fails(self):
        sm, kube = nodes()
        c = cluster()
        monitor = hp.Monitor(
            region="us-east-2",
            cluster_name="test",
            eks_name="gr00t-rl-hyperpod-eks",
            kubeconfig="/tmp/test",
            expected={"eval-learner": 1, "rollout": 1},
            image_id="ami-example",
        )

        def aws(operation, *args):
            return {"describe-cluster": c, "list-cluster-nodes": sm, "list-cluster-events": {"Events": []}}[
                operation
            ]

        with patch.object(monitor, "aws", side_effect=aws), patch.object(hp, "run_json", return_value=kube):
            c["InstanceGroups"][0].pop("DesiredImageId")
            self.assertFalse(monitor.snapshot()["ready"])
            c["InstanceGroups"][0]["DesiredImageId"] = "ami-example"
            self.assertTrue(monitor.snapshot()["ready"])
            c["InstanceGroups"][0]["DesiredImageId"] = "ami-other"
            with self.assertRaisesRegex(hp.ApiError, "requested AMI pin"):
                monitor.snapshot()


class GateTests(unittest.TestCase):
    def test_matching_atomic_signal_opens_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "request.json"
            path.write_text(json.dumps({"run_id": "run", "stage": 2}))
            eval_gate.wait_for_start(path, "run", 2, 1)

    def test_wrong_run_or_stage_never_opens_gate(self):
        for document in (
            {"run_id": "other", "stage": 2},
            {"run_id": "run", "stage": 1},
            {"run_id": "run", "stage": None},
        ):
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "request.json"
                path.write_text(json.dumps(document))
                with patch.object(eval_gate.time, "monotonic", side_effect=[0, 0, 2]), patch.object(
                    eval_gate.time, "sleep"
                ):
                    with self.assertRaises(TimeoutError):
                        eval_gate.wait_for_start(path, "run", 2, 1)

    def test_release_requires_own_run_and_tests_exact_data(self):
        a = controller.settings(["--backend", "eks", "--model-path", "/mnt/fsx/models/example"], env={})
        a.run_id = "owner"
        a.kubeconfig = "/tmp/kubeconfig"
        raw = json.dumps({"run_id": "owner", "stage": None})
        with patch.object(
            controller, "command", side_effect=[json.dumps({"data": {"request.json": raw}}), ""]
        ) as command:
            controller.set_start_gate(a, 1, 100, None)
            changes = json.loads(command.call_args_list[1].args[1][-1])
            self.assertEqual(changes[0], {"op": "test", "path": "/data/request.json", "value": raw})
            self.assertEqual(json.loads(changes[1]["value"]), {"run_id": "owner", "stage": 1})
        with patch.object(
            controller,
            "command",
            return_value=json.dumps(
                {"data": {"request.json": json.dumps({"run_id": "other", "stage": None})}}
            ),
        ) as command:
            with self.assertRaisesRegex(RuntimeError, "another evaluation"):
                controller.set_start_gate(a, 1, 100, None)
            self.assertEqual(command.call_count, 1)

    def test_phase_transition_never_extends_overall_deadline(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.json"
            path.write_text(json.dumps({"hard_deadline": 1100, "deadline": 1000}))
            with patch.object(controller.time, "monotonic", return_value=10), patch.object(
                controller.time, "time", return_value=1000
            ):
                deadline = controller.set_phase(path, "capacity", 500, 110)
            self.assertEqual(deadline, 110)
            self.assertEqual(json.loads(path.read_text())["deadline"], 1100)

    def test_ready_pods_must_match_current_request(self):
        a = NS(run_id="run", workers=1, image="image@sha256:example")
        pods = {"items": []}
        for role in ("head", "worker"):
            pods["items"].append(
                {
                    "metadata": {"labels": {"ray-role": role}},
                    "status": {"phase": "Running", "conditions": [{"type": "Ready", "status": "True"}]},
                    "spec": {
                        "containers": [
                            {
                                "image": a.image,
                                "env": [
                                    {"name": "EVAL_RUN_ID", "value": "run"},
                                    {"name": "EVAL_SUCCESS_STAGE", "value": "2"},
                                ],
                            }
                        ]
                    },
                }
            )
        self.assertTrue(controller.ready_ray_pods(pods, a, 2)[0])
        self.assertFalse(controller.ready_ray_pods(pods, a, 3)[0])
        pods["items"][0]["spec"]["containers"][0]["env"][0]["value"] = "old-run"
        self.assertFalse(controller.ready_ray_pods(pods, a, 2)[0])

    def test_controller_releases_only_after_readiness_and_cleans_up_on_timeout(self):
        owner = "1" * 12
        for acquired in (False, True):
            with self.subTest(acquired=acquired):
                a = controller.settings(
                    [
                        "--backend",
                        "hyperpod-eks",
                        "--model-path",
                        "/mnt/fsx/models/example",
                        "--n",
                        "8",
                        "--stages",
                        "1",
                        "--execute",
                    ],
                    env={
                        "AWS_REGION": "us-east-2",
                        "CDK_DEFAULT_ACCOUNT": owner,
                        "VPC_ID": "vpc-example",
                        "S3_DATA_BUCKET": "example-bucket",
                        "IMAGE_URI": f"{owner}.dkr.ecr.us-east-2.amazonaws.com/repo:tag",
                        "FSX_SUBNET_ID": "subnet-example",
                        "KUBERNETES_VERSION": "1.31",
                        "HYPERPOD_AMI_ID": "ami-example",
                        "HYPERPOD_NUM_ROLLOUT_WORKERS": "1",
                    },
                )
                aws = {name: Mock() for name in ("sts", "sagemaker", "s3", "ecr", "cloudformation")}
                aws["sts"].get_caller_identity.return_value = {"Account": owner}
                aws["ecr"].describe_images.return_value = {
                    "imageDetails": [{"imageDigest": "sha256:" + "a" * 64}]
                }
                events = []
                reads = []

                def capacity(*args):
                    events.append("readiness")
                    if not acquired:
                        raise TimeoutError("capacity unavailable")

                def result(*args):
                    reads.append(args[-1])
                    if len(reads) == 1:
                        return None
                    self.assertIn("release", events)
                    return controller.contract.result(
                        args[-1],
                        metrics={"success_once": 0.5, "num_trajectories": 8, "applied_success_stage": 1},
                    )

                with tempfile.TemporaryDirectory() as tmp, patch.object(
                    controller, "tool_preflight"
                ), patch.object(controller, "clients", return_value=aws), patch.object(
                    controller, "hp_state", return_value=None
                ), patch.object(
                    controller.contract, "read", side_effect=result
                ), patch(
                    "builtins.input", return_value="eval-checkpoint"
                ), patch.object(
                    controller.tempfile, "mkdtemp", return_value=tmp
                ), patch.object(
                    controller, "arm_watchdog"
                ), patch.object(
                    controller, "verify_runtime"
                ), patch.object(
                    controller, "command", return_value=""
                ), patch.object(
                    controller, "kubeconfig_command", return_value=["aws"]
                ), patch.object(
                    controller, "wait_for_capacity", side_effect=capacity
                ), patch.object(
                    controller, "set_start_gate", side_effect=lambda *a: events.append("release")
                ), patch.object(
                    controller, "cleanup_locked", side_effect=lambda *a: events.append("cleanup")
                ):
                    if acquired:
                        controller.execute(a)
                    else:
                        with self.assertRaisesRegex(TimeoutError, "capacity unavailable"):
                            controller.execute(a)
                self.assertEqual(
                    events, ["readiness", "release", "cleanup"] if acquired else ["readiness", "cleanup"]
                )

    def test_ray_readiness_retries_transient_reads_without_releasing_capacity(self):
        a = NS(backend="eks", kubeconfig="/tmp/test", env={}, workers=1)
        with patch.object(
            hp, "run_json", side_effect=[hp.TransientApiError("TLS handshake timeout"), {"items": []}]
        ) as read, patch.object(
            controller, "ready_ray_pods", return_value=(True, {"head": 1, "worker": 1})
        ), patch.object(
            controller.time, "sleep"
        ):
            controller.wait_for_capacity(a, {}, 1, controller.time.monotonic() + 10, Path("/tmp"), None)
            self.assertEqual(read.call_count, 2)
        with patch.object(hp, "run_json", side_effect=hp.ApiError("Forbidden")) as read:
            with self.assertRaisesRegex(hp.ApiError, "Forbidden"):
                controller.wait_for_capacity(a, {}, 1, controller.time.monotonic() + 10, Path("/tmp"), None)
            self.assertEqual(read.call_count, 1)


class PreflightTests(unittest.TestCase):
    def test_signal_interrupt_escapes_subprocess_polling(self):
        code = f"""
import os, signal, subprocess, sys, threading
sys.path.insert(0, {str(INFRA)!r})
from eval_checkpoint import interrupted
signal.signal(signal.SIGTERM, interrupted)
timer = threading.Timer(.2, lambda: os.kill(os.getpid(), signal.SIGTERM))
timer.start()
try:
    subprocess.run([sys.executable, '-c', 'import time; time.sleep(2)'],
                   stdout=subprocess.PIPE, timeout=5)
except KeyboardInterrupt:
    print('interrupt reached cleanup')
else:
    raise SystemExit('interrupt was swallowed')
finally:
    timer.cancel()
"""
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=8)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("interrupt reached cleanup", result.stdout)

    def test_real_cli_version_numbers_are_not_library_versions(self):
        self.assertGreater(
            preflight.version_tuple("2.1140.0 (build example)"), preflight.version_tuple("2.1122.0")
        )
        with self.assertRaises(ValueError):
            preflight.version_tuple("garbage")

    def test_capability_preflight_only_uses_local_input_skeletons(self):
        def command(argv, **kwargs):
            self.assertIn("--generate-cli-skeleton", argv)
            self.assertEqual(argv[argv.index("--generate-cli-skeleton") + 1], "input")
            data = (
                {"NodeProvisioningMode": "Continuous", "InstanceGroups": [{"ImageId": "string"}]}
                if argv[2] == "create-cluster"
                else {}
            )
            return NS(returncode=0, stdout=json.dumps(data), stderr="")

        with patch.object(preflight.subprocess, "run", side_effect=command) as run:
            preflight.check_hyperpod_api()
            self.assertEqual(run.call_count, 3)

    def test_old_cli_or_response_model_is_rejected(self):
        with patch.object(
            preflight.subprocess, "run", return_value=NS(returncode=2, stdout="", stderr="invalid command")
        ):
            with self.assertRaisesRegex(RuntimeError, "Update AWS CLI"):
                preflight.check_hyperpod_api()
        with patch.object(preflight.subprocess, "run", return_value=NS(returncode=0, stdout="{}", stderr="")):
            with self.assertRaisesRegex(RuntimeError, "continuous provisioning"):
                preflight.check_hyperpod_api()

    def test_tool_failure_precedes_any_cloud_client(self):
        a = controller.settings(["--backend", "eks", "--model-path", "/mnt/fsx/models/example"], env={})
        with patch.object(controller, "tool_preflight", side_effect=RuntimeError("old CLI")), patch.object(
            controller, "clients"
        ) as cloud:
            with self.assertRaisesRegex(RuntimeError, "old CLI"):
                controller.execute(a)
            cloud.assert_not_called()

    def test_controller_preflight_uses_the_deploy_interpreter_and_environment(self):
        a = NS(backend="hyperpod-eks", env={"PATH": "/example/deploy/bin"})
        with patch.object(controller.subprocess, "run") as run:
            controller.tool_preflight(a)
        self.assertEqual(
            run.call_args.args[0], ["python3", str(INFRA / "runbook_preflight.py"), "--hyperpod"]
        )
        self.assertEqual(run.call_args.kwargs["env"], a.env)
        self.assertTrue(run.call_args.kwargs["check"])


if __name__ == "__main__":
    unittest.main()
