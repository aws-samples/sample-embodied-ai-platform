"""Offline failure-path tests for explicit stage evaluation; no AWS calls."""

import copy
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

INFRA = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(INFRA))
sys.path.insert(0, str(INFRA.parent / "docker" / "eval_runtime"))
import eval_checkpoint as controller
import eval_contract as contract
from gr00t_eval_ext import stage_config, stage_environment
from botocore.response import StreamingBody
from botocore.exceptions import ClientError
import boto3
from botocore.stub import Stubber, ANY

OWNER = "1" * 12
BUCKET = "example-training-data"


def req(stage=4):
    return contract.request(
        "test-run", stage, 64, "hyperpod-eks", "model", "/mnt/fsx/models/example", "config", "example:tag"
    )


def success():
    return contract.result(
        req(), metrics={"success_once": 0.5, "num_trajectories": 64, "applied_success_stage": 4}
    )


def s3_client():
    return boto3.client("s3", region_name="us-east-2", aws_access_key_id="fake", aws_secret_access_key="fake")


def listing(stub, request, exists):
    key = contract.key_for(request)
    stub.add_response(
        "list_objects_v2",
        {"Contents": [{"Key": key}] if exists else []},
        {"Bucket": BUCKET, "Prefix": key, "MaxKeys": 1, "ExpectedBucketOwner": OWNER},
    )


def get_result(stub, doc):
    payload = json.dumps(doc).encode()
    stub.add_response(
        "get_object",
        {"Body": StreamingBody(io.BytesIO(payload), len(payload))},
        {"Bucket": BUCKET, "Key": contract.key_for(req()), "ExpectedBucketOwner": OWNER},
    )


class ContractTests(unittest.TestCase):
    def test_observed_count_and_success_are_required(self):
        for metrics in (
            {"success_once": 0.5},
            {"success_once": 0.5, "num_trajectories": 32},
            {"success_once": float("nan"), "num_trajectories": 64},
            {"success_once": 1.1, "num_trajectories": 64},
            {"success_once": 0.51, "num_trajectories": 64},
        ):
            with self.subTest(metrics=metrics), self.assertRaises(ValueError):
                contract.result(req(), metrics=metrics)
        self.assertEqual(contract.validate(success(), req())["status"], "succeeded")

    def test_wrong_request_cannot_be_accepted(self):
        for field, value in [
            ("run_id", "other"),
            ("stage", 3),
            ("payload_path", "/mnt/fsx/other"),
            ("image", "new:tag"),
            ("n", 32),
        ]:
            expected = {**req(), field: value}
            with self.subTest(field=field), self.assertRaises(ValueError):
                contract.validate(success(), expected)

    def test_missing_is_distinct_from_access_denied(self):
        s3 = s3_client()
        with Stubber(s3) as stub:
            listing(stub, req(), False)
            self.assertIsNone(contract.read(s3, BUCKET, OWNER, req()))
            stub.add_client_error("list_objects_v2", service_error_code="AccessDenied", http_status_code=403)
            with self.assertRaises(ClientError):
                contract.read(s3, BUCKET, OWNER, req())

    def test_conditional_publish_and_collision_keep_first_result(self):
        s3 = s3_client()
        expected = {
            "Bucket": BUCKET,
            "Key": contract.key_for(req()),
            "ExpectedBucketOwner": OWNER,
            "IfNoneMatch": "*",
            "ContentType": "application/json",
            "Body": ANY,
        }
        with Stubber(s3) as stub:
            stub.add_response("put_object", {"ETag": '"test"'}, expected)
            self.assertEqual(contract.publish(s3, BUCKET, OWNER, req(), success())["status"], "succeeded")
            stub.add_client_error(
                "put_object",
                service_error_code="PreconditionFailed",
                http_status_code=412,
                expected_params=expected,
            )
            listing(stub, req(), True)
            original = contract.result(req(), error="first attempt failed")
            get_result(stub, original)
            self.assertEqual(contract.publish(s3, BUCKET, OWNER, req(), success()), original)
            stub.assert_no_pending_responses()

    def test_s3_read_validates_identity(self):
        s3 = s3_client()
        with Stubber(s3) as stub:
            listing(stub, req(), True)
            doc = success()
            doc["request"]["stage"] = 2
            get_result(stub, doc)
            with self.assertRaises(ValueError):
                contract.read(s3, BUCKET, OWNER, req())

    def test_publication_failure_keeps_computed_candidate(self):
        env = {
            "EVAL_RUN_ID": "test-run",
            "EVAL_SUCCESS_STAGE": "4",
            "EVAL_TOTAL_ENVS": "64",
            "COMPUTE_BACKEND": "hyperpod-eks",
            "MODEL_PATH": "/mnt/fsx/models/example",
            "CONFIG_NAME": "config",
            "EVAL_IMAGE_URI": "example:tag",
            "AWS_REGION": "us-east-2",
            "EVAL_RESULTS_BUCKET": BUCKET,
            "EVAL_BUCKET_OWNER": OWNER,
            "EVAL_CKPT": "",
        }
        with tempfile.TemporaryDirectory() as tmp, patch.dict(
            os.environ, {**env, "EVAL_RESULT_CANDIDATE": tmp + "/result.json"}
        ), patch.object(contract, "client"), patch.object(contract, "publish") as publish:
            publish.side_effect = RuntimeError("delivery failed")
            with self.assertRaises(RuntimeError):
                contract.publish_from_env(success())
            publish.side_effect = None
            contract.publish_from_env(contract.result(req(), error="outer handler"))
            self.assertEqual(publish.call_args.args[-1]["status"], "succeeded")

    def test_409_is_retried_with_same_conditional_write(self):
        s3 = s3_client()
        with Stubber(s3) as stub, patch.object(contract.time, "sleep"):
            stub.add_client_error(
                "put_object", service_error_code="ConditionalRequestConflict", http_status_code=409
            )
            stub.add_response("put_object", {"ETag": '"test"'})
            self.assertEqual(contract.publish(s3, BUCKET, OWNER, req(), success())["status"], "succeeded")


class StageTests(unittest.TestCase):
    def test_each_loaded_config_has_its_own_stage(self):
        shared_params = {"success_stage": 4, "print_log": False}
        configs = [
            NS(scene=NS(num_envs=1), terminations=NS(task_success=NS(params=shared_params))) for _ in range(2)
        ]
        stage_config(configs[0], 1, 8)
        stage_config(configs[1], 3, 16)
        self.assertEqual([c.terminations.task_success.params["success_stage"] for c in configs], [1, 3])
        self.assertEqual(shared_params["success_stage"], 4)
        for bad in (0, 5, "1", True):
            with self.assertRaises(ValueError):
                stage_config(configs[0], bad, 8)

    def test_factory_applies_stage_before_gym_and_closes_failed_app(self):
        app = Mock()
        config = NS(scene=NS(num_envs=1), terminations=NS(task_success=NS(params={"success_stage": 4})))
        seen = []

        def make(task, cfg, render_mode):
            seen.append((task, cfg.terminations.task_success.params["success_stage"], cfg.scene.num_envs))
            return NS(
                unwrapped=NS(
                    termination_manager=NS(
                        get_term_cfg=lambda name: NS(params=cfg.terminations.task_success.params)
                    )
                )
            )

        modules = {
            "isaaclab": Mock(),
            "isaaclab.app": NS(AppLauncher=lambda **kw: NS(app=app)),
            "gymnasium": NS(make=make),
            "simulation": Mock(),
            "simulation.tasks": Mock(),
            "simulation.tasks.assemble_trocar": Mock(),
            "isaaclab_tasks": Mock(),
            "isaaclab_tasks.utils": NS(load_cfg_from_registry=lambda *args: copy.deepcopy(config)),
        }
        cls = stage_environment(object, "task-id")
        env = cls.__new__(cls)
        env.cfg = NS(init_params=NS(success_stage=2, num_envs=8))
        env.isaaclab_env_id = "task-id"
        with patch.dict(sys.modules, modules):
            wrapped, returned_app = env._make_env_function()()
            self.assertIs(returned_app, app)
            self.assertEqual(wrapped.applied_stage(), 2)
            env.cfg.init_params.success_stage = 5
            with self.assertRaises(ValueError):
                env._make_env_function()()
        self.assertEqual(seen, [("task-id", 2, 8)])
        app.close.assert_called_once()

    def test_extension_failure_cannot_leave_an_unstaged_fallback_alias(self):
        import gr00t_eval_ext as extension

        registry = {extension.SOURCE_TASK_IDS[0]: object}
        modules = {
            "rlinf_ext": NS(register=lambda: None),
            "rlinf.envs.isaaclab": NS(REGISTER_ISAACLAB_ENVS=registry),
        }
        with patch.dict(sys.modules, modules), patch.object(extension, "_registered", False):
            with self.assertRaises(KeyError):
                extension.register()
        self.assertFalse(set(extension.STAGE_TASK_IDS) & set(registry))

    def test_child_exit_and_missing_stage_evidence_fail(self):
        import queue
        from gr00t_eval_ext import ProcessQueue, ObservedStageEnv

        responses = Mock()
        responses.get.side_effect = queue.Empty
        process = Mock(exitcode=1)
        process.is_alive.return_value = False
        with self.assertRaisesRegex(RuntimeError, "subprocess exited"):
            ProcessQueue(responses, process).get()
        simulator = NS(termination_manager=NS(get_term_cfg=lambda name: NS(params={"success_stage": 4})))
        with self.assertRaisesRegex(ValueError, "applied stage 4"):
            ObservedStageEnv(simulator, 1)
        cls = stage_environment(object, "task-id")
        with self.assertRaisesRegex(ValueError, "success_stage"):
            cls(NS(init_params=NS(success_stage="wrong")))

    def test_stage_evidence_survives_native_info_discard_and_is_consumed(self):
        import queue
        from gr00t_eval_ext import ProcessQueue

        class NativeShape:
            def step(self):
                _, reward, done, _, info = self.env.step()
                return self._record_metrics(reward, done, {})  # pinned RLinf discards info

            def _record_metrics(self, reward, done, infos):
                return {"episode": {"return": reward, "success_once": done}}

        responses = queue.Queue()
        responses.put(("obs", [1, 1], [True, False], False, {"gr00t_applied_stage": 2}))
        checked = ProcessQueue(responses, Mock())
        cls = stage_environment(NativeShape, "task-id")
        env = cls.__new__(cls)
        env.cfg = NS(init_params=NS(success_stage=2))
        env.env = NS(obs_queue=checked, step=checked.get)
        with patch.dict(sys.modules, {"torch": NS(full_like=lambda values, value: [value] * len(values))}):
            metrics = env.step()["episode"]
            self.assertEqual(metrics["applied_success_stage"], [2.0, 2.0])
            with self.assertRaisesRegex(ValueError, "stage evidence"):
                env._record_metrics([1, 1], [True, False], {})


class ControllerTests(unittest.TestCase):
    def setUp(self):
        for name in ("tool_preflight", "wait_for_capacity", "set_start_gate", "verify_runtime"):
            patcher = patch.object(controller, name)
            patcher.start()
            self.addCleanup(patcher.stop)

    def settings(self, extra=(), **env):
        return controller.settings(
            ["--backend", "eks", "--model-path", "/mnt/fsx/models/example", *extra],
            env={"AWS_REGION": "us-east-2", **env},
        )

    def test_dry_run_never_imports_aws_clients(self):
        with patch.object(controller, "clients", side_effect=AssertionError("AWS forbidden")), patch.dict(
            os.environ, {}, clear=True
        ):
            controller.main(["--backend", "eks", "--model-path", "/mnt/fsx/models/example"])

    def test_topology_stage_and_path_fail_before_deploy(self):
        for extra, env in [
            (["--stages", "1 1"], {}),
            (["--stages", ""], {}),
            (["--n", "65"], {}),
            ([], {"EVAL_ACTOR_GBS": "2047"}),
            ([], {"EKS_ROLLOUT_INSTANCE_TYPE": "g6e.48xlarge"}),
            ([], {"CONFIG_NAME": "unknown"}),
            ([], {"FSX_MOUNT": "/different"}),
        ]:
            with self.subTest(extra=extra, env=env), self.assertRaises(ValueError):
                self.settings(extra, **env)

    def test_hp_errors_are_not_absence(self):
        sm = Mock()
        sm.describe_cluster.side_effect = ClientError({"Error": {"Code": "AccessDenied"}}, "DescribeCluster")
        with self.assertRaises(ClientError):
            controller.hp_state(sm)
        sm.describe_cluster.side_effect = ClientError(
            {"Error": {"Code": "ResourceNotFound"}}, "DescribeCluster"
        )
        self.assertIsNone(controller.hp_state(sm))

    def test_existing_hp_is_refused_before_cleanup_or_deploy(self):
        a = self.settings()
        a.backend = "hyperpod-eks"
        a.account = OWNER
        aws = {"sts": Mock(), "sagemaker": Mock()}
        aws["sts"].get_caller_identity.return_value = {"Account": OWNER}
        aws["sagemaker"].describe_cluster.return_value = {"ClusterStatus": "InService"}
        with patch.object(controller, "clients", return_value=aws), patch.object(
            controller, "cleanup_locked"
        ) as cleanup, patch.object(controller, "command") as command:
            with self.assertRaisesRegex(RuntimeError, "already exists"):
                controller.execute(a)
            cleanup.assert_not_called()
            command.assert_not_called()

    def test_transition_restarts_only_owned_cluster_pods(self):
        a = self.settings()
        a.run_id = "owned"
        a.kubeconfig = "/private/kubeconfig"
        env = [{"name": "EVAL_RUN_ID", "value": "owned"}, {"name": "EVAL_SUCCESS_STAGE", "value": "1"}]
        doc = {
            "metadata": {"resourceVersion": "8"},
            "spec": {"headGroupSpec": {"template": {"spec": {"containers": [{"env": env}]}}}},
        }
        with patch.object(controller, "command", side_effect=[json.dumps(doc), "", ""]) as command:
            controller.transition(a, 2, 100, None)
            calls = command.call_args_list
            self.assertIn("ray.io/cluster=gr00t-rl-training", calls[2].args[1])
            payload = json.loads(calls[1].args[1][-1])
            self.assertEqual(payload[0]["op"], "test")
            self.assertEqual(payload[1]["value"][1]["value"], "2")
        doc["spec"]["headGroupSpec"]["template"]["spec"]["containers"][0]["env"][0]["value"] = "another-run"
        with patch.object(controller, "command", return_value=json.dumps(doc)) as command:
            with self.assertRaisesRegex(RuntimeError, "no longer owned"):
                controller.transition(a, 2, 100, None)
            self.assertEqual(command.call_count, 1)

    def test_resize_polls_update_with_nodegroup_name(self):
        a = self.settings()
        eks = Mock()
        eks.update_nodegroup_config.return_value = {"update": {"id": "update-id"}}
        eks.describe_update.return_value = {"update": {"status": "Successful"}}
        controller.resize(a, {"eks": eks}, "eval-nodegroup", 0, float("inf"))
        eks.describe_update.assert_called_once_with(
            name=a.cluster, nodegroupName="eval-nodegroup", updateId="update-id"
        )

    def test_cleanup_does_not_accept_delete_ack_as_release(self):
        a = self.settings()
        a.backend = "hyperpod-eks"
        a.teardown_timeout = 50
        aws = {"sagemaker": Mock(), "cloudformation": Mock()}
        aws["cloudformation"].describe_stacks.return_value = {"Stacks": [{"StackStatus": "UPDATE_COMPLETE"}]}
        with patch.object(
            controller, "hp_state", side_effect=["InService", "Deleting", None]
        ) as state, patch.object(controller.time, "sleep"):
            controller.cleanup(a, aws)
        aws["sagemaker"].delete_cluster.assert_called_once_with(ClusterName=controller.HP_CLUSTER)
        self.assertEqual(state.call_count, 3)

    def test_cleanup_api_error_does_not_report_absent(self):
        a = self.settings()
        a.backend = "hyperpod-eks"
        aws = {"sagemaker": Mock(), "cloudformation": Mock()}
        aws["cloudformation"].describe_stacks.return_value = {"Stacks": [{"StackStatus": "UPDATE_COMPLETE"}]}
        with patch.object(controller, "hp_state", side_effect=RuntimeError("denied")):
            with self.assertRaisesRegex(RuntimeError, "denied"):
                controller.cleanup(a, aws)

    def test_failed_deploy_still_invokes_cleanup_after_watchdog_is_armed(self):
        a = controller.settings(
            [
                "--backend",
                "hyperpod-eks",
                "--model-path",
                "/mnt/fsx/models/example",
                "--stages",
                "4",
                "--execute",
            ],
            env={
                "AWS_REGION": "us-east-2",
                "CDK_DEFAULT_ACCOUNT": OWNER,
                "S3_DATA_BUCKET": BUCKET,
                "IMAGE_URI": f"{OWNER}.dkr.ecr.us-east-2.amazonaws.com/example:tag",
                "VPC_ID": "vpc-example",
                "FSX_SUBNET_ID": "subnet-example",
                "KUBERNETES_VERSION": "1.31",
                "HYPERPOD_AMI_ID": "ami-example",
            },
        )
        aws = {"sts": Mock(), "sagemaker": Mock(), "s3": Mock(), "ecr": Mock()}
        aws["ecr"].describe_images.return_value = {"imageDetails": [{"imageDigest": "sha256:" + "a" * 64}]}
        aws["sts"].get_caller_identity.return_value = {"Account": OWNER}
        events = []

        def launch(*args, **kwargs):
            events.append("deploy")
            raise RuntimeError("deployment failed")

        with tempfile.TemporaryDirectory() as tmp, patch.object(
            controller, "clients", return_value=aws
        ), patch.object(controller, "hp_state", return_value=None), patch.object(
            contract, "read", return_value=None
        ), patch(
            "builtins.input", return_value="eval-checkpoint"
        ), patch.object(
            controller.tempfile, "mkdtemp", return_value=tmp
        ), patch.object(
            controller, "arm_watchdog", side_effect=lambda *a, **kw: events.append("watchdog")
        ), patch.object(
            controller, "command", side_effect=launch
        ), patch.object(
            controller, "cleanup_locked", side_effect=lambda *a: events.append("cleanup")
        ):
            with self.assertRaisesRegex(RuntimeError, "deployment failed"):
                controller.execute(a)
            state = json.loads((Path(tmp) / "state.json").read_text())
            self.assertLessEqual(state["deadline"] - controller.time.time(), a.max_runtime)
            self.assertEqual(events, ["watchdog", "deploy", "cleanup"])

    def test_kubeconfig_uses_role_from_deployed_output_as_data(self):
        a = self.settings()
        a.account = OWNER
        a.kubeconfig = "/private/config"
        role = f"arn:aws:iam::{OWNER}:role/example-admin"
        cfn = Mock()
        cfn.describe_stacks.return_value = {
            "Stacks": [
                {
                    "Outputs": [
                        {
                            "OutputKey": "KubeconfigCommand",
                            "OutputValue": f"aws eks update-kubeconfig --name example --role-arn {role}",
                        }
                    ]
                }
            ]
        }
        cmd = controller.kubeconfig_command(a, {"cloudformation": cfn})
        self.assertEqual(cmd[cmd.index("--role-arn") + 1], role)
        self.assertEqual(cmd[cmd.index("--name") + 1], a.cluster)

    def test_initial_stage_restarts_pending_pods_after_deploy(self):
        a = controller.settings(
            [
                "--backend",
                "hyperpod-eks",
                "--model-path",
                "/mnt/fsx/models/example",
                "--stages",
                "4",
                "--execute",
            ],
            env={
                "AWS_REGION": "us-east-2",
                "CDK_DEFAULT_ACCOUNT": OWNER,
                "S3_DATA_BUCKET": BUCKET,
                "IMAGE_URI": f"{OWNER}.dkr.ecr.us-east-2.amazonaws.com/repo:tag",
                "VPC_ID": "vpc-example",
                "FSX_SUBNET_ID": "subnet-example",
                "KUBERNETES_VERSION": "1.31",
                "HYPERPOD_AMI_ID": "ami-example",
            },
        )
        aws = {key: Mock() for key in ("sts", "sagemaker", "s3", "ecr", "cloudformation")}
        aws["sts"].get_caller_identity.return_value = {"Account": OWNER}
        aws["ecr"].describe_images.return_value = {"imageDetails": [{"imageDigest": "sha256:" + "c" * 64}]}
        aws["cloudformation"].describe_stacks.return_value = {
            "Stacks": [
                {
                    "Outputs": [
                        {
                            "OutputKey": "KubeconfigCommand",
                            "OutputValue": f"aws eks update-kubeconfig --role-arn arn:aws:iam::{OWNER}:role/admin",
                        }
                    ]
                }
            ]
        }
        events = []
        reads = []

        def read(*args):
            reads.append(args[-1])
            if len(reads) == 1:
                return None
            return contract.result(
                args[-1], metrics={"success_once": 0.5, "num_trajectories": 64, "applied_success_stage": 4}
            )

        def run(a, argv, *args, **kwargs):
            events.append("deploy" if argv[0] == "env" else "configure" if argv[0] == "aws" else "restart")
            if argv[0] == "kubectl":
                self.assertIn("ray.io/cluster=gr00t-rl-training", argv)
            return ""

        with tempfile.TemporaryDirectory() as tmp, patch.object(
            controller, "clients", return_value=aws
        ), patch.object(controller, "hp_state", return_value=None), patch.object(
            contract, "read", side_effect=read
        ), patch(
            "builtins.input", return_value="eval-checkpoint"
        ), patch.object(
            controller.tempfile, "mkdtemp", return_value=tmp
        ), patch.object(
            controller, "arm_watchdog"
        ), patch.object(
            controller, "command", side_effect=run
        ), patch.object(
            controller, "cleanup_locked", side_effect=lambda *args: events.append("cleanup")
        ):
            controller.execute(a)
        self.assertEqual(events, ["deploy", "configure", "restart", "cleanup"])

    def test_ecr_tag_is_pinned_before_deployment(self):
        a = self.settings(IMAGE_URI=f"{OWNER}.dkr.ecr.us-east-2.amazonaws.com/repo:build")
        ecr = Mock()
        ecr.describe_images.return_value = {"imageDetails": [{"imageDigest": "sha256:" + "b" * 64}]}
        image = controller.pin_image(a, ecr)
        self.assertTrue(image.endswith("@sha256:" + "b" * 64))
        ecr.describe_images.assert_called_once_with(
            registryId=OWNER, repositoryName="repo", imageIds=[{"imageTag": "build"}]
        )

    def test_poll_retries_transient_errors_but_not_credentials(self):
        call = Mock(
            side_effect=[
                ClientError(
                    {"Error": {"Code": "SlowDown"}, "ResponseMetadata": {"HTTPStatusCode": 503}},
                    "ListObjectsV2",
                ),
                "ok",
            ]
        )
        with patch.object(controller.time, "sleep"):
            self.assertEqual(controller.retry_transient(call, float("inf")), "ok")
        denied = Mock(
            side_effect=ClientError(
                {"Error": {"Code": "AccessDenied"}, "ResponseMetadata": {"HTTPStatusCode": 403}},
                "ListObjectsV2",
            )
        )
        with self.assertRaises(ClientError):
            controller.retry_transient(denied, float("inf"))
        self.assertEqual(denied.call_count, 1)

    def test_deploy_timeout_kills_child_process_group(self):
        a = self.settings()
        a.execute = True
        a.env = dict(os.environ)
        with self.assertRaises(subprocess.TimeoutExpired):
            controller.command(
                a, [sys.executable, "-c", "import time; time.sleep(20)"], controller.time.monotonic() + 0.05
            )


if __name__ == "__main__":
    unittest.main()
