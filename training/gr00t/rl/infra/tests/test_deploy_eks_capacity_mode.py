"""Documented wrapper capacity-mode checks; execution tests use fake clients."""
from contextlib import ExitStack
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

INFRA = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(INFRA))
import deploy_eks
from test_on_demand_runtime import ACCOUNT, IMAGE, REGION, SUBNET, VPC, manifests, run_app


def environment():
    return {
        "AWS_REGION": REGION, "CDK_DEFAULT_ACCOUNT": ACCOUNT,
        "VPC_ID": VPC, "S3_DATA_BUCKET": "example-training-data", "IMAGE_URI": IMAGE,
        "FSX_SUBNET_ID": SUBNET, "EKS_NODE_AMI_RELEASE": "1.35.7-20260903",
        "LEARNER_LIFECYCLE": "on-demand", "CONTROL_NODE_AMI_RELEASE": "1.35.7-20260903",
        "RESOURCE_PROFILE": "small-node", "LEARNER_INSTANCE_TYPE": "g6.24xlarge",
        "NUM_ROLLOUT_WORKERS": "2", "ENVS_PER_WORKER": "4", "MAX_EPOCHS": "2",
    }


class CapacityModeWrapper(unittest.TestCase):
    def test_inference_and_explicit_context_use_canonical_mode(self):
        for changes, expected in (
            ({}, "on-demand"),
            ({"LEARNER_CAPACITY_MODE": "on-demand"}, "on-demand"),
            ({"CAPACITY_RESERVATION_ID": "cr-" + "4" * 17}, "capacity-block"),
            ({"LEARNER_CAPACITY_MODE": "capacity-block", "CAPACITY_RESERVATION_ID": "cr-" + "4" * 17},
             "capacity-block"),
        ):
            with self.subTest(changes=changes):
                value = deploy_eks.settings([], {**environment(), **changes})
                self.assertEqual(value.context["learner_capacity_mode"], expected)
                self.assertEqual(value.env["LEARNER_CAPACITY_MODE"], expected)
                self.assertEqual(value.context["compute_backend"], "eks")
                self.assertEqual(value.context["provision_nodes"], "false")
        value = deploy_eks.settings(["--context", "learner_capacity_mode=on-demand"], environment())
        self.assertEqual(value.context["learner_capacity_mode"], "on-demand")

    def test_invalid_mode_and_reservation_conflicts_fail_before_clients(self):
        cases = [
            ["--context", "learner_capacity_mode=spot"],
            ["--context", "learner_capacity_mode="],
            ["--context", "learner_capacity_mode=capacity-block"],
            ["--context", "learner_capacity_mode=on-demand", "--context",
             "capacity_reservation_id=cr-" + "4" * 17],
            ["--context", "learner_capacity_mode=on-demand", "--context", "learner_capacity_mode=capacity-block"],
            ["--context", "mode=eval"],
            ["--context", "compute_backend=hyperpod-eks"],
            ["--provision-nodes"],
        ]
        with patch.object(deploy_eks.boto3, "client", side_effect=AssertionError("No AWS clients allowed")):
            for arguments in cases:
                with self.subTest(arguments=arguments), self.assertRaises(ValueError):
                    deploy_eks.settings(arguments, environment())
            missing = environment()
            missing.pop("CONTROL_NODE_AMI_RELEASE")
            with self.assertRaises(ValueError):
                deploy_eks.settings([], missing)

    def test_documented_shell_wrapper_previews_unreserved_g_learner(self):
        env = {key: value for key, value in os.environ.items()
               if not key.startswith(("AWS_", "CDK_", "EKS_")) and key not in deploy_eks.ENV_CONTEXT}
        with tempfile.TemporaryDirectory() as tools:
            # The preview checks the CLI on PATH; a stub keeps this test local.
            cli = Path(tools) / "cdk"
            cli.write_text("#!/bin/sh\necho '9999.0.0 (build fixture)'\n")
            cli.chmod(0o755)
            env.update(environment(), AWS_EC2_METADATA_DISABLED="true",
                       AWS_CONFIG_FILE="/dev/null", AWS_SHARED_CREDENTIALS_FILE="/dev/null",
                       PATH=os.pathsep.join((tools, str(Path(sys.executable).parent), os.environ.get("PATH", ""))),
                       PYTHONDONTWRITEBYTECODE="1")
            result = subprocess.run(["bash", str(INFRA / "deploy-eks.sh")],
                                    env=env, capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("CDK compatibility: CLI 9999.0.0", result.stdout)
        self.assertIn("DRY-RUN", result.stdout)
        self.assertIn("learner_capacity_mode=on-demand", result.stdout)
        self.assertIn("learner_instance_type=g6.24xlarge", result.stdout)
        self.assertIn("provision_nodes=false", result.stdout)
        self.assertNotIn("capacity_reservation_id=", result.stdout)

    def test_actual_wrapper_context_synthesizes_the_small_node_deployment(self):
        settings = deploy_eks.settings([], environment())
        process, templates, missing = run_app(settings.context)
        self.assertEqual(process.returncode, 0, process.stderr)
        self.assertFalse(missing)
        import json
        cm = next(m for m in manifests(templates[settings.stack]["Resources"])
                  if m["kind"] == "ConfigMap" and m["metadata"]["name"] == "gr00t-on-demand-runtime")
        deployment = json.loads(cm["data"]["deployment.json"])
        self.assertEqual(deployment["backend"], "eks")
        self.assertEqual(deployment["learner_capacity_mode"], "on-demand")
        self.assertEqual(deployment["learner_gpus"], 4)
        self.assertEqual(deployment["learner_instance_type"], "g6.24xlarge")
        self.assertEqual(deployment["rollout_workers"], 2)

    def test_execute_path_checks_hardware_then_dispatches_unreserved_context(self):
        instance = {"InstanceType": "g6.24xlarge", "GpuInfo": {"Gpus": [{"Count": 4}]},
                    "VCpuInfo": {"DefaultVCpus": 96}, "MemoryInfo": {"SizeInMiB": 384 * 1024}}
        aws = {service: Mock() for service in ("sts", "eks", "ec2", "fsx", "autoscaling", "cloudformation", "ecr")}
        aws["sts"].get_caller_identity.return_value = {"Account": ACCOUNT}
        aws["ec2"].describe_instance_types.return_value = {"InstanceTypes": [instance]}
        with ExitStack() as stack:
            stack.enter_context(patch.dict(os.environ, environment(), clear=True))
            stack.enter_context(patch.object(deploy_eks.boto3, "client", side_effect=lambda service, **kw: aws[service]))
            stack.enter_context(patch.object(deploy_eks.runbook_preflight, "check_cdk"))
            stack.enter_context(patch("eval_checkpoint.pin_image", return_value=IMAGE))
            stack.enter_context(patch.object(deploy_eks.eks_preflight, "image_and_addons",
                                             return_value={"ImageId": "ami-fixture", "Name": "fixture"}))
            stack.enter_context(patch.object(deploy_eks.eks_preflight, "existing", return_value=None))
            execute = stack.enter_context(patch.object(deploy_eks.subprocess, "run"))
            stack.enter_context(patch("sys.stdout", new_callable=io.StringIO))
            deploy_eks.main(["--execute"])
            aws["ec2"].describe_instance_types.assert_called_once_with(InstanceTypes=["g6.24xlarge"])
            command = execute.call_args.args[0]
            self.assertIn("learner_capacity_mode=on-demand", command)
            self.assertIn("provision_nodes=false", command)
            self.assertFalse(any("capacity_reservation_id=" in arg for arg in command))
            execute.reset_mock()
            instance["GpuInfo"]["Gpus"][0]["Count"] = 8
            with self.assertRaisesRegex(RuntimeError, "has 8 GPUs.*requires 4"):
                deploy_eks.main(["--execute"])
            execute.assert_not_called()

    def test_incompatible_cdk_cli_aborts_preview_and_execute_before_clients(self):
        for arguments in ([], ["--execute"]):
            with self.subTest(arguments=arguments), ExitStack() as stack:
                stack.enter_context(patch.dict(os.environ, environment(), clear=True))
                client = stack.enter_context(patch.object(deploy_eks.boto3, "client"))
                execute = stack.enter_context(patch.object(deploy_eks.subprocess, "run"))
                stack.enter_context(patch.object(deploy_eks.runbook_preflight, "check_cdk",
                                                 side_effect=RuntimeError("CDK CLI 2.1.0 is too old")))
                output = stack.enter_context(patch("sys.stdout", new_callable=io.StringIO))
                with self.assertRaisesRegex(RuntimeError, "too old"):
                    deploy_eks.main(arguments)
                client.assert_not_called()
                execute.assert_not_called()
                self.assertNotIn("cdk deploy", output.getvalue())


if __name__ == "__main__":
    unittest.main()
