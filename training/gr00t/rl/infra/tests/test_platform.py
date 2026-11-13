"""Version, isolation and migration checks for the two EKS backends."""

import hashlib
import json
import shutil
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import zipfile
import types
import os
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from test_bootstrap import compute_context, run_app

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import platform_config as config
import eks_preflight
import eval_checkpoint as controller


class PlatformTests(unittest.TestCase):
    def test_isolated_eks_foundation_has_no_requested_nodes_and_keeps_pins(self):
        proc, templates, missing = run_app(
            compute_context(
                "eks",
                mode="eval",
                num_rollout_workers="1",
                provision_nodes=False,
                eks_stack_name="ExampleEKSStack",
                eks_cluster_name="example-eks",
            )
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertFalse(missing)
        resources = templates["ExampleEKSStack"]["Resources"]
        cluster = next(r for r in resources.values() if r["Type"] == "Custom::AWSCDK-EKS-Cluster")
        self.assertEqual(cluster["Properties"]["Config"]["version"], "1.35")
        self.assertEqual(cluster["Properties"]["Config"]["name"], "example-eks")
        groups = [r["Properties"] for r in resources.values() if r["Type"] == "AWS::EKS::Nodegroup"]
        self.assertEqual(len(groups), 2)
        core_ids = {
            key
            for key, r in resources.items()
            if r["Type"] == "AWS::EKS::Addon"
            and r["Properties"]["AddonName"] in ("kube-proxy", "coredns", "vpc-cni")
        }
        for resource in resources.values():
            if resource["Type"] == "AWS::EKS::Nodegroup":
                self.assertTrue(core_ids <= set(resource["DependsOn"]))
        for group in groups:
            self.assertEqual(group["ReleaseVersion"], "1.35.7-20260903")
            self.assertEqual(group["AmiType"], "AL2023_x86_64_NVIDIA")
            self.assertEqual(group["ScalingConfig"]["DesiredSize"], 0)
            self.assertEqual(group["ScalingConfig"]["MinSize"], 0)
        fsx = next(r for r in resources.values() if r["Type"] == "AWS::FSx::FileSystem")
        self.assertTrue({"FsxSelfIngress988", "FsxSelfIngress1018"} <= set(fsx["DependsOn"]))
        addons = {
            r["Properties"]["AddonName"]: r["Properties"]["AddonVersion"]
            for r in resources.values()
            if r["Type"] == "AWS::EKS::Addon"
        }
        self.assertEqual(addons, config.VERSIONS["addons"]["1.35"])
        charts = [r["Properties"] for r in resources.values() if "HelmChart" in r["Type"]]
        operator = next(c for c in charts if c.get("Release") == "kuberay-operator")
        self.assertTrue(operator["SkipCrds"])
        # The chart is installed from a vendored, checksum-verified asset, so the
        # version pin is the asset's recorded provenance, not a repository lookup.
        self.assertNotIn("Repository", operator)
        self.assertIn("ChartAssetURL", operator)
        assets = Path(__file__).resolve().parents[1] / "assets"
        provenance = json.loads((assets / f"kuberay-operator-{config.KUBERAY_VERSION}.json").read_text())
        self.assertEqual(provenance["version"], config.KUBERAY_VERSION)
        archive = assets / f"kuberay-operator-{config.KUBERAY_VERSION}.zip"
        self.assertEqual(hashlib.sha256(archive.read_bytes()).hexdigest(), provenance["archive_sha256"])
        self.assertTrue(any(c.get("Release") == "kuberay-crds" for c in charts))
        rendered = json.dumps(templates["ExampleEKSStack"])
        self.assertNotIn("/aws/containerinsights/gr00t-rl-eks/", rendered)

    def test_standard_eks_requires_matching_node_release(self):
        for value in (None, "1.31.14-20260903", "latest"):
            with self.subTest(value=value):
                context = compute_context("eks", node_ami_release=value)
                proc, templates, _ = run_app(context)
                self.assertNotEqual(proc.returncode, 0)
                self.assertIn("node_ami_release", proc.stderr)
                self.assertFalse(templates)

    def test_operator_override_cannot_drift_from_packaged_crds(self):
        with self.assertRaisesRegex(ValueError, "matching packaged CRDs"):
            config.kuberay_version("1.1.0")
        with self.assertRaisesRegex(ValueError, "disagree"):
            config.operator_version({"KUBERAY_VERSION": "1.2.2", "EKS_KUBERAY_VERSION": "1.1.0"})

    def test_crd_archive_preserves_upstream_definitions_and_renders(self):
        root = config.INFRA / "assets"
        archive = root / f"kuberay-crds-{config.KUBERAY_VERSION}.zip"
        record = json.loads(archive.with_suffix(".json").read_text())
        self.assertEqual(hashlib.sha256(archive.read_bytes()).hexdigest(), record["archive_sha256"])
        with zipfile.ZipFile(archive) as package:
            self.assertIn("Chart.yaml", package.namelist())
            self.assertFalse(any(name.startswith("crds/") for name in package.namelist()))
            for item in record["sources"]:
                data = package.read("definitions/" + item["file"])
                self.assertEqual(hashlib.sha256(data).hexdigest(), item["sha256"])
        # Exercise the installed CDK consumer. Helm accepts tgz directly, but
        # CDK chartAsset requires a ZIP directory and rejected tgz in AWS.
        import aws_cdk

        package = next((Path(aws_cdk.__file__).parent / "_jsii").glob("*.tgz"))
        with tarfile.open(package) as wheel:
            source = wheel.extractfile(
                "package/custom-resource-handlers/dist/aws-eks/kubectl-handler/helm/__init__.py"
            ).read()
        provider = types.ModuleType("installed_cdk_helm")
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"TEST_OUTDIR": directory}):
            exec(compile(source, "installed_cdk_helm.py", "exec"), provider.__dict__)

            def download(args):
                self.assertEqual(args[:3], ["aws", "s3", "cp"])
                shutil.copyfile(archive, args[-1])

            with patch.object(provider.subprocess, "check_call", side_effect=download):
                extracted = provider.get_chart_asset_from_url("s3://example/chart.zip")
            self.assertTrue((Path(extracted) / "Chart.yaml").is_file())
            if shutil.which("helm"):
                proc = subprocess.run(
                    ["helm", "template", "kuberay-crds", extracted, "--namespace", "kuberay-system"],
                    text=True,
                    capture_output=True,
                    timeout=30,
                )
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertEqual(proc.stdout.count("kind: CustomResourceDefinition"), 3)

    def test_legacy_crds_are_not_silently_adopted(self):
        document = {"items": [{"metadata": {"name": "rayclusters.ray.io"}}]}
        with patch.object(
            eks_preflight.subprocess, "run", return_value=NS(returncode=0, stdout=json.dumps(document))
        ):
            with self.assertRaisesRegex(RuntimeError, "explicit migration"):
                eks_preflight.crd_ownership("/unused", {})

    def test_existing_cluster_cannot_jump_minors_before_any_update(self):
        a = NS(cluster="example", stack="ExampleStack", kubernetes_version="1.35")
        aws = {"eks": Mock(), "cloudformation": Mock()}
        aws["eks"].describe_cluster.return_value = {"cluster": {"status": "ACTIVE", "version": "1.31"}}
        aws["cloudformation"].describe_stacks.return_value = {
            "Stacks": [
                {
                    "StackStatus": "UPDATE_COMPLETE",
                    "Outputs": [{"OutputKey": "ClusterName", "OutputValue": "example"}],
                }
            ]
        }
        for upgrade in (False, True):
            with self.assertRaisesRegex(RuntimeError, "exactly one minor step"):
                eks_preflight.existing(a, aws, allow_upgrade=upgrade)
        aws["eks"].update_cluster_version.assert_not_called()

    def test_custom_names_and_pins_reach_evaluation_deploy(self):
        a = controller.settings(
            ["--backend", "eks", "--model-path", "/mnt/fsx/models/test"],
            env={
                "EKS_STACK_NAME": "ExampleStack",
                "EKS_CLUSTER_NAME": "example",
                "KUBERNETES_VERSION": "1.35",
                "EKS_NODE_AMI_RELEASE": "1.35.7-20260903",
            },
        )
        args = controller.deploy_command(a)
        for expected in (
            "eks_stack_name=ExampleStack",
            "eks_cluster_name=example",
            "node_ami_release=1.35.7-20260903",
            "kubernetes_version=1.35",
            "provision_nodes=false",
            "kuberay_version=1.2.2",
        ):
            self.assertIn(expected, args)

    def test_nodegroup_discovery_uses_roles_not_generated_name_fragments(self):
        eks = Mock()
        eks.get_paginator.return_value.paginate.return_value = [
            {"nodegroups": ["arbitrary-head", "arbitrary-rollout"]}
        ]
        eks.describe_nodegroup.side_effect = lambda **kw: {
            "nodegroup": {
                "labels": {
                    "node-role": "eval-learner" if kw["nodegroupName"] == "arbitrary-head" else "rollout"
                }
            }
        }
        a = NS(cluster="example", workers=1, env={})
        self.assertEqual(
            controller.nodegroups(a, {"eks": eks}), [("arbitrary-head", 1), ("arbitrary-rollout", 1)]
        )


if __name__ == "__main__":
    unittest.main()


class DeployInputTests(unittest.TestCase):
    def test_training_shape_rejects_wrong_gpu_width_before_deployment(self):
        ec2 = Mock()
        instance = {
            "InstanceType": "g6.24xlarge",
            "GpuInfo": {"Gpus": [{"Count": 4}]},
            "VCpuInfo": {"DefaultVCpus": 96},
            "MemoryInfo": {"SizeInMiB": 384 * 1024},
        }
        ec2.describe_instance_types.return_value = {"InstanceTypes": [instance]}
        context = {"mode": "train", "learner_instance_type": "g6.24xlarge"}
        with self.assertRaisesRegex(RuntimeError, "has 4 GPUs.*requires 8"):
            eks_preflight.training_shape(context, ec2)
        context["resource_profile"] = "small-node"
        self.assertEqual(eks_preflight.training_shape(context, ec2), instance)
        instance["InstanceType"] = "g6e.12xlarge"
        self.assertEqual(
            eks_preflight.training_shape(
                {"mode": "train", "resource_profile": "small-node", "learner_instance_type": ""}, ec2
            ),
            instance,
        )
        ec2.describe_instance_types.assert_called_with(InstanceTypes=["g6e.12xlarge"])
        instance["InstanceType"] = "g6.24xlarge"
        instance["MemoryInfo"]["SizeInMiB"] = 128 * 1024
        with self.assertRaisesRegex(RuntimeError, "CPU/memory"):
            eks_preflight.training_shape(context, ec2)
        instance.update(
            InstanceType="p5.48xlarge",
            GpuInfo={"Gpus": [{"Count": 8}]},
            MemoryInfo={"SizeInMiB": 2048 * 1024},
        )
        self.assertEqual(
            eks_preflight.training_shape({"mode": "train", "learner_instance_type": "p5.48xlarge"}, ec2),
            instance,
        )
        ec2.reset_mock()
        self.assertIsNone(eks_preflight.training_shape({"mode": "eval"}, ec2))
        ec2.describe_instance_types.assert_not_called()

    def test_foundation_passthrough_preserves_pins_and_defaults_idle(self):
        import deploy_eks

        env = dict(
            AWS_REGION="us-east-2",
            CDK_DEFAULT_ACCOUNT="123456789012",
            VPC_ID="vpc-example",
            S3_DATA_BUCKET="example",
            IMAGE_URI="image",
            FSX_SUBNET_ID="subnet-example",
            EKS_NODE_AMI_RELEASE="1.35.7-20260903",
        )
        a = deploy_eks.settings(
            [
                "--stack-name",
                "ExampleStack",
                "--context",
                "eks_cluster_name=example",
                "--context",
                "mode=eval",
                "--context",
                "num_rollout_workers=1",
            ],
            env,
        )
        self.assertEqual(a.context["provision_nodes"], "false")
        self.assertEqual(a.context["mode"], "eval")
        self.assertEqual(a.stack, "ExampleStack")
        self.assertEqual(a.cluster, "example")
        for args in (
            ["--context", "image_uri=a", "--context", "image_uri=b"],
            ["--context", "compute_backend=batch-mnp"],
            ["--context", "eval_actor_mbs=1"],
        ):
            with self.subTest(args=args), self.assertRaisesRegex(ValueError, "Unsupported or repeated"):
                deploy_eks.settings(args, env)

    def test_absent_crds_do_not_fail_empty_kubectl_output(self):
        with patch.object(eks_preflight.subprocess, "run", return_value=NS(returncode=0, stdout="\n")):
            eks_preflight.crd_ownership("/unused", {})

    def test_exec_probes_use_outer_deadline_instead_of_short_rest_timeout(self):
        a = NS(kubeconfig="/unused")
        self.assertIn("--request-timeout=0", controller.kube(a, "exec", "pod", "--", "true"))
        self.assertIn("--request-timeout=20s", controller.kube(a, "get", "nodes"))
