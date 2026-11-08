"""Offline synthesis checks for the EKS chart assets."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

from aws_cdk import App, Environment, aws_ec2 as ec2

INFRA = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(INFRA))
import eks_platform
from eks_kuberay_stack import EKSKubeRayStack
from hyperpod_eks_stack import HyperPodEKSStack


def imported_vpc(scope, name, **_):
    """Supply the lookup boundary locally; synthesis performs no AWS calls."""
    return ec2.Vpc.from_vpc_attributes(
        scope, name, vpc_id="vpc-" + "1" * 17,
        availability_zones=["us-east-2a", "us-east-2b"],
        private_subnet_ids=["subnet-" + "1" * 17, "subnet-" + "2" * 17],
        private_subnet_route_table_ids=["rtb-" + "1" * 17, "rtb-" + "2" * 17],
    )


class HelmAssetsTest(unittest.TestCase):
    def test_both_backends_stage_all_declared_charts(self):
        with tempfile.TemporaryDirectory() as directory:
            app = App(outdir=directory)
            args = dict(
                vpc_id="vpc-" + "1" * 17, s3_data_bucket="example-training-data",
                image_uri="example.invalid/rl:test", kubernetes_version="1.35",
                fsx_subnet_id="subnet-" + "1" * 17,
                env=Environment(account="1" * 12, region="us-east-2"),
            )
            with mock.patch.object(ec2.Vpc, "from_lookup", side_effect=imported_vpc):
                EKSKubeRayStack(
                    app, "Standard", **args, node_ami_release="1.35.0-20260101",
                    provision_nodes=False,
                )
                HyperPodEKSStack(
                    app, "HyperPod", **args, hyperpod_ami_id="ami-" + "1" * 17,
                    create_hyperpod_cluster=False,
                )
            app.synth()
            for stack, expected in (
                ("Standard", {"kuberay-crds", "kuberay-operator", "nvidia-device-plugin"}),
                ("HyperPod", {"kuberay-crds", "kuberay-operator"}),
            ):
                with self.subTest(stack=stack):
                    resources = json.loads(
                        (Path(directory) / f"{stack}.template.json").read_text()
                    )["Resources"]
                    charts = {
                        item["Properties"]["Release"]: (key, item)
                        for key, item in resources.items()
                        if item["Type"] == "Custom::AWSCDK-EKS-HelmChart"
                    }
                    self.assertEqual(set(charts), expected)
                    for _, chart in charts.values():
                        properties = chart["Properties"]
                        self.assertIn("ChartAssetURL", properties)
                        self.assertTrue({"Chart", "Repository", "Version"}.isdisjoint(properties))
                    crd_id = charts["kuberay-crds"][0]
                    operator = charts["kuberay-operator"][1]
                    self.assertIn(crd_id, operator["DependsOn"])
                    self.assertTrue(operator["Properties"]["SkipCrds"])
                    if stack == "Standard":
                        self.assertEqual(
                            json.loads(charts["nvidia-device-plugin"][1]["Properties"]["Values"]),
                            {"gfd": {"enabled": True}, "mofedEnabled": False},
                        )

    def test_modified_archive_is_rejected_before_asset_creation(self):
        source = INFRA / "assets" / "kuberay-operator-1.2.2.zip"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            assets = root / "assets"
            assets.mkdir()
            (assets / source.name).write_bytes(source.read_bytes() + b"changed")
            (assets / source.with_suffix(".json").name).write_text(json.dumps({
                "name": "kuberay-operator", "version": "1.2.2",
                "archive_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            }))
            with mock.patch.object(eks_platform, "__file__", str(root / "eks_platform.py")):
                with self.assertRaisesRegex(ValueError, "checksum"):
                    eks_platform.packaged_chart(None, "Unused", "kuberay-operator", "1.2.2")


if __name__ == "__main__":
    unittest.main()
