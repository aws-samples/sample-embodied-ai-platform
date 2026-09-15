"""HyperPod training profile, quota and readiness contracts."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from test_bootstrap import compute_context, run_app
from test_eval_cdk import documents
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import hyperpod_training_preflight as preflight
import hyperpod_readiness


class HyperPodTrainingTests(unittest.TestCase):
    def test_named_small_profiles_reach_service_pod_and_trainer(self):
        for instance, micro in (("ml.g6e.12xlarge", "8"), ("ml.g6.24xlarge", "4")):
            with self.subTest(instance=instance):
                proc, templates, missing = run_app(compute_context(
                    "hyperpod-eks", resource_profile="small-node",
                    learner_instance_type=instance, train_run_id="node-recovery", max_epochs="2"))
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertFalse(missing)
                resources = templates["GR00TRLHyperPodEKSStack"]["Resources"]
                cluster = next(r["Properties"] for r in resources.values() if r["Type"] == "AWS::SageMaker::Cluster")
                self.assertEqual(cluster["InstanceGroups"][0]["InstanceType"], instance)
                self.assertEqual([g["InstanceCount"] for g in cluster["InstanceGroups"]], [1, 2])
                _, _, ray = next(row for row in documents(resources) if row[2]["kind"] == "RayCluster")
                head = ray["spec"]["headGroupSpec"]
                pod = head["template"]["spec"]
                container = pod["containers"][0]
                env = {e["name"]: e.get("value") for e in container["env"]}
                self.assertEqual(head["rayStartParams"]["num-gpus"], "4")
                self.assertEqual(container["resources"]["requests"],
                                 {"cpu": "40", "memory": "280Gi", "nvidia.com/gpu": "4"})
                self.assertEqual(next(v["emptyDir"]["sizeLimit"] for v in pod["volumes"] if v["name"] == "dshm"), "64Gi")
                for key, value in {"TRAIN_RUN_ID": "node-recovery", "TRAIN_HOLD_AFTER_EXIT": "true",
                                   "MAX_EPOCHS": "2", "SAVE_INTERVAL": "1", "LEARNER_GPUS": "4",
                                   "MICRO_BATCH_SIZE": micro, "ENVS_PER_WORKER": "2",
                                   "COMPUTE_BACKEND": "hyperpod-eks"}.items():
                    self.assertEqual(env[key], value)

    def test_invalid_profile_inputs_fail_before_synthesis(self):
        for overrides in (
            {"resource_profile": "small-node", "mode": "eval"},
            {"resource_profile": "small-node", "learner_instance_type": "ml.g6.8xlarge"},
            {"resource_profile": "small-node", "num_rollout_workers": "3"},
            {"resource_profile": "small-node", "training_plan_arn": "example-plan"},
            {"train_run_id": "../wrong"}, {"max_epochs": "0"},
        ):
            with self.subTest(overrides=overrides):
                proc, templates, _ = run_app(compute_context("hyperpod-eks", **overrides))
                self.assertNotEqual(proc.returncode, 0)
                self.assertFalse(templates)

    def test_quota_gate_uses_l4_quota_not_available_p5_quota(self):
        args = SimpleNamespace(mode="train", profile="small-node", learner="ml.g6.24xlarge",
                               workers=2, training_plan="", run_id="run", max_epochs=2)
        ec2, quotas = Mock(), Mock()
        hardware = {
            "g6.24xlarge": {"InstanceType": "g6.24xlarge", "GpuInfo": {"Gpus": [{"Count": 4}]},
                           "VCpuInfo": {"DefaultVCpus": 96}, "MemoryInfo": {"SizeInMiB": 384 * 1024}},
            "g6e.8xlarge": {"InstanceType": "g6e.8xlarge", "GpuInfo": {"Gpus": [{"Count": 1}]},
                           "VCpuInfo": {"DefaultVCpus": 32}, "MemoryInfo": {"SizeInMiB": 256 * 1024}},
        }
        ec2.describe_instance_types.side_effect = lambda InstanceTypes: {"InstanceTypes": [hardware[InstanceTypes[0]]]}
        values = {"l4": 0, "l40": 8, "p5": 1}
        quotas.get_paginator.return_value.paginate.return_value = [{"Quotas": [
            {"QuotaName": "ml.g6.24xlarge for cluster usage", "QuotaCode": "l4"},
            {"QuotaName": "ml.g6e.8xlarge for cluster usage", "QuotaCode": "l40"},
            {"QuotaName": "ml.p5.48xlarge for cluster usage", "QuotaCode": "p5"},
        ]}]
        quotas.get_service_quota.side_effect = lambda ServiceCode, QuotaCode: {"Quota": {"Value": values[QuotaCode]}}
        with self.assertRaisesRegex(RuntimeError, "ml.g6.24xlarge.*quota 0"):
            preflight.check(args, ec2, quotas)
        values["l4"] = 1
        self.assertEqual(preflight.check(args, ec2, quotas), {"ml.g6e.8xlarge": 2, "ml.g6.24xlarge": 1})
        self.assertNotIn("p5", [c.kwargs["QuotaCode"] for c in quotas.get_service_quota.call_args_list])
        args.mode, args.profile, args.learner, args.max_epochs, args.run_id = "eval", "full", "ml.p5.48xlarge", None, ""
        quotas.get_service_quota.reset_mock()
        self.assertEqual(preflight.check(args, ec2, quotas), {"ml.g6e.8xlarge": 3})
        self.assertEqual(quotas.get_service_quota.call_count, 1)

    def test_readiness_cli_passes_four_gpu_requirement(self):
        with patch.object(sys, "argv", ["readiness", "--region", "us-east-2", "--mode", "train",
                                       "--workers", "2", "--head-gpus", "4"]), \
             patch.object(hyperpod_readiness, "Monitor") as monitor:
            monitor.return_value.snapshot.return_value = {"ready": True}
            self.assertEqual(hyperpod_readiness.main(), 0)
            self.assertEqual(monitor.call_args.kwargs["head_gpus"], 4)
