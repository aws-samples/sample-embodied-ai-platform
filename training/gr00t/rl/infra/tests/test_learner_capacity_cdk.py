"""Offline EKS learner capacity-mode synthesis; no lookup or deployment APIs."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import unittest

from test_on_demand_runtime import compute_context, manifests, run_app


def context(**changes):
    return compute_context(
        backend="eks", learner_lifecycle="on-demand",
        control_node_ami_release="1.35.7-20260903",
        learner_instance_type="g6.24xlarge", resource_profile="small-node",
        num_rollout_workers="2", envs_per_worker="4", **changes)


def regional(values, role):
    return {**values, "cross_region_role": role, "cross_region_peer_bucket": "example-peer-data",
            "cross_region_peer_prefix": "ppo/artifacts"}


def synth(values, infra=None):
    process, templates, missing = run_app(values, **({"infra": infra} if infra else {}))
    if process.returncode or missing:
        raise AssertionError(process.stderr + repr(missing))
    return templates["GR00TRLEKSStack"]


def envelope(template):
    cm = next(m for m in manifests(template["Resources"])
              if m["kind"] == "ConfigMap" and m["metadata"]["name"] == "gr00t-on-demand-runtime")
    return json.loads(cm["data"]["deployment.json"])


class LearnerCapacityTemplates(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ordinary = context()
        cls.contexts = {
            "g4": ordinary,
            "g4_regional": regional({**ordinary, "learner_capacity_mode": "on-demand"}, "learner"),
            "g8": {**ordinary, "resource_profile": "full", "learner_instance_type": "g6e.48xlarge",
                   "learner_capacity_mode": "on-demand"},
            "p8_ordinary": regional({**ordinary, "resource_profile": "full",
                                     "learner_instance_type": "p5en.48xlarge"}, "learner"),
            "g4_block": {**ordinary, "learner_capacity_mode": "capacity-block",
                         "capacity_reservation_id": "cr-" + "4" * 17},
            "p8_block": {**ordinary, "resource_profile": "full", "learner_instance_type": "p5en.48xlarge",
                         "capacity_reservation_id": "cr-" + "4" * 17},
            "rollout_block_metadata": regional({**ordinary, "learner_capacity_mode": "capacity-block"}, "rollout"),
        }
        with ThreadPoolExecutor(max_workers=2) as pool:
            cls.templates = dict(zip(cls.contexts, pool.map(synth, cls.contexts.values())))

    def test_every_new_config_has_canonical_backend_and_capacity_mode(self):
        for name, template in self.templates.items():
            with self.subTest(name=name):
                expected = "capacity-block" if "block" in name else "on-demand"
                cfg = envelope(template)
                self.assertEqual(cfg["backend"], "eks")
                self.assertEqual(cfg["learner_capacity_mode"], expected)
                self.assertEqual(cfg["learner_gpus"], 8 if name.startswith(("g8", "p8")) else 4)

    def test_unreserved_four_and_eight_gpu_learners_have_no_block_launch_terms(self):
        for name in ("g4", "g4_regional", "g8", "p8_ordinary"):
            with self.subTest(name=name):
                resources = self.templates[name]["Resources"]
                learner = next(r["Properties"] for r in resources.values()
                               if r["Type"] == "AWS::EKS::Nodegroup"
                               and r["Properties"]["Labels"]["node-role"] == "learner")
                self.assertEqual(learner.get("CapacityType", "ON_DEMAND"), "ON_DEMAND")
                self.assertEqual(learner["InstanceTypes"], [self.contexts[name]["learner_instance_type"]])
                self.assertNotIn("LaunchTemplate", learner)
                launch = [r["Properties"]["LaunchTemplateData"] for r in resources.values()
                          if r["Type"] == "AWS::EC2::LaunchTemplate"]
                self.assertFalse(any("CapacityReservationSpecification" in r or "InstanceMarketOptions" in r
                                     for r in launch))

    def test_reservation_mode_is_independent_of_family_and_gpu_profile(self):
        for name in ("g4_block", "p8_block"):
            with self.subTest(name=name):
                resources = self.templates[name]["Resources"]
                learner = next(r["Properties"] for r in resources.values()
                               if r["Type"] == "AWS::EKS::Nodegroup"
                               and r["Properties"]["Labels"]["node-role"] == "learner")
                self.assertEqual(learner["CapacityType"], "CAPACITY_BLOCK")
                launch = next(r["Properties"]["LaunchTemplateData"] for r in resources.values()
                              if r["Type"] == "AWS::EC2::LaunchTemplate"
                              and "CapacityReservationSpecification" in r["Properties"]["LaunchTemplateData"])
                self.assertEqual(launch["InstanceType"], self.contexts[name]["learner_instance_type"])
                self.assertEqual(launch["InstanceMarketOptions"]["MarketType"], "capacity-block")
                self.assertEqual(launch["CapacityReservationSpecification"]["CapacityReservationTarget"]
                                 ["CapacityReservationId"], self.contexts[name]["capacity_reservation_id"])

    def test_cpu_control_and_all_initial_gpu_targets_are_unchanged(self):
        for name, template in self.templates.items():
            with self.subTest(name=name):
                groups = [r["Properties"] for r in template["Resources"].values()
                          if r["Type"] == "AWS::EKS::Nodegroup"]
                cpu = next(g for g in groups if g["Labels"]["node-role"] == "on-demand-control")
                self.assertEqual(cpu["ScalingConfig"], {"MinSize": 1, "MaxSize": 1, "DesiredSize": 1})
                self.assertEqual(cpu["InstanceTypes"], ["m7i.2xlarge"])
                self.assertEqual(cpu["AmiType"], "AL2023_x86_64_STANDARD")
                for group in groups:
                    if group is not cpu:
                        self.assertEqual(group["ScalingConfig"]["DesiredSize"], 0)
                        self.assertEqual(group["ScalingConfig"]["MinSize"], 0)
                ray = next(m for m in manifests(template["Resources"]) if m["kind"] == "RayCluster")
                head = ray["spec"]["headGroupSpec"]
                self.assertEqual(head["rayStartParams"]["num-gpus"], "0")
                self.assertEqual(head["template"]["spec"]["nodeSelector"], {"node-role": "on-demand-control"})
                workers = ray["spec"]["workerGroupSpecs"]
                if name == "rollout_block_metadata":
                    self.assertEqual([w["groupName"] for w in workers], ["rollout-workers"])
                else:
                    learner = next(w for w in workers if w["groupName"] == "learner-workers")
                    self.assertEqual(int(learner["rayStartParams"]["num-gpus"]), envelope(template)["learner_gpus"])

    def test_rollout_only_can_describe_peer_mode_without_local_learner_or_cr(self):
        template = self.templates["rollout_block_metadata"]
        cfg = envelope(template)
        self.assertEqual(set(cfg["nodegroups"]), {"rollout"})
        self.assertNotIn("capacity_reservation_id", cfg)
        self.assertNotIn("learner_instance_type", cfg)
        groups = [r["Properties"]["Labels"]["node-role"] for r in template["Resources"].values()
                  if r["Type"] == "AWS::EKS::Nodegroup"]
        self.assertEqual(set(groups), {"rollout", "on-demand-control"})

    def test_wrong_modes_conflicts_profiles_and_non_eks_backends_are_rejected(self):
        ordinary = context()
        cases = [
            {**ordinary, "learner_capacity_mode": "spot"},
            {**ordinary, "learner_capacity_mode": ""},
            {**ordinary, "learner_capacity_mode": True},
            {**ordinary, "learner_capacity_mode": "capacity-block"},
            {**ordinary, "learner_capacity_mode": "on-demand", "capacity_reservation_id": "cr-" + "4" * 17},
            {**ordinary, "learner_instance_type": "g6e.48xlarge"},  # wrong existing four-GPU profile
            {**ordinary, "control_node_ami_release": None},
            {**ordinary, "mode": "eval"},
            regional({**ordinary, "capacity_reservation_id": "cr-" + "4" * 17}, "rollout"),
        ]
        cases += [{**ordinary, "compute_backend": backend, "learner_capacity_mode": "on-demand"}
                  for backend in ("hyperpod-eks", "sagemaker", "network")]
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(run_app, cases))
        for case, (process, _, _) in zip(cases, results):
            with self.subTest(context=case):
                self.assertNotEqual(process.returncode, 0)


@unittest.skipUnless(os.environ.get("EKS_TEMPLATE_BASELINE_INFRA"),
                     "Set EKS_TEMPLATE_BASELINE_INFRA to an unmodified offline baseline for full template comparison")
class DefaultTemplateParity(unittest.TestCase):
    def test_always_on_eval_and_hyperpod_compute_templates_match_supplied_baseline(self):
        baseline = Path(os.environ["EKS_TEMPLATE_BASELINE_INFRA"])
        variants = [
            compute_context(backend="eks"),
            compute_context(backend="eks", capacity_reservation_id="cr-" + "4" * 17,
                            learner_instance_type="p5en.48xlarge"),
            compute_context(backend="eks", mode="eval"),
            compute_context(backend="hyperpod-eks"),
        ]
        def pair(values):
            old = run_app(values, infra=baseline)
            new = run_app(values)
            return old, new
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(pair, variants))
        for values, (old, new) in zip(variants, results):
            with self.subTest(context=values):
                for process, _, missing in (old, new):
                    self.assertEqual(process.returncode, 0, process.stderr)
                    self.assertFalse(missing)
                # The artifacts stack fingerprints all source files, including
                # these tests. Compare complete compute templates; source-bundle
                # hashes necessarily change whenever implementation changes.
                key = "GR00TRLEKSStack" if values["compute_backend"] == "eks" else "GR00TRLHyperPodEKSStack"
                self.assertEqual(json.dumps(old[1][key], separators=(",", ":")).encode(),
                                 json.dumps(new[1][key], separators=(",", ":")).encode())


if __name__ == "__main__":
    unittest.main()
