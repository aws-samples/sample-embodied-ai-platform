import json
from pathlib import Path
import re
import unittest

from test_on_demand_runtime import compute_context, control_node_role, manifests, run_app

INFRA = Path(__file__).resolve().parents[1]


class EksCapacityBlockTemplates(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.context = compute_context(
            backend="eks", learner_lifecycle="on-demand",
            control_node_ami_release="1.35.7-20260903",
            capacity_reservation_id="cr-" + "4" * 17,
            learner_instance_type="p5en.48xlarge",
            num_rollout_workers="2", envs_per_worker="4")
        process, templates, missing = run_app(cls.context)
        if process.returncode or missing:
            raise AssertionError(process.stderr + str(missing))
        cls.resources = templates["GR00TRLEKSStack"]["Resources"]

    def test_cpu_head_and_separate_eight_gpu_learner(self):
        ray = next(item for item in manifests(self.resources) if item["kind"] == "RayCluster")
        head = ray["spec"]["headGroupSpec"]
        self.assertEqual(head["rayStartParams"]["num-gpus"], "0")
        self.assertEqual(head["template"]["spec"]["nodeSelector"], {"node-role": "on-demand-control"})
        learner = next(g for g in ray["spec"]["workerGroupSpecs"] if g["groupName"] == "learner-workers")
        self.assertEqual(learner["rayStartParams"]["num-gpus"], "8")
        self.assertEqual(learner["template"]["spec"]["nodeSelector"], {"node-role": "learner"})
        self.assertEqual(head["template"]["spec"]["serviceAccountName"], "gr00t-on-demand-controller")

    def test_control_node_logging_permission_respects_configuration(self):
        self.assertIn("CloudWatchAgentServerPolicy",
                      json.dumps(control_node_role(self.resources)["ManagedPolicyArns"]))
        process, templates, missing = run_app({**self.context, "enable_cloudwatch_logs": "false"})
        self.assertEqual(process.returncode, 0, process.stderr)
        self.assertFalse(missing)
        self.assertNotIn("CloudWatchAgentServerPolicy", json.dumps(control_node_role(
            templates["GR00TRLEKSStack"]["Resources"])["ManagedPolicyArns"]))

    def test_gpu_groups_are_empty_and_capacity_block_is_explicit(self):
        groups = [r["Properties"] for r in self.resources.values() if r["Type"] == "AWS::EKS::Nodegroup"]
        gpu = [g for g in groups if g["AmiType"] == "AL2023_x86_64_NVIDIA"]
        self.assertEqual(len(gpu), 3)  # learner, idle eval learner, rollout
        self.assertTrue(all(g["ScalingConfig"]["DesiredSize"] == 0 for g in gpu))
        learner = next(g for g in gpu if g.get("CapacityType") == "CAPACITY_BLOCK")
        self.assertEqual(learner["ScalingConfig"]["MaxSize"], 1)
        cpu = next(g for g in groups if g["AmiType"] == "AL2023_x86_64_STANDARD")
        self.assertEqual(cpu["ScalingConfig"]["DesiredSize"], 1)
        templates = [r["Properties"]["LaunchTemplateData"] for r in self.resources.values()
                     if r["Type"] == "AWS::EC2::LaunchTemplate"]
        template = next(t for t in templates if "InstanceMarketOptions" in t)
        self.assertEqual(template["InstanceMarketOptions"]["MarketType"], "capacity-block")
        self.assertEqual(template["InstanceType"], "p5en.48xlarge")

    def test_lustre_callbacks_remain_until_all_client_nodes_are_deleted(self):
        rules = {name: value for name, value in self.resources.items()
                 if name.startswith("OnDemandFsxClientIngress")}
        self.assertEqual({(r["Properties"]["FromPort"], r["Properties"]["ToPort"])
                          for r in rules.values()}, {(988, 988), (1018, 1023)})
        for rule in rules.values():
            self.assertEqual(rule["Type"], "AWS::EC2::SecurityGroupIngress")
            self.assertEqual(rule["Properties"]["IpProtocol"], "tcp")
            self.assertEqual(rule["Properties"]["SourceSecurityGroupId"],
                             {"Fn::GetAtt": ["FsxLustreSG", "GroupId"]})
            self.assertIn("GroupId", rule["Properties"])
        for resource in self.resources.values():
            if resource["Type"] == "AWS::EKS::Nodegroup":
                self.assertTrue(set(rules) <= set(resource["DependsOn"]))

    def test_controller_mutations_target_only_two_created_nodegroups(self):
        policy = next(r for name, r in self.resources.items()
                      if r["Type"] == "AWS::IAM::Policy" and "OnDemandController" in name)
        statements = policy["Properties"]["PolicyDocument"]["Statement"]
        mutate = next(s for s in statements if "eks:UpdateNodegroupConfig" in s["Action"])
        self.assertEqual(len(mutate["Resource"]), 2)
        for resource in mutate["Resource"]:
            target = resource["Fn::GetAtt"][0]
            self.assertEqual(self.resources[target]["Type"], "AWS::EKS::Nodegroup")
            self.assertNotIn("Eval", target)
            self.assertNotIn("Control", target)
        self.assertNotIn("iam:PassRole", json.dumps(statements))
        read = next(s for s in statements if s["Resource"] == "*")
        self.assertTrue(all(":Describe" in action for action in read["Action"]))

    def test_runtime_configuration_selects_eks(self):
        cm = next(m for m in manifests(self.resources)
                  if m["kind"] == "ConfigMap" and m["metadata"]["name"] == "gr00t-on-demand-runtime")
        config = json.loads(cm["data"]["deployment.json"])
        self.assertEqual(config["backend"], "eks")
        self.assertEqual(config["learner_capacity_mode"], "capacity-block")
        self.assertEqual(set(config["nodegroups"]), {"learner", "rollout"})
        self.assertEqual(config["learner_gpus"], 8)
        self.assertEqual(config["envs_per_worker"], 4)
        self.assertEqual(config["micro_batch_size"], 4)
        staged = re.search(r'^MODEL_DIRNAME="([^"]+)"', (INFRA / "stage-s3-eks.sh").read_text(), re.M).group(1)
        self.assertEqual(config["model_path"], "/mnt/fsx/models/" + staged)
        resource = next(value for name, value in self.resources.items()
                        if "OnDemandRuntimeConfigMap" in name)
        tokens = resource["Properties"]["Manifest"]["Fn::Join"][1]
        for name, value in self.resources.items():
            if (value["Type"] == "AWS::EKS::Nodegroup"
                    and value["Properties"].get("Labels", {}).get("node-role") in ("learner", "rollout")):
                self.assertIn({"Fn::GetAtt": [name, "NodegroupName"]}, tokens)
                self.assertNotIn({"Ref": name}, tokens)

    def test_explicit_capacity_block_without_reservation_or_eval_is_rejected(self):
        for change in ({"capacity_reservation_id": None, "learner_capacity_mode": "capacity-block"},
                       {"mode": "eval"}):
            process, _, _ = run_app({**self.context, **change})
            self.assertNotEqual(process.returncode, 0)


if __name__ == "__main__":
    unittest.main()
