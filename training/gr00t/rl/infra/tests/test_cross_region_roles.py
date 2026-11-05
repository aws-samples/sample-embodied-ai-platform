"""Offline regional topology, IAM and native placement contracts."""
import copy
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "docker"))
from on_demand.config import phase_config, phase_placement, verify_upstream
from on_demand.phase import execute
from on_demand.store import StoreError
from test_on_demand_runtime import compute_context, manifests, run_app


def nodes(role, gpus=8):
    control = {"rank": 0, "role": "control", "gpus": 0, "accelerators": []}
    if role == "learner":
        return [control, {"rank": 1, "role": role, "gpus": gpus,
                          "accelerators": list(range(gpus))}]
    return [control] + [{"rank": i + 1, "role": role, "gpus": 1, "accelerators": [i]}
                        for i in range(2)]


def context(role):
    return compute_context(
        backend="eks", learner_lifecycle="on-demand",
        control_node_ami_release="1.35.7-20260903",
        learner_instance_type="p5en.48xlarge", num_rollout_workers="2",
        envs_per_worker="4", cross_region_role=role,
        capacity_reservation_id="cr-" + "4" * 17 if role == "learner" else None,
        cross_region_peer_bucket="example-peer-data",
        cross_region_peer_prefix="ppo/artifacts",
    )


class RegionalPlacement(unittest.TestCase):
    def test_only_local_workers_have_gpu_placements(self):
        rollout = phase_placement(nodes("rollout"), "collect", 8, 2, role="rollout")
        self.assertEqual(rollout, {"actor": {"node_group": "node", "placement": "0:0-7"},
                                   "env,rollout": "0,1"})
        for phase in ("bootstrap", "learn"):
            learner = phase_placement(nodes("learner"), phase, 8, 2, role="learner")
            self.assertEqual(learner, {"actor": "0,1,2,3,4,5,6,7",
                                       "env,rollout": {"node_group": "node", "placement": "0:0-1"}})

    def test_role_phase_mismatch_rejected_before_runtime_imports(self):
        for role, phase in [("rollout", "learn"), ("rollout", "bootstrap"),
                            ("learner", "collect"), ("typo", "collect")]:
            with self.subTest(role=role, phase=phase), patch("on_demand.phase.environment") as env:
                with self.assertRaises(StoreError):
                    execute({}, phase, 0, "/tmp/attempt", role=role)
                env.assert_not_called()

    def test_rejects_opposite_unknown_missing_and_corrupt_nodes(self):
        for role, phase in (("rollout", "collect"), ("learner", "learn")):
            valid = nodes(role)
            wrong_gpu = copy.deepcopy(valid)
            wrong_gpu[-1]["gpus"] += 1
            duplicate = copy.deepcopy(valid)
            duplicate[-1]["rank"] = 0
            wrong_accelerator = copy.deepcopy(valid)
            wrong_accelerator[-1]["accelerators"][0] = 99
            control_gpu = copy.deepcopy(valid)
            control_gpu[0]["gpus"] = 1
            for broken in (valid[1:], valid[:-1], wrong_gpu, duplicate, wrong_accelerator,
                           control_gpu,
                           valid + [{"rank": len(valid), "role": "eval", "gpus": 0, "accelerators": []}],
                           nodes("learner" if role == "rollout" else "rollout")):
                with self.subTest(role=role, nodes=broken), self.assertRaises(StoreError):
                    phase_placement(broken, phase, 8, 2, role=role)

    def test_default_collection_is_identical_and_learner_still_requires_rollouts(self):
        self.assertEqual(phase_placement(nodes("rollout"), "collect", 8, 2),
                         phase_placement(nodes("rollout"), "collect", 8, 2, role=None))
        with self.assertRaises(StoreError):
            phase_placement(nodes("learner"), "learn", 8, 2)

    def test_phase_config_preserves_immutable_spec_and_partition_counts(self):
        from test_on_demand_config import ConfigurationContracts
        training = ConfigurationContracts().config()
        training["runner"]["logger"] = {}
        spec = {"training": training, "steps": 2, "run_directory": "/mnt/fsx/example",
                "learner_gpus": 8, "rollout_workers": 2}
        training["env"]["train"]["total_num_envs"] = 8
        original = copy.deepcopy(spec)
        cfg = phase_config(spec, nodes("learner"), "learn", 1, role="learner")
        self.assertEqual(spec, original)
        self.assertEqual(cfg["cluster"]["num_nodes"], 2)
        self.assertEqual(cfg["env"]["train"]["total_num_envs"], 8)
        self.assertEqual(cfg["actor"]["global_batch_size"], training["actor"]["global_batch_size"])

    def test_invalid_actual_topology_rejected_before_worker_launch(self):
        from test_on_demand_config import ConfigurationContracts
        training = ConfigurationContracts().config()
        training["runner"]["logger"] = {}
        spec = {"training": training, "steps": 2, "run_directory": "/tmp/regional-test",
                "learner_gpus": 8, "rollout_workers": 2, "inputs": {}}
        workers = SimpleNamespace(CollectEnvWorker=Mock(), CollectWorker=Mock(), LearnWorker=Mock())
        modules = {
            "omegaconf": SimpleNamespace(OmegaConf=SimpleNamespace(create=lambda value: value)),
            "rlinf.config": SimpleNamespace(validate_cfg=Mock()),
            "rlinf.scheduler": SimpleNamespace(Channel=Mock()),
            "rlinf.utils.metric_utils": SimpleNamespace(compute_evaluate_metrics=Mock()),
            "rlinf.utils.placement": SimpleNamespace(HybridComponentPlacement=Mock()),
            "on_demand.workers": workers,
        }
        store = Mock()
        store.load.return_value = None
        with (patch.dict(sys.modules, modules),
              patch("on_demand.phase.verify_inputs"),
              patch("on_demand.phase.environment"),
              patch("on_demand.cross_region_store.regional_store", return_value=store) as factory,
              patch("on_demand.phase.create_cluster"),
              patch("on_demand.phase.observed_nodes", return_value=nodes("rollout")),
              patch("on_demand.phase.cleanup_phase") as cleanup):
            with self.assertRaises(StoreError):
                execute(spec, "bootstrap", 0, "/tmp/attempt", role="learner")
            factory.assert_called_once_with(spec, role="learner")
            cleanup.assert_called_once_with([])
            for worker in vars(workers).values():
                worker.create_group.assert_not_called()


class RegionalTemplates(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.templates = {}
        for role in ("rollout", "learner"):
            process, templates, missing = run_app(context(role))
            if process.returncode or missing:
                raise AssertionError(process.stderr + str(missing))
            cls.templates[role] = templates["GR00TRLEKSStack"]

    def test_one_cpu_and_only_local_gpu_nodegroup_and_ray_workers(self):
        for role, template in self.templates.items():
            resources = template["Resources"]
            groups = [r["Properties"] for r in resources.values() if r["Type"] == "AWS::EKS::Nodegroup"]
            self.assertEqual({g["Labels"]["node-role"] for g in groups}, {"on-demand-control", role})
            control = next(g for g in groups if g["Labels"]["node-role"] == "on-demand-control")
            self.assertEqual(control["ScalingConfig"], {"MinSize": 1, "MaxSize": 1, "DesiredSize": 1})
            gpu = next(g for g in groups if g["Labels"]["node-role"] == role)
            self.assertEqual(gpu["ScalingConfig"]["DesiredSize"], 0)
            ray = next(m for m in manifests(resources) if m["kind"] == "RayCluster")
            self.assertEqual(ray["spec"]["headGroupSpec"]["rayStartParams"]["num-gpus"], "0")
            self.assertEqual([g["groupName"] for g in ray["spec"]["workerGroupSpecs"]], [role + "-workers"])
            self.assertNotIn("EvalLearnerNodeGroupArn", template["Outputs"])
            self.assertNotIn(("Learner" if role == "rollout" else "Rollout") + "NodeGroupArn",
                             template["Outputs"])

    def test_rollout_has_no_reservation_or_learner_dependencies(self):
        resources = self.templates["rollout"]["Resources"]
        self.assertFalse(any("Learner" in key for key in resources))
        launch_templates = [r["Properties"] for r in resources.values()
                            if r["Type"] == "AWS::EC2::LaunchTemplate"]
        self.assertNotIn("CapacityReservation", json.dumps(launch_templates))
        self.assertNotIn("capacity-block", json.dumps(launch_templates))
        learner = next(r["Properties"] for r in self.templates["learner"]["Resources"].values()
                       if r["Type"] == "AWS::EKS::Nodegroup"
                       and r["Properties"]["Labels"]["node-role"] == "learner")
        self.assertEqual(learner["CapacityType"], "CAPACITY_BLOCK")

    def test_regional_head_projects_its_own_identity_for_preflight(self):
        for role, template in self.templates.items():
            ray = next(m for m in manifests(template["Resources"]) if m["kind"] == "RayCluster")
            head = ray["spec"]["headGroupSpec"]["template"]["spec"]
            identity = next(v for v in head["volumes"] if v["name"] == "on-demand-podinfo")
            self.assertEqual(
                {item["path"]: item["fieldRef"]["fieldPath"]
                 for item in identity["downwardAPI"]["items"]},
                {"uid": "metadata.uid", "name": "metadata.name", "namespace": "metadata.namespace"},
            )
            self.assertIn(
                {"name": "on-demand-podinfo", "mountPath": "/etc/gr00t-podinfo", "readOnly": True},
                head["containers"][0]["volumeMounts"],
            )
            for group in ray["spec"]["workerGroupSpecs"]:
                self.assertFalse(any(v["name"] == "on-demand-podinfo"
                                     for v in group["template"]["spec"]["volumes"]))

    def test_envelope_matches_rendered_pods(self):
        for role, template in self.templates.items():
            objects = list(manifests(template["Resources"]))
            cm = next(m for m in objects if m["kind"] == "ConfigMap"
                      and m["metadata"]["name"] == "gr00t-on-demand-runtime")
            deployment = json.loads(cm["data"]["deployment.json"])
            ray = next(m for m in objects if m["kind"] == "RayCluster")
            self.assertEqual(deployment["role"], role)
            self.assertEqual(set(deployment["nodegroups"]), {role})
            self.assertEqual(deployment["namespace"], ray["metadata"]["namespace"])
            self.assertEqual(deployment["head_service"], ray["metadata"]["name"] + "-head-svc")
            self.assertEqual(deployment["ray_address"], deployment["head_service"] + ":6379")
            self.assertEqual(deployment["python_executable"], "/isaac-sim/python.sh")
            self.assertEqual(deployment["runtime_config_map"], cm["metadata"]["name"])
            for group in [ray["spec"]["headGroupSpec"]] + ray["spec"]["workerGroupSpecs"]:
                pod = group["template"]["spec"]
                self.assertEqual(pod["serviceAccountName"], deployment["service_account"])
                self.assertTrue(any(v.get("persistentVolumeClaim", {}).get("claimName") == deployment["pvc_name"]
                                    for v in pod["volumes"]))
                for container in pod["containers"]:
                    self.assertEqual(container["image"], deployment["image_uri"])
                    env = {e["name"]: e.get("value") for e in container["env"]}
                    self.assertEqual(env["PYTHONPATH"], deployment["python_path"])
            if role == "rollout":
                self.assertNotIn("capacity_reservation_id", deployment)

    def test_iam_scopes_local_writes_peer_reads_and_local_capacity_only(self):
        for role, template in self.templates.items():
            resources = template["Resources"]
            policy = next(r for name, r in resources.items()
                          if r["Type"] == "AWS::IAM::Policy" and "OnDemandController" in name)
            statements = policy["Properties"]["PolicyDocument"]["Statement"]
            if role == "rollout":
                self.assertNotIn("ec2:DescribeCapacityReservations", json.dumps(statements))
                self.assertNotIn("ec2:DescribeLaunchTemplateVersions", json.dumps(statements))
            s3 = [s for s in statements if "s3:" in json.dumps(s["Action"])]
            self.assertEqual(len(s3), 4)
            for statement in s3:
                target = json.dumps(statement["Resource"])
                self.assertIn("ppo/artifacts", json.dumps(statement))
                if "s3:ListBucket" in statement["Action"]:
                    self.assertEqual(statement["Condition"], {
                        "StringLike": {"s3:prefix": ["ppo/artifacts", "ppo/artifacts/*"]}})
                else:
                    self.assertIn("/ppo/artifacts/*", target)
                if "example-peer-data" in target and "s3:ListBucket" not in statement["Action"]:
                    self.assertEqual(statement["Action"], "s3:GetObject")
            mutate = next(s for s in statements if "eks:UpdateNodegroupConfig" in s["Action"])
            target = mutate["Resource"]["Fn::GetAtt"][0]
            self.assertEqual(resources[target]["Properties"]["Labels"]["node-role"], role)

    def test_rendered_regional_jobs_use_the_synthesized_envelope(self):
        from on_demand.cross_region import render_job
        from on_demand.store import digest
        for role, template in self.templates.items():
            cm = next(m for m in manifests(template["Resources"])
                      if m["kind"] == "ConfigMap" and m["metadata"]["name"] == "gr00t-on-demand-runtime")
            deployment = json.loads(cm["data"]["deployment.json"])
            # Offline CFN has not resolved this ARN. Resolve the cluster token
            # from the synthesized region/account/name for the Job validator.
            deployment["cluster_arn"] = (
                f'arn:aws:eks:{deployment["region"]}:{deployment["account"]}:'
                f'cluster/{deployment["cluster_name"]}')
            spec = {"run_id": "envelope-test", "hard_deadline_epoch": 1000}
            run_hash = digest(spec)
            location = {key: deployment[key] for key in ("bucket", "prefix", "region")}
            # Each template is synthesized independently in the test region.
            # Inputs come from its deployed peer; authority always belongs to
            # the learner (local for bootstrap, peer for rollout collection).
            peer_location = {
                "bucket": deployment["peer_bucket"],
                "prefix": deployment["peer_prefix"],
                "region": "us-west-2" if deployment["region"] != "us-west-2" else "us-east-2",
            }
            parent = "a" * 64 if role == "rollout" else None
            request = {
                "schema": 1, "spec": spec, "run_hash": run_hash, "role": role,
                "phase": "collect" if role == "rollout" else "bootstrap",
                "version": 0, "attempt": 0, "parent_id": parent, "batch_id": None,
                "inputs": ([{"run_hash": run_hash, "kind": "checkpoint", "version": 0,
                            "artifact_id": parent, "profile": "policy",
                            **peer_location}] if parent else []),
                "output": {**location, "profile": "full" if parent else "policy"},
                "deployment": deployment,
                "authority_location": peer_location if role == "rollout" else location,
                "authority": {"run_hash": run_hash, "deadline_epoch": 1000,
                              "cleanup_deadline_epoch": 1100},
                "deadline_epoch": 1000, "cleanup_deadline_epoch": 1100,
            }
            request["request_id"] = digest(request)
            _, job = render_job(request, now=100)
            pod = job["spec"]["template"]["spec"]
            container = pod["containers"][0]
            env = {item["name"]: item["value"] for item in container["env"]}
            self.assertEqual(job["metadata"]["namespace"], deployment["namespace"])
            self.assertEqual(pod["serviceAccountName"], deployment["service_account"])
            self.assertEqual(env["RAY_ADDRESS"], deployment["ray_address"])
            self.assertEqual(env["PYTHONPATH"], deployment["python_path"])
            self.assertEqual(container["command"][0], deployment["python_executable"])
            self.assertEqual(container["image"], deployment["image_uri"])
            volumes = {item["name"]: item for item in pod["volumes"]}
            self.assertEqual(volumes["runtime"]["configMap"]["name"], deployment["runtime_config_map"])
            self.assertEqual(volumes["fsx"]["persistentVolumeClaim"]["claimName"], deployment["pvc_name"])

    def test_invalid_or_implicit_peer_configuration_is_rejected(self):
        cases = [
            {"cross_region_role": "invalid"},
            {"cross_region_peer_prefix": ""},
            {"cross_region_peer_prefix": "ppo/*"},
            {"cross_region_peer_prefix": "../ppo"},
            {"cross_region_peer_bucket": None},
            {"image_uri": "example:latest"},
            {"capacity_reservation_id": "cr-" + "4" * 17},
            {"learner_lifecycle": "always-on"},
            {"cross_region_role": None},
            {"compute_backend": "hyperpod-eks"},
        ]
        for changes in cases:
            with self.subTest(changes=changes):
                process, _, _ = run_app({**context("rollout"), **changes})
                self.assertNotEqual(process.returncode, 0)
        process, _, _ = run_app({**context("learner"), "capacity_reservation_id": None,
                                 "learner_capacity_mode": "capacity-block"})
        self.assertNotEqual(process.returncode, 0)


@unittest.skipUnless(os.environ.get("RLINF_SOURCE"), "Set RLINF_SOURCE for native placement checks")
class NativeRegionalPlacement(unittest.TestCase):
    def test_real_pinned_placement_preserves_both_logical_world_sizes(self):
        source = os.environ["RLINF_SOURCE"]
        verify_upstream(source)
        sys.path.insert(0, source)
        from omegaconf import OmegaConf
        from rlinf.utils.placement import HybridComponentPlacement
        from rlinf.utils.metric_utils import compute_split_num
        from rlinf.config import validate_cfg
        from test_on_demand_config import ConfigurationContracts
        # Only the cluster inventory is synthetic; parser, validation, strategy
        # construction and split arithmetic execute the pinned upstream code.
        for role, phase in (("rollout", "collect"), ("learner", "bootstrap"), ("learner", "learn")):
            inventory = nodes(role)
            node_group = SimpleNamespace(label="node", hardware_type=None,
                                         hardware_resource_count=len(inventory))
            gpu_group = SimpleNamespace(label="cluster", hardware_type="NV_GPU",
                                        hardware_resource_count=sum(n["gpus"] for n in inventory))
            cluster = SimpleNamespace(get_node_group=lambda label=None:
                                      node_group if label == "node" else gpu_group)
            cfg = OmegaConf.create({"cluster": {"component_placement":
                phase_placement(inventory, phase, 8, 2, role=role)}})
            placement = HybridComponentPlacement(cfg, cluster)
            self.assertEqual(placement.get_world_size("actor"), 8)
            self.assertEqual(placement.get_world_size("env"), 2)
            self.assertEqual(placement.get_world_size("rollout"), 2)
            absent = "actor" if role == "rollout" else "rollout"
            self.assertEqual(placement.get_hardware_ranks(absent), [0])
            self.assertEqual(compute_split_num(8, 2), 4)
            training = ConfigurationContracts().config()
            training["cluster"] = OmegaConf.to_container(cfg.cluster)
            training["cluster"]["num_nodes"] = len(inventory)
            training["runner"]["task_type"] = "embodied"
            training["algorithm"]["adv_type"] = "gae"
            training["actor"]["fsdp_config"]["mixed_precision"] = {}
            training["env"]["train"]["group_size"] = 1
            training["env"]["eval"] = {"env_type": "isaaclab"}
            training["critic"] = {"use_critic_model": False, "training_backend": "none"}
            # Run the real config checks without opening a Ray connection. The
            # inventory is the same one consumed by the real placement parser.
            with patch("rlinf.config.Cluster", return_value=cluster):
                validated = validate_cfg(OmegaConf.create(training))
            self.assertEqual(validated.actor.global_batch_size, 2048)


if __name__ == "__main__":
    unittest.main()
