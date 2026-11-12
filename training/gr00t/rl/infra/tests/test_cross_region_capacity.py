"""Offline checks for the default cross-region EKS capacity adapter."""
from contextlib import redirect_stdout
import copy
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "docker"))
from on_demand.cross_region import DEFAULT_CAPACITY_FACTORY, KubectlUnavailable, main
from on_demand.deadline_guard import guard
from on_demand.eks import EksCapacity
from on_demand.regional_capacity import RegionalCapacity, make_capacity
from on_demand.store import StoreError
from test_cross_region_coordinator import configuration
from test_on_demand_eks import GROUPS, SETTINGS, Clock, Service


class Cluster:
    """Kubernetes view of the fake node groups, optionally lagging behind EC2."""
    def __init__(self, service):
        self.service, self.calls = service, []
        self.not_ready = self.unavailable = self.lingering = 0
        self.shared_node = False

    def call(self, role, arguments):
        self.calls.append((role, arguments))
        if self.unavailable:
            self.unavailable -= 1
            raise KubectlUnavailable("kubectl failed: connection refused")
        count = self.service.groups[role]["scalingConfig"]["desiredSize"]
        if arguments[1] == "nodes":
            if self.not_ready:
                self.not_ready -= 1
                status = "False"
            else:
                status = "True"
            if not count and self.lingering:
                self.lingering -= 1
                count = 1
            return {"items": [{"metadata": {"name": f"node-{i}"}, "status": {
                "conditions": [{"type": "Ready", "status": status}]}} for i in range(count)]}
        return {"items": [{
            "metadata": {"name": f"pod-{i}"},
            "spec": {"nodeName": "node-0" if self.shared_node else f"node-{i}"},
            "status": {"conditions": [{"type": "Ready", "status": "True"}]},
        } for i in range(count)] or [{"metadata": {"name": "pending"}, "spec": {}, "status": {}}]}


class DefaultAdapter(unittest.TestCase):
    def setUp(self):
        self.service, self.clock = Service(), Clock()
        self.cluster = Cluster(self.service)
        backend = EksCapacity({key: self.service for key in ("eks", "ec2", "autoscaling")},
                              copy.deepcopy(SETTINGS), clock=self.clock, wall=self.clock,
                              sleep=self.clock.sleep)
        # The wall clock is deliberately offset from the monotonic clock.
        self.capacity = RegionalCapacity({"learner": backend, "rollout": backend}, self.cluster,
                                         wall=lambda: self.clock() + 5000, clock=self.clock)

    def test_acquire_waits_for_ready_node_and_ray_worker_within_epoch_bound(self):
        self.cluster.not_ready = 2
        result = self.capacity.wait("learner", 1, 6020)
        self.assertEqual(result["instance_ids"], ["i-learner-0"])
        self.assertEqual([c["scalingConfig"] for c in self.service.calls],
                         [{"minSize": 0, "desiredSize": 1}])
        self.assertLess(self.clock(), 1020)
        self.assertIn(("learner", ["get", "pods", "-l", "ray.io/group=learner-workers", "-o", "json"]),
                      self.cluster.calls)

    def test_node_that_never_becomes_ready_expires_at_the_original_bound(self):
        self.cluster.not_ready = 10**6
        with self.assertRaises(TimeoutError):
            self.capacity.wait("learner", 1, 6005)
        self.assertLessEqual(self.clock(), 1005)

    def test_release_requires_instances_and_kubernetes_nodes_to_be_gone(self):
        self.capacity.wait("learner", 1, 6020)
        self.cluster.lingering = 2
        before = self.clock()
        self.assertEqual(self.capacity.wait("learner", 0, 6020)["instance_ids"], [])
        self.assertGreater(self.clock(), before)
        self.assertEqual(self.service.calls[-1]["scalingConfig"], {"minSize": 0, "desiredSize": 0})
        self.service.remaining = True
        self.capacity.wait("learner", 1, 6040)
        with self.assertRaises(TimeoutError):
            self.capacity.wait("learner", 0, 6045)

    def test_rollout_needs_one_ready_worker_per_declared_node(self):
        self.assertEqual(self.capacity.wait("rollout", 2, 6020)["count"], 2)
        self.cluster.shared_node = True
        with self.assertRaises(TimeoutError):
            self.capacity.wait("rollout", 2, 6025)
        with self.assertRaises(StoreError):
            self.capacity.wait("rollout", 1, 6030)

    def test_kubectl_outage_is_retried_but_unknown_role_is_rejected(self):
        self.cluster.unavailable = 3
        self.assertEqual(self.capacity.wait("learner", 1, 6020)["count"], 1)
        with self.assertRaises(StoreError):
            self.capacity.wait("eval", 1, 6020)


class Wiring(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.addCleanup(self.directory.cleanup)
        self.config = configuration(self.root)
        for role in ("learner", "rollout"):
            self.config[role]["deployment"].update(
                backend="eks", account="1" * 12, nodegroups={role: GROUPS[role]})

    def test_factory_builds_one_regional_eks_backend_per_role(self):
        seen = []
        capacity = make_capacity(self.config, backend=lambda s: seen.append(s) or s, kubectl=object())
        self.assertEqual([s["region"] for s in seen], ["us-west-2", "us-east-1"])
        self.assertTrue(all(s["poll_seconds"] == 1 and s["hard_deadline_epoch"] == 2000 for s in seen))
        self.assertEqual(set(capacity.backends), {"learner", "rollout"})

    def test_factory_rejects_deployments_without_an_eks_group_for_the_role(self):
        for change in ({"backend": "hyperpod"}, {"nodegroups": {}}):
            config = copy.deepcopy(self.config)
            config["rollout"]["deployment"].update(change)
            with self.assertRaises(StoreError):
                make_capacity(config, backend=lambda s: s, kubectl=object())

    def run_main(self, config):
        path = self.root / "run.json"
        path.write_text(json.dumps(config))
        result = {"status": "succeeded"}
        with patch("on_demand.cross_region.Coordinator") as coordinator, redirect_stdout(io.StringIO()):
            coordinator.return_value.run.return_value = result
            self.assertEqual(main(["--config", str(path), "--execute"]), 0)
        return coordinator.call_args.args[1]

    def test_execute_uses_the_default_adapter_unless_a_factory_is_configured(self):
        self.assertEqual(DEFAULT_CAPACITY_FACTORY, "on_demand.regional_capacity:make_capacity")
        with patch("on_demand.regional_capacity.make_capacity", return_value="default") as factory:
            self.assertEqual(self.run_main(self.config), "default")
        factory.assert_called_once()
        with patch("on_demand.regional_capacity.make_capacity", side_effect=AssertionError):
            custom = self.run_main({**self.config, "capacity_factory": "copy:deepcopy"})
        self.assertEqual(custom["capacity_factory"], "copy:deepcopy")

    def test_init_writes_a_valid_configuration_once_from_a_saved_preview(self):
        spec = {**self.config["spec"], "cluster_arn": "regional", "capacity": {}, "image_uri": "x"}
        spec["limits"]["cleanup_seconds"] = 300
        (self.root / "preview.txt").write_text(
            "runtime log line\n" + json.dumps({"mode": "preview", "specification": spec}, indent=2)
            + "\ntrailing log line\n")
        arguments = ["--config", str(self.root / "cross-region.json"), "--init",
                     "--spec", str(self.root / "preview.txt"), "--journal", str(self.root / "journal")]
        for role in ("learner", "rollout"):
            path = self.root / (role + ".json")
            path.write_text(json.dumps(self.config[role]["deployment"]))
            arguments += [f"--{role}-deployment", str(path), f"--{role}-context", role + "-context"]
        with self.assertRaises(StoreError):
            main(arguments[:-2])
        with redirect_stdout(io.StringIO()):
            self.assertEqual(main(arguments), 0)
        written = json.loads((self.root / "cross-region.json").read_text())
        self.assertEqual(written["spec"], self.config["spec"])
        self.assertEqual(written["cleanup_deadline_epoch"], 2300)
        self.assertEqual(written["rollout"], self.config["rollout"])
        with self.assertRaises(FileExistsError):
            main(arguments)
        with patch("on_demand.cross_region.time.time", return_value=1000), redirect_stdout(io.StringIO()):
            self.assertEqual(main(["--config", str(self.root / "cross-region.json")]), 0)

    def test_regional_guard_releases_only_the_group_its_deployment_owns(self):
        calls = []
        class Backend:
            arn = "test-arn"
            settings = {"nodegroups": {"rollout": GROUPS["rollout"]}}
            def describe(self):
                pass
            def wait(self, group, count, deadline):
                calls.append((group, count))
        now = [1000]
        def sleep(seconds):
            now[0] += seconds
        result = guard(Backend(), 1002, 30, self.root / "guard.json", wall=lambda: now[0],
                       clock=lambda: now[0], sleep=sleep)
        self.assertTrue(result["compute_released"])
        self.assertEqual(calls, [("rollout", 0)])


if __name__ == "__main__":
    unittest.main()
