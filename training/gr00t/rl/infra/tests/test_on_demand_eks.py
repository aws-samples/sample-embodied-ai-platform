import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import tempfile
import unittest

import botocore.session
from botocore.validate import validate_parameters

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "docker"))
from on_demand.cli import load_settings
from on_demand.eks import EksCapacityBlock
from on_demand.store import StoreError


ACCOUNT = "1" * 12
ARN = f"arn:aws:eks:us-west-2:{ACCOUNT}:cluster/test-ppo"
GROUPS = {role: {"name": role, "arn": f"arn:aws:eks:us-west-2:{ACCOUNT}:nodegroup/test-ppo/{role}/example"}
          for role in ("learner", "rollout")}
SETTINGS = {
    "backend": "eks-capacity-block", "cluster_name": "test-ppo", "cluster_arn": ARN,
    "region": "us-west-2", "account": ACCOUNT, "nodegroups": GROUPS,
    "learner_instance_type": "p5en.48xlarge", "rollout_instance_type": "g6e.8xlarge",
    "rollout_workers": 2, "capacity_reservation_id": "cr-" + "1" * 17,
    "node_ami_release": "1.35.7-20260903", "kubernetes_version": "1.35",
    "hard_deadline_epoch": 5000, "poll_seconds": 1,
}
CAPACITY_ISSUE = {
    "code": "AsgInstanceLaunchFailures",
    "message": "Could not launch On-Demand Instances. InsufficientInstanceCapacity - unavailable.",
}


class Clock:
    def __init__(self):
        self.now = 1000
    def __call__(self):
        return self.now
    def sleep(self, seconds):
        self.now += seconds


class Service:
    def __init__(self):
        self.calls = []
        self.remaining = False
        self.groups = {}
        for role, count in (("learner", 0), ("rollout", 2)):
            self.groups[role] = {
                "nodegroupName": role, "nodegroupArn": GROUPS[role]["arn"],
                "clusterName": "test-ppo", "status": "ACTIVE",
                "scalingConfig": {"minSize": 0, "maxSize": 1 if role == "learner" else 2,
                                  "desiredSize": count},
                "capacityType": "CAPACITY_BLOCK" if role == "learner" else "ON_DEMAND",
                "releaseVersion": SETTINGS["node_ami_release"], "version": "1.35",
                "labels": {"node-role": role},
                "resources": {"autoScalingGroups": [{"name": role + "-asg"}]},
                "instanceTypes": [SETTINGS[role + "_instance_type"]],
            }
        self.groups["learner"]["launchTemplate"] = {"id": "lt-" + "1" * 17, "version": "1"}
        self.block = {
            "CapacityReservationId": SETTINGS["capacity_reservation_id"],
            "InstanceType": "p5en.48xlarge", "TotalInstanceCount": 1,
            "ReservationType": "capacity-block", "State": "active",
            "StartDate": datetime.fromtimestamp(900, timezone.utc),
            "EndDate": datetime.fromtimestamp(10000, timezone.utc),
        }
        self.template_reservation = SETTINGS["capacity_reservation_id"]

    def describe_cluster(self, **args):
        return {"cluster": {"name": "test-ppo", "arn": ARN, "version": "1.35", "status": "ACTIVE"}}
    def describe_nodegroup(self, **args):
        return {"nodegroup": copy.deepcopy(self.groups[args["nodegroupName"]])}
    def update_nodegroup_config(self, **args):
        model = botocore.session.get_session().get_service_model("eks")
        validate_parameters(args, model.operation_model("UpdateNodegroupConfig").input_shape)
        self.calls.append(args)
        self.groups[args["nodegroupName"]]["scalingConfig"].update(args["scalingConfig"])
        return {"update": {"id": "example-update"}}
    def describe_launch_template_versions(self, **args):
        return {"LaunchTemplateVersions": [{"LaunchTemplateData": {
            "InstanceType": "p5en.48xlarge",
            "InstanceMarketOptions": {"MarketType": "capacity-block"},
            "CapacityReservationSpecification": {"CapacityReservationTarget": {
                "CapacityReservationId": self.template_reservation}},
        }}]}
    def describe_capacity_reservations(self, **args):
        return {"CapacityReservations": [self.block]}
    def describe_auto_scaling_groups(self, **args):
        name = args["AutoScalingGroupNames"][0]
        role = name.removesuffix("-asg")
        count = self.groups[role]["scalingConfig"]["desiredSize"]
        return {"AutoScalingGroups": [{
            "AutoScalingGroupName": name, "DesiredCapacity": count,
            "Instances": [{"InstanceId": f"i-{role}-{i}", "LifecycleState": "InService"}
                          for i in range(count)],
        }]}
    def describe_instances(self, **args):
        role = args["Filters"][0]["Values"][0].removesuffix("-asg")
        count = self.groups[role]["scalingConfig"]["desiredSize"]
        if self.remaining and role == "learner":
            count = max(1, count)
        return {"Reservations": [{"Instances": [
            {"InstanceId": f"i-{role}-{i}", "State": {"Name": "running"},
             "InstanceType": SETTINGS[role + "_instance_type"],
             "CapacityReservationId": SETTINGS["capacity_reservation_id"]}
            for i in range(count)
        ]}]}


class EksTests(unittest.TestCase):
    def setUp(self):
        self.service, self.clock = Service(), Clock()
        self.settings = copy.deepcopy(SETTINGS)
        self.backend = EksCapacityBlock(
            {key: self.service for key in ("eks", "ec2", "autoscaling")},
            self.settings, clock=self.clock, wall=self.clock, sleep=self.clock.sleep)

    def test_scale_acquire_release_reacquire_only_changes_target(self):
        for count in (1, 0, 1):
            self.assertEqual(self.backend.wait("learner", count, 1020)["count"], count)
        self.assertEqual([c["scalingConfig"] for c in self.service.calls],
                         [{"minSize": 0, "desiredSize": n} for n in (1, 0, 1)])
        self.assertEqual(self.service.groups["rollout"]["scalingConfig"]["desiredSize"], 2)

    def test_zero_asg_count_cannot_hide_remaining_ec2_instance(self):
        self.service.remaining = True
        with self.assertRaises(TimeoutError):
            self.backend.wait("learner", 0, 1003)

    def test_wrong_nodegroup_identity_prevents_mutation(self):
        self.service.groups["learner"]["nodegroupArn"] += "-wrong"
        with self.assertRaises(StoreError):
            self.backend.wait("learner", 1, 1003)
        self.assertFalse(self.service.calls)

    def test_wrong_reservation_prevents_acquire_but_not_release(self):
        self.service.template_reservation = "different"
        with self.assertRaises(StoreError):
            self.backend.wait("learner", 1, 1003)
        self.service.groups["learner"]["scalingConfig"]["desiredSize"] = 1
        self.assertEqual(self.backend.wait("learner", 0, 1003)["count"], 0)

    def test_image_drift_prevents_acquire(self):
        self.service.groups["learner"]["releaseVersion"] = "different"
        with self.assertRaises(StoreError):
            self.backend.wait("learner", 1, 1003)
        self.assertFalse(self.service.calls)

    def test_pending_block_does_not_request_nodes(self):
        self.service.block["State"] = "scheduled"
        self.service.block["TotalInstanceCount"] = 0
        self.service.block["StartDate"] = datetime.fromtimestamp(5000, timezone.utc)
        with self.assertRaises(TimeoutError):
            self.backend.wait("learner", 1, 1003)
        self.assertFalse(self.service.calls)

    def test_scheduled_zero_count_waits_for_confirmed_active_capacity(self):
        self.service.block.update(State="scheduled", TotalInstanceCount=0)
        self.service.block["StartDate"] = datetime.fromtimestamp(1002, timezone.utc)
        original = self.service.describe_capacity_reservations
        def activate(**kwargs):
            if self.clock() >= 1002:
                self.service.block.update(State="active", TotalInstanceCount=1)
            return original(**kwargs)
        self.service.describe_capacity_reservations = activate
        self.assertEqual(self.backend.wait("learner", 1, 1010)["count"], 1)
        self.assertGreaterEqual(self.clock(), 1002)
        self.assertEqual(len(self.service.calls), 1)

    def test_active_zero_count_cannot_allocate(self):
        self.service.block["TotalInstanceCount"] = 0
        with self.assertRaises(TimeoutError):
            self.backend.wait("learner", 1, 1003)
        self.assertFalse(self.service.calls)

    def test_wrong_reservation_quantity_prevents_allocation(self):
        for count in (None, 2):
            with self.subTest(count=count):
                self.service.block["TotalInstanceCount"] = count
                with self.assertRaises(StoreError):
                    self.backend.wait("learner", 1, 1003)
                self.assertFalse(self.service.calls)

    def test_deadline_must_leave_hour_for_managed_shutdown(self):
        self.settings["hard_deadline_epoch"] = 9000
        with self.assertRaises(StoreError):
            self.backend.wait("learner", 1, 1003)
        self.assertFalse(self.service.calls)

    def test_expired_reservation_does_not_prevent_release(self):
        self.service.block["State"] = "expired"
        self.service.groups["learner"]["scalingConfig"]["desiredSize"] = 1
        self.assertEqual(self.backend.wait("learner", 0, 1003)["count"], 0)

    def test_degraded_group_can_release(self):
        self.service.groups["learner"]["status"] = "DEGRADED"
        self.service.groups["learner"]["scalingConfig"]["desiredSize"] = 1
        self.assertEqual(self.backend.wait("learner", 0, 1003)["count"], 0)

    def test_capacity_shortage_waits_for_actual_instances_despite_stale_health(self):
        group = self.service.groups["rollout"]
        group.update(status="DEGRADED", health={"issues": [CAPACITY_ISSUE]})
        original = self.service.describe_instances
        def acquire_later(**args):
            if self.clock() < 1002:
                return {"Reservations": []}
            return original(**args)
        self.service.describe_instances = acquire_later
        readiness = []
        def ready(role, count):
            readiness.append((role, count))
            return True
        self.assertEqual(self.backend.wait("rollout", 2, 1010, ready=ready)["count"], 2)
        self.assertEqual(self.clock(), 1002)
        self.assertEqual(readiness, [("rollout", 2)])
        self.assertFalse(self.service.calls)

    def test_capacity_shortage_keeps_original_deadline(self):
        self.service.groups["rollout"].update(
            status="DEGRADED", health={"issues": [CAPACITY_ISSUE]})
        self.service.describe_instances = lambda **args: {"Reservations": []}
        with self.assertRaisesRegex(TimeoutError, "capacity deadline expired"):
            self.backend.wait("rollout", 2, 1003)
        self.assertEqual(self.clock(), 1003)
        self.assertFalse(self.service.calls)

    def test_degraded_unknown_or_mixed_health_prevents_allocation(self):
        cases = [
            [], [{"code": "AsgInstanceLaunchFailures", "message": "AccessDenied"}],
            [{"code": "NodeCreationFailure", "message": "InsufficientInstanceCapacity"}],
            [{"code": "AsgInstanceLaunchFailures", "message": "NotInsufficientInstanceCapacity"}],
            [CAPACITY_ISSUE, {"code": "IamNodeRoleNotFound", "message": "Role missing"}],
            [{"code": "AsgInstanceLaunchFailures", "message": None}],
        ]
        for issues in cases:
            with self.subTest(issues=issues):
                self.service.groups["rollout"].update(status="DEGRADED", health={"issues": issues})
                with self.assertRaisesRegex(StoreError, "DEGRADED"):
                    self.backend.wait("rollout", 2, 1003)
                self.assertFalse(self.service.calls)

    def test_degraded_capacity_issue_does_not_allow_changing_target(self):
        group = self.service.groups["rollout"]
        group.update(status="DEGRADED", health={"issues": [CAPACITY_ISSUE]})
        group["scalingConfig"]["desiredSize"] = 0
        with self.assertRaisesRegex(StoreError, "DEGRADED"):
            self.backend.wait("rollout", 2, 1003)
        self.assertFalse(self.service.calls)

    def test_ray_readiness_is_required(self):
        with self.assertRaises(TimeoutError):
            self.backend.wait("learner", 1, 1003, ready=lambda *_: False)

    def test_slow_preflight_cannot_allocate_after_deadline(self):
        original = self.service.describe_capacity_reservations
        def delayed(**kwargs):
            self.clock.sleep(4)
            return original(**kwargs)
        self.service.describe_capacity_reservations = delayed
        with self.assertRaises(TimeoutError):
            self.backend.wait("learner", 1, 1003)
        self.assertFalse(self.service.calls)

    def test_stop_during_preflight_prevents_allocation(self):
        states = iter([False, True])
        with self.assertRaises(InterruptedError):
            self.backend.wait("learner", 1, 1003, aborted=lambda: next(states))
        self.assertFalse(self.service.calls)

    def test_eks_settings_check_cluster_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "settings.json"
            path.write_text(json.dumps(self.settings))
            self.assertEqual(load_settings(path)["backend"], "eks-capacity-block")
            self.settings["cluster_name"] = "other"
            path.write_text(json.dumps(self.settings))
            with self.assertRaises(StoreError):
                load_settings(path)


if __name__ == "__main__":
    unittest.main()
