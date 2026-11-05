"""Exercise the same lifecycle against plain On-Demand and reserved learners."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from test_on_demand_eks import Clock, Service, SETTINGS
from on_demand.cli import capacity_backend, load_settings
from on_demand.eks import EksCapacity, EksCapacityBlock, learner_capacity_mode
from on_demand.store import StoreError


class OrdinaryService(Service):
    def __init__(self, instance_type="g6.24xlarge"):
        super().__init__()
        self.instance_type = instance_type
        self.groups["learner"]["capacityType"] = "ON_DEMAND"
        self.groups["learner"]["instanceTypes"] = [instance_type]
        self.groups["learner"].pop("launchTemplate")
        self.instance_lifecycle = None
        self.template = {"InstanceType": instance_type}

    def describe_capacity_reservations(self, **kwargs):
        raise AssertionError("Ordinary On-Demand mode must not consult Capacity Blocks")

    def describe_launch_template_versions(self, **kwargs):
        return {"LaunchTemplateVersions": [{"LaunchTemplateData": copy.deepcopy(self.template)}]}

    def describe_instances(self, **kwargs):
        response = super().describe_instances(**kwargs)
        for reservation in response["Reservations"]:
            for instance in reservation["Instances"]:
                if instance["InstanceId"].startswith("i-learner-"):
                    instance["InstanceType"] = self.instance_type
                    # A plain instance may consume an open ODCR. That is not a
                    # Capacity Block or permission to target another market.
                    if self.instance_lifecycle:
                        instance["InstanceLifecycle"] = self.instance_lifecycle
        return response


class CapacityModeTests(unittest.TestCase):
    def ordinary(self, instance_type="g6.24xlarge", **changes):
        settings = copy.deepcopy(SETTINGS)
        settings.update(backend="eks", learner_instance_type=instance_type,
                        learner_capacity_mode="on-demand", learner_gpus=4)
        settings.pop("capacity_reservation_id")
        settings.update(changes)
        service, clock = OrdinaryService(instance_type), Clock()
        backend = EksCapacity({key: service for key in ("eks", "ec2", "autoscaling")},
                              settings, clock=clock, wall=clock, sleep=clock.sleep)
        return settings, service, clock, backend

    def test_g_learner_acquires_releases_and_reacquires_without_block(self):
        settings, service, clock, backend = self.ordinary()
        for count in (1, 0, 1):
            result = backend.wait("learner", count, clock() + 10)
            self.assertEqual(result["count"], count)
        self.assertEqual([c["scalingConfig"]["desiredSize"] for c in service.calls], [1, 0, 1])

    def test_ordinary_mode_is_not_hardcoded_to_g_family(self):
        _, _, _, backend = self.ordinary("p5e.48xlarge")
        self.assertEqual(backend.wait("learner", 1, 1010)["count"], 1)

    def test_infer_modes_and_preserve_old_class_import(self):
        settings, _, _, _ = self.ordinary()
        settings.pop("learner_capacity_mode")
        self.assertEqual(learner_capacity_mode(settings), "on-demand")
        self.assertEqual(learner_capacity_mode(SETTINGS), "capacity-block")
        self.assertIs(EksCapacityBlock, EksCapacity)

    def test_generic_backend_can_still_use_capacity_block(self):
        settings = dict(SETTINGS, backend="eks", learner_capacity_mode="capacity-block")
        clock, service = Clock(), Service()
        backend = EksCapacity({s: service for s in ("eks", "ec2", "autoscaling")},
                              settings, clock=clock, wall=clock, sleep=clock.sleep)
        self.assertEqual(backend.wait("learner", 1, 1010)["count"], 1)

    def test_conflicting_or_missing_reservation_rejected(self):
        for settings in (
            dict(SETTINGS, backend="eks", learner_capacity_mode="on-demand"),
            dict(SETTINGS, learner_capacity_mode="on-demand"),
            {**SETTINGS, "capacity_reservation_id": None},
            dict(SETTINGS, backend="eks", learner_capacity_mode="spot"),
        ):
            with self.subTest(settings=settings), self.assertRaises(StoreError):
                learner_capacity_mode(settings)

    def test_rollout_only_keeps_block_metadata_without_learner_reservation(self):
        settings = copy.deepcopy(SETTINGS)
        settings["nodegroups"].pop("learner")
        settings.pop("capacity_reservation_id")
        self.assertEqual(learner_capacity_mode(settings), "capacity-block")

    def test_wrong_capacity_market_prevents_positive_target(self):
        _, service, _, backend = self.ordinary()
        service.groups["learner"]["capacityType"] = "CAPACITY_BLOCK"
        with self.assertRaises(StoreError):
            backend.wait("learner", 1, 1010)
        self.assertFalse(service.calls)

    def test_ordinary_node_lifecycle_rejects_spot_or_block(self):
        for lifecycle in ("spot", "capacity-block"):
            _, service, _, backend = self.ordinary()
            service.groups["learner"]["scalingConfig"]["desiredSize"] = 1
            service.instance_lifecycle = lifecycle
            with self.subTest(lifecycle=lifecycle), self.assertRaises(StoreError):
                backend.wait("learner", 1, 1010)
            self.assertFalse(service.calls)

    def test_open_odcr_occupancy_does_not_require_capacity_block(self):
        _, service, _, backend = self.ordinary()
        # The fixture's EC2 instance has an open reservation ID. It is allowed;
        # ordinary operation makes no reservation API call.
        self.assertEqual(backend.wait("learner", 1, 1010)["count"], 1)

    def test_explicit_ordinary_launch_template_is_checked(self):
        _, service, _, backend = self.ordinary()
        service.groups["learner"]["launchTemplate"] = {"id": "lt-example", "version": "1"}
        self.assertEqual(backend.wait("learner", 1, 1010)["count"], 1)

    def test_ordinary_template_cannot_smuggle_another_market_or_target(self):
        for change in (
            {"InstanceMarketOptions": {"MarketType": "spot"}},
            {"InstanceMarketOptions": {"MarketType": "capacity-block"}},
            {"CapacityReservationSpecification": {"CapacityReservationTarget": {
                "CapacityReservationId": SETTINGS["capacity_reservation_id"]}}},
            {"InstanceType": "g6e.48xlarge"},
        ):
            _, service, _, backend = self.ordinary()
            service.groups["learner"]["launchTemplate"] = {"id": "lt-example", "version": "1"}
            service.template.update(change)
            with self.subTest(change=change), self.assertRaises(StoreError):
                backend.wait("learner", 1, 1010)
            self.assertFalse(service.calls)

    def test_release_does_not_require_positive_market_compatibility(self):
        _, service, _, backend = self.ordinary()
        service.groups["learner"].update(capacityType="CAPACITY_BLOCK")
        service.groups["learner"]["scalingConfig"]["desiredSize"] = 1
        service.instance_lifecycle = "capacity-block"
        self.assertEqual(backend.wait("learner", 0, 1010)["count"], 0)

    def test_slow_ordinary_preflight_cannot_allocate_after_deadline(self):
        _, service, clock, backend = self.ordinary()
        original = service.describe_nodegroup
        def delayed(**kwargs):
            clock.sleep(4)
            return original(**kwargs)
        service.describe_nodegroup = delayed
        with self.assertRaises(TimeoutError):
            backend.wait("learner", 1, 1003)
        self.assertFalse(service.calls)

    def test_cluster_upgrade_does_not_prevent_owned_zero_target(self):
        for changes in ({"status": "UPDATING"}, {"version": "1.36"}):
            _, service, _, backend = self.ordinary()
            service.groups["learner"]["scalingConfig"]["desiredSize"] = 1
            original = service.describe_cluster
            def changed(**kwargs):
                result = original(**kwargs)
                result["cluster"].update(changes)
                return result
            service.describe_cluster = changed
            with self.subTest(changes=changes):
                self.assertEqual(backend.wait("learner", 0, 1010)["count"], 0)
                with self.assertRaises(StoreError):
                    backend.wait("learner", 1, 1010)

    def test_slow_stop_check_prevents_late_positive_update(self):
        _, service, clock, backend = self.ordinary()
        calls = []
        def stopped():
            calls.append(True)
            if len(calls) == 2:
                clock.sleep(30)
            return False
        with self.assertRaises(TimeoutError):
            backend.wait("learner", 1, 1020, aborted=stopped)
        self.assertFalse(service.calls)

    def test_late_observation_readiness_or_emission_never_certifies_success(self):
        for boundary in ("instances", "ready", "emit"):
            _, service, clock, backend = self.ordinary()
            ready = None
            if boundary == "instances":
                original = service.describe_instances
                def late(**kwargs):
                    result = original(**kwargs)
                    clock.sleep(30)
                    return result
                service.describe_instances = late
            elif boundary == "ready":
                def ready(*args):
                    clock.sleep(30)
                    return True
            else:
                backend.emit = lambda *_: clock.sleep(30)
            with self.subTest(boundary=boundary), self.assertRaises(TimeoutError):
                backend.wait("learner", 0, 1020, ready=ready)
            self.assertFalse(service.calls)

    def test_generic_settings_and_backend_dispatch(self):
        settings, service, _, _ = self.ordinary()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "settings.json"
            path.write_text(json.dumps(settings))
            self.assertEqual(load_settings(path), settings)
        with patch("on_demand.cli.capacity_client", return_value={
                key: service for key in ("eks", "ec2", "autoscaling")}):
            self.assertIsInstance(capacity_backend(settings), EksCapacity)


if __name__ == "__main__":
    unittest.main()
