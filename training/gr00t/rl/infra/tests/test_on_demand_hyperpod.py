import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "docker"))
from on_demand.hyperpod import HyperPod, group_request
from on_demand.store import StoreError


ARN = "arn:aws:sagemaker:us-east-2:123456789012:cluster/test-cluster"
EKS = "arn:aws:eks:us-east-2:123456789012:cluster/test-eks"
ROLE = "arn:aws:iam::123456789012:role/test-role"


class Clock:
    def __init__(self):
        self.now = 0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


class Service:
    def __init__(self):
        self.calls = []
        self.remaining_node = False
        self.response = {
            "ClusterArn": ARN, "ClusterName": "test-cluster", "ClusterStatus": "InService",
            "NodeProvisioningMode": "Continuous", "Orchestrator": {"Eks": {"ClusterArn": EKS}},
            "InstanceGroups": [self.group("learner", 1, "ml.g6.24xlarge"),
                               self.group("rollout", 2, "ml.g6e.8xlarge")],
        }

    @staticmethod
    def group(name, count, instance):
        return {
            "InstanceGroupName": name, "InstanceType": instance,
            "CurrentCount": count, "TargetCount": count, "MinCount": 0,
            "CurrentImageId": "ami-0123456789abcdef0", "DesiredImageId": "ami-0123456789abcdef0",
            "ExecutionRole": ROLE,
            "LifeCycleConfig": {"SourceS3Uri": "s3://example-bucket/lifecycle", "OnCreate": "on_create.sh"},
            "KubernetesConfig": {"CurrentLabels": {"node-role": name},
                                 "DesiredLabels": {"node-role": name},
                                 "CurrentTaints": [], "DesiredTaints": []},
        }

    def describe_cluster(self, **request):
        self.calls.append(("describe", request))
        return copy.deepcopy(self.response)

    def update_cluster(self, **request):
        self.calls.append(("update", request))
        group = request["InstanceGroups"][0]
        for current in self.response["InstanceGroups"]:
            if current["InstanceGroupName"] == group["InstanceGroupName"]:
                current["CurrentCount"] = current["TargetCount"] = group["InstanceCount"]
        return {"ClusterArn": ARN}

    def list_cluster_nodes(self, **request):
        name = request["InstanceGroupNameContains"]
        group = next(g for g in self.response["InstanceGroups"] if g["InstanceGroupName"] == name)
        count = group["CurrentCount"]
        if self.remaining_node and name == "learner":
            count = max(count, 1)
        return {"ClusterNodeSummaries": [
            {"InstanceGroupName": name, "InstanceId": f"i-test-{i}",
             "InstanceStatus": {"Status": "Running"}}
            for i in range(count)
        ]}


class HyperPodContracts(unittest.TestCase):
    def setUp(self):
        self.service, self.clock = Service(), Clock()
        self.settings = {
            "cluster_arn": ARN, "cluster_name": "test-cluster", "eks_cluster_arn": EKS,
            "image_id": "ami-0123456789abcdef0", "learner_instance_type": "ml.g6.24xlarge",
            "rollout_instance_type": "ml.g6e.8xlarge", "rollout_workers": 2, "poll_seconds": 1,
        }
        self.backend = HyperPod(self.service, self.settings, clock=self.clock, sleep=self.clock.sleep)

    def test_release_changes_only_target_group_and_preserves_settings(self):
        result = self.backend.wait("learner", 0, 10, ready=lambda group, count: True)
        self.assertEqual(result["count"], 0)
        request = next(data for kind, data in self.service.calls if kind == "update")
        self.assertEqual(request["ClusterName"], ARN)
        self.assertEqual(len(request["InstanceGroups"]), 1)
        group = request["InstanceGroups"][0]
        self.assertEqual(group["ImageId"], self.settings["image_id"])
        self.assertEqual(group["ExecutionRole"], ROLE)
        self.assertEqual(group["LifeCycleConfig"]["OnCreate"], "on_create.sh")
        self.assertEqual(group["KubernetesConfig"], {"Labels": {"node-role": "learner"}, "Taints": []})
        self.assertNotIn("CurrentCount", group)
        self.assertEqual(self.service.response["InstanceGroups"][1]["TargetCount"], 2)

    def test_zero_count_does_not_hide_remaining_nodes(self):
        self.service.remaining_node = True
        with self.assertRaises(TimeoutError):
            self.backend.wait("learner", 0, 3)
        self.assertEqual(self.clock.now, 3)

    def test_ray_readiness_is_also_required(self):
        with self.assertRaises(TimeoutError):
            self.backend.wait("learner", 1, 3, ready=lambda group, count: False)
        self.assertFalse(any(kind == "update" for kind, _ in self.service.calls))

    def test_reserved_capacity_is_rejected_for_acquisition(self):
        self.service.response["InstanceGroups"][0]["TrainingPlanArn"] = "reserved"
        with self.assertRaises(StoreError):
            self.backend.wait("learner", 1, 3)
        self.assertFalse(any(kind == "update" for kind, _ in self.service.calls))

    def test_empty_group_can_have_only_a_desired_image(self):
        group = self.service.response["InstanceGroups"][0]
        group["CurrentCount"] = group["TargetCount"] = 0
        del group["CurrentImageId"]
        self.backend.compatible(group, "learner")
        group["CurrentCount"] = 1
        with self.assertRaises(StoreError):
            self.backend.compatible(group, "learner")

    def test_transport_error_retries_within_original_deadline(self):
        from botocore.exceptions import EndpointConnectionError
        normal = self.service.describe_cluster
        calls = []
        def describe(**kwargs):
            calls.append(kwargs)
            if len(calls) == 1:
                raise EndpointConnectionError(endpoint_url="https://example.invalid")
            return normal(**kwargs)
        self.service.describe_cluster = describe
        self.backend.wait("learner", 0, 5)
        self.assertGreaterEqual(len(calls), 2)
        self.assertLess(self.clock.now, 5)

    def test_denied_request_is_not_mistaken_for_absence(self):
        from botocore.exceptions import ClientError
        def denied(**kwargs):
            raise ClientError({"Error": {"Code": "AccessDeniedException"}}, "DescribeCluster")
        self.service.describe_cluster = denied
        with self.assertRaises(ClientError):
            self.backend.wait("learner", 0, 5)
        self.assertEqual(self.clock.now, 0)

    def test_wrong_deployment_is_not_modified(self):
        self.service.response["Orchestrator"]["Eks"]["ClusterArn"] = "another"
        with self.assertRaises(StoreError):
            self.backend.wait("learner", 0, 3)
        self.assertFalse(any(kind == "update" for kind, _ in self.service.calls))

    def test_stop_prevents_new_acquisition(self):
        with self.assertRaises(InterruptedError):
            self.backend.wait("learner", 1, 3, aborted=lambda: True)
        self.assertEqual(self.service.calls, [])

    def test_request_matches_installed_aws_service_model(self):
        from botocore.session import get_session
        from botocore.validate import validate_parameters
        shape = get_session().get_service_model("sagemaker").operation_model("UpdateCluster").input_shape
        request = {"ClusterName": ARN,
                   "InstanceGroups": [group_request(self.service.response["InstanceGroups"][0], 0)]}
        validate_parameters(request, shape)

    def test_response_fixture_matches_describe_model(self):
        from botocore.session import get_session
        from botocore.validate import validate_parameters
        model = get_session().get_service_model("sagemaker")
        shape = model.operation_model("DescribeCluster").output_shape.members["InstanceGroups"].member
        validate_parameters(self.service.response["InstanceGroups"][0], shape)

    def test_desired_empty_taints_are_preserved(self):
        detail = self.service.response["InstanceGroups"][0]
        detail["KubernetesConfig"]["CurrentTaints"] = [
            {"Key": "old", "Value": "true", "Effect": "NoSchedule"}]
        request = group_request(detail, 0)
        self.assertEqual(request["KubernetesConfig"]["Taints"], [])
        detail["KubernetesConfig"]["DesiredLabels"] = {}
        with self.assertRaises(StoreError):
            self.backend.compatible(detail, "learner")


if __name__ == "__main__":
    unittest.main()
