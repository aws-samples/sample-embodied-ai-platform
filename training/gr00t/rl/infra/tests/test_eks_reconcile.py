"""Node release checks. All cloud responses are fixtures."""
from contextlib import ExitStack
import io
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

from botocore.exceptions import ClientError

INFRA = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(INFRA))
import deploy_eks
import eks_reconcile

ACCOUNT = "123456789012"
ENV = {"AWS_REGION": "us-east-2", "CDK_DEFAULT_ACCOUNT": ACCOUNT, "EKS_STACK_NAME": "ExampleStack",
       "EKS_CLUSTER_NAME": "example"}


class Cloud:
    """EKS, Auto Scaling and CloudFormation state for one stack-owned cluster."""

    def __init__(self, groups, template=None, terminate=True, owner="example"):
        self.groups = {name: dict(desired=desired, minimum=0, maximum=maximum, role=role,
                                  instances=[f"i-{name}{index}" for index in range(desired)])
                       for name, (desired, maximum, role) in groups.items()}
        self.template, self.terminate, self.owner, self.calls = template or {}, terminate, owner, []
        self.eks, self.autoscaling, self.cloudformation, self.sts = Mock(), Mock(), Mock(), Mock()
        self.sts.get_caller_identity.return_value = {"Account": ACCOUNT}
        self.eks.describe_cluster.return_value = {"cluster": {"status": "ACTIVE", "version": "1.35"}}
        self.eks.get_paginator.return_value.paginate.return_value = [{"nodegroups": list(self.groups)}]
        self.eks.describe_nodegroup.side_effect = self.describe_nodegroup
        self.eks.update_nodegroup_config.side_effect = self.update
        self.eks.describe_update.return_value = {"update": {"status": "Successful"}}
        self.autoscaling.describe_auto_scaling_groups.side_effect = self.scaling
        self.cloudformation.describe_stacks.side_effect = lambda **kw: {"Stacks": [{
            "StackStatus": "UPDATE_COMPLETE", "Outputs": [
                {"OutputKey": "ClusterName", "OutputValue": self.owner},
                {"OutputKey": "KubeconfigCommand", "OutputValue": KUBECONFIG}]}]}
        self.cloudformation.get_template.side_effect = lambda **kw: {"TemplateBody": {"Resources": {
            **{"Group" + name: {"Type": "AWS::EKS::Nodegroup", "Properties": {"ScalingConfig": {"DesiredSize": size}}}
               for name, size in self.template.items()},
            "Bucket": {"Type": "AWS::S3::Bucket", "Properties": {}}}}}
        self.cloudformation.get_paginator.return_value.paginate.return_value = [{"StackResourceSummaries": [
            {"LogicalResourceId": "Group" + name, "ResourceType": "AWS::EKS::Nodegroup",
             "PhysicalResourceId": "example/" + name} for name in self.template]}]
        self.aws = {"sts": self.sts, "eks": self.eks, "autoscaling": self.autoscaling,
                    "cloudformation": self.cloudformation}

    def describe_nodegroup(self, clusterName, nodegroupName):
        group = self.groups[nodegroupName]
        return {"nodegroup": {"labels": {"node-role": group["role"]},
                              "scalingConfig": {"minSize": group["minimum"], "maxSize": group["maximum"],
                                                "desiredSize": group["desired"]},
                              "resources": {"autoScalingGroups": [{"name": "asg-" + nodegroupName}]}}}

    def update(self, clusterName, nodegroupName, scalingConfig):
        self.calls.append((nodegroupName, scalingConfig["desiredSize"]))
        group = self.groups[nodegroupName]
        group["desired"] = scalingConfig["desiredSize"]
        if self.terminate:
            group["instances"] = group["instances"][:group["desired"]]
        return {"update": {"id": "update-" + nodegroupName}}

    def scaling(self, AutoScalingGroupNames):
        group = self.groups[AutoScalingGroupNames[0].removeprefix("asg-")]
        return {"AutoScalingGroups": [{"DesiredCapacity": group["desired"],
                                       "Instances": [{"InstanceId": value} for value in group["instances"]]}]}


def release_settings(timeout=900):
    return NS(cluster="example", stack="ExampleStack", release_timeout=timeout)


class Clock:
    """Monotonic time that advances only when the code under test sleeps."""

    def __init__(self):
        self.now = 0.0

    def sleep(self, seconds):
        self.now += seconds


def frozen(stack):
    clock = Clock()
    stack.enter_context(patch.object(time, "monotonic", side_effect=lambda: clock.now))
    stack.enter_context(patch.object(time, "sleep", side_effect=clock.sleep))
    return stack.enter_context(patch("sys.stdout", new_callable=io.StringIO))


class ReleaseTests(unittest.TestCase):
    def test_release_scales_every_active_group_and_waits_for_empty_groups(self):
        cloud = Cloud({"learner": (1, 1, "learner"), "rollout": (2, 2, "rollout"), "eval": (0, 1, "eval-learner")})
        cloud.terminate = False
        polls = []

        def scaling(AutoScalingGroupNames):
            polls.append(AutoScalingGroupNames[0])
            if len(polls) == 4:  # Instances disappear only after the first verification round.
                for group in cloud.groups.values():
                    group["instances"] = []
            return cloud.scaling(AutoScalingGroupNames)
        cloud.autoscaling.describe_auto_scaling_groups.side_effect = scaling
        with ExitStack() as stack:
            output = frozen(stack)
            eks_reconcile.release(release_settings(), cloud.aws)
        self.assertEqual(cloud.calls, [("learner", 0), ("rollout", 0)])
        self.assertGreater(len(polls), 3)
        self.assertIn("learner: desired size 1 -> 0", output.getvalue())
        self.assertIn("eval: desired size already 0", output.getvalue())
        self.assertIn("All node groups are empty", output.getvalue())
        cloud.cloudformation.update_stack.assert_not_called()

    def test_release_timeout_names_what_is_still_running(self):
        cloud = Cloud({"learner": (1, 1, "learner"), "rollout": (0, 2, "rollout")}, terminate=False)
        with ExitStack() as stack:
            frozen(stack)
            with self.assertRaisesRegex(RuntimeError, r"not confirmed within 60s.*learner: desired size 0, instances i-learner0"):
                eks_reconcile.release(release_settings(60), cloud.aws)
        with ExitStack() as stack:
            stack.enter_context(patch.dict(os.environ, ENV, clear=True))
            stack.enter_context(patch.object(deploy_eks.boto3, "client", side_effect=lambda service, **kw: cloud.aws[service]))
            run = stack.enter_context(patch.object(deploy_eks.subprocess, "run"))
            frozen(stack)
            with self.assertRaisesRegex(RuntimeError, "still present"):
                deploy_eks.main(["--release-nodes", "--execute", "--release-timeout", "30"])
            run.assert_not_called()

    def test_release_preview_creates_no_clients_and_needs_only_names(self):
        with ExitStack() as stack:
            stack.enter_context(patch.dict(os.environ, ENV, clear=True))
            client = stack.enter_context(patch.object(deploy_eks.boto3, "client", side_effect=AssertionError("No AWS clients allowed")))
            check = stack.enter_context(patch.object(deploy_eks.runbook_preflight, "check_cdk"))
            run = stack.enter_context(patch.object(deploy_eks.subprocess, "run"))
            output = stack.enter_context(patch("sys.stdout", new_callable=io.StringIO))
            deploy_eks.main(["--release-nodes"])
            client.assert_not_called(); check.assert_not_called(); run.assert_not_called()
        self.assertIn("DRY-RUN: release the nodes of cluster example (stack ExampleStack)", output.getvalue())
        for arguments in (["--provision-nodes"], ["--upgrade"], ["--force"], ["--release-timeout", "0"]):
            with self.subTest(arguments=arguments), self.assertRaises(ValueError):
                deploy_eks.settings(["--release-nodes", *arguments], ENV)

    def test_release_refuses_foreign_or_changing_stacks_and_controller_owned_clusters(self):
        foreign = Cloud({"learner": (1, 1, "learner")}, owner="another")
        with self.assertRaisesRegex(RuntimeError, "does not own"):
            eks_reconcile.release(release_settings(), foreign.aws)
        missing = Cloud({"learner": (1, 1, "learner")})
        missing.cloudformation.describe_stacks.side_effect = ClientError(
            {"Error": {"Code": "ValidationError", "Message": "Stack does not exist"}}, "DescribeStacks")
        with self.assertRaisesRegex(RuntimeError, "must both exist"):
            eks_reconcile.release(release_settings(), missing.aws)
        busy = Cloud({"learner": (1, 1, "learner")})
        busy.cloudformation.describe_stacks.side_effect = lambda **kw: {"Stacks": [{"StackStatus": "UPDATE_IN_PROGRESS"}]}
        with self.assertRaisesRegex(RuntimeError, "UPDATE_IN_PROGRESS"):
            eks_reconcile.release(release_settings(), busy.aws)
        controlled = Cloud({"control": (1, 1, "on-demand-control"), "learner": (1, 1, "learner")})
        with self.assertRaisesRegex(RuntimeError, "controller owns GPU allocation"):
            eks_reconcile.release(release_settings(), controlled.aws)
        for cloud in (foreign, missing, busy, controlled):
            cloud.eks.update_nodegroup_config.assert_not_called()


if __name__ == "__main__":
    unittest.main()
