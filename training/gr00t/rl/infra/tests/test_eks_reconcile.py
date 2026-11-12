"""Node release, size reconciliation and stale-pod checks. All cloud and cluster responses are fixtures."""
from contextlib import ExitStack
import copy
import io
import json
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
import eval_checkpoint

ACCOUNT = "123456789012"
ENV = {"AWS_REGION": "us-east-2", "CDK_DEFAULT_ACCOUNT": ACCOUNT, "EKS_STACK_NAME": "ExampleStack",
       "EKS_CLUSTER_NAME": "example"}
DEPLOY_ENV = {**ENV, "VPC_ID": "vpc-example", "S3_DATA_BUCKET": "example-training-data",
              "IMAGE_URI": f"{ACCOUNT}.dkr.ecr.us-east-2.amazonaws.com/example:tag",
              "FSX_SUBNET_ID": "subnet-example", "EKS_NODE_AMI_RELEASE": "1.35.7-20260903",
              "TRAIN_RUN_ID": "run-2"}
KUBECONFIG = f"aws eks update-kubeconfig --name example --region us-east-2 --role-arn arn:aws:iam::{ACCOUNT}:role/example"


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


class SizeTests(unittest.TestCase):
    def test_drifted_group_is_raised_and_no_group_is_lowered(self):
        cloud = Cloud({"learner": (0, 1, "learner"), "rollout": (2, 2, "rollout"), "eval": (1, 1, "eval-learner")},
                      template={"learner": 1, "rollout": 2, "eval": 0})
        with ExitStack() as stack:
            output = frozen(stack)
            eks_reconcile.reconcile_sizes(release_settings(), cloud.aws)
        self.assertEqual(cloud.calls, [("learner", 1)])
        self.assertEqual(cloud.groups["eval"]["desired"], 1)
        self.assertIn("learner: desired size 0 -> 1", output.getvalue())
        self.assertIn("rollout: desired size 2 satisfies the template (2)", output.getvalue())

    def test_busy_group_is_retried_and_unusable_templates_are_refused(self):
        cloud = Cloud({"rollout": (0, 2, "rollout")}, template={"rollout": 2})
        busy = ClientError({"Error": {"Code": "ResourceInUseException", "Message": "busy"}}, "UpdateNodegroupConfig")
        attempts = []

        def update(**kw):
            attempts.append(kw)
            if len(attempts) == 1:
                raise busy
            return cloud.update(**kw)
        cloud.eks.update_nodegroup_config.side_effect = update
        with ExitStack() as stack:
            frozen(stack)
            eks_reconcile.reconcile_sizes(release_settings(), cloud.aws)
            self.assertEqual((len(attempts), cloud.groups["rollout"]["desired"]), (2, 2))
            cloud.groups["rollout"].update(desired=0, maximum=1)
            with self.assertRaisesRegex(RuntimeError, "at most 1"):
                eks_reconcile.reconcile_sizes(release_settings(), cloud.aws)
            cloud.cloudformation.get_paginator.return_value.paginate.return_value = [{"StackResourceSummaries": [
                {"LogicalResourceId": "Grouprollout", "ResourceType": "AWS::EKS::Nodegroup",
                 "PhysicalResourceId": "another/rollout"}]}]
            with self.assertRaisesRegex(RuntimeError, "Cannot determine"):
                eks_reconcile.reconcile_sizes(release_settings(), cloud.aws)
        self.assertEqual(len(attempts), 2)


def container(name, gpus, env):
    resources = {"limits": {"cpu": "32", **({"nvidia.com/gpu": gpus} if gpus else {})}}
    return {"name": name, "resources": resources, "env": [{"name": key, "value": value} for key, value in env.items()]}


def raycluster(role="learner", gpus="8", extension="rlinf_ext", run="run-2"):
    head = {"nodeSelector": {"node-role": role},
            "containers": [container("ray-head", gpus, {"RLINF_EXT_MODULE": extension, "TRAIN_RUN_ID": run, "EVAL_CKPT": ""})]}
    worker = {"nodeSelector": {"node-role": "rollout"},
              "containers": [container("ray-worker", "1", {"RLINF_EXT_MODULE": extension})]}
    return {"spec": {"headGroupSpec": {"template": {"spec": head}},
                     "workerGroupSpecs": [{"groupName": "rollout-workers", "template": {"spec": worker}}]}}


def pod(name, template, kind="head", group="headgroup", **metadata):
    spec = copy.deepcopy(template)
    # The operator and the API server add fields that no template defines.
    spec["containers"][0]["env"] += [{"name": "RAY_CLUSTER_NAME", "value": "gr00t-rl-training"},
                                     {"name": "KUBERAY_GEN_RAY_START_CMD", "value": "ray start"}]
    spec["containers"][0]["env"] = [item for item in spec["containers"][0]["env"] if item["value"] != ""] + [{"name": "EVAL_CKPT"}]
    spec["nodeSelector"]["topology.kubernetes.io/zone"] = "example-zone"
    spec["containers"].append({"name": "sidecar"})
    return {"metadata": {"name": name, "uid": "uid-" + name, **metadata,
                         "labels": {"ray.io/cluster": "gr00t-rl-training", "ray.io/node-type": kind, "ray.io/group": group}},
            "spec": spec}


class Kubernetes:
    """kubectl stand-in: deleted pods disappear unless they are held back."""

    def __init__(self, cluster, pods, hold=False):
        self.cluster, self.pods, self.hold, self.deleted, self.commands = cluster, list(pods), hold, [], []

    def run(self, command, **kw):
        self.commands.append((command, kw))
        verb = command[command.index("training") + 1:]
        if verb[:2] == ["get", "raycluster"]:
            return NS(returncode=0, stdout=json.dumps(self.cluster) if self.cluster else "", stderr="")
        if verb[:2] == ["get", "pods"]:
            return NS(returncode=0, stdout=json.dumps({"items": self.pods}), stderr="")
        if verb[:2] == ["delete", "pod"]:
            self.deleted.append(verb[2])
            if not self.hold:
                self.pods = [item for item in self.pods if item["metadata"]["name"] != verb[2]]
            return NS(returncode=0, stdout="", stderr="")
        raise AssertionError(command)


def reconcile(kubernetes, timeout=180):
    with ExitStack() as stack:
        output = frozen(stack)
        stack.enter_context(patch.object(eks_reconcile.subprocess, "run", side_effect=kubernetes.run))
        try:
            eks_reconcile.reconcile_pods("/unused/kubeconfig", {"EXAMPLE": "1"}, timeout)
        finally:
            kubernetes.output = output.getvalue()


class PodTests(unittest.TestCase):
    def test_each_template_difference_deletes_only_the_outdated_pod(self):
        current = raycluster()
        worker = pod("worker", current["spec"]["workerGroupSpecs"][0]["template"]["spec"], "worker", "rollout-workers")
        for stale, reason in (
            (raycluster(role="eval-learner"), "nodeSelector node-role=eval-learner (RayCluster: learner)"),
            (raycluster(gpus="1"), "nvidia.com/gpu limit 1 (RayCluster: 8)"),
            (raycluster(gpus=None), "nvidia.com/gpu limit 0 (RayCluster: 8)"),
            (raycluster(run="run-1"), "env TRAIN_RUN_ID=run-1 (RayCluster: run-2)"),
            (raycluster(extension="gr00t_eval_ext"), "env RLINF_EXT_MODULE=gr00t_eval_ext (RayCluster: rlinf_ext)"),
        ):
            with self.subTest(reason=reason):
                kubernetes = Kubernetes(current, [pod("head", stale["spec"]["headGroupSpec"]["template"]["spec"]), worker])
                reconcile(kubernetes)
                self.assertEqual(kubernetes.deleted, ["head"])
                self.assertIn(f"Deleting outdated pod head: {reason}", kubernetes.output)
                self.assertIn("1 present, 1 outdated deleted", kubernetes.output)
        removed = pod("learner", current["spec"]["headGroupSpec"]["template"]["spec"], "worker", "learner-workers")
        kubernetes = Kubernetes(current, [removed, worker])
        reconcile(kubernetes)
        self.assertEqual(kubernetes.deleted, ["learner"])

    def test_matching_pods_with_operator_additions_are_kept(self):
        current = raycluster()
        pods = [pod("head", current["spec"]["headGroupSpec"]["template"]["spec"]),
                pod("worker", current["spec"]["workerGroupSpecs"][0]["template"]["spec"], "worker", "rollout-workers"),
                pod("other", {"nodeSelector": {}, "containers": [container("job", None, {})]}, "submitter", "none")]
        kubernetes = Kubernetes(current, pods)
        reconcile(kubernetes)
        self.assertEqual(kubernetes.deleted, [])
        self.assertIn("3 present, 0 outdated deleted", kubernetes.output)
        for command, options in kubernetes.commands:
            self.assertEqual(command[:6], ["kubectl", "--kubeconfig", "/unused/kubeconfig", "--request-timeout=20s", "-n", "training"])
            self.assertEqual((options["env"], options["timeout"]), ({"EXAMPLE": "1"}, 30))

    def test_absent_cluster_and_empty_pod_list_are_no_ops(self):
        for kubernetes in (Kubernetes(None, []), Kubernetes(raycluster(), [])):
            reconcile(kubernetes)
            self.assertEqual(kubernetes.deleted, [])
        self.assertIn("0 present, 0 outdated deleted", kubernetes.output)

    def test_timeout_reports_remaining_pods_and_api_failures(self):
        stale = pod("head", raycluster(run="run-1")["spec"]["headGroupSpec"]["template"]["spec"])
        kubernetes = Kubernetes(raycluster(), [stale], hold=True)
        with self.assertRaisesRegex(RuntimeError, r"1 RayCluster pod\(s\) still differ.*kubectl -n training delete pod head \(after 60s\)"):
            reconcile(kubernetes, 60)
        self.assertEqual(kubernetes.deleted, ["head"])  # One request; later rounds only wait.
        terminating = Kubernetes(raycluster(), [dict(stale, metadata={**stale["metadata"], "deletionTimestamp": "set"})], hold=True)
        # A pod whose deletion is already accepted is not a failure: it can
        # outlive the wait while its node finishes pulling the image.
        reconcile(terminating, 10)
        self.assertEqual(terminating.deleted, [])
        with ExitStack() as stack:
            frozen(stack)
            stack.enter_context(patch.object(eks_reconcile.subprocess, "run",
                                             return_value=NS(returncode=1, stdout="", stderr="Unauthorized")))
            with self.assertRaisesRegex(RuntimeError, "could not be checked: kubectl get failed: Unauthorized"):
                eks_reconcile.reconcile_pods("/unused", {}, 10)


class WrapperTests(unittest.TestCase):
    def deploy(self, arguments, after=None, environment=DEPLOY_ENV):
        cloud = Cloud({"learner": (0, 1, "learner")}, template={"learner": 1})
        aws = {**cloud.aws, "ec2": Mock(), "fsx": Mock(), "ecr": Mock()}
        events = []
        with ExitStack() as stack:
            stack.enter_context(patch.dict(os.environ, environment, clear=True))
            stack.enter_context(patch.object(deploy_eks.boto3, "client", side_effect=lambda service, **kw: aws[service]))
            stack.enter_context(patch.object(deploy_eks.runbook_preflight, "check_cdk"))
            stack.enter_context(patch.object(deploy_eks.eks_preflight, "training_shape", return_value=None))
            stack.enter_context(patch("eval_checkpoint.pin_image", return_value=environment["IMAGE_URI"]))
            stack.enter_context(patch.object(deploy_eks.eks_preflight, "image_and_addons",
                                             return_value={"ImageId": "ami-fixture", "Name": "fixture"}))
            # A first deployment: the stack is absent before the deploy command runs.
            stack.enter_context(patch.object(deploy_eks.eks_preflight, "existing", return_value=None))
            stack.enter_context(patch.object(deploy_eks.subprocess, "run",
                                             side_effect=lambda command, **kw: events.append(command[:2])))
            stack.enter_context(patch.object(eks_reconcile, "reconcile_sizes", side_effect=lambda *a, **kw: events.append("sizes")))
            stack.enter_context(patch.object(eks_reconcile, "reconcile_pods", side_effect=after or (lambda *a, **kw: events.append("pods"))))
            output = stack.enter_context(patch("sys.stdout", new_callable=io.StringIO))
            try:
                deploy_eks.main(arguments)
            finally:
                self.output = output.getvalue()
        return events

    def test_provisioning_reconciles_sizes_then_pods_after_the_deployment(self):
        events = self.deploy(["--execute", "--provision-nodes"])
        self.assertEqual(events, [["cdk", "deploy"], "sizes", ["aws", "eks"], "pods"])
        self.assertIn("TRAIN_RUN_ID=run-2 starts only as a new run", self.output)

    def test_preview_and_foundation_deployments_do_not_reconcile(self):
        self.assertEqual(self.deploy(["--provision-nodes"]), [])
        self.assertEqual(self.deploy(["--execute"]), [["cdk", "deploy"]])
        self.assertEqual(self.deploy(["--execute", "--context", "mode=eval"]), [["cdk", "deploy"]])
        self.assertNotIn("TRAIN_RUN_ID=", self.output)
        with self.assertRaisesRegex(ValueError, "omit --provision-nodes"):
            self.deploy(["--execute", "--provision-nodes"], environment={
                **DEPLOY_ENV, "LEARNER_LIFECYCLE": "on-demand", "CONTROL_NODE_AMI_RELEASE": "1.35.7-20260903"})

    def test_failed_reconciliation_reports_that_the_stack_was_deployed(self):
        def fail(*a, **kw):
            raise RuntimeError("1 RayCluster pod(s) still differ")
        with self.assertRaisesRegex(RuntimeError, r"stack deployment succeeded, but.*1 RayCluster pod\(s\) still differ"):
            self.deploy(["--execute", "--provision-nodes"], after=fail)

    def test_managed_evaluation_deploys_idle_stack_without_the_wrapper(self):
        a = eval_checkpoint.settings(["--backend", "eks", "--model-path", "/mnt/fsx/models/test"], env={
            "EKS_STACK_NAME": "ExampleStack", "EKS_CLUSTER_NAME": "example",
            "KUBERNETES_VERSION": "1.35", "EKS_NODE_AMI_RELEASE": "1.35.7-20260903"})
        command = eval_checkpoint.deploy_command(a)
        self.assertIn("provision_nodes=false", command)
        self.assertFalse(any("deploy-eks" in part or "deploy_eks" in part for part in command))


if __name__ == "__main__":
    unittest.main()
