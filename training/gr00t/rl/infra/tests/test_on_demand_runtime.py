"""Offline infrastructure checks for the optional learner lifecycle."""
import json
import os
import subprocess
import tempfile
from pathlib import Path
import sys
import unittest

INFRA = Path(__file__).resolve().parents[1]

ACCOUNT = "1" * 12

REGION = "us-east-2"

VPC = "vpc-" + "1" * 17

SUBNET = "subnet-" + "2" * 17

AMI = "ami-" + "3" * 17

IMAGE = f"{ACCOUNT}.dkr.ecr.{REGION}.amazonaws.com/example@sha256:" + "a" * 64

def cached_network():
    groups = []
    for kind, offset in [("Private", 2), ("Public", 4)]:
        groups.append({
            "name": kind,
            "type": kind,
            "subnets": [{
                "subnetId": "subnet-" + str(offset + index) * 17,
                "cidr": f"10.0.{offset + index}.0/24",
                "availabilityZone": REGION + suffix,
                "routeTableId": "rtb-" + str(offset + index) * 17,
            } for index, suffix in enumerate(("a", "b"))],
        })
    key = (
        f"vpc-provider:account={ACCOUNT}:filter.vpc-id={VPC}:"
        f"region={REGION}:returnAsymmetricSubnets=true"
    )
    return {
        f"availability-zones:account={ACCOUNT}:region={REGION}":
            [REGION + "a", REGION + "b"],
        key: {
            "vpcId": VPC,
            "vpcCidrBlock": "10.0.0.0/16",
            "ownerAccountId": ACCOUNT,
            "availabilityZones": [],
            "subnetGroups": groups,
        },
    }

def compute_context(backend="hyperpod-eks", **overrides):
    return {
        "compute_backend": backend,
        "vpc_id": VPC,
        "s3_data_bucket": "example-training-data",
        "image_uri": IMAGE,
        "fsx_subnet_id": SUBNET,
        "kubernetes_version": "1.35",
        "node_ami_release": "1.35.7-20260903",
        "hyperpod_ami_id": AMI,
        **overrides,
    }

def run_app(context, infra=INFRA):
    with tempfile.TemporaryDirectory(prefix="rl-cdk-test-") as directory:
        output = Path(directory)
        env = {
            key: value for key, value in os.environ.items()
            if not key.startswith(("AWS_", "CDK_")) and key != "PYTHONPATH"
        }
        env.update({
            "AWS_REGION": REGION,
            "AWS_DEFAULT_REGION": REGION,
            "CDK_DEFAULT_REGION": REGION,
            "CDK_DEFAULT_ACCOUNT": ACCOUNT,
            "AWS_EC2_METADATA_DISABLED": "true",
            "CDK_CONTEXT_JSON": json.dumps({**cached_network(), **context}),
            "CDK_OUTDIR": str(output),
        })
        process = subprocess.run(
            [sys.executable, "-B", "app.py"], cwd=infra, env=env,
            capture_output=True, text=True, timeout=90,
        )
        templates = {
            path.name.removesuffix(".template.json"): json.loads(path.read_text())
            for path in output.glob("*.template.json")
        }
        manifest = output / "manifest.json"
        missing = json.loads(manifest.read_text()).get("missing", []) if manifest.exists() else []
        return process, templates, missing


def manifests(resources):
    for resource in resources.values():
        if resource["Type"] == "Custom::AWSCDK-EKS-KubernetesResource":
            value = resource["Properties"]["Manifest"]
            # Token-bearing manifests use Fn::Join. The tokens are opaque here.
            if isinstance(value, dict):
                value = "".join(x if isinstance(x, str) else "TOKEN"
                                for x in value["Fn::Join"][1])
            yield from json.loads(value)


def control_node_role(resources):
    node = next(r["Properties"] for r in resources.values()
                if r["Type"] == "AWS::EKS::Nodegroup"
                and r["Properties"].get("Labels", {}).get("node-role") == "on-demand-control")
    return resources[node["NodeRole"]["Fn::GetAtt"][0]]["Properties"]


class OnDemandRuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.resources = {}
        for create in ("false", "true"):
            process, templates, missing = run_app(compute_context(
                learner_lifecycle="on-demand", control_node_ami_release="1.35.7-20260903",
                resource_profile="small-node", learner_instance_type="ml.g6.24xlarge",
                create_hyperpod_cluster=create,
            ))
            if process.returncode or missing:
                raise AssertionError(process.stderr + str(missing))
            cls.resources[create] = templates["GR00TRLHyperPodEKSStack"]["Resources"]

    def test_both_passes_separate_cpu_head_from_gpu_workers(self):
        for resources in self.resources.values():
            objects = list(manifests(resources))
            ray = next(m for m in objects if m["kind"] == "RayCluster")
            head = ray["spec"]["headGroupSpec"]
            self.assertEqual(head["rayStartParams"]["num-gpus"], "0")
            pod = head["template"]["spec"]
            self.assertEqual(pod["nodeSelector"], {"node-role": "on-demand-control"})
            self.assertEqual(pod["serviceAccountName"], "gr00t-on-demand-controller")
            self.assertNotIn("entrypoint-eks.sh", " ".join(pod["containers"][0]["args"]))
            self.assertNotIn("nvidia.com/gpu", pod["containers"][0]["resources"]["limits"])
            groups = ray["spec"]["workerGroupSpecs"]
            learner = next(g for g in groups if g["groupName"] == "learner-workers")
            self.assertEqual(learner["rayStartParams"]["num-gpus"], "4")
            self.assertEqual(learner["template"]["spec"]["nodeSelector"], {"node-role": "learner"})
            for template in [head["template"]] + [g["template"] for g in groups]:
                mounts = template["spec"]["containers"][0]["volumeMounts"]
                self.assertTrue(any(m["mountPath"] == "/opt/gr00t-runtime/on_demand" for m in mounts))

    def test_gpu_groups_start_empty_and_cpu_is_pinned(self):
        resources = self.resources["true"]
        hp = next(r for r in resources.values() if r["Type"] == "AWS::SageMaker::Cluster")
        self.assertEqual([(g["InstanceCount"], g["MinInstanceCount"])
                          for g in hp["Properties"]["InstanceGroups"]], [(0, 0), (0, 0)])
        node = next(r for r in resources.values() if r["Type"] == "AWS::EKS::Nodegroup")
        self.assertEqual(node["Properties"]["AmiType"], "AL2023_x86_64_STANDARD")
        self.assertEqual(node["Properties"]["ReleaseVersion"], "1.35.7-20260903")
        self.assertEqual(node["Properties"]["ScalingConfig"]["MaxSize"], 1)
        self.assertFalse(any(r["Type"] == "AWS::SageMaker::Cluster"
                             for r in self.resources["false"].values()))

    def test_control_node_logging_permission_respects_configuration(self):
        for resources in self.resources.values():
            self.assertIn("CloudWatchAgentServerPolicy",
                          json.dumps(control_node_role(resources)["ManagedPolicyArns"]))
        process, templates, missing = run_app(compute_context(
            learner_lifecycle="on-demand", control_node_ami_release="1.35.7-20260903",
            create_hyperpod_cluster="false", enable_cloudwatch_logs="false"))
        self.assertEqual(process.returncode, 0, process.stderr)
        self.assertFalse(missing)
        self.assertNotIn("CloudWatchAgentServerPolicy", json.dumps(control_node_role(
            templates["GR00TRLHyperPodEKSStack"]["Resources"])["ManagedPolicyArns"]))

    def test_controller_policy_is_scoped_to_created_cluster(self):
        resources = self.resources["true"]
        policy = next(r for name, r in resources.items()
                      if r["Type"] == "AWS::IAM::Policy" and "OnDemandController" in name)
        statements = policy["Properties"]["PolicyDocument"]["Statement"]
        statement = next(s for s in statements if "sagemaker:UpdateCluster" in s["Action"])
        self.assertEqual(statement["Resource"], {"Fn::GetAtt": ["HyperPodCluster", "ClusterArn"]})
        self.assertNotIn("sagemaker:DeleteCluster", statement["Action"])
        eks_read = next(s for s in statements if s["Action"] == "eks:DescribeCluster")
        cluster = resources["HyperPodCluster"]["Properties"]["Orchestrator"]["Eks"]["ClusterArn"]
        self.assertEqual(eks_read["Resource"], cluster)
        pass_role = next(s for s in statements if s["Action"] == "iam:PassRole")
        self.assertEqual(pass_role["Condition"], {
            "StringEquals": {"iam:PassedToService": "sagemaker.amazonaws.com"},
        })
        self.assertNotEqual(pass_role["Resource"], "*")
        self.assertFalse(any(s["Resource"] == "*" for s in statements))

    def test_resource_dependency_graph_is_acyclic(self):
        for resources in self.resources.values():
            edges = {}
            def refs(value):
                if isinstance(value, dict):
                    if "Ref" in value and value["Ref"] in resources:
                        yield value["Ref"]
                    if "Fn::GetAtt" in value:
                        target = value["Fn::GetAtt"][0]
                        if target in resources:
                            yield target
                    for child in value.values():
                        yield from refs(child)
                elif isinstance(value, list):
                    for child in value:
                        yield from refs(child)
            for name, resource in resources.items():
                deps = resource.get("DependsOn", [])
                edges[name] = set(refs(resource)) | set([deps] if isinstance(deps, str) else deps)
            done, active = set(), set()
            def visit(name):
                if name in active:
                    self.fail(f"Dependency cycle at {name}")
                if name in done:
                    return
                active.add(name)
                for target in edges.get(name, ()):
                    visit(target)
                active.remove(name)
                done.add(name)
            for name in edges:
                visit(name)

    def test_mode_requires_pins_and_rejects_reserved_or_eval(self):
        cases = [
            {"control_node_ami_release": None},
            {"training_plan_arn": "arn:aws:sagemaker:us-east-2:111111111111:training-plan/test"},
            {"mode": "eval"},
        ]
        for changes in cases:
            ctx = compute_context(learner_lifecycle="on-demand",
                                  control_node_ami_release="1.35.7-20260903")
            ctx.update(changes)
            process, _, _ = run_app(ctx)
            self.assertNotEqual(process.returncode, 0)


if __name__ == "__main__":
    unittest.main()
