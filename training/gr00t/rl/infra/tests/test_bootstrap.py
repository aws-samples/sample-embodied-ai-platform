"""Offline CDK routing and deployment-input regression checks.

Run with the infrastructure requirements installed:
    python -m unittest discover -s tests -v

VPC context is synthetic. No credentials, context lookups, or deployments are used.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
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


class BootstrapTests(unittest.TestCase):
    def assert_success(self, context):
        process, templates, missing = run_app(context)
        self.assertEqual(process.returncode, 0, process.stderr)
        self.assertFalse(missing, f"Unexpected context lookup: {missing}")
        return templates

    def test_context_free_synthesis_selects_no_stack(self):
        # `cdk bootstrap` synthesizes the app without any deployment context.
        process, templates, missing = run_app({})
        self.assertEqual(process.returncode, 0, process.stderr)
        # The CDK CLI rejects an app with no stacks, so the app emits one
        # placeholder stack without resources.
        self.assertEqual(set(templates), {"GR00TRLNoStackSelected"})
        self.assertFalse(templates["GR00TRLNoStackSelected"].get("Resources"))
        self.assertFalse(missing)
        self.assertIn("No stack selected", process.stderr)
        self.assertIn("--context compute_backend=", process.stderr)
        self.assertNotIn("Traceback", process.stderr)

    def test_cli_settings_do_not_count_as_deployment_context(self):
        process, templates, _ = run_app({
            "cli-telemetry": False, "acknowledged-issue-numbers": [1],
            "@aws-cdk/core:checkSecretUsage": True,
        })
        self.assertEqual(process.returncode, 0, process.stderr)
        self.assertEqual(set(templates), {"GR00TRLNoStackSelected"})
        self.assertIn("No stack selected", process.stderr)

    def test_any_deployment_context_keeps_validation(self):
        cases = [
            ({"compute_backend": "eks"}, "s3_data_bucket"),
            ({"compute_backend": "hyperpod-eks"}, "s3_data_bucket"),
            ({"compute_backend": "sagemaker"}, "s3_data_bucket"),
            ({"artifacts_only": "true"}, "s3_data_bucket"),
            ({"image_uri": IMAGE}, "s3_data_bucket"),
            ({"vpc_id": VPC}, "s3_data_bucket"),
            ({"s3_data_bucket": "example-training-data"}, "compute_backend=eks requires ONE of"),
        ]
        for context, expected in cases:
            with self.subTest(context=context):
                process, templates, _ = run_app(context)
                self.assertNotEqual(process.returncode, 0)
                self.assertIn(expected, process.stderr)
                self.assertNotIn("Traceback", process.stderr)
                self.assertNotIn("No stack selected", process.stderr)
                self.assertFalse(templates)

    def test_missing_bucket_message_names_the_remedy(self):
        process, _, _ = run_app({"compute_backend": "hyperpod-eks", "artifacts_only": "true"})
        self.assertNotEqual(process.returncode, 0)
        self.assertIn("compute_backend=hyperpod-eks requires --context s3_data_bucket=<bucket>",
                      process.stderr)

    def test_default_backend_is_eks_when_other_context_is_given(self):
        templates = self.assert_success({
            "artifacts_only": "true", "s3_data_bucket": "example-training-data"})
        self.assertEqual(set(templates), {"GR00TRLArtifactsStack"})

    def test_artifacts_only_needs_no_compute_inputs(self):
        for backend in ("eks", "hyperpod-eks"):
            with self.subTest(backend=backend):
                templates = self.assert_success({
                    "compute_backend": backend,
                    "artifacts_only": "true",
                    "s3_data_bucket": "example-training-data",
                })
                self.assertEqual(set(templates), {"GR00TRLArtifactsStack"})

    def test_artifacts_only_remains_exclusive_with_image(self):
        for backend in ("eks", "hyperpod-eks"):
            with self.subTest(backend=backend):
                templates = self.assert_success({
                    "compute_backend": backend,
                    "artifacts_only": "true",
                    "image_uri": IMAGE,
                    "s3_data_bucket": "example-training-data",
                })
                self.assertEqual(set(templates), {"GR00TRLArtifactsStack"})

    def test_missing_image_does_not_silently_skip_compute(self):
        for backend in ("eks", "hyperpod-eks"):
            with self.subTest(backend=backend):
                process, templates, _ = run_app({
                    "compute_backend": backend,
                    "artifacts_only": "false",
                    "s3_data_bucket": "example-training-data",
                })
                self.assertNotEqual(process.returncode, 0)
                self.assertIn(f"compute_backend={backend} requires ONE of", process.stderr)
                self.assertFalse(templates)

    def test_hyperpod_requires_each_structural_input(self):
        for key in ("fsx_subnet_id", "kubernetes_version", "hyperpod_ami_id"):
            with self.subTest(key=key):
                context = compute_context()
                del context[key]
                process, templates, _ = run_app(context)
                self.assertNotEqual(process.returncode, 0)
                self.assertIn(key, process.stderr)
                self.assertFalse(templates)

    def test_hyperpod_rejects_unsupported_kubernetes_minor(self):
        process, templates, _ = run_app(compute_context(kubernetes_version="9.99"))
        self.assertNotEqual(process.returncode, 0)
        self.assertIn("Choose one of", process.stderr)
        self.assertFalse(templates)

    def test_hyperpod_two_phase_templates_keep_pins(self):
        for create in ("false", "true"):
            with self.subTest(create=create):
                templates = self.assert_success(compute_context(
                    create_hyperpod_cluster=create, kubernetes_version="1.35"))
                resources = templates["GR00TRLHyperPodEKSStack"]["Resources"].values()
                clusters = [r for r in resources if r["Type"] == "AWS::SageMaker::Cluster"]
                self.assertEqual(len(clusters), int(create == "true"))
                control_planes = [r for r in resources if r["Type"] == "Custom::AWSCDK-EKS-Cluster"]
                self.assertEqual(control_planes[0]["Properties"]["Config"]["version"], "1.35")
                filesystems = [r for r in resources if r["Type"] == "AWS::FSx::FileSystem"]
                self.assertEqual(filesystems[0]["Properties"]["SubnetIds"], [SUBNET])
                self.assertTrue(
                    {"FsxSelfIngress988", "FsxSelfIngress1018"}.issubset(
                        set(filesystems[0].get("DependsOn", []))
                    ),
                    "FSx creation must wait for its required self-ingress rules",
                )
                if clusters:
                    groups = clusters[0]["Properties"]["InstanceGroups"]
                    self.assertTrue(groups)
                    self.assertTrue(all(group["ImageId"] == AMI for group in groups))

    def test_plain_eks_does_not_require_hyperpod_inputs(self):
        context = compute_context("eks", mode="eval", num_rollout_workers="1")
        for key in ("fsx_subnet_id", "kubernetes_version", "hyperpod_ami_id"):
            del context[key]
        templates = self.assert_success(context)
        self.assertIn("GR00TRLEKSStack", templates)
        self.assertNotIn("GR00TRLHyperPodEKSStack", templates)

    def test_wrapper_rejects_missing_pins_before_external_commands(self):
        commands = [
            ["bash", str(INFRA / "deploy-hyperpod-eks.sh")],
            ["bash", str(INFRA / "eval-checkpoint.sh"), "--backend", "hyperpod-eks",
             "--model-path", "/mnt/fsx/models/example", "--stages", "4"],
            ["bash", str(INFRA / "eval-checkpoint.sh"), "--backend", "hyperpod-eks",
             "--model-path", "/mnt/fsx/models/example", "--stages", "4", "--execute"],
        ]
        cases = [(command, key) for command in commands
                 for key in ("FSX_SUBNET_ID", "KUBERNETES_VERSION", "HYPERPOD_AMI_ID")]
        for command, key in cases:
            with self.subTest(command=command[1], key=key), tempfile.TemporaryDirectory() as directory:
                temp = Path(directory)
                marker = temp / "external-called"
                fake = temp / "aws"
                fake.write_text(f"#!/bin/sh\ntouch '{marker}'\nexit 77\n")
                fake.chmod(0o755)
                env = {
                    **os.environ,
                    "PATH": str(temp) + os.pathsep + os.environ["PATH"],
                    "AWS_REGION": REGION,
                    "AWS_DEFAULT_REGION": REGION,
                    "CDK_DEFAULT_REGION": REGION,
                    "CDK_DEFAULT_ACCOUNT": ACCOUNT,
                    "VPC_ID": VPC,
                    "S3_DATA_BUCKET": "example-training-data",
                    "IMAGE_URI": IMAGE,
                    "FSX_SUBNET_ID": SUBNET,
                    "KUBERNETES_VERSION": "1.31",
                    "HYPERPOD_AMI_ID": AMI,
                    "MODE": "train",
                    "ENVS_PER_WORKER": "8",
                    "WORKDIR": directory,
                }
                env.pop(key)
                process = subprocess.run(
                    command, env=env, input="", capture_output=True, text=True, timeout=10,
                )
                self.assertNotEqual(process.returncode, 0)
                self.assertIn(key, process.stderr)
                self.assertFalse(marker.exists(), "AWS was invoked before local validation")

    def test_wrapper_forwards_pins_to_both_deploy_passes(self):
        with tempfile.TemporaryDirectory() as directory:
            temp = Path(directory)
            aws = temp / "aws"
            aws.write_text(
                "#!/bin/sh\ncase \"$1 $2\" in\n"
                f"  'sts get-caller-identity') echo {ACCOUNT} ;;\n"
                "  'service-quotas get-service-quota') echo 8 ;;\n"
                "  'eks describe-cluster') exit 254 ;;\n"
                "  *) echo 'Unexpected AWS call' >&2; exit 77 ;;\nesac\n"
            )
            aws.chmod(0o755)
            for name in ("cdk", "kubectl", "helm", "git", "jq"):
                fake = temp / name
                fake.write_text("#!/bin/sh\nexit 0\n")
                fake.chmod(0o755)
            # The preview runs the local CLI/library compatibility check.
            (temp / "cdk").write_text("#!/bin/sh\necho '2.999999.0 (build example)'\n")
            python = temp / "python3"
            python.write_text(
                "#!/bin/sh\ncase \"$1\" in\n"
                "  */hyperpod_training_preflight.py) printf 'PREFLIGHT %s\\n' \"$*\"; exit 0 ;;\n"
                "esac\nexec " + sys.executable + ' "$@"\n'
            )
            python.chmod(0o755)
            env = {
                **os.environ,
                "PATH": str(temp) + os.pathsep + os.environ["PATH"],
                "AWS_REGION": REGION,
                "AWS_DEFAULT_REGION": REGION,
                "CDK_DEFAULT_REGION": REGION,
                "CDK_DEFAULT_ACCOUNT": ACCOUNT,
                "VPC_ID": VPC,
                "S3_DATA_BUCKET": "example-training-data",
                "IMAGE_URI": IMAGE,
                "FSX_SUBNET_ID": SUBNET,
                "KUBERNETES_VERSION": "1.35",
                "HYPERPOD_AMI_ID": AMI,
                "MODE": "train",
                "ENVS_PER_WORKER": "8",
                "NUM_ROLLOUT_WORKERS": "8",
                "RESOURCE_PROFILE": "full",
                "LEARNER_INSTANCE_TYPE": "ml.p5.48xlarge",
                "TRAIN_RUN_ID": "named-run",
                "MAX_EPOCHS": "2",
                "WORKDIR": directory,
            }
            process = subprocess.run(
                ["bash", str(INFRA / "deploy-hyperpod-eks.sh")],
                env=env, capture_output=True, text=True, timeout=10,
            )
            self.assertEqual(process.returncode, 0, process.stdout + process.stderr)
            deploys = [
                line for line in process.stdout.splitlines()
                if "DRY-RUN >>" in line and "cdk deploy " in line
            ]
            self.assertEqual(len(deploys), 2, process.stdout)
            for line in deploys:
                self.assertIn(f"--context fsx_subnet_id={SUBNET}", line)
                self.assertIn("--context kubernetes_version=1.35", line)
                self.assertIn(f"--context hyperpod_ami_id={AMI}", line)
                self.assertIn("--context train_run_id=named-run", line)
                self.assertIn("--context max_epochs=2", line)
                self.assertIn("--context learner_instance_type=ml.p5.48xlarge", line)
            self.assertIn("create_hyperpod_cluster=false", deploys[0])
            self.assertIn("create_hyperpod_cluster=true", deploys[1])

    def test_artifact_wrapper_rejects_hyperpod_direct_deploy_before_aws(self):
        for extra in (["--deploy"], ["--", "--context", "fsx_subnet_id=" + SUBNET]):
            with self.subTest(extra=extra), tempfile.TemporaryDirectory() as directory:
                temp = Path(directory)
                marker = temp / "aws-called"
                fake = temp / "aws"
                fake.write_text(f"#!/bin/sh\ntouch '{marker}'\nexit 77\n")
                fake.chmod(0o755)
                process = subprocess.run(
                    ["bash", str(INFRA / "prepare-artifacts.sh"), "--region", REGION,
                     "--backend", "hyperpod-eks", *extra],
                    env={**os.environ, "PATH": str(temp) + os.pathsep + os.environ["PATH"]},
                    capture_output=True, text=True, timeout=10,
                )
                self.assertNotEqual(process.returncode, 0)
                self.assertIn("deploy-hyperpod-eks.sh", process.stderr)
                self.assertFalse(marker.exists(), "Started artifact work before validating deploy mode")

    def test_eks_eval_preserves_optional_fsx_subnet(self):
        for subnet in (SUBNET, ""):
            with self.subTest(subnet=subnet), tempfile.TemporaryDirectory() as directory:
                temp = Path(directory)
                marker = temp / "aws-called"
                fake = temp / "aws"
                fake.write_text(f"#!/bin/sh\ntouch '{marker}'\nexit 77\n")
                fake.chmod(0o755)
                env = {
                    **os.environ,
                    "PATH": str(temp) + os.pathsep + os.environ["PATH"],
                    "AWS_REGION": REGION,
                    "AWS_DEFAULT_REGION": REGION,
                    "CDK_DEFAULT_REGION": REGION,
                    "CDK_DEFAULT_ACCOUNT": ACCOUNT,
                    "VPC_ID": VPC, "S3_DATA_BUCKET": "example-training-data",
                    "IMAGE_URI": IMAGE, "FSX_SUBNET_ID": subnet,
                }
                process = subprocess.run(
                    ["bash", str(INFRA / "eval-checkpoint.sh"), "--backend", "eks",
                     "--model-path", "/mnt/fsx/models/example", "--stages", "1"],
                    env=env, capture_output=True, text=True, timeout=15,
                )
                self.assertEqual(process.returncode, 0, process.stdout + process.stderr)
                lines = [line for line in process.stdout.splitlines()
                         if "DRY-RUN >>" in line and "cdk deploy " in line]
                self.assertEqual(len(lines), 1, process.stdout)
                self.assertEqual(f"fsx_subnet_id={SUBNET}" in lines[0], bool(subnet))
                self.assertFalse(marker.exists())


if __name__ == "__main__":
    unittest.main()
