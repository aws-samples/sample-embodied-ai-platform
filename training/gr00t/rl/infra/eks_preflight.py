"""Read-only checks before standard-EKS deployment or evaluation."""
import json
import shlex
import subprocess
from pathlib import Path

from botocore.exceptions import ClientError
import platform_config as config
import resource_profiles

CRDS = ("rayclusters.ray.io", "rayjobs.ray.io", "rayservices.ray.io")


def training_shape(context, ec2):
    """Check hardware against the training pod before any deployment request."""
    if context["mode"] != "train":
        return
    profile = resource_profiles.profile(
        context.get("resource_profile", "full"), context.get("learner_instance_type"))
    instance_type = context.get("learner_instance_type") or profile.learner_instance_type
    rows = ec2.describe_instance_types(InstanceTypes=[instance_type])["InstanceTypes"]
    if len(rows) != 1 or rows[0]["InstanceType"] != instance_type:
        raise RuntimeError("EC2 did not return the requested learner instance type")
    actual = rows[0]
    gpus = sum(gpu["Count"] for gpu in actual.get("GpuInfo", {}).get("Gpus", []))
    # single-node also schedules every rollout worker pod on the learner machine.
    shared = int(context.get("num_rollout_workers") or profile.rollout_workers) \
        if context.get("resource_profile") == resource_profiles.SINGLE_NODE else 0
    if gpus != profile.learner_gpus + shared:
        raise RuntimeError(
            f"{instance_type} has {gpus} GPUs; resource_profile="
            f"{context.get('resource_profile', 'full')} requires {profile.learner_gpus + shared}. "
            "Select a matching training profile before deployment."
        )
    cpu = int(profile.cpu_request) + shared * resource_profiles.ROLLOUT_POD_CPU
    memory = int(profile.memory_request.removesuffix("Gi")) + shared * resource_profiles.ROLLOUT_POD_MEMORY_GIB
    if actual["VCpuInfo"]["DefaultVCpus"] < cpu or actual["MemoryInfo"]["SizeInMiB"] < memory * 1024:
        raise RuntimeError(f"{instance_type} cannot fit the training pod's CPU/memory requests")
    return actual


def optional(client, operation, missing, **kwargs):
    try:
        return getattr(client, operation)(**kwargs)
    except ClientError as exc:
        code = exc.response["Error"]["Code"]
        if code in missing and (code != "ValidationError" or "does not exist" in str(exc)):
            return None
        raise


def existing(a, aws, allow_upgrade=False):
    """Refuse name/pin drift or active capacity before acquiring ownership."""
    cluster = optional(aws["eks"], "describe_cluster", {"ResourceNotFoundException"}, name=a.cluster)
    stack = optional(aws["cloudformation"], "describe_stacks", {"ValidationError"}, StackName=a.stack)
    if not cluster and not stack:
        return None
    if not cluster or not stack:
        raise RuntimeError("EKS cluster and stack must both exist or both be absent; inspect the incomplete deployment")
    detail = stack["Stacks"][0]
    if detail["StackStatus"] not in ("CREATE_COMPLETE", "UPDATE_COMPLETE", "UPDATE_ROLLBACK_COMPLETE"):
        raise RuntimeError(f"Stack is {detail['StackStatus']}; wait for a stable state before deployment")
    outputs = {item["OutputKey"]: item["OutputValue"] for item in detail.get("Outputs", [])}
    if outputs.get("ClusterName") != a.cluster:
        raise RuntimeError("EKS_STACK_NAME does not own the selected EKS_CLUSTER_NAME")
    observed = cluster["cluster"]
    if observed["status"] != "ACTIVE":
        raise RuntimeError(f"EKS is {observed['status']}; wait before deployment")
    if observed["version"] != a.kubernetes_version:
        hop = tuple(map(int, a.kubernetes_version.split(".")))
        previous = tuple(map(int, observed["version"].split(".")))
        if not allow_upgrade or hop != (previous[0], previous[1] + 1):
            raise RuntimeError(
                f"Existing EKS is {observed['version']}, requested {a.kubernetes_version}. "
                "Evaluation never upgrades a cluster; deployment upgrades require --upgrade and exactly one minor step."
            )
    for page in aws["eks"].get_paginator("list_nodegroups").paginate(clusterName=a.cluster):
        for name in page["nodegroups"]:
            nodegroup = aws["eks"].describe_nodegroup(clusterName=a.cluster, nodegroupName=name)["nodegroup"]
            groups = [group["name"] for group in nodegroup.get("resources", {}).get("autoScalingGroups", [])]
            if not groups:
                raise RuntimeError(f"Cannot verify Auto Scaling resources for {name}")
            observed_groups = aws["autoscaling"].describe_auto_scaling_groups(AutoScalingGroupNames=groups)["AutoScalingGroups"]
            if (len(observed_groups) != len(groups) or nodegroup["scalingConfig"]["desiredSize"]
                    or any(group["DesiredCapacity"] or group["Instances"] for group in observed_groups)):
                raise RuntimeError("EKS capacity is active or unverifiable; stop the existing workload before deployment "
                                   "(deploy-eks.sh --release-nodes --execute releases training nodes)")
    if outputs.get("DataBucketName") != a.bucket:
        raise RuntimeError("S3_DATA_BUCKET differs from the deployed stack")
    if not outputs.get("FsxFileSystemId"):
        raise RuntimeError("Existing stack lacks FsxFileSystemId; inspect its template and outputs before migration")
    filesystem = aws["fsx"].describe_file_systems(FileSystemIds=[outputs["FsxFileSystemId"]])["FileSystems"][0]
    if filesystem["Lifecycle"] != "AVAILABLE":
        raise RuntimeError(f"FSx is {filesystem['Lifecycle']}; wait before deployment")
    if filesystem["SubnetIds"] != [a.env["FSX_SUBNET_ID"]] or filesystem["StorageCapacity"] != int(a.env.get("EKS_FSX_CAPACITY_GIB", "1200")):
        raise RuntimeError("FSx subnet/capacity differs from the deployed filesystem; refusing an evaluation-time replacement")
    return outputs


def image_and_addons(a, aws):
    """Verify regional image availability and each explicit add-on version."""
    release = config.node_ami_release(a.node_ami_release, a.kubernetes_version)
    image_name = f"amazon-eks-node-al2023-x86_64-nvidia-{a.kubernetes_version}-v{release.rsplit('-', 1)[1]}"
    images = aws["ec2"].describe_images(
        Owners=["amazon"], IncludeDeprecated=True,
        Filters=[{"Name": "name", "Values": [image_name]}, {"Name": "state", "Values": ["available"]}],
    )["Images"]
    if len(images) != 1:
        raise RuntimeError(f"Expected one available regional EKS NVIDIA image for {release}; found {len(images)}")
    for name, version in config.VERSIONS["addons"][a.kubernetes_version].items():
        response = aws["eks"].describe_addon_versions(addonName=name, kubernetesVersion=a.kubernetes_version)
        if not any(v["addonVersion"] == version and "amd64" in v["architecture"]
                   for addon in response["addons"] for v in addon["addonVersions"]):
            raise RuntimeError(f"Configured add-on {name} {version} is not offered for Kubernetes {a.kubernetes_version}")
    return images[0]


def configure_kubectl(a, outputs, destination):
    parts = shlex.split(outputs["KubeconfigCommand"])
    if parts[:3] != ["aws", "eks", "update-kubeconfig"] or "--role-arn" not in parts:
        raise RuntimeError("Unsupported KubeconfigCommand output")
    role = parts[parts.index("--role-arn") + 1]
    if f":iam::{a.account}:role/" not in role:
        raise RuntimeError("Kubeconfig role is outside the selected account")
    return ["aws", "eks", "update-kubeconfig", "--name", a.cluster, "--region", a.region,
            "--role-arn", role, "--kubeconfig", str(destination)]


def crd_ownership(kubeconfig, environment):
    args = ["kubectl", "--kubeconfig", str(kubeconfig), "--request-timeout=20s",
            "get", "crd", *CRDS, "--ignore-not-found", "-o", "json"]
    result = subprocess.run(args, env=environment, text=True, capture_output=True, timeout=30)  # argument list, no shell. nosemgrep: dangerous-subprocess-use-audit
    if result.returncode:
        raise RuntimeError(f"Cannot verify KubeRay CRD ownership: {result.stderr}")
    for resource in json.loads(result.stdout.strip() or '{"items": []}').get("items", []):
        metadata = resource["metadata"]
        annotations = metadata.get("annotations", {})
        if (annotations.get("meta.helm.sh/release-name") != "kuberay-crds"
                or annotations.get("meta.helm.sh/release-namespace") != "kuberay-system"
                or metadata.get("labels", {}).get("app.kubernetes.io/managed-by") != "Helm"):
            raise RuntimeError(
                f"{metadata['name']} needs explicit migration to the matched KubeRay CRD release. "
                "Inspect schema/ownership and follow the runbook before deployment; no adoption was performed."
            )


def main():
    import argparse
    import os
    import tempfile
    from types import SimpleNamespace
    import boto3
    from botocore.config import Config
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("region", "account", "cluster", "stack", "kubernetes-version", "bucket", "fsx-subnet"):
        parser.add_argument("--"+key, required=True)
    parser.add_argument("--fsx-capacity", default="1200")
    args = parser.parse_args()
    env = dict(os.environ, FSX_SUBNET_ID=args.fsx_subnet, EKS_FSX_CAPACITY_GIB=args.fsx_capacity,
               AWS_REGION=args.region, AWS_DEFAULT_REGION=args.region, CDK_DEFAULT_REGION=args.region)
    a = SimpleNamespace(**vars(args), env=env)
    sdk = Config(connect_timeout=5, read_timeout=20, retries={"total_max_attempts": 2})
    aws = {service: boto3.client(service, region_name=a.region, config=sdk)
           for service in ("sts", "eks", "cloudformation", "fsx", "autoscaling")}
    if aws["sts"].get_caller_identity()["Account"] != a.account:
        raise RuntimeError("AWS identity differs from the selected account")
    outputs = existing(a, aws)
    if outputs:
        with tempfile.TemporaryDirectory(prefix="eks-existing-preflight-") as directory:
            path = Path(directory) / "kubeconfig"
            subprocess.run(configure_kubectl(a, outputs, path), env=env, check=True, timeout=45)  # argument list, no shell. nosemgrep: dangerous-subprocess-use-audit, dangerous-subprocess-use-tainted-env-args
            crd_ownership(path, env)
        print("Existing foundation pins and CRD ownership verified.")
    else:
        print("Cluster and stack are absent; fresh bootstrap permitted.")


if __name__ == "__main__":
    try:
        main()
    except (Exception, KeyboardInterrupt) as exc:
        raise SystemExit(f"ERROR: {exc}")
