"""Version inputs shared by the EKS stacks, runbooks and evaluation controller."""
import json
import re
from pathlib import Path

INFRA = Path(__file__).resolve().parent
VERSIONS = json.loads((INFRA / "platform-versions.json").read_text())
DEFAULT_KUBERNETES_VERSION = VERSIONS["kubernetes"]
KUBERAY_VERSION = VERSIONS["kuberay"]
NVIDIA_PLUGIN_VERSION = VERSIONS["nvidia_device_plugin"]
RUNTIME = json.loads((INFRA.parent / "docker" / "runtime-versions.json").read_text())
RAY_VERSION = RUNTIME["ray"]
NVIDIA_DRIVER_BRANCH = RUNTIME["nvidia_driver_branch"]


def kubernetes_version(value):
    value = value or DEFAULT_KUBERNETES_VERSION
    if value not in VERSIONS["addons"]:
        raise ValueError(f"Unsupported Kubernetes minor {value!r}; expected one of {', '.join(VERSIONS['addons'])}")
    return value


def kuberay_version(value=None):
    value = value or KUBERAY_VERSION
    if value != KUBERAY_VERSION:
        raise ValueError(
            f"KubeRay {value!r} has no matching packaged CRDs. "
            f"Use {KUBERAY_VERSION}, or update the operator and CRD package together."
        )
    return value


def node_ami_release(value, minor):
    if not value or not re.fullmatch(r"\d+\.\d+\.\d+-\d{8}", value):
        raise ValueError("EKS requires node_ami_release, an explicitly verified AL2023 NVIDIA release such as <minor>.<patch>-<date>")
    if ".".join(value.split(".")[:2]) != minor:
        raise ValueError(f"node_ami_release {value!r} does not match Kubernetes {minor}")
    return value


def deployment_names(stack, cluster):
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9-]{0,127}", stack):
        raise ValueError("EKS_STACK_NAME must be a valid CloudFormation stack name")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,99}", cluster):
        raise ValueError("EKS_CLUSTER_NAME must be a valid EKS cluster name")
    return stack, cluster


def addon_version(minor, name):
    return VERSIONS["addons"][kubernetes_version(minor)][name]


def region(environment, required=True):
    values = {environment.get(key) for key in ("AWS_REGION", "AWS_DEFAULT_REGION", "CDK_DEFAULT_REGION")
              if environment.get(key)}
    if len(values) > 1:
        raise ValueError("AWS_REGION, AWS_DEFAULT_REGION and CDK_DEFAULT_REGION must agree")
    if not values and required:
        raise ValueError("Set AWS_REGION (and use that region for S3, ECR, EKS and FSx)")
    return next(iter(values), "")


def operator_version(environment):
    values = {environment.get(key) for key in ("KUBERAY_VERSION", "EKS_KUBERAY_VERSION") if environment.get(key)}
    if len(values) > 1:
        raise ValueError("KUBERAY_VERSION and EKS_KUBERAY_VERSION disagree")
    return kuberay_version(next(iter(values), None))


if __name__ == "__main__":
    import os
    import sys
    if sys.argv[1:] == ["kuberay"]:
        print(operator_version(os.environ))
    else:
        raise SystemExit("Usage: platform_config.py kuberay")
