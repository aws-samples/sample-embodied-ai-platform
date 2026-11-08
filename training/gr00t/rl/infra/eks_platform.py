"""CDK resources shared by the standard EKS and HyperPod EKS backends."""
import hashlib
import json
import zipfile
from pathlib import Path

from aws_cdk import aws_eks as eks, aws_s3_assets as assets
from aws_cdk.lambda_layer_kubectl_v31 import KubectlV31Layer
from aws_cdk.lambda_layer_kubectl_v32 import KubectlV32Layer
from aws_cdk.lambda_layer_kubectl_v33 import KubectlV33Layer
from aws_cdk.lambda_layer_kubectl_v34 import KubectlV34Layer
from aws_cdk.lambda_layer_kubectl_v35 import KubectlV35Layer
import platform_config as config

KUBECTL_LAYERS = {
    "1.31": (eks.KubernetesVersion.V1_31, KubectlV31Layer),
    "1.32": (eks.KubernetesVersion.V1_32, KubectlV32Layer),
    "1.33": (eks.KubernetesVersion.V1_33, KubectlV33Layer),
    "1.34": (eks.KubernetesVersion.V1_34, KubectlV34Layer),
    "1.35": (eks.KubernetesVersion.V1_35, KubectlV35Layer),
}


def kubernetes(minor):
    return KUBECTL_LAYERS[config.kubernetes_version(minor)]


def core_addons(scope, cluster, minor):
    """Make add-on changes explicit in CloudFormation at each Kubernetes hop."""
    return [
        eks.CfnAddon(
            scope, f"CoreAddon{name.replace('-', '').title()}",
            addon_name=name, cluster_name=cluster.cluster_name,
            addon_version=config.addon_version(minor, name),
            resolve_conflicts="OVERWRITE",
        )
        for name in ("kube-proxy", "coredns", "vpc-cni")
    ]


def packaged_chart(scope, construct_id, name, version):
    """Use a verified local chart instead of fetching a repository during deploy."""
    archive = Path(__file__).resolve().parent / "assets" / f"{name}-{version}.zip"
    provenance = json.loads(archive.with_suffix(".json").read_text())
    if (
        provenance.get("name") != name
        or provenance.get("version") != version
        or hashlib.sha256(archive.read_bytes()).hexdigest()
        != provenance.get("archive_sha256")
    ):
        raise ValueError(f"{name} chart does not match its recorded version/checksum")
    with zipfile.ZipFile(archive) as chart:
        if "Chart.yaml" not in chart.namelist():
            raise ValueError("CDK chart assets require Chart.yaml at the ZIP root")
    return assets.Asset(scope, construct_id, path=str(archive))


def kuberay(scope, cluster, version=None, dependencies=()):
    """Install matched operator and CRDs, both tracked by CDK/Helm.

    The upstream chart puts CRDs in crds/, which Helm does not upgrade. A small
    companion chart renders the unchanged upstream definitions as normal Helm
    resources. Packaging avoids CloudFormation's template and annotation limits.
    """
    version = config.kuberay_version(version)
    directory = Path(__file__).resolve().parent / "assets"
    archive = directory / f"kuberay-crds-{version}.zip"
    provenance = json.loads(archive.with_suffix(".json").read_text())
    if provenance["version"] != version or hashlib.sha256(archive.read_bytes()).hexdigest() != provenance["archive_sha256"]:
        raise ValueError("KubeRay CRD package does not match its recorded version/checksum")
    with zipfile.ZipFile(archive) as chart:
        if "Chart.yaml" not in chart.namelist():
            raise ValueError("CDK chart assets require Chart.yaml at the ZIP root")
    crds = cluster.add_helm_chart(
        "KubeRayCRDs", release="kuberay-crds", namespace="kuberay-system",
        create_namespace=True,
        chart_asset=assets.Asset(scope, "KubeRayCRDAsset", path=str(archive)),
    )
    for dependency in dependencies:
        crds.node.add_dependency(dependency)
    operator = cluster.add_helm_chart(
        "KubeRayChart", release="kuberay-operator",
        chart_asset=packaged_chart(scope, "KubeRayOperatorAsset", "kuberay-operator", version),
        namespace="kuberay-system", create_namespace=True,
        skip_crds=True, values={},
    )
    operator.node.add_dependency(crds)
    return operator
