"""Fail before allocation if the container cannot represent the HyperPod API."""
from importlib.metadata import version

from .store import StoreError


def validate_model(model):
    describe = model.operation_model("DescribeCluster").output_shape.members
    update = model.operation_model("UpdateCluster").input_shape.members
    requirements = (
        ("DescribeCluster", describe, {"NodeProvisioningMode"}),
        ("DescribeCluster.InstanceGroups",
         describe["InstanceGroups"].member.members,
         {"CurrentImageId", "DesiredImageId", "MinCount", "KubernetesConfig"}),
        ("UpdateCluster.InstanceGroups",
         update["InstanceGroups"].member.members,
         {"ImageId", "MinInstanceCount", "KubernetesConfig"}),
    )
    for name, fields, required in requirements:
        missing = required - set(fields)
        if missing:
            raise StoreError(
                f"Container AWS SDK lacks {name} fields {sorted(missing)}. "
                "Build the unified image with its pinned AWS SDK dependencies before allocation."
            )


def contract():
    import botocore.session
    model = botocore.session.get_session().get_service_model("sagemaker")
    validate_model(model)
    return {"boto3": version("boto3"), "botocore": version("botocore"),
            "service_api_version": model.api_version}
