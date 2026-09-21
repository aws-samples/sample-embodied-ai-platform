"""Container version selection for the DCV workstation.

This module maps supported IsaacLab versions to container images and pins the
associated DCV and LeIsaac versions.

The supported image is isaac-lab:2.3.0 (Isaac Sim 5.1). Simulation runs in this
container; GR00T policy servers run separately and communicate over ZMQ.
"""
from typing import Dict, Any


# Future versions can be added here.
SUPPORTED_CONFIGS: Dict[str, Dict[str, Any]] = {
    "v2.3.0": {
        "container_image": "nvcr.io/nvidia/isaac-lab:2.3.0",
        "dcv": "2025.0-20103",
        "leisaac": "ef16f985e3bb2bf6f3012d0a40c2ca5c17c31cb6",
    },
}


def validate_version_config(isaac_sim_version: str, isaac_lab_version: str) -> Dict[str, Any]:
    """Validate the IsaacLab version and return the pinned runtime versions.

    The isaac_sim_version parameter is informational and is not validated.
    The container image is determined solely by isaac_lab_version.

    Args:
        isaac_sim_version: IsaacSim version (informational only, depends on IsaacLab version)
        isaac_lab_version: IsaacLab version (e.g. "v2.3.0")

    Returns:
        Dict with keys: container_image, dcv, leisaac

    Raises:
        ValueError: If isaac_lab_version is unsupported

    Examples:
        >>> config = validate_version_config("5.1.0", "v2.3.0")
        >>> config["container_image"]
        'nvcr.io/nvidia/isaac-lab:2.3.0'
        >>> config["dcv"]
        '2025.0-20103'
    """
    if isaac_lab_version not in SUPPORTED_CONFIGS:
        supported_versions = ", ".join(sorted(SUPPORTED_CONFIGS.keys()))
        raise ValueError(
            f"Unsupported IsaacLab version: {isaac_lab_version}. "
            f"Supported versions: {supported_versions}"
        )

    config = SUPPORTED_CONFIGS[isaac_lab_version]
    return {
        "container_image": config["container_image"],
        "dcv": config["dcv"],
        "leisaac": config["leisaac"],
    }
