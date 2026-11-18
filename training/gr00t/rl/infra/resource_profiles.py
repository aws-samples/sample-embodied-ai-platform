"""Named EKS training profiles.

full and small-node place the learner and each rollout worker on separate nodes;
small-node checks plumbing, not convergence. single-node runs the learner and the
rollout workers on the GPUs of one machine.
"""
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Profile:
    learner_instance_type: str
    rollout_workers: int
    learner_gpus: int
    cpu_request: str
    memory_request: str
    cpu_limit: str
    shm: str
    micro_batch_size: int = 32


PROFILES = {
    "full": Profile("g6e.48xlarge", 4, 8, "90", "600Gi", "192", "128Gi"),
    "small-node": Profile("g6e.12xlarge", 2, 4, "40", "280Gi", "48", "64Gi", 8),
    # Four learner GPUs and four one-GPU rollout pods (24 vCPUs, 200 GiB each) share
    # the eight GPUs, 192 vCPUs and 1,536 GiB of one g6e.48xlarge. A g7e.48xlarge
    # (eight GPUs, 192 vCPUs, 2,048 GiB) holds the same pods.
    "single-node": Profile("g6e.48xlarge", 4, 4, "80", "600Gi", "96", "128Gi"),
}
SINGLE_NODE = "single-node"
SINGLE_NODE_INSTANCE_TYPES = ("g6e.48xlarge", "g7e.48xlarge")
# Requests of one rollout worker pod, used to check that a single machine fits them.
ROLLOUT_POD_CPU, ROLLOUT_POD_MEMORY_GIB = 24, 200


def profile(name, learner_instance_type=None):
    try:
        selected = PROFILES[name]
    except KeyError:
        raise ValueError("resource_profile must be full, small-node or single-node") from None

    if name == SINGLE_NODE and learner_instance_type:
        if learner_instance_type not in SINGLE_NODE_INSTANCE_TYPES:
            raise ValueError("single-node runs on one g6e.48xlarge or g7e.48xlarge")
        return replace(selected, learner_instance_type=learner_instance_type)

    if name == "small-node" and learner_instance_type:
        if learner_instance_type == "g6.24xlarge":
            return replace(selected, learner_instance_type=learner_instance_type, micro_batch_size=4)
        if learner_instance_type != selected.learner_instance_type:
            raise ValueError("small-node supports four-GPU g6e.12xlarge or g6.24xlarge learners")
    return selected
