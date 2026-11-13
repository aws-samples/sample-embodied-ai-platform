"""Named EKS training profiles. The small-node profile checks plumbing, not convergence."""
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
}


def profile(name, learner_instance_type=None):
    try:
        selected = PROFILES[name]
    except KeyError:
        raise ValueError("resource_profile must be full or small-node") from None

    if name == "small-node" and learner_instance_type:
        if learner_instance_type == "g6.24xlarge":
            return replace(selected, learner_instance_type=learner_instance_type, micro_batch_size=4)
        if learner_instance_type != selected.learner_instance_type:
            raise ValueError("small-node supports four-GPU g6e.12xlarge or g6.24xlarge learners")
    return selected
