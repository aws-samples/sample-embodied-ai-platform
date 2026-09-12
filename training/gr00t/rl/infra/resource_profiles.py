"""Named EKS training profiles. A smoke run checks plumbing, not convergence."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Profile:
    learner_instance_type: str
    rollout_workers: int
    learner_gpus: int
    cpu_request: str
    memory_request: str
    cpu_limit: str
    shm: str


PROFILES = {
    "full": Profile("g6e.48xlarge", 4, 8, "90", "600Gi", "192", "128Gi"),
    "small-node": Profile("g6e.12xlarge", 2, 4, "40", "280Gi", "48", "64Gi"),
}


def profile(name):
    try:
        return PROFILES[name]
    except KeyError:
        raise ValueError("resource_profile must be full or small-node") from None
