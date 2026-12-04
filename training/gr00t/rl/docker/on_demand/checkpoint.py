"""Per-rank random state and required native FSDP checkpoint files."""
from pathlib import Path
import random
import re

from .store import StoreError, regular_path


def capture_rng():
    import numpy as np
    import torch
    name, keys, position, gaussian, cached = np.random.get_state()
    result = {
        "python": random.getstate(),
        "numpy": (name, keys.tolist(), position, gaussian, cached),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        result["cuda"] = torch.cuda.get_rng_state()
    return result


def restore_rng(state):
    import numpy as np
    import torch
    if not {"python", "numpy", "torch"} <= set(state):
        raise StoreError("Incomplete rank random state")
    name, keys, position, gaussian, cached = state["numpy"]
    random.setstate(state["python"])
    np.random.set_state((name, np.asarray(keys, dtype=np.uint32), position, gaussian, cached))
    torch.set_rng_state(state["torch"].cpu())
    if torch.cuda.is_available():
        if "cuda" not in state:
            raise StoreError("Missing CUDA random state")
        torch.cuda.set_rng_state(state["cuda"].cpu())


def required_native_files(directory, learner_gpus):
    directory = Path(directory)
    required = ["actor/dcp_checkpoint/.metadata", "actor/model_state_dict/full_weights.pt"]
    for rank in range(learner_gpus):
        required.append(f"rng/rank-{rank:04d}.pt")
        shards = sorted((directory / "actor/dcp_checkpoint").glob(f"__{rank}_*.distcp"))
        if not shards:
            raise StoreError(f"Checkpoint has no DCP shard for learner rank {rank}")
        required.extend(p.relative_to(directory).as_posix() for p in shards)
    for path in (directory / "actor/dcp_checkpoint").glob("*.distcp"):
        match = re.fullmatch(r"__(\d+)_(\d+)\.distcp", path.name)
        if not match or int(match[1]) >= learner_gpus:
            raise StoreError("Checkpoint contains an unexpected DCP shard")
    for name in required:
        path = regular_path(directory, name)
        if not path.is_file() or path.stat().st_size == 0:
            raise StoreError(f"Incomplete native checkpoint: {name}")
    return required
