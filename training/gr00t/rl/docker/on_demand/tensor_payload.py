"""A weights-only-loadable representation of the pinned RLinf Trajectory."""
import dataclasses
import os
from pathlib import Path
import tempfile

from .store import Conflict, StoreError, file_digest, sync_directory


FIELDS = {
    "max_episode_length", "model_weights_id", "actions", "intervene_flags",
    "rewards", "terminations", "truncations", "dones", "prev_logprobs",
    "prev_values", "forward_inputs", "curr_obs", "next_obs",
}
TENSORS = {
    "actions", "intervene_flags", "rewards", "terminations", "truncations",
    "dones", "prev_logprobs", "prev_values",
}
OPTIONAL_TENSORS = {"actions", "intervene_flags"}
NESTED = {"forward_inputs", "curr_obs", "next_obs"}


def cpu_value(value):
    import torch
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().contiguous()
    if isinstance(value, dict) and all(isinstance(k, str) for k in value):
        return {k: cpu_value(v) for k, v in value.items()}
    if value is None or type(value) in (int, float, bool, str):
        return value
    raise StoreError(f"Unsupported payload value: {type(value).__name__}")


def pack(trajectory, *, run_hash, policy, producer, part, target):
    if not dataclasses.is_dataclass(trajectory):
        raise StoreError("Expected a native trajectory dataclass")
    names = {f.name for f in dataclasses.fields(trajectory)}
    if names != FIELDS:
        raise StoreError("The RLinf Trajectory schema does not match the pinned adapter")
    return {
        "schema": 1,
        "run_hash": run_hash,
        "policy": policy,
        "producer": producer,
        "part": part,
        "target": target,
        "trajectory": {name: cpu_value(getattr(trajectory, name)) for name in FIELDS},
    }


def validate(payload, *, run_hash, policy, producer, part, target,
             rounds, horizon, action_chunks, environments):
    import torch
    expected = {
        "schema": 1, "run_hash": run_hash, "policy": policy,
        "producer": producer, "part": part, "target": target,
    }
    if set(payload) != set(expected) | {"trajectory"}:
        raise StoreError("Unexpected payload fields")
    if any(payload[k] != v for k, v in expected.items()):
        raise StoreError("Trajectory identity does not match the committed request")
    if any(type(x) is not int or x < 1 for x in
           (rounds, horizon, action_chunks, environments)) or horizon % action_chunks:
        raise StoreError("Invalid trajectory dimensions")
    t = payload["trajectory"]
    if not isinstance(t, dict) or set(t) != FIELDS:
        raise StoreError("Unexpected trajectory schema")
    if t["model_weights_id"] != policy or t["max_episode_length"] != horizon:
        raise StoreError("Wrong collection policy or horizon")
    steps = rounds * (horizon // action_chunks)
    bootstrap_steps = steps + rounds
    if (t["actions"] is None) != (t["intervene_flags"] is None):
        raise StoreError("Generic actions and intervention flags must be present or absent together")
    for name in TENSORS:
        value = t[name]
        if name in OPTIONAL_TENSORS and value is None:
            # Native GR00T stores its action information in diffusion chains,
            # leaving the generic trajectory action/intervention fields empty.
            continue
        if not isinstance(value, torch.Tensor) or value.device.type != "cpu":
            raise StoreError(f"{name} must be a CPU tensor")
        count = bootstrap_steps if name in {"dones", "terminations", "truncations", "prev_values"} else steps
        if value.ndim < 2 or tuple(value.shape[:2]) != (count, environments):
            raise StoreError(f"Invalid {name} shape: {tuple(value.shape)}")
        if name in {"dones", "terminations", "truncations", "intervene_flags"}:
            if value.dtype != torch.bool:
                raise StoreError(f"{name} must have boolean dtype")
        elif value.is_floating_point() and not torch.isfinite(value).all().item():
            raise StoreError(f"{name} contains non-finite values")
    for name in NESTED:
        if not isinstance(t[name], dict):
            raise StoreError(f"{name} must be a tensor dictionary")
        for key, value in t[name].items():
            if (not isinstance(key, str) or not isinstance(value, torch.Tensor)
                    or value.device.type != "cpu" or value.ndim < 2
                    or tuple(value.shape[:2]) != (steps, environments)):
                raise StoreError(f"Invalid tensor in {name}")
    if not t["forward_inputs"]:
        raise StoreError("Exact policy forward inputs are required for PPO")
    if t["actions"] is None and not {"chains", "denoise_inds"} <= t["forward_inputs"].keys():
        raise StoreError("GR00T diffusion chains and indices are required when generic actions are absent")
    return t


def save(path, payload):
    """Never replace an existing rank output with a different payload."""
    import torch
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".tensor-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError:
            if path.is_symlink() or file_digest(path) != file_digest(temporary):
                raise Conflict("Rank output already exists with different contents") from None
        sync_directory(path.parent)
    finally:
        os.unlink(temporary)


def load(path):
    import torch
    return torch.load(path, map_location="cpu", weights_only=True)
