"""Validation and deterministic partitioning for the opt-in synchronous runtime."""
import copy
import math
from pathlib import Path
import re

from .store import SAFE_ID, StoreError, file_digest


PINNED_RLINF = "649e7579775997ade74efff33a7c23e90c61e60a"


def partition(rollout_workers, learner_gpus):
    if min(rollout_workers, learner_gpus) < 1:
        raise StoreError("Worker counts must be positive")
    divisor = math.gcd(rollout_workers, learner_gpus)
    pieces = learner_gpus // divisor
    return [
        {"producer": worker, "part": part, "target": (worker * pieces + part) % learner_gpus,
         "path": f"trajectories/worker-{worker:04d}-part-{part:04d}.pt"}
        for worker in range(rollout_workers) for part in range(pieces)
    ]


def validate_training_config(cfg, learner_gpus, rollout_workers):
    """Reject modes whose storage/replay semantics are not qualified here."""
    if learner_gpus not in (4, 8):
        raise StoreError("The initial on-demand profile supports four or eight learner GPUs")
    if type(rollout_workers) is not int or not 1 <= rollout_workers <= 16:
        raise StoreError("Use 1..16 rollout workers in this profile")
    actor, algorithm, env, rollout, runner = (
        cfg["actor"], cfg["algorithm"], cfg["env"]["train"], cfg["rollout"], cfg["runner"])
    if (actor["training_backend"] != "fsdp" or algorithm["loss_type"] != "actor_critic"
            or actor["model"]["model_type"] != "gr00t" or runner["only_eval"]
            or env.get("env_type") != "isaaclab" or not actor["model"].get("add_value_head")):
        raise StoreError("On-demand learning requires synchronous GR00T FSDP PPO")
    if runner.get("val_check_interval", -1) > 0:
        raise StoreError("Use separate checkpoint evaluation for the on-demand profile")
    if rollout["pipeline_stage_num"] != 1:
        raise StoreError("The on-demand profile requires one rollout pipeline stage")
    if env["auto_reset"] or env["ignore_terminations"]:
        raise StoreError("Preserve the fixed-window training termination semantics")
    if actor.get("enable_offload") or actor["fsdp_config"].get("cpu_offload"):
        raise StoreError("Learner CPU offload is not part of this profile")
    if cfg["env"].get("enable_offload"):
        raise StoreError("Environment process offload is not part of this profile")
    integer_fields = {
        "environments": env["total_num_envs"], "horizon": env["max_steps_per_rollout_epoch"],
        "episode_limit": env["max_episode_steps"], "rounds": algorithm["rollout_epoch"],
        "update_passes": algorithm["update_epoch"], "batch": actor["global_batch_size"],
        "micro_batch": actor["micro_batch_size"], "action_chunks": actor["model"]["num_action_chunks"],
    }
    if any(type(v) is not int or v < 1 for v in integer_fields.values()):
        raise StoreError("Batch, horizon and iteration settings must be positive integers")
    if integer_fields["action_chunks"] != 1:
        raise StoreError("The initial GR00T profile executes one action per inference")
    if env["max_episode_steps"] != env["max_steps_per_rollout_epoch"]:
        raise StoreError("Episode and collection horizons must match")
    if env["total_num_envs"] % rollout_workers:
        raise StoreError("Environment count must divide across rollout workers")
    pieces_per_worker = learner_gpus // math.gcd(rollout_workers, learner_gpus)
    if (env["total_num_envs"] // rollout_workers) % pieces_per_worker:
        raise StoreError("Each rollout batch must divide into complete actor shards")
    if actor["global_batch_size"] % (actor["micro_batch_size"] * learner_gpus):
        raise StoreError("Global batch must divide across micro-batches and learner GPUs")
    samples = env["total_num_envs"] * algorithm["rollout_epoch"] * env["max_steps_per_rollout_epoch"]
    if samples % actor["global_batch_size"]:
        raise StoreError("The optimizer batch must divide the collected sample count")
    return integer_fields


def validate_request(run_id, steps, image, model_path, limits):
    if not SAFE_ID.fullmatch(run_id):
        raise StoreError("Invalid run ID")
    if type(steps) is not int or not 1 <= steps <= 10000:
        raise StoreError("steps must be in 1..10000")
    if not re.fullmatch(r"\d{12}\.dkr\.ecr\.[a-z0-9-]+\.amazonaws\.com(?:\.cn)?/.+@sha256:[0-9a-f]{64}", image):
        raise StoreError("Use an ECR image pinned by digest")
    if not model_path.startswith("/mnt/fsx/") or ".." in Path(model_path).parts:
        raise StoreError("The base model must be under /mnt/fsx")
    required = {"work_seconds", "acquire_seconds", "phase_seconds", "cleanup_seconds", "poll_seconds"}
    if set(limits) != required or any(type(v) is not int or v < 1 for v in limits.values()):
        raise StoreError("All lifecycle time limits must be positive integers")


def verify_upstream(path):
    import json
    manifest = json.loads(Path(__file__).with_name("upstream-contract.json").read_text())
    for relative, expected in manifest["files"].items():
        source = Path(path) / relative
        if not source.is_file() or file_digest(source) != expected:
            raise StoreError(f"Unqualified RLinf source: {relative}; expected {PINNED_RLINF}")


def fingerprint_inputs(roots):
    """Freeze shared executable source and model/processor metadata for a run."""
    files = {}
    for root in roots:
        root = Path(root)
        if not root.is_dir():
            raise StoreError(f"Required input directory is missing: {root}")
        for path in sorted(root.rglob("*")):
            if (path.suffix in {".py", ".json", ".yaml", ".yml"}
                    and not any(part.startswith(".") for part in path.relative_to(root).parts)
                    and path.is_file()):
                if path.is_symlink():
                    raise StoreError(f"Input source must not be a symlink: {path}")
                files[str(path)] = file_digest(path)
    if not files:
        raise StoreError("Input provenance contains no source or metadata files")
    return {"roots": list(map(str, roots)), "files": files}


def verify_inputs(expected):
    if fingerprint_inputs(expected["roots"]) != expected:
        raise StoreError("Shared code or model metadata changed during the run")


def validate_phase_role(phase, role):
    if role not in ("rollout", "learner"):
        raise StoreError("Regional role must be rollout or learner")
    allowed = {"rollout": {"collect"}, "learner": {"bootstrap", "learn"}}
    if phase not in allowed[role]:
        raise StoreError(f"Regional role {role} cannot execute phase {phase}")


def regional_placement(nodes, phase, learner_gpus, rollout_workers, role):
    validate_phase_role(phase, role)
    if learner_gpus not in (4, 8) or not 1 <= rollout_workers <= 16:
        raise StoreError("Unsupported regional worker counts")
    if sorted(n["rank"] for n in nodes) != list(range(len(nodes))):
        raise StoreError("Regional node ranks must be unique and contiguous")
    accelerators = []
    for node in sorted(nodes, key=lambda n: n["rank"]):
        if len(node["accelerators"]) != node["gpus"]:
            raise StoreError("Regional accelerator inventory does not match GPU count")
        accelerators.extend(node["accelerators"])
    if accelerators != list(range(len(accelerators))):
        raise StoreError("Regional accelerator ranks must be unique and contiguous")
    control = [n for n in nodes if n["role"] == "control"]
    local = [n for n in nodes if n["role"] == role]
    if (len(control) != 1 or control[0]["gpus"]
            or len(nodes) != len(control) + len(local)):
        raise StoreError("Regional cluster requires one CPU control node and only its local role")
    expected_nodes, expected_gpus = (rollout_workers, 1) if role == "rollout" else (1, learner_gpus)
    if len(local) != expected_nodes or any(n["gpus"] != expected_gpus for n in local):
        raise StoreError("Regional GPU topology does not match the request")
    # Pinned ComponentPlacement's reserved "node" group counts processes
    # independently of GPUs. The absent component is a logical destination for
    # native world-size/partition validation only; phase.execute never launches it.
    logical_count = learner_gpus if role == "rollout" else rollout_workers
    logical = {"node_group": "node",
               "placement": f'{control[0]["rank"]}:0-{logical_count - 1}'}
    physical = ",".join(str(a) for n in sorted(local, key=lambda n: n["rank"])
                        for a in n["accelerators"])
    return ({"actor": logical, "env,rollout": physical} if role == "rollout"
            else {"actor": physical, "env,rollout": logical})


def phase_placement(nodes, phase, learner_gpus, rollout_workers, *, role=None):
    """Use observed node roles, not IP ordering or fixed global GPU ordinals.

    During collection the actor is only a logical destination for the serialized
    partition map. No actor worker is launched on that CPU placement.
    """
    if role is not None:
        return regional_placement(nodes, phase, learner_gpus, rollout_workers, role)
    if phase not in {"bootstrap", "collect", "learn"}:
        raise StoreError("Unknown phase")
    control = [n for n in nodes if n["role"] == "control"]
    learners = [n for n in nodes if n["role"] == "learner"]
    rollouts = [n for n in nodes if n["role"] == "rollout"]
    if len(control) != 1 or control[0]["gpus"] or len(rollouts) != rollout_workers:
        raise StoreError("Observed control/rollout topology does not match the request")
    if len(nodes) != len(control) + len(learners) + len(rollouts):
        raise StoreError("Unrecognized node in the Ray cluster")
    if any(n["gpus"] != 1 for n in rollouts):
        raise StoreError("Each rollout node must expose exactly one GPU")
    if phase == "collect":
        if learners:
            raise StoreError("Collection starts only after the learner has been released")
        actor = {"node_group": "node", "placement": f'{control[0]["rank"]}:0-{learner_gpus - 1}'}
    else:
        if len(learners) != 1 or learners[0]["gpus"] != learner_gpus:
            raise StoreError("The expected learner node and GPU count are not ready")
        actor = ",".join(map(str, learners[0]["accelerators"]))
    rollout_ranks = [a for n in sorted(rollouts, key=lambda n: n["rank"]) for a in n["accelerators"]]
    return {"actor": actor, "env,rollout": ",".join(map(str, rollout_ranks))}


def phase_config(spec, nodes, phase, version, checkpoint_weights=None, *, role=None):
    cfg = copy.deepcopy(spec["training"])
    cfg["cluster"] = {
        "num_nodes": len(nodes),
        "component_placement": phase_placement(
            nodes, phase, spec["learner_gpus"], spec["rollout_workers"], role=role),
    }
    cfg["runner"]["max_epochs"] = spec["steps"]
    cfg["runner"]["resume_dir"] = None
    cfg["runner"]["logger"]["log_path"] = str(Path(spec["run_directory"]) / "logs")
    if checkpoint_weights is not None:
        cfg["runner"]["ckpt_path"] = str(checkpoint_weights)
    else:
        cfg["runner"].pop("ckpt_path", None)
    # Each new collection phase is a reproducible episode-reset stream. Retried
    # uncommitted collection uses the same stream; it is not mid-episode resume.
    cfg["env"]["train"]["seed"] = int(cfg["env"]["train"].get("seed", 0)) + version
    validate_training_config(cfg, spec["learner_gpus"], spec["rollout_workers"])
    return cfg
