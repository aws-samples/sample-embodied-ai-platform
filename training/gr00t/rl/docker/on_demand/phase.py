"""Execute one bounded, independently restartable RLinf phase on a CPU head."""
import argparse
import json
import math
import os
from pathlib import Path
import sys
import time

from .checkpoint import required_native_files
from .config import partition, phase_config, validate_phase_role, verify_inputs, verify_upstream
from .scheduler import create_cluster
from .store import Store, StoreError, publish_json


def plain_metrics(value, *, path=(), diagnostics=None):
    if isinstance(value, dict):
        return {str(k): plain_metrics(v, path=path + (k,), diagnostics=diagnostics)
                for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [plain_metrics(v, path=path + (i,), diagnostics=diagnostics)
                for i, v in enumerate(value)]
    if value is None or isinstance(value, (str, bool, int)):
        return value
    try:
        number = float(value)
    except (ValueError, TypeError):
        return str(value)
    if not math.isfinite(number):
        # Pinned EmbodiedFSDPActor returns one flat metric dict per rank.
        # Its critic intentionally emits NaN when explained variance is
        # undefined. Keep that diagnostic unavailable, never zero or finite.
        if (math.isnan(number) and diagnostics is not None and len(path) == 3
                and path[0] == "training" and type(path[1]) is int
                and path[2] == "critic/explained_variance"):
            diagnostics.append({
                "path": ["metrics", *path], "original_value": "NaN",
                "reason": "upstream_explained_variance_undefined",
            })
            return None
        metric_path = "/".join(str(part) for part in ("metrics", *path))
        raise StoreError(
            f"A phase reported non-finite metrics at {metric_path} ({number}); "
            "refusing checkpoint publication"
        )
    return number


def metric_record(metrics, *, phase, version, elapsed_seconds):
    diagnostics = [] if phase == "learn" else None
    record = {"phase": phase, "version": version, "elapsed_seconds": elapsed_seconds,
              "metrics": plain_metrics(metrics, diagnostics=diagnostics)}
    if diagnostics:
        record["metric_diagnostics"] = diagnostics
    return record


def environment():
    fsx = Path("/mnt/fsx")
    paths = [
        fsx / "third_party/RLinf",
        fsx / "third_party/Isaac-GR00T",
        fsx / "third_party/embodied-ai-platform",
        fsx / "third_party/IsaacLab/source",
        fsx / "workflows/rheo/scripts",
        fsx / "workflows/rheo/scripts/simulation/rl",
    ]
    os.environ["RLINF_EXT_MODULE"] = "rlinf_ext"
    os.environ["EMBODIED_PATH"] = str(fsx / "third_party/embodied-ai-platform")
    os.environ["TORCHDYNAMO_DISABLE"] = "1"
    os.environ["NCCL_IB_DISABLE"] = "1"
    os.environ["NCCL_SOCKET_IFNAME"] = "eth0"
    os.environ["PYTHONPATH"] = ":".join(map(str, paths)) + ":" + os.environ.get("PYTHONPATH", "")
    sys.path[:0] = list(map(str, paths))
    verify_upstream(paths[0])


def observed_nodes(cluster):
    nodes = []
    for rank, accelerators in enumerate(cluster.accelerator_ranks):
        info = cluster.get_node_info(rank)
        nodes.append({
            "rank": rank, "role": info.default_env_vars.get("NODE_ROLE", ""),
            "gpus": info.num_accelerators, "accelerators": accelerators,
            "ray_id": info.ray_id,
        })
    return nodes


def cleanup_phase(groups, env_group=None):
    """Release phase workers only while their Ray driver is still connected."""
    import ray

    # The pinned RLinf worker-failure handler disconnects Ray before raising
    # SystemExit. Calling ray.kill afterward auto-connects a new driver whose
    # core worker does not own these handles and can abort the process.
    if not ray.is_initialized():
        return
    try:
        if env_group is not None:
            try:
                env_group.close_environments().wait()
            except Exception:
                pass
        if ray.is_initialized():
            for group in reversed(groups):
                for worker in group.worker_info_list:
                    ray.kill(worker.worker, no_restart=True)
    finally:
        ray.shutdown()


def execute(spec, phase, version, attempt, *, role=None):
    if role is not None:
        validate_phase_role(phase, role)
    verify_inputs(spec["inputs"])
    environment()
    from omegaconf import OmegaConf
    from rlinf.config import validate_cfg
    from rlinf.scheduler import Channel
    from rlinf.utils.metric_utils import compute_evaluate_metrics
    from rlinf.utils.placement import HybridComponentPlacement
    from .workers import CollectEnvWorker, CollectWorker, LearnWorker

    if role is None:
        store = Store(spec["run_directory"], spec)
    else:
        from .cross_region_store import regional_store
        store = regional_store(spec, role=role)
    kind, output_version = ("batch", version) if phase == "collect" else (
        "checkpoint", 0 if phase == "bootstrap" else version + 1)
    existing = store.load(kind, output_version)
    if existing:
        return {"artifact": existing["id"], "already_committed": True}
    parent = store.load("checkpoint", version) if phase != "bootstrap" else None
    if phase != "bootstrap" and parent is None:
        raise StoreError("The requested parent checkpoint is not committed")
    weights = parent["directory"] / "actor/model_state_dict/full_weights.pt" if phase == "collect" else None
    cluster = create_cluster("gr00t_ondemand_" + Path(attempt).name)
    nodes = observed_nodes(cluster)
    try:
        cfg = OmegaConf.create(phase_config(spec, nodes, phase, version, weights, role=role))
        cfg = validate_cfg(cfg)
        placement = HybridComponentPlacement(cfg, cluster)
    except BaseException:
        if role is not None:
            cleanup_phase([])
        raise
    groups = []
    env_group = None
    started = time.monotonic()
    try:
        if phase == "collect":
            if parent is None:
                raise StoreError("No published policy is available for collection")
            rollout = CollectWorker.create_group(cfg, spec, str(attempt), parent["id"]).launch(
                cluster, name=cfg.rollout.group_name, placement_strategy=placement.get_strategy("rollout"))
            groups.append(rollout)
            env_group = CollectEnvWorker.create_group(cfg).launch(
                cluster, name=cfg.env.group_name, placement_strategy=placement.get_strategy("env"))
            groups.append(env_group)
            rollout.init_worker().wait()
            env_group.init_worker().wait()
            rollout.set_global_step(version).wait()
            env_channel, rollout_channel = Channel.create("Env"), Channel.create("Rollout")
            env_handle = env_group.interact(input_channel=rollout_channel, output_channel=env_channel)
            rollout.generate(input_channel=env_channel, output_channel=rollout_channel, actor_channel=None).wait()
            env_results = env_handle.wait()
            parts = [p for worker in rollout.durable_parts().wait() for p in worker]
            required = [p["path"] for p in partition(spec["rollout_workers"], spec["learner_gpus"])]
            if sorted(p["path"] for p in parts) != sorted(required):
                raise StoreError("Not every planned trajectory part was produced")
            metrics = compute_evaluate_metrics([x for x in env_results if x is not None])
            env_group.close_environments().wait()
            env_group = None
        else:
            actor = LearnWorker.create_group(cfg, spec).launch(
                cluster, name=cfg.actor.group_name, placement_strategy=placement.get_strategy("actor"))
            groups.append(actor)
            actor.init_worker().wait()
            if phase == "learn":
                if parent is None:
                    raise StoreError("No parent training state is available")
                actor.restore_version(version).wait()
                actor.set_global_step(version).wait()
                actor.receive_versioned_batch(version).wait()
                advantages = actor.compute_advantages_and_returns().wait()
                training = actor.run_training().wait()
                metrics = {"advantages": advantages, "training": training}
            else:
                actor.set_global_step(0).wait()
                metrics = {"bootstrap": True}
            ranks = actor.save_version(str(attempt), output_version).wait()
            if sorted(ranks) != list(range(spec["learner_gpus"])):
                raise StoreError("Not every learner rank saved its training state")
            required = required_native_files(attempt, spec["learner_gpus"])
        publish_json(Path(attempt) / "metrics.json", metric_record(
            metrics, phase=phase, version=output_version,
            elapsed_seconds=time.monotonic() - started))
        committed = store.commit(kind, output_version, attempt, required=required + ["metrics.json"],
                                 metadata={"phase": phase, "nodes": nodes})
        return {"artifact": committed["id"], "kind": kind, "version": output_version}
    finally:
        # Kill only workers owned by this phase. A subsequent driver process
        # obtains a fresh inventory and fresh communication managers.
        cleanup_phase(groups, env_group)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-directory", required=True, type=Path)
    parser.add_argument("--phase", choices=["bootstrap", "collect", "learn"], required=True)
    parser.add_argument("--version", type=int, required=True)
    parser.add_argument("--attempt", type=Path, required=True)
    args = parser.parse_args(argv)
    spec = json.loads((args.run_directory / "run.json").read_text())["spec"]
    if str(args.run_directory) != spec["run_directory"]:
        raise StoreError("Run directory does not match its immutable specification")
    result = execute(spec, args.phase, args.version, args.attempt)
    print("ON_DEMAND_PHASE_RESULT " + json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
