"""Preview or run the optional on-demand learner from the stable CPU head."""
import argparse
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import time
import uuid

from .config import fingerprint_inputs, validate_request, validate_training_config, verify_upstream
from .aws_sdk import contract as sdk_contract
from .controller import Controller, SubprocessPhases, request_stop, stop_phase
from .hyperpod import HyperPod
from .store import Store, StoreError, publish_json


def load_settings(path):
    settings = json.loads(Path(path).read_text())
    arn = settings.get("cluster_arn", "")
    backend = settings.get("backend", "hyperpod")
    if backend not in ("hyperpod", "eks", "eks-capacity-block"):
        raise StoreError("Unknown on-demand capacity backend")
    service = "eks" if backend in ("eks", "eks-capacity-block") else "sagemaker"
    match = re.fullmatch(r"arn:aws(?:-us-gov|-cn)?:" + service
                        + r":([a-z0-9-]+):(\d{12}):cluster/([A-Za-z0-9_-]+)", arn)
    if not match:
        raise StoreError("Finish the compute deployment before starting the on-demand controller")
    if settings["region"] != match[1] or settings["account"] != match[2]:
        raise StoreError("Deployment region/account and cluster ARN do not match")
    if backend in ("eks", "eks-capacity-block"):
        if settings["cluster_name"] != match[3]:
            raise StoreError("EKS cluster name and ARN do not match")
        from .eks import learner_capacity_mode
        learner_capacity_mode(settings)
    if settings.get("ppo_mode", "sync") != "sync" or os.environ.get("PPO_MODE", "sync") != "sync":
        raise StoreError("The on-demand learner supports synchronous PPO only")
    return settings


def compose_training_config(config_dir, rlinf):
    from hydra import compose, initialize_config_dir
    with initialize_config_dir(version_base="1.1", config_dir=str(config_dir)):
        return compose(config_name="isaaclab_ppo_gr00t_assemble_trocar", overrides=[
            f"hydra.searchpath=[file://{rlinf}/examples/embodiment/config]",
        ])


def prepare_spec(args, settings):
    from omegaconf import OmegaConf, open_dict

    sdk = sdk_contract()
    limits = {
        "work_seconds": args.work_seconds, "acquire_seconds": args.acquire_seconds,
        "phase_seconds": args.phase_seconds, "cleanup_seconds": args.cleanup_seconds,
        "poll_seconds": args.poll_seconds,
    }
    model = args.model_path or settings["model_path"]
    if args.execute and args.hard_deadline_epoch is None:
        raise StoreError("Set --hard-deadline-epoch to the armed operator guard's deadline")
    if args.hard_deadline_epoch is not None and args.hard_deadline_epoch <= time.time():
        raise StoreError("The hard deadline has already passed; do not acquire capacity")
    validate_request(args.run_id, args.steps, settings["image_uri"], model, limits)
    if type(args.max_phase_attempts) is not int or not 1 <= args.max_phase_attempts <= 3:
        raise StoreError("max-phase-attempts must be in 1..3")
    if not 1 <= args.max_artifact_gib <= 1024:
        raise StoreError("max-artifact-gib must be in 1..1024")
    directory = Path("/mnt/fsx/rl-training/on-demand") / args.run_id
    config_dir = Path("/mnt/fsx/workflows/rheo/scripts/simulation/rl/rlinf_ext/config")
    os.environ["EMBODIED_PATH"] = "/mnt/fsx/third_party/embodied-ai-platform"
    verify_upstream("/mnt/fsx/third_party/RLinf")
    cfg = compose_training_config(config_dir, "/mnt/fsx/third_party/RLinf")
    with open_dict(cfg):
        cfg.actor.model.model_path = model
        cfg.rollout.model.model_path = model
        cfg.actor.micro_batch_size = int(settings["micro_batch_size"])
        cfg.actor.fsdp_config.gradient_checkpointing = True
        cfg.actor.fsdp_config.cpu_offload = False
        cfg.actor.enable_offload = False
        cfg.env.train.total_num_envs = int(settings["rollout_workers"]) * int(settings["envs_per_worker"])
        cfg.runner.max_epochs = args.steps
        cfg.runner.val_check_interval = -1
        if args.rollout_rounds is not None:
            if args.rollout_rounds < 1:
                raise StoreError("rollout-rounds must be positive")
            cfg.algorithm.rollout_epoch = args.rollout_rounds
        cfg.runner.logger.log_path = str(directory / "logs")
        if settings.get("task_description"):
            cfg.env.train.init_params.task_description = settings["task_description"]
    training = OmegaConf.to_container(cfg, resolve=True)
    validate_training_config(training, settings["learner_gpus"], settings["rollout_workers"])
    return {
        "run_id": args.run_id, "run_directory": str(directory), "steps": args.steps,
        "aws_sdk": sdk,
        "cluster_arn": settings["cluster_arn"], "capacity": {
            **settings, "poll_seconds": args.poll_seconds,
            "hard_deadline_epoch": args.hard_deadline_epoch},
        "image_uri": settings["image_uri"], "training": training,
        "learner_gpus": settings["learner_gpus"], "rollout_workers": settings["rollout_workers"],
        "limits": limits, "max_phase_attempts": args.max_phase_attempts,
        "max_artifact_bytes": args.max_artifact_gib * 1024**3,
        "hard_deadline_epoch": args.hard_deadline_epoch or int(time.time() + args.work_seconds),
        "inputs": fingerprint_inputs([
            "/mnt/fsx/third_party/RLinf/rlinf",
            "/mnt/fsx/third_party/Isaac-GR00T/gr00t",
            "/mnt/fsx/workflows/rheo/scripts",
            model,
        ]),
    }


def capacity_client(settings):
    sdk_contract()
    import boto3
    from botocore.config import Config
    session = boto3.Session(region_name=settings["region"])
    config = Config(connect_timeout=5, read_timeout=10,
                    retries={"mode": "standard", "total_max_attempts": 1})
    identity = session.client("sts", config=config).get_caller_identity()
    if identity["Account"] != settings["account"]:
        raise StoreError("AWS caller account does not match the deployment")
    if settings.get("backend") in ("eks", "eks-capacity-block"):
        return {service: session.client(service, config=config)
                for service in ("eks", "ec2", "autoscaling")}
    return session.client("sagemaker", config=config)


def capacity_backend(settings):
    if settings.get("backend") in ("eks", "eks-capacity-block"):
        from .eks import EksCapacity
        return EksCapacity(capacity_client(settings), settings)
    return HyperPod(capacity_client(settings), settings)


def ray_readiness(settings):
    import ray
    ray.init(address="auto", namespace="gr00t-on-demand-controller", logging_level="ERROR")

    def ready(group, count):
        gpu_counts = [int(n.get("Resources", {}).get("GPU", 0))
                      for n in ray.nodes() if n.get("Alive")]
        expected = settings["learner_gpus"] if group == "learner" else 1
        if gpu_counts.count(0) != 1 or any(n not in (0, 1, settings["learner_gpus"]) for n in gpu_counts):
            raise StoreError("Unexpected Ray topology in the dedicated on-demand cluster")
        return gpu_counts.count(expected) == count
    return ready


def watchdog(run_directory, token):
    if not re.fullmatch(r"[0-9a-f]{32}", token):
        raise StoreError("Invalid watchdog token")
    directory = Path(run_directory)
    spec = json.loads((directory / "run.json").read_text())["spec"]
    if str(directory) != spec["run_directory"]:
        raise StoreError("Watchdog run directory does not match its specification")
    store = Store(directory, spec)
    settings = spec["capacity"]
    backend = capacity_backend(settings)
    control = Controller(store, backend, None)
    ready_file = directory / f"watchdog-{token}.json"
    publish_json(ready_file, {"token": token, "pid": os.getpid(),
                             "pgid": os.getpgrp(), "run_hash": store.run_hash})
    while True:
        result_file = directory / "result.json"
        if result_file.exists() and json.loads(result_file.read_text()).get("compute_released"):
            return 0
        if control.aborted():
            request_stop(store, "work deadline or explicit cancellation")
            stop_phase(store)
            while True:
                try:
                    control.cleanup()
                    publish_json(directory / "watchdog-result.json",
                                 {"run_id": spec["run_id"], "compute_released": True})
                    return 0
                except Exception as exc:
                    if time.monotonic() >= control.budget.cleanup():
                        print(f"Watchdog could not confirm release: {exc}", flush=True)
                        return 1
                    time.sleep(1)  # intentional poll or retry interval. nosemgrep: arbitrary-sleep
        time.sleep(0.5)  # intentional poll or retry interval. nosemgrep: arbitrary-sleep


def arm_watchdog(store):
    token = uuid.uuid4().hex
    executable = "/isaac-sim/python.sh"
    log = (store.root / "watchdog.log").open("ab")
    try:
        process = subprocess.Popen(
            [executable, "-m", "on_demand.cli", "watchdog",
             "--run-directory", str(store.root), "--token", token],
            stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
        )
    finally:
        log.close()
    until = time.monotonic() + 30
    while time.monotonic() < until:
        if process.poll() is not None:
            raise StoreError("Deadline watchdog exited before arming; inspect watchdog.log")
        path = store.root / f"watchdog-{token}.json"
        if path.exists():
            value = json.loads(path.read_text())
            if (value.get("token") == token and value.get("run_hash") == store.run_hash
                    and value.get("pgid") == process.pid
                    and os.getpgid(value["pid"]) == process.pid):
                return process
        time.sleep(0.1)  # intentional poll or retry interval. nosemgrep: arbitrary-sleep
    os.killpg(process.pid, signal.SIGTERM)
    raise TimeoutError("Deadline watchdog did not arm")


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="Preview by default; --execute acquires GPU capacity")
    run.add_argument("--settings", default="/opt/gr00t-runtime/on_demand/deployment.json")
    run.add_argument("--run-id", required=True)
    run.add_argument("--steps", type=int, default=2)
    run.add_argument("--rollout-rounds", type=int,
                     help="Override collection rounds per update; must still satisfy batch divisibility")
    run.add_argument("--model-path")
    run.add_argument("--work-seconds", type=int, default=21600)
    run.add_argument("--hard-deadline-epoch", type=int,
                     help="Absolute deadline shared with the operator-host guard; required for --execute")
    run.add_argument("--acquire-seconds", type=int, default=3600)
    run.add_argument("--phase-seconds", type=int, default=10800)
    run.add_argument("--cleanup-seconds", type=int, default=3600)
    run.add_argument("--poll-seconds", type=int, default=10)
    run.add_argument("--max-phase-attempts", type=int, default=2)
    run.add_argument("--max-artifact-gib", type=int, default=512)
    run.add_argument("--execute", action="store_true")
    watch = sub.add_parser("watchdog")
    watch.add_argument("--run-directory", required=True)
    watch.add_argument("--token", required=True)
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    if args.command == "watchdog":
        return watchdog(args.run_directory, args.token)
    settings = load_settings(args.settings)
    spec = prepare_spec(args, settings)
    if not args.execute:
        print(json.dumps({"mode": "preview", "specification": spec,
                          "actions": ["bootstrap if needed", "collect", "acquire learner",
                                      "restore and learn", "commit", "release owned GPU groups"]},
                         indent=2, sort_keys=True))
        return 0
    store = Store(spec["run_directory"], spec)
    backend = capacity_backend(spec["capacity"])
    readiness = ray_readiness(settings)
    watched = []

    def arm():
        watched.append(arm_watchdog(store))
        return watched[-1]

    def interrupted(signum, frame):
        raise InterruptedError(f"Controller received signal {signum}")

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    control = Controller(store, backend, SubprocessPhases(store), ready=readiness, arm_watchdog=arm)
    result = control.run()
    print(json.dumps(result, indent=2, sort_keys=True))
    if result["compute_released"]:
        for process in watched:
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.terminate()
    return 0 if result["status"] == "success" else 1


if __name__ == "__main__":
    raise SystemExit(main())
