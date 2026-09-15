"""Recover failed training without restarting completed bounded training.

Environment: NAMESPACE (training), RAYCLUSTER (gr00t-rl-training), LOG
(/tmp/auto-recover.log), MAX_RECOVERIES (20), MAX_MONITOR_SECONDS (86400).
RECOVERY_START_TIMEOUT (600) bounds waiting for a replacement head after mutation.
Optional RUN_DIR selects an exact run; RESULTS_ROOT overrides the derived root.
Requires TRAIN_HOLD_AFTER_EXIT=true and an explicit run identity.
The monitor does not allocate or release AWS capacity. Keep a separate teardown
deadline. Evaluation clusters are refused.
"""
from datetime import datetime, timezone
import inspect
import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import time

ERRORS = re.compile(
    r"Connection closed by peer|Application timeout caused pair closure|"
    r"Unsupported object type|UnpicklingError|Timed out waiting [0-9]+ms for recv operation")
RUN_FIELDS = ("TRAIN_RUN_ID", "MODEL_PATH", "CONFIG_NAME", "PPO_MODE", "COMPUTE_BACKEND",
              "MAX_EPOCHS", "LEARNER_GPUS", "MICRO_BATCH_SIZE", "NUM_ROLLOUT_WORKERS", "ENVS_PER_WORKER")


class ReadInterrupted(RuntimeError):
    """A recovery decision failed before any mutation was attempted."""


def inspect_run(directory, started):
    """Runs inside the pod, including all filesystem and process discovery."""
    import json
    import pathlib
    import re
    root = pathlib.Path(directory)
    terminal = root / "training-result.json"
    result = None
    if terminal.is_file() and terminal.stat().st_mtime >= started:
        result = json.loads(terminal.read_text())
        if result.get("log_dir") != str(root) or type(result.get("exit_code")) is not int:
            raise ValueError("Training terminal result does not identify this run")
    checkpoints = []
    for path in (root / "gr00t_assemble_trocar/checkpoints").glob("global_step_*"):
        match = re.fullmatch(r"global_step_([0-9]+)", path.name)
        weights = path / "actor/model_state_dict/full_weights.pt"
        metadata = path / "actor/dcp_checkpoint/.metadata"
        shards = list((path / "actor/dcp_checkpoint").glob("*.distcp"))
        if (match and weights.is_file() and weights.stat().st_size
                and metadata.is_file() and metadata.stat().st_size
                and shards and all(p.stat().st_size for p in shards)):
            checkpoints.append((int(match[1]), str(path)))
    pids = []
    for proc in pathlib.Path("/proc").glob("[0-9]*"):
        try:
            args = (proc / "cmdline").read_bytes().decode(errors="replace").split("\0")
            if any(pathlib.PurePosixPath(arg).name in
                   ("train_embodied_agent.py", "train_async.py") for arg in args):
                pids.append(int(proc.name))
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            pass
    return {"terminal": result, "pids": pids,
            "checkpoint": max(checkpoints)[1] if checkpoints else None}


def environment(pod):
    return {item["name"]: item["value"] for item in
            pod["spec"]["containers"][0].get("env", []) if "value" in item}


def run_directory(pod, root_override=None, run_override=None):
    env = environment(pod)
    if env.get("MODE", "train") != "train":
        raise ValueError("Auto-recovery is only for training; refusing this evaluation pod")
    if env.get("TRAIN_HOLD_AFTER_EXIT") != "true":
        raise ValueError("Recovery requires TRAIN_HOLD_AFTER_EXIT=true; deploy with train_run_id")
    config = env.get("CONFIG_NAME") or (
        "isaaclab_async_ppo_gr00t_assemble_trocar" if env.get("PPO_MODE") == "async"
        else "isaaclab_ppo_gr00t_assemble_trocar")
    root = PurePosixPath(root_override or
        "/mnt/fsx/rl-training/results/"
        f"{config}_"
        f"{env.get('COMPUTE_BACKEND', 'eks')}_train")
    path = run_override or env.get("RESUME_LOG_DIR")
    if not path and env.get("TRAIN_RUN_ID"):
        path = str(root / env["TRAIN_RUN_ID"])
    if not path:
        raise ValueError("Recovery requires TRAIN_RUN_ID, RESUME_LOG_DIR or an explicit RUN_DIR")
    path = PurePosixPath(path)
    if not path.is_absolute() or ".." in path.parts or path.parent != root:
        raise ValueError(f"Run directory must identify one run directly under {root}")
    return str(path)


class Kubernetes:
    def __init__(self, namespace, cluster, emit=print):
        self.namespace, self.cluster = namespace, cluster
        self.emit = emit

    def call(self, *args, input=None, timeout=90):
        rest = "0" if args[0] == "exec" else "20s"
        command = ["kubectl", "--request-timeout=" + rest, "-n", self.namespace, *args]
        return subprocess.run(command, input=input, text=True, capture_output=True,
                              check=True, timeout=timeout).stdout

    def head(self):
        # A wrong namespace/cluster is a configuration error, not an idle head.
        cluster = json.loads(self.call("get", "raycluster", self.cluster, "-o", "json"))
        if cluster["metadata"].get("deletionTimestamp"):
            raise RuntimeError("RayCluster is being deleted; stopping recovery")
        rows = json.loads(self.call("get", "pods", "-l",
            f"ray.io/cluster={self.cluster},ray.io/node-type=head", "-o", "json"))["items"]
        rows = [p for p in rows if not p["metadata"].get("deletionTimestamp")]
        if len(rows) > 1:
            raise RuntimeError("Multiple active head pods; refusing ambiguous recovery")
        return rows[0] if rows else None

    def probe(self, pod, directory, started):
        source = inspect.getsource(inspect_run)
        source += "\nimport json,sys\nprint(json.dumps(inspect_run(sys.argv[1], float(sys.argv[2]))))\n"
        return json.loads(self.call("exec", "-i", pod["metadata"]["name"], "--",
            "/isaac-sim/python.sh", "-", directory, str(started), input=source))

    def prepare_recovery(self, pod, directory):
        current = json.loads(self.call("get", "pod", pod["metadata"]["name"], "-o", "json"))
        if (current["metadata"]["uid"] != pod["metadata"]["uid"]
                or current["metadata"].get("deletionTimestamp")):
            raise RuntimeError("Head changed during recovery inspection")
        cluster = json.loads(self.call("get", "raycluster", self.cluster, "-o", "json"))
        if cluster["metadata"].get("deletionTimestamp"):
            raise RuntimeError("RayCluster is being deleted; refusing recovery")
        container = cluster["spec"]["headGroupSpec"]["template"]["spec"]["containers"][0]
        if container.get("image") != pod["spec"]["containers"][0].get("image"):
            raise RuntimeError("RayCluster image changed; refusing recovery of a different run")
        env = list(container.get("env", []))
        if next((item.get("value") for item in env if item["name"] == "MODE"), "train") != "train":
            raise RuntimeError("RayCluster changed to evaluation; refusing recovery")
        current_env = {item["name"]: item.get("value") for item in env}
        observed_env = environment(pod)
        for name in RUN_FIELDS:
            if current_env.get(name) != observed_env.get(name):
                raise RuntimeError(f"RayCluster {name} changed; refusing recovery of a different run")
        started = current["status"]["containerStatuses"][0]["state"]["running"]["startedAt"]
        snapshot = completion_snapshot(self, current, self.probe(
            current, directory, datetime.fromisoformat(started.replace("Z", "+00:00")).timestamp()))
        if snapshot["terminal"] and snapshot["terminal"]["exit_code"] == 0:
            return None
        if not snapshot["checkpoint"]:
            raise RuntimeError("Checkpoint disappeared before recovery")
        checkpoint = snapshot["checkpoint"]
        updates = {"RESUME_DIR": checkpoint, "RESUME_LOG_DIR": directory,
                   "TRAIN_HOLD_AFTER_EXIT": "true"}
        env = [item for item in env if item["name"] not in updates]
        env += [{"name": name, "value": value} for name, value in updates.items()]
        patch = [
            {"op": "test", "path": "/metadata/resourceVersion",
             "value": cluster["metadata"]["resourceVersion"]},
            {"op": "test", "path": "/metadata/uid", "value": cluster["metadata"]["uid"]},
            {"op": "add", "path": "/spec/headGroupSpec/template/spec/containers/0/env", "value": env},
        ]
        return patch, checkpoint

    def recover(self, pod, directory, deadline=None):
        try:
            prepared = self.prepare_recovery(pod, directory)
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
            if transient_read(exc):
                raise ReadInterrupted(str(exc)) from exc
            raise
        if prepared is None:
            return False
        patch, checkpoint = prepared
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError("Monitor deadline reached before the recovery mutation")
        # An error from here may follow a successful server-side mutation.
        # Propagate it; never classify it as a retryable observation.
        self.call("patch", "raycluster", self.cluster, "--type=json", "-p", json.dumps(patch))
        self.emit(f"Recovery resume settings patched: {checkpoint}; deleting Ray pods.")
        self.call("delete", "pods", "-l", f"ray.io/cluster={self.cluster}", "--grace-period=10")
        return checkpoint


def completion_snapshot(client, pod, snapshot):
    """Use current-container exit reporting even when the FSx result write failed."""
    if snapshot["terminal"] is None and not snapshot.get("pids"):
        logs = client.call("logs", pod["metadata"]["name"], "--tail=2000")
        codes = re.findall(
            r"^TRAINING_PROCESS_EXIT ([0-9]+)$|"
            r"^Training finished \(exit ([0-9]+)\); waiting for compute teardown\.$",
            logs, re.MULTILINE)
        if codes:
            snapshot = dict(snapshot, terminal={"exit_code": int(codes[-1][0] or codes[-1][1])})
        elif re.search(r"^TRAINING_RECOVERY_REQUIRED .+$", logs, re.MULTILINE):
            snapshot = dict(snapshot, recovery_required=True)
    return snapshot


def transient_read(error):
    if isinstance(error, subprocess.TimeoutExpired):
        return True
    detail = ((getattr(error, "stderr", None) or "") + " " + str(error)).lower()
    if any(text in detail for text in ("forbidden", "unauthorized", "authorization error")):
        return False
    return (bool(re.search(r'\bpods?\s+"[^"]+"\s+not found\b', detail))
            or "pod does not exist" in detail
            or ("error dialing backend" in detail and bool(re.search(r"\beof\b", detail)))
            or any(text in detail for text in (
        "timeout", "timed out", "connection reset", "connection refused", "unexpected eof",
        "service unavailable", "too many requests", "container not found", "container not running",
    )))


def observe(client, previous_start, previous_directory, recovering_uid, root_override, run_override, emit):
    """Retry transient reads by reacquiring the head, never by replaying mutations."""
    try:
        pod = client.head()
        if not pod or pod["status"]["phase"] != "Running" or pod["metadata"]["uid"] == recovering_uid:
            return None
        running = pod["status"].get("containerStatuses", [{}])[0].get("state", {}).get("running")
        if not running:
            return None
        identity = (pod["metadata"]["uid"], running["startedAt"])
        started = datetime.fromisoformat(running["startedAt"].replace("Z", "+00:00")).timestamp()
        directory = previous_directory if identity == previous_start else None
        if directory is None:
            directory = run_directory(pod, root_override=root_override, run_override=run_override)
        snapshot = completion_snapshot(client, pod, client.probe(pod, directory, started))
        logs = "" if snapshot["terminal"] and snapshot["terminal"]["exit_code"] == 0 else \
            client.call("logs", pod["metadata"]["name"], "--since=10m", "--tail=2000")
        return pod, identity, directory, started, snapshot, logs
    except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
        if not transient_read(exc):
            raise
        emit(f"Read interrupted; reacquiring the head within the monitor deadline: {exc}")
        return None


def monitor(client, emit, *, max_recoveries=20, max_seconds=86400,
            recovery_start_timeout=600, root_override=None, run_override=None, pause=time.sleep):
    deadline = time.monotonic() + max_seconds
    recoveries = missing = 0
    observed_start = recovering_uid = directory = None
    binding = expected_checkpoint = recovery_start_deadline = None
    head_changed = False
    seen_training = False
    while time.monotonic() < deadline:
        if recovery_start_deadline is not None and time.monotonic() >= recovery_start_deadline:
            raise TimeoutError("Replacement head did not start within RECOVERY_START_TIMEOUT")
        sample = observe(client, observed_start, directory, recovering_uid, root_override, run_override, emit)
        if sample is None:
            pause(30)
            continue
        pod, identity, directory, started, snapshot, logs = sample
        uid = pod["metadata"]["uid"]
        env = environment(pod)
        current_binding = (directory, tuple(env.get(name) for name in RUN_FIELDS),
                           pod["spec"]["containers"][0].get("image"))
        if binding is None:
            binding = current_binding
        elif current_binding != binding:
            raise RuntimeError("Training run or configuration changed; refusing recovery of another run")
        if identity != observed_start:
            if expected_checkpoint is not None:
                if env.get("RESUME_DIR") != expected_checkpoint or env.get("RESUME_LOG_DIR") != directory:
                    raise RuntimeError("Replacement head did not receive the requested resume settings")
                emit(f"Replacement head observed: {uid}; resume settings confirmed.")
                expected_checkpoint = recovery_start_deadline = recovering_uid = None
            elif observed_start is not None:
                head_changed = True
                emit("Unexpected head/container replacement; checkpoint recovery required.")
            observed_start, missing, seen_training = identity, 0, False
        terminal = snapshot["terminal"]
        if terminal and terminal["exit_code"] == 0:
            emit(f"Training completed successfully: {directory}; no recovery requested.")
            return 0
        if snapshot["pids"]:
            seen_training = True
            missing = 0
        elif seen_training or time.time() - started >= 1800:
            missing += 1
        failed = (terminal is not None or head_changed or snapshot.get("recovery_required", False)
                  or missing >= 3 or len(ERRORS.findall(logs)) >= 5)
        if not failed:
            pause(60)
            continue
        if recoveries >= max_recoveries:
            raise RuntimeError("MAX_RECOVERIES reached; inspect the run and its teardown deadline")
        interrupted = False
        for _ in range(5):
            if snapshot["checkpoint"]:
                break
            pause(30)
            try:
                snapshot = completion_snapshot(client, pod, client.probe(pod, directory, started))
            except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
                if not transient_read(exc):
                    raise
                emit(f"Checkpoint read interrupted; reacquiring the head: {exc}")
                interrupted = True
                break
            if snapshot["terminal"] and snapshot["terminal"]["exit_code"] == 0:
                emit(f"Training completed while checking checkpoints: {directory}.")
                return 0
        if interrupted:
            continue
        if not snapshot["checkpoint"]:
            raise RuntimeError(f"No resumable checkpoint found for the active run {directory}")
        if time.monotonic() >= deadline:
            raise TimeoutError("Monitor deadline reached before recovery")
        try:
            recovered_checkpoint = client.recover(pod, directory, deadline=deadline)
        except ReadInterrupted as exc:
            emit(f"Recovery read interrupted before any mutation; reacquiring the head: {exc}")
            pause(30)
            continue
        if not recovered_checkpoint:
            emit(f"Training completed before recovery: {directory}.")
            return 0
        recoveries += 1
        head_changed = False
        recovering_uid = uid
        expected_checkpoint = recovered_checkpoint
        recovery_start_deadline = min(deadline, time.monotonic() + recovery_start_timeout)
        emit(f"Recovery {recoveries}: {recovered_checkpoint}; waiting for a new head.")
        pause(30)
    raise TimeoutError("MAX_MONITOR_SECONDS reached; the monitor does not release AWS capacity")


def main():
    log = Path(os.environ.get("LOG", "/tmp/auto-recover.log"))
    def emit(message):
        with log.open("a") as stream:
            stream.write(f"[{datetime.now(timezone.utc).isoformat()}] {message}\n")
    try:
        maximum = int(os.environ.get("MAX_RECOVERIES", "20"))
        seconds = int(os.environ.get("MAX_MONITOR_SECONDS", "86400"))
        start_timeout = int(os.environ.get("RECOVERY_START_TIMEOUT", "600"))
        if maximum < 0 or seconds < 1 or start_timeout < 1:
            raise ValueError("MAX_RECOVERIES must be nonnegative; monitor and recovery-start timeouts must be positive")
        return monitor(Kubernetes(os.environ.get("NAMESPACE", "training"),
                                  os.environ.get("RAYCLUSTER", "gr00t-rl-training"), emit=emit),
                       emit, max_recoveries=maximum, max_seconds=seconds,
                       recovery_start_timeout=start_timeout,
                       root_override=os.environ.get("RESULTS_ROOT"), run_override=os.environ.get("RUN_DIR"))
    except (Exception, KeyboardInterrupt) as exc:
        emit(f"Monitor stopped: {exc}")
        print(f"ERROR: {exc}", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
