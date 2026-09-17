"""Publish run-scoped RL metrics and checkpoint observations to CloudWatch.

Preview is the default. --execute requires --expected-account. The optional
operator-host watch loop reads the Ray head; it never starts or recovers training.
"""
from datetime import datetime, timezone
import argparse
import fcntl
import hashlib
import inspect
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import time

METRICS = {
    "time/step": ("PpoStepSeconds", "Seconds"),
    "time/generate_rollouts": ("RolloutSeconds", "Seconds"),
    "time/sync_weights": ("WeightSyncSeconds", "Seconds"),
    "time/actor_training": ("ActorTrainingSeconds", "Seconds"),
    "env/num_trajectories": ("RolloutTrajectories", "Count"),
    "env/return": ("TrainingReturn", "None"),
    "env/success_once": ("TrainingSuccessOncePercent", "Percent"),
    "train/actor/policy_loss": ("PolicyLoss", "None"),
    "train/critic/value_loss": ("ValueLoss", "None"),
    "train/actor/grad_norm": ("GradientNorm", "None"),
    "train/actor/approx_kl": ("ApproximateKL", "None"),
    "train/actor/clip_fraction": ("ClipFraction", "None"),
}
EXTRA_UNITS = {
    "LoggedStep": "Count", "TrajectoriesPerCollectionSecond": "Count/Second",
    "NonfiniteScalarCount": "Count", "ExportVerifiedStep": "Count",
    "ExportVerifiedFiles": "Count",
}


def utc(value):
    if isinstance(value, (int, float)) and math.isfinite(value):
        return datetime.fromtimestamp(value, timezone.utc)
    result = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if result.tzinfo is None:
        raise ValueError("Timestamps must include a timezone")
    return result.astimezone(timezone.utc)


def load_config(path):
    config = json.loads(Path(path).read_text())
    for key in ("run_id", "region", "cluster_name", "backend", "ppo_mode"):
        if not isinstance(config.get(key), str) or not config[key].strip():
            raise ValueError(f"Missing {key}")
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,160}", config["run_id"]):
        raise ValueError("run_id must be a single safe name")
    if config["backend"] not in ("eks", "hyperpod-eks"):
        raise ValueError("Monitoring supports the two EKS backends")
    if config["ppo_mode"] not in ("sync", "async"):
        raise ValueError("ppo_mode must be sync or async")
    config.setdefault("metric_namespace", "GR00T/RL")
    config.setdefault("log_group", "/gr00t/rl/monitoring")
    config.setdefault("dashboard_name", "GR00T-RL-PostTraining")
    config.setdefault("native_log_group", f"/aws/containerinsights/{config['cluster_name']}/application")
    if config["metric_namespace"].startswith("AWS/"):
        raise ValueError("Use a custom metric namespace")
    return config


def read_run(directory, tags):
    """Self-contained read-only probe; also runs through Isaac Sim's Python."""
    import json
    from pathlib import Path
    import re
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    root = Path(directory)
    scalars = {}
    for path in sorted(root.rglob("*tfevents*")):
        if not path.is_file():
            continue
        event = EventAccumulator(str(path), size_guidance={"scalars": 0},
                                 purge_orphaned_data=False).Reload()
        for tag in set(event.Tags().get("scalars", [])) & set(tags):
            scalars.setdefault(tag, []).extend(
                {"step": x.step, "value": x.value, "wall_time": x.wall_time}
                for x in event.Scalars(tag)
            )
    checkpoints = []
    for folder in (root / "gr00t_assemble_trocar/checkpoints").glob("global_step_*"):
        match = re.fullmatch(r"global_step_([0-9]+)", folder.name)
        if not match:
            continue
        actor = folder / "actor"
        files = [actor / "model_state_dict/full_weights.pt",
                 actor / "dcp_checkpoint/.metadata",
                 *sorted((actor / "dcp_checkpoint").glob("*.distcp"))]
        if len(files) < 3 or any(not f.is_file() or f.stat().st_size <= 0 for f in files):
            continue
        checkpoints.append({"step": int(match[1]), "files": {
            str(f.relative_to(actor)): f.stat().st_size for f in files
        }})
    result_file = root / "training-result.json"
    terminal = json.loads(result_file.read_text()) if result_file.is_file() else None
    if terminal and terminal.get("log_dir") != str(root):
        raise ValueError("Terminal result belongs to another run")
    return {"scalars": scalars, "checkpoints": checkpoints, "terminal": terminal}


def base_record(config, kind, timestamp):
    return {
        "SchemaVersion": 1, "RecordType": kind, "RunId": config["run_id"],
        "Backend": config["backend"], "PpoMode": config["ppo_mode"],
        "ObservedAt": utc(timestamp).isoformat(),
    }


def training_records(snapshot, config):
    """Match tags to one logged iteration, never to another replay of that step."""
    scalars = snapshot["scalars"]
    anchors = scalars.get("time/step", [])
    if not anchors:
        # Async implementations can emit an actor timer without a whole-step timer.
        anchors = scalars.get("time/actor_training", [])
    records = []
    for anchor in anchors:
        timestamp = float(anchor["wall_time"])
        step = anchor["step"]
        if type(step) is not int or step < 0:
            raise ValueError("Logged step must be a nonnegative integer")
        record = base_record(config, "training", timestamp)
        record.update(LoggedStep=step, NonfiniteScalarCount=0)
        bad = []
        present = set()
        for tag, (name, _) in METRICS.items():
            candidates = [x for x in scalars.get(tag, [])
                          if x["step"] == step and abs(float(x["wall_time"]) - timestamp) <= 2]
            if not candidates:
                continue
            nearest = min(candidates, key=lambda x: abs(float(x["wall_time"]) - timestamp))
            present.add(tag)
            value = float(nearest["value"])
            if not math.isfinite(value):
                bad.append(tag)
                continue
            if tag == "env/success_once":
                if not 0 <= value <= 1:
                    raise ValueError("success_once must be a fraction")
                value *= 100
            if name.endswith("Seconds") and value < 0:
                raise ValueError("Durations cannot be negative")
            if name == "RolloutTrajectories" and (value < 0 or not value.is_integer()):
                raise ValueError("Trajectory count must be a nonnegative integer")
            record[name] = value
        if config["ppo_mode"] == "sync" and not {
            "time/step", "time/generate_rollouts", "time/sync_weights",
            "env/num_trajectories", "env/return", "train/actor/grad_norm",
        }.issubset(present):
            # The writer can flush an iteration in multiple chunks.
            continue
        record["NonfiniteScalarCount"] = len(bad)
        if bad:
            record["NonfiniteTags"] = bad
        duration = record.get("RolloutSeconds", 0)
        count = record.get("RolloutTrajectories")
        if config["ppo_mode"] == "sync" and duration > 0 and count is not None and count >= 0:
            record["TrajectoriesPerCollectionSecond"] = count / duration
        record["Source"] = "original_tensorboard_scalars"
        records.append(record)
    unique = {fingerprint(x): x for x in records}
    return sorted(unique.values(), key=lambda x: (x["ObservedAt"], x["LoggedStep"]))


def fingerprint(record):
    return hashlib.sha256(json.dumps(record, sort_keys=True, allow_nan=False).encode()).hexdigest()


def emf(record, config):
    if any(record.get(k) != config[v] for k, v in
           (("RunId", "run_id"), ("Backend", "backend"), ("PpoMode", "ppo_mode"))):
        raise ValueError("Observation identity differs from the selected run")
    if record.get("RecordType") not in ("training", "checkpoint"):
        raise ValueError("Unsupported monitoring record type")
    units = {name: unit for name, unit in METRICS.values()} | EXTRA_UNITS
    metrics = []
    for name, unit in units.items():
        if name in record:
            if not isinstance(record[name], (int, float)) or not math.isfinite(record[name]):
                raise ValueError(f"Invalid {name}")
            metrics.append({"Name": name, "Unit": unit})
    if not metrics:
        raise ValueError("Observation has no supported metrics")
    return record | {
        "EventId": fingerprint(record),
        "_aws": {
            "Timestamp": int(utc(record["ObservedAt"]).timestamp() * 1000),
            "CloudWatchMetrics": [{
                "Namespace": config["metric_namespace"],
                "Dimensions": [["RunId", "Backend", "PpoMode"]],
                "Metrics": metrics,
            }],
        },
    }


def validate_files(files, learner_gpus):
    required = ("model_state_dict/full_weights.pt", "dcp_checkpoint/.metadata")
    if any(type(files.get(k)) is not int or files[k] <= 0 for k in required):
        raise ValueError("Checkpoint needs nonempty weights and distributed metadata")
    shards = [key for key in files if key.startswith("dcp_checkpoint/") and key.endswith(".distcp")]
    if len(shards) < learner_gpus:
        raise ValueError("Checkpoint has fewer distributed shards than learner ranks")
    if any(type(size) is not int or size <= 0 for size in files.values()):
        raise ValueError("Checkpoint files must have positive sizes")
    if any(PurePosixPath(key).is_absolute() or ".." in PurePosixPath(key).parts for key in files):
        raise ValueError("Checkpoint file names must be relative")


def verify_checkpoint(candidate, config, s3, observed_at=None):
    """Check all recorded local file sizes against their exported S3 objects."""
    files = candidate["files"]
    validate_files(files, int(config["learner_gpus"]))
    uri = config["s3_run_uri"].rstrip("/")
    if not uri.startswith("s3://"):
        raise ValueError("s3_run_uri must identify the run's exported directory")
    bucket, prefix = uri[5:].split("/", 1)
    if PurePosixPath(prefix).name != config["run_id"]:
        raise ValueError("S3 prefix must identify the selected run")
    actor_prefix = f"{prefix}/gr00t_assemble_trocar/checkpoints/global_step_{candidate['step']}/actor/"
    remote = {}
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=actor_prefix):
        for obj in page.get("Contents", []):
            relative = obj["Key"][len(actor_prefix):]
            if relative in files:
                remote[relative] = obj
    if any(remote.get(key, {}).get("Size") != size for key, size in files.items()):
        return None
    record = base_record(config, "checkpoint", observed_at or datetime.now(timezone.utc).isoformat())
    record.update(
        ExportVerifiedStep=candidate["step"], ExportVerifiedFiles=len(files),
        Verification="all_recorded_files_match_s3_sizes",
        CheckpointRelativePath=f"gr00t_assemble_trocar/checkpoints/global_step_{candidate['step']}",
        ManifestSHA256=fingerprint({"files": files}),
    )
    return record


class Publisher:
    def __init__(self, config, logs, execute=False, now=None):
        self.config, self.logs, self.execute = config, logs, execute
        self.now = now or (lambda: datetime.now(timezone.utc))
        self.ready = False

    def prepare(self):
        group = self.config["log_group"]
        found = self.logs.describe_log_groups(logGroupNamePrefix=group).get("logGroups", [])
        existing = next((x for x in found if x["logGroupName"] == group), None)
        if not existing:
            self.logs.create_log_group(logGroupName=group, tags={"Project": "gr00t-rl", "Purpose": "monitoring"})
            self.logs.put_retention_policy(logGroupName=group, retentionInDays=30)
        elif existing.get("retentionInDays") and existing["retentionInDays"] < 14:
            raise ValueError("Monitoring log retention is too short for retained-record ingestion")
        try:
            self.logs.create_log_stream(logGroupName=group, logStreamName=self.config["run_id"])
        except self.logs.exceptions.ResourceAlreadyExistsException:
            pass
        self.ready = True

    def publish(self, records, state):
        bodies = []
        seen = set(state.get("published", []))
        for record in records:
            body = emf(record, self.config)
            event_id = body["EventId"]
            if event_id in seen:
                continue
            age = (self.now() - utc(record["ObservedAt"])).total_seconds()
            if age > 14 * 86400 or age < -2 * 3600:
                raise ValueError("Original timestamp is outside CloudWatch Logs ingestion limits; do not retimestamp it")
            bodies.append(body)
            seen.add(event_id)
        bodies.sort(key=lambda x: x["_aws"]["Timestamp"])
        if not self.execute:
            return bodies
        if bodies and not self.ready:
            self.prepare()
        # Keep batches small and within the service's 24-hour event-time span.
        while bodies:
            start = bodies[0]["_aws"]["Timestamp"]
            batch = []
            size = 0
            while bodies and len(batch) < 1000:
                body = bodies[0]
                message = json.dumps(body, allow_nan=False, separators=(",", ":"))
                event_size = len(message.encode()) + 26
                if batch and (size + event_size > 900000 or body["_aws"]["Timestamp"] - start > 86400000):
                    break
                if event_size > 900000:
                    raise ValueError("Monitoring event exceeds the bounded payload size")
                bodies.pop(0)
                batch.append((body, message))
                size += event_size
            result = self.logs.put_log_events(
                logGroupName=self.config["log_group"], logStreamName=self.config["run_id"],
                logEvents=[{"timestamp": body["_aws"]["Timestamp"], "message": msg} for body, msg in batch],
            )
            if result.get("rejectedLogEventsInfo"):
                raise RuntimeError(f"CloudWatch rejected event timestamps: {result['rejectedLogEventsInfo']}")
            state.setdefault("published", []).extend(body["EventId"] for body, _ in batch)
        return []


def aws_clients(config, expected):
    import boto3
    from botocore.config import Config
    session = boto3.Session(region_name=config["region"])
    policy = Config(connect_timeout=10, read_timeout=30, retries={"max_attempts": 2})
    identity = session.client("sts", config=policy).get_caller_identity()
    if not expected or identity["Account"] != expected:
        raise ValueError("AWS identity must match --expected-account before any write")
    return {name: session.client(name, config=policy) for name in ("logs", "cloudwatch", "s3")}


def kubernetes_snapshot(config):
    from auto_recover import Kubernetes, RUN_FIELDS, environment, run_directory
    kube = Kubernetes(config.get("kubernetes_namespace", "training"),
                      config.get("raycluster", "gr00t-rl-training"))
    pod = kube.head()
    if pod is None:
        return None
    statuses = pod.get("status", {}).get("containerStatuses", [])
    name = pod["spec"]["containers"][0]["name"]
    status = next((x for x in statuses if x.get("name") == name), {})
    if not status.get("state", {}).get("running") or not status.get("imageID"):
        return None
    env = environment(pod)
    if (env.get("TRAIN_RUN_ID") != config["run_id"]
            or env.get("PPO_MODE", "sync") != config["ppo_mode"]
            or env.get("COMPUTE_BACKEND", "eks") != config["backend"]):
        raise ValueError("Ray head does not identify the selected training run")
    directory = run_directory(pod, run_override=config.get("run_dir"))
    code = inspect.getsource(read_run)
    code += "\nimport json,sys\nprint(json.dumps(read_run(sys.argv[1], json.loads(sys.argv[2]))))\n"
    result = kube.call("exec", "-i", pod["metadata"]["name"], "--",
                       "/isaac-sim/python.sh", "-", directory, json.dumps(list(METRICS)), input=code)
    snapshot = json.loads(result.strip().splitlines()[-1])
    if snapshot.get("terminal") and snapshot["terminal"].get("run_id") != config["run_id"]:
        raise ValueError("Terminal marker belongs to another run")
    snapshot["runtime_signature"] = {
        "image": pod["spec"]["containers"][0]["image"],
        "image_id": (re.search(r"sha256:[a-f0-9]{64}", status["imageID"]).group(0)
                     if re.search(r"sha256:[a-f0-9]{64}", status["imageID"]) else status["imageID"]),
        "environment": {key: env.get(key) for key in RUN_FIELDS},
    }
    pods = json.loads(kube.call("get", "pods", "-l",
                               f"ray.io/cluster={kube.cluster}", "-o", "json"))["items"]
    snapshot["nodes"] = {}
    for item in pods:
        node = item.get("spec", {}).get("nodeName")
        kind = item["metadata"].get("labels", {}).get("ray.io/node-type")
        if node and kind in ("head", "worker"):
            snapshot["nodes"][node] = "learner" if kind == "head" else "rollout"
    snapshot["head_pod"] = pod["metadata"]["name"]
    snapshot["run_dir"] = directory
    return snapshot


def update_runtime_config(config, snapshot, state):
    signature = snapshot["runtime_signature"]
    if state.get("runtime_signature") not in (None, signature):
        raise ValueError("Training image/configuration changed; start a new monitoring run")
    state["runtime_signature"] = signature
    roles = state.setdefault("node_roles", dict(config.get("node_roles", {})))
    changed = False
    for node, role in snapshot["nodes"].items():
        if node in roles:
            if roles[node]["role"] != role:
                raise ValueError("Observed node changed learner/rollout role")
            continue
        count = sum(x["role"] == role for x in roles.values()) + 1
        roles[node] = {"role": role, "label": f"{role.title()} node {count}"}
        changed = True
    heads = state.setdefault("head_pods", list(config.get("head_pods", [])))
    if snapshot["head_pod"] not in heads:
        heads.append(snapshot["head_pod"])
        changed = True
    config.update(node_roles=roles, head_pods=heads)
    if snapshot.get("run_dir"):
        config["run_dir"] = snapshot["run_dir"]
    return changed


def write_state(path, state):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(state, indent=2) + "\n")
    os.replace(temporary, path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--expected-account", default=os.getenv("CDK_DEFAULT_ACCOUNT"))
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--state", default=".cloudwatch-monitor-state.json")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--events", help="Local run directory containing original TensorBoard files")
    source.add_argument("--records", help="Previously prepared monitoring records with original timestamps")
    source.add_argument("--kubernetes", action="store_true")
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--interval", type=int, default=60)
    parser.add_argument("--max-seconds", type=int, default=21600)
    parser.add_argument("--output", help="Write prepared structured records for review/replay")
    parser.add_argument("--runtime-config-out", help="Write the observed node/head configuration without changing the input file")
    parser.add_argument("--update-dashboard", action="store_true",
                        help="Discover observed nodes and refresh the owned dashboard while watching Kubernetes")
    args = parser.parse_args(argv)
    if args.interval < 10 or args.max_seconds <= 0:
        parser.error("interval must be >=10 and max-seconds must be positive")
    if args.watch and (args.records or not args.execute):
        parser.error("watch requires execute and an event-directory or Kubernetes source")
    if args.update_dashboard and not (args.kubernetes and args.execute):
        parser.error("update-dashboard requires kubernetes and execute")
    config = load_config(args.config)
    clients = aws_clients(config, args.expected_account) if args.execute else {}
    publisher = Publisher(config, clients.get("logs"), args.execute)
    state_path = Path(args.state)
    state_path.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + args.max_seconds
    target = {key: config[key] for key in
              ("run_id", "backend", "ppo_mode", "region", "log_group", "metric_namespace")}
    with state_path.with_suffix(state_path.suffix + ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = json.loads(state_path.read_text()) if state_path.exists() else {
            "run_id": config["run_id"], "target": target, "published": [], "verified_steps": [],
        }
        if state.get("target") != target:
            raise ValueError("Publication cursor belongs to another run or monitoring destination")
        if args.execute and args.watch:
            publisher.prepare()
        failed_reads = 0
        dashboard_refreshed = 0.0
        while True:
            snapshot = None
            if args.records:
                records = json.loads(Path(args.records).read_text())
            else:
                try:
                    snapshot = kubernetes_snapshot(config) if args.kubernetes else read_run(args.events, list(METRICS))
                    failed_reads = 0
                except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
                    failed_reads += 1
                    if not args.watch or failed_reads >= 5:
                        raise
                    print(f"Head read interrupted ({type(error).__name__}); retry {failed_reads}/5.", flush=True)
                    snapshot = None
                records = training_records(snapshot, config) if snapshot else []
                if snapshot and args.kubernetes:
                    changed = update_runtime_config(config, snapshot, state)
                    if args.update_dashboard and (changed or time.monotonic() - dashboard_refreshed >= 300):
                        from cloudwatch_dashboard import apply_dashboard, build_dashboard, discover_metrics
                        config["native_metrics"] = discover_metrics(config, clients["cloudwatch"])
                        apply_dashboard(config, build_dashboard(config), clients["cloudwatch"], replace=True)
                        write_state(state_path.with_suffix(".runtime-config.json"), config)
                        dashboard_refreshed = time.monotonic()
                if snapshot and args.execute and config.get("s3_run_uri"):
                    anchors = (snapshot["scalars"].get("time/step")
                               or snapshot["scalars"].get("time/actor_training", []))
                    eligible = max((x["step"] for x in anchors), default=-2)
                    eligible += 1 if config["ppo_mode"] == "sync" else 0
                    for candidate in snapshot["checkpoints"]:
                        if candidate["step"] > eligible or candidate["step"] in state.get("verified_steps", []):
                            continue
                        result = verify_checkpoint(candidate, config, clients["s3"])
                        if result:
                            records.append(result)
            preview = publisher.publish(records, state)
            if args.output:
                Path(args.output).write_text(json.dumps(records, indent=2, allow_nan=False) + "\n")
            if args.runtime_config_out:
                write_state(Path(args.runtime_config_out), config)
            if args.execute:
                for record in records:
                    if record.get("RecordType") == "checkpoint":
                        step = record["ExportVerifiedStep"]
                        if step not in state.setdefault("verified_steps", []):
                            state["verified_steps"].append(step)
                write_state(state_path, state)
                print(f"Monitoring records published or already present: {len(records)}", flush=True)
            else:
                print(json.dumps(preview, indent=2, allow_nan=False))
            if not args.watch:
                break
            terminal = snapshot.get("terminal") if snapshot else None
            if terminal and terminal.get("exit_code") == 0:
                anchors = (snapshot["scalars"].get("time/step")
                           or snapshot["scalars"].get("time/actor_training", []))
                latest = max((x["step"] for x in anchors), default=-2)
                latest += 1 if config["ppo_mode"] == "sync" else 0
                required = [x["step"] for x in snapshot["checkpoints"] if x["step"] <= latest]
                if not config.get("s3_run_uri") or (required and all(x in state["verified_steps"] for x in required)):
                    print("Training completed; monitoring stopped.", flush=True)
                    break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Monitoring deadline reached; no compute action was taken")
            time.sleep(min(args.interval, remaining))


if __name__ == "__main__":
    main()
