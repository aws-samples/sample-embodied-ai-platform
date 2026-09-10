#!/usr/bin/env python3
"""Owned EKS/HyperPod evaluation sweeps. Dry-run by default; results come from S3."""
import argparse
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import signal
import subprocess
import sys
import tempfile
import time
import uuid

INFRA = Path(__file__).resolve().parent
sys.path.insert(0, str(INFRA.parent / "docker" / "eval_runtime"))
import eval_contract as contract

RAY_CLUSTER = "gr00t-rl-training"
HP_CLUSTER = "gr00t-rl-hyperpod"


def positive(value):
    number = int(value)
    if number < 1:
        raise ValueError("expected positive integer")
    return number


def settings(argv=None, env=None):
    env = dict(os.environ if env is None else env)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("eks", "hyperpod-eks"), default=env.get("COMPUTE_BACKEND", "hyperpod-eks"))
    payload = parser.add_mutually_exclusive_group(required=True)
    payload.add_argument("--ckpt")
    payload.add_argument("--model-path")
    parser.add_argument("--n", type=positive, default=64)
    parser.add_argument("--stages", default="1 2 3 4")
    parser.add_argument("--max-runtime", type=positive, default=positive(env.get("MAX_RUNTIME", "10800")), help="Maximum evaluation seconds per stage, bounded by --max-total-runtime")
    parser.add_argument("--capacity-wait", type=positive, default=positive(env.get("CAPACITY_WAIT", "3600")), help="Seconds to wait for the complete GPU fleet and ready Ray pods")
    parser.add_argument("--setup-timeout", type=positive, default=positive(env.get("SETUP_TIMEOUT", "5400")), help="Maximum seconds for deployment")
    parser.add_argument("--max-total-runtime", type=positive, default=positive(env.get("MAX_TOTAL_RUNTIME", "10800")), help="Overall seconds for setup, capacity acquisition and evaluation; cleanup is separately bounded")
    parser.add_argument("--ref", default="100,93.75,85.9,78.1", help="Four reference percentages; reported with Wilson intervals")
    parser.add_argument("--execute", action="store_true")
    a = parser.parse_args(argv)
    a.env = env
    a.region = env.get("AWS_REGION", "us-east-2")
    a.account = env.get("CDK_DEFAULT_ACCOUNT", "")
    a.bucket = env.get("S3_DATA_BUCKET", "")
    a.image = env.get("IMAGE_URI", "")
    a.config = env.get("CONFIG_NAME", "isaaclab_ppo_gr00t_assemble_trocar")
    if a.config != "isaaclab_ppo_gr00t_assemble_trocar":
        raise ValueError("this profile requires CONFIG_NAME=isaaclab_ppo_gr00t_assemble_trocar")
    a.cluster = "gr00t-rl-eks" if a.backend == "eks" else "gr00t-rl-hyperpod-eks"
    a.stack = "GR00TRLEKSStack" if a.backend == "eks" else "GR00TRLHyperPodEKSStack"
    # These names are fixed in the corresponding CDK stacks. Reject desynchronized overrides.
    for name, value in (("EKS_CLUSTER_NAME", "gr00t-rl-eks"), ("EKS_STACK_NAME", "GR00TRLEKSStack"), ("K8S_NAMESPACE", "training"), ("FSX_MOUNT", "/mnt/fsx")):
        if env.get(name, value) != value:
            raise ValueError(f"{name} must match the CDK stack's {value}")
    a.stages = [int(s) for s in a.stages.split()]
    if not a.stages or any(s not in range(1, 5) for s in a.stages) or len(set(a.stages)) != len(a.stages):
        raise ValueError("--stages must contain distinct stages in 1..4")
    a.refs = [float(x) for x in a.ref.split(",")]
    if len(a.refs) != 4 or any(not math.isfinite(x) or not 0 <= x <= 100 for x in a.refs):
        raise ValueError("--ref requires four finite percentages in [0, 100]")
    if a.backend == "hyperpod-eks":
        for pin in ("FSX_SUBNET_ID", "KUBERNETES_VERSION", "HYPERPOD_AMI_ID"):
            if not env.get(pin, "").strip():
                raise ValueError(f"hyperpod-eks requires {pin} for dry-run and execution")
        if env["KUBERNETES_VERSION"] not in ("1.31", "1.32", "1.33", "1.34", "1.35"):
            raise ValueError("unsupported KUBERNETES_VERSION")
    prefix = "EKS" if a.backend == "eks" else "HYPERPOD"
    a.workers = positive(env.get(prefix + "_NUM_ROLLOUT_WORKERS", "7"))
    a.gbs = positive(env.get("EVAL_ACTOR_GBS", "2048"))
    a.mbs = positive(env.get("EVAL_ACTOR_MBS", "128"))
    if a.workers > 16 or a.n % (a.workers + 1) or a.gbs % (a.mbs * (a.workers + 1)):
        raise ValueError("eval requires 1..16 workers, N divisible by workers+1, and global batch divisible by micro batch × (workers+1)")
    # Current placement uses one global GPU rank per node, so multi-GPU instance
    # types need a separate placement profile, not an instance-type substitution.
    a.instance = env.get("EKS_ROLLOUT_INSTANCE_TYPE", "g6e.8xlarge")
    if a.backend == "eks" and a.instance not in ("g6e.8xlarge", "g6e.16xlarge"):
        raise ValueError("EKS_ROLLOUT_INSTANCE_TYPE must be a single-GPU g6e.8xlarge or g6e.16xlarge for this profile")
    a.teardown_timeout = positive(env.get("TEARDOWN_TIMEOUT", "1800"))
    a.run_id = "eval-" + uuid.uuid4().hex
    a.kind = "checkpoint" if a.ckpt else "model"
    a.source = a.ckpt or a.model_path
    a.path = a.source
    if a.source.startswith("s3://"):
        prefix = f"s3://{a.bucket}/"
        if not a.bucket or not a.source.startswith(prefix):
            raise ValueError("S3 payload must be under S3_DATA_BUCKET, which is mounted at /mnt/fsx")
        a.path = "/mnt/fsx/" + a.source[len(prefix):].rstrip("/")
    if not a.path.startswith("/mnt/fsx/") or ".." in PurePosixPath(a.path).parts:
        raise ValueError("payload must be a path under /mnt/fsx or its linked S3 bucket")
    if env.get("PPO_MODE", "sync") != "sync":
        raise ValueError("this eval driver uses the pinned synchronous RLinf checkout; unset PPO_MODE=async")
    if env.get("TRAINING_PLAN_ARN") and a.backend == "hyperpod-eks":
        raise ValueError("unset TRAINING_PLAN_ARN for on-demand evaluation")
    for key in ("EKS_FSX_CAPACITY_GIB",):
        positive(env.get(key, "1200"))
    if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", env.get("EKS_KUBERAY_VERSION", "1.1.0")):
        raise ValueError("EKS_KUBERAY_VERSION must be a semantic version")
    if a.execute:
        for name in ("CDK_DEFAULT_ACCOUNT", "VPC_ID", "S3_DATA_BUCKET", "IMAGE_URI"):
            if not env.get(name):
                raise ValueError(f"{name} is required for --execute")
        if not re.fullmatch(r"\d{12}", a.account):
            raise ValueError("CDK_DEFAULT_ACCOUNT must have 12 digits")
    return a


def expected(a, stage):
    return contract.request(a.run_id, stage, a.n, a.backend, a.kind, a.path, a.config, a.image or "<IMAGE_URI>")


def clients(a):
    import boto3
    from botocore.config import Config
    cfg = Config(connect_timeout=5, read_timeout=15, retries={"mode": "standard", "total_max_attempts": 2})
    return {name: boto3.client(name, region_name=a.region, config=cfg)
            for name in ("sts", "s3", "sagemaker", "eks", "autoscaling", "ec2", "cloudformation", "ecr")}


def pin_image(a, ecr):
    match = re.fullmatch(r"(\d{12})\.dkr\.ecr\.([a-z0-9-]+)\.amazonaws\.com(?:\.cn)?/(.+?)(?::([^/@]+)|@(sha256:[0-9a-f]{64}))", a.image)
    if not match or match[2] != a.region:
        raise ValueError("IMAGE_URI must reference private ECR in AWS_REGION")
    image_id = {"imageTag": match[4]} if match[4] else {"imageDigest": match[5]}
    response = ecr.describe_images(registryId=match[1], repositoryName=match[3], imageIds=[image_id])
    digest = response["imageDetails"][0]["imageDigest"]
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", digest):
        raise ValueError("ECR returned an invalid image digest")
    host = a.image.split("/", 1)[0]
    return f"{host}/{match[3]}@{digest}"


def hp_state(sm):
    from botocore.exceptions import ClientError
    try:
        return sm.describe_cluster(ClusterName=HP_CLUSTER)["ClusterStatus"]
    except ClientError as exc:
        if exc.response["Error"]["Code"] == "ResourceNotFound":
            return None
        raise


def deploy_command(a):
    stage = a.stages[0]
    overrides = dict(AWS_REGION=a.region, AWS_DEFAULT_REGION=a.region, CDK_DEFAULT_REGION=a.region,
                     MODE="eval", IMAGE_URI=a.image, CONFIG_NAME=a.config,
                     EVAL_START_GATE_TIMEOUT=str(a.max_total_runtime), HYPERPOD_DEFER_READINESS="1", EVAL_TOTAL_ENVS=str(a.n),
                     EVAL_ACTOR_GBS=str(a.gbs), EVAL_SUCCESS_STAGE=str(stage), EVAL_RUN_ID=a.run_id,
                     NUM_ROLLOUT_WORKERS=str(a.workers), PPO_MODE="sync")
    if hasattr(a, "kubeconfig"):
        overrides["KUBECONFIG"] = a.kubeconfig
    overrides.update(EVAL_CKPT=a.path if a.kind == "checkpoint" else "",
                     MODEL_PATH=a.path if a.kind == "model" else a.env.get("MODEL_PATH", ""))
    if a.backend == "hyperpod-eks":
        return ["env", *[f"{k}={v}" for k, v in overrides.items()], str(INFRA / "deploy-hyperpod-eks.sh"), "--execute"]
    context = dict(compute_backend="eks", mode="eval", vpc_id=a.env.get("VPC_ID", ""),
                   s3_data_bucket=a.bucket, image_uri=a.image, eval_total_envs=a.n,
                   num_rollout_workers=a.workers, rollout_instance_type=a.instance,
                   fsx_capacity_gib=a.env.get("EKS_FSX_CAPACITY_GIB", "1200"),
                   kuberay_version=a.env.get("EKS_KUBERAY_VERSION", "1.1.0"),
                   eval_actor_gbs=a.gbs, eval_success_stage=stage, eval_run_id=a.run_id,
                   eval_start_gate_timeout=a.max_total_runtime,
                   capacity_reservation_id=a.env.get("CAPACITY_RESERVATION_ID", ""))
    context["eval_ckpt"] = a.path if a.kind == "checkpoint" else ""
    context["model_path"] = a.path if a.kind == "model" else a.env.get("MODEL_PATH", "")
    for env_name, key in (("FSX_SUBNET_ID", "fsx_subnet_id"), ("EKS_ROLLOUT_SUBNET_IDS", "rollout_subnet_ids"),
                          ("EKS_EVAL_LEARNER_SUBNET_IDS", "eval_learner_subnet_ids"),
                          ("CAPACITY_RESERVATION_ID", "capacity_reservation_id")):
        if a.env.get(env_name):
            context[key] = a.env[env_name]
    if a.env.get("CAPACITY_RESERVATION_ID"):
        context["learner_instance_type"] = a.env.get("EKS_LEARNER_INSTANCE_TYPE", "p5.48xlarge")
    return ["env", *[f"{k}={v}" for k, v in overrides.items()], "cdk", "deploy", a.stack,
            *[part for key, value in context.items() for part in ("--context", f"{key}={value}")], "--require-approval", "never"]


def save_state(path, state):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(state))
    temporary.replace(path)


def command(a, argv, deadline, *, capture=False, state_path=None):
    if not a.execute:
        print("DRY-RUN >> " + shlex.join(argv))
        return ""
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("evaluation deadline exceeded")
    with subprocess.Popen(argv, cwd=INFRA, env=a.env, start_new_session=True,
                          stdout=subprocess.PIPE if capture else None, text=True) as proc:
        if state_path:
            state = json.loads(state_path.read_text()); state["child_pgid"] = proc.pid
            save_state(state_path, state)
        try:
            stdout, _ = proc.communicate(timeout=remaining)
            if proc.returncode:
                raise subprocess.CalledProcessError(proc.returncode, argv)
            return stdout or ""
        except BaseException:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=5)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            raise
        finally:
            if state_path:
                state = json.loads(state_path.read_text()); state["child_pgid"] = None
                save_state(state_path, state)


def kube(a, *args):
    return ["kubectl", "--kubeconfig", a.kubeconfig, "--request-timeout=20s", "-n", "training", *args]


def kubeconfig_command(a, aws):
    outputs = aws["cloudformation"].describe_stacks(StackName=a.stack)["Stacks"][0]["Outputs"]
    value = next(o["OutputValue"] for o in outputs if o["OutputKey"] == "KubeconfigCommand")
    argv = shlex.split(value)
    try:
        role = argv[argv.index("--role-arn") + 1]
    except (ValueError, IndexError) as exc:
        raise RuntimeError("KubeconfigCommand output lacks its authentication role") from exc
    if not re.fullmatch(r"arn:[a-z0-9-]+:iam::" + a.account + r":role/[A-Za-z0-9_+=,.@/-]+", role):
        raise RuntimeError("unexpected kubectl role ARN in stack output")
    return ["aws", "eks", "update-kubeconfig", "--name", a.cluster, "--region", a.region,
            "--role-arn", role, "--kubeconfig", a.kubeconfig]


def nodegroups(a, aws):
    groups = []
    for page in aws["eks"].get_paginator("list_nodegroups").paginate(clusterName=a.cluster):
        groups.extend(page["nodegroups"])
    result = []
    for env_name, fragment, desired in (("EKS_EVAL_LEARNER_NG", "NodegroupEva", 1), ("EKS_ROLLOUT_NG", "NodegroupRol", a.workers)):
        matches = [a.env[env_name]] if a.env.get(env_name) else [g for g in groups if fragment in g]
        if len(matches) != 1 or matches[0] not in groups:
            raise RuntimeError(f"expected exactly one {env_name} in {a.cluster}; found {matches}")
        result.append((matches[0], desired))
    return result


def resize(a, aws, name, desired, deadline):
    from botocore.exceptions import ClientError
    while time.monotonic() < deadline:
        try:
            update = aws["eks"].update_nodegroup_config(clusterName=a.cluster, nodegroupName=name,
                scalingConfig={"minSize": 0, "desiredSize": desired})["update"]["id"]
            break
        except ClientError as exc:
            if exc.response["Error"]["Code"] != "ResourceInUseException":
                raise
            time.sleep(5)
    else:
        raise TimeoutError(f"nodegroup {name} remained busy")
    while time.monotonic() < deadline:
        update_state = aws["eks"].describe_update(name=a.cluster, nodegroupName=name, updateId=update)["update"]
        if update_state["status"] == "Successful":
            return
        if update_state["status"] in ("Failed", "Cancelled"):
            raise RuntimeError(f"nodegroup update failed: {update_state}")
        time.sleep(5)
    raise TimeoutError(f"nodegroup {name} update exceeded deadline")


def cleanup(a, aws, deadline=None):
    """Bounded release of owned compute; EKS/FSx and stack are retained."""
    from botocore.exceptions import ClientError
    deadline = deadline if deadline is not None else time.monotonic() + a.teardown_timeout
    # An interrupted CDK process can leave CloudFormation creating capacity. Wait
    # for the operation to settle before treating an absent cluster as released.
    while time.monotonic() < deadline:
        try:
            status = aws["cloudformation"].describe_stacks(StackName=a.stack)["Stacks"][0]["StackStatus"]
        except ClientError as exc:
            if exc.response["Error"]["Code"] == "ValidationError" and "does not exist" in exc.response["Error"]["Message"]:
                status = "ABSENT"
            else:
                raise
        if not status.endswith("_IN_PROGRESS"):
            break
        time.sleep(10)
    else:
        raise TimeoutError("CloudFormation still in progress; capacity release not confirmed")
    if a.backend == "hyperpod-eks":
        deletion_requested = False
        while time.monotonic() < deadline:
            status = hp_state(aws["sagemaker"])
            if status is None:
                print("HyperPod cluster absence confirmed; EKS/FSx retained.", flush=True)
                return
            if (not deletion_requested and status != "Deleting") or status == "Failed":
                aws["sagemaker"].delete_cluster(ClusterName=HP_CLUSTER)
                deletion_requested = True
            time.sleep(10)
    else:
        groups = nodegroups(a, aws)
        instance_ids = set()
        for name, _ in groups:
            ng = aws["eks"].describe_nodegroup(clusterName=a.cluster, nodegroupName=name)["nodegroup"]
            names = [g["name"] for g in ng["resources"]["autoScalingGroups"]]
            asgs = aws["autoscaling"].describe_auto_scaling_groups(AutoScalingGroupNames=names)["AutoScalingGroups"]
            instance_ids.update(i["InstanceId"] for g in asgs for i in g["Instances"])
            resize(a, aws, name, 0, deadline)
        while time.monotonic() < deadline:
            empty = True
            for name, _ in groups:
                ng = aws["eks"].describe_nodegroup(clusterName=a.cluster, nodegroupName=name)["nodegroup"]
                names = [g["name"] for g in ng["resources"]["autoScalingGroups"]]
                asgs = aws["autoscaling"].describe_auto_scaling_groups(AutoScalingGroupNames=names)["AutoScalingGroups"]
                if len(asgs) != len(names) or not names:
                    raise RuntimeError("cannot verify managed nodegroup Auto Scaling groups")
                instance_ids.update(i["InstanceId"] for g in asgs for i in g["Instances"])
                empty &= ng["scalingConfig"]["desiredSize"] == 0 and all(g["DesiredCapacity"] == 0 and not g["Instances"] for g in asgs)
            if empty:
                reservations = aws["ec2"].describe_instances(Filters=[{"Name": "instance-id", "Values": sorted(instance_ids)}])["Reservations"] if instance_ids else []
                if all(i["State"]["Name"] == "terminated" for r in reservations for i in r["Instances"]):
                    print("Eval nodegroups are empty; observed instances terminated. EKS/FSx retained.", flush=True)
                    return
            time.sleep(10)
    raise TimeoutError("capacity release not confirmed before teardown deadline")


def cleanup_locked(a, aws, state_path):
    import fcntl
    with state_path.with_suffix(".lock").open("w") as lock:
        deadline = time.monotonic() + a.teardown_timeout
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise TimeoutError("another cleanup process still owns the lock; release unconfirmed")
                time.sleep(5)
        state = json.loads(state_path.read_text())
        if state.get("released"):
            return
        cleanup_deadline = time.monotonic() + a.teardown_timeout
        retry_transient(lambda: cleanup(a, aws, deadline=cleanup_deadline), cleanup_deadline)
        state = json.loads(state_path.read_text()); state["released"] = True
        save_state(state_path, state)


def watchdog(state_path):
    state_path = Path(state_path)
    while True:
        state = json.loads(state_path.read_text())
        if state.get("released") or state.get("cancelled"):
            return
        deadline = min(state["deadline"], state["hard_deadline"])
        if time.time() >= deadline:
            break
        time.sleep(min(5, max(0.1, deadline - time.time())))
    print("Hard deadline reached; watchdog initiating compute cleanup", flush=True)
    for pid, is_group in ((state.get("child_pgid"), True), (state["pid"], False)):
        if pid:
            try:
                (os.killpg if is_group else os.kill)(pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
    a = argparse.Namespace(**state["settings"])
    cleanup_locked(a, clients(a), state_path)


def transition(a, stage, deadline, state_path):
    set_start_gate(a, None, deadline, state_path)
    raw = command(a, kube(a, "get", "raycluster", RAY_CLUSTER, "-o", "json"), deadline, capture=True)
    manifest = json.loads(raw)
    path = "/spec/headGroupSpec/template/spec/containers/0/env"
    env = manifest["spec"]["headGroupSpec"]["template"]["spec"]["containers"][0]["env"]
    current = {v["name"]: v.get("value") for v in env}
    if "EVAL_SUCCESS_STAGE" not in current:
        raise RuntimeError("RayCluster is missing EVAL_SUCCESS_STAGE")
    if current.get("EVAL_RUN_ID") != a.run_id:
        raise RuntimeError("RayCluster is no longer owned by this evaluation request")
    patched = [dict(item, value=str(stage)) if item["name"] == "EVAL_SUCCESS_STAGE" else item for item in env]
    patch = [{"op": "test", "path": "/metadata/resourceVersion", "value": manifest["metadata"]["resourceVersion"]},
             {"op": "replace", "path": path, "value": patched}]
    command(a, kube(a, "patch", "raycluster", RAY_CLUSTER, "--type=json", "-p", json.dumps(patch)), deadline, state_path=state_path)
    restart_pods(a, deadline, state_path)


def restart_pods(a, deadline, state_path):
    command(a, kube(a, "delete", "pods", "-l", f"ray.io/cluster={RAY_CLUSTER}",
                    "--wait=true", "--timeout=180s", "--grace-period=10"), deadline, state_path=state_path)


def retry_transient(operation, deadline):
    from botocore.exceptions import ClientError, ConnectionClosedError, ConnectTimeoutError, EndpointConnectionError, ReadTimeoutError
    while True:
        try:
            return operation()
        except (ConnectionClosedError, ConnectTimeoutError, EndpointConnectionError, ReadTimeoutError):
            pass
        except ClientError as exc:
            if exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode") not in (429, 500, 502, 503, 504):
                raise
        if time.monotonic() + 5 >= deadline:
            raise TimeoutError("transient API failures persisted until the deadline")
        time.sleep(5)


def tool_preflight(a):
    # cdk.json synthesizes with python3 from PATH, which can differ from the
    # interpreter used to invoke this controller directly.
    subprocess.run(["python3", str(INFRA / "runbook_preflight.py"),
                    *(["--hyperpod"] if a.backend == "hyperpod-eks" else [])],
                   env=a.env, check=True, timeout=150)


def set_phase(state_path, phase, timeout, overall_deadline):
    deadline = min(overall_deadline, time.monotonic() + timeout)
    if deadline <= time.monotonic():
        raise TimeoutError("overall evaluation deadline reached")
    state = json.loads(state_path.read_text())
    state.update(phase=phase, deadline=min(state["hard_deadline"], time.time() + deadline - time.monotonic()))
    save_state(state_path, state)
    print(f"Phase: {phase}; up to {int(deadline-time.monotonic())}s remaining in this phase", flush=True)
    return deadline


def set_start_gate(a, stage, deadline, state_path):
    raw = command(a, kube(a, "get", "configmap", "gr00t-eval-start", "-o", "json"), deadline, capture=True)
    current = json.loads(raw)["data"]["request.json"]
    if json.loads(current).get("run_id") != a.run_id:
        raise RuntimeError("start gate belongs to another evaluation request")
    update = json.dumps({"run_id": a.run_id, "stage": stage})
    patch = [{"op": "test", "path": "/data/request.json", "value": current},
             {"op": "replace", "path": "/data/request.json", "value": update}]
    command(a, kube(a, "patch", "configmap", "gr00t-eval-start", "--type=json", "-p", json.dumps(patch)), deadline, state_path=state_path)


def ready_ray_pods(document, a, stage):
    ready = {"head": 0, "worker": 0}
    for pod in document.get("items", []):
        if pod.get("metadata", {}).get("deletionTimestamp") or pod.get("status", {}).get("phase") != "Running":
            continue
        if not any(c.get("type") == "Ready" and c.get("status") == "True" for c in pod.get("status", {}).get("conditions", [])):
            continue
        role = pod.get("metadata", {}).get("labels", {}).get("ray-role")
        if role not in ready:
            continue
        containers = pod.get("spec", {}).get("containers", [])
        if not containers or containers[0].get("image") != a.image:
            continue
        if role == "head":
            env = {v["name"]: v.get("value") for v in containers[0].get("env", [])}
            if env.get("EVAL_RUN_ID") != a.run_id or env.get("EVAL_SUCCESS_STAGE") != str(stage):
                continue
        ready[role] += 1
    return ready["head"] == 1 and ready["worker"] == a.workers, ready


def wait_for_capacity(a, aws, stage, deadline, directory, state_path):
    from hyperpod_readiness import Monitor, TransientApiError, run_json
    if a.backend == "hyperpod-eks":
        monitor = Monitor(region=a.region, cluster_name=HP_CLUSTER, eks_name=a.cluster, kubeconfig=a.kubeconfig,
                          expected={"eval-learner": 1, "rollout": a.workers}, image_id=a.env["HYPERPOD_AMI_ID"],
                          evidence=directory / "capacity")
        monitor.wait(deadline)
    # Ray starts before the head's evaluation gate. Requiring Ready pods therefore
    # tests scheduling/image pull/GCS without starting the simulator on a partial fleet.
    while time.monotonic() < deadline:
        try:
            pods = run_json(kube(a, "get", "pods", "-l", f"ray.io/cluster={RAY_CLUSTER}", "-o", "json"),
                            timeout=deadline-time.monotonic(), environment=a.env)
        except TransientApiError as exc:
            print(f"Ray readiness API retry: {exc}", flush=True)
            time.sleep(min(10, max(0, deadline-time.monotonic())))
            continue
        is_ready, counts = ready_ray_pods(pods, a, stage)
        print(f"Ray pods ready: head {counts['head']}/1, workers {counts['worker']}/{a.workers}", flush=True)
        if is_ready:
            return
        time.sleep(min(10, max(0, deadline-time.monotonic())))
    raise TimeoutError("GPU/Ray readiness deadline reached; evaluation was not started")


def report(a, results):
    print("Stage | Successes | Rate | Wilson 95% CI | Configured ref | Ref above CI?")
    short = []
    for stage, doc in zip(a.stages, results):
        n = a.n; p = doc["metrics"]["success_once"]; z = 1.96
        center = (p + z*z/(2*n)) / (1 + z*z/n)
        half = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / (1 + z*z/n)
        lo, hi = max(0, center-half)*100, min(1, center+half)*100
        above = a.refs[stage-1] > hi + 1e-9
        if above:
            short.append(stage)
        print(f"{stage} | {round(p*n)}/{n} | {p*100:.2f}% | [{lo:.2f}, {hi:.2f}]% | {a.refs[stage-1]:.2f}% | {above}")
    print(f"VERDICT: CONTINUE — reference above upper CI at stages {short}" if short else
          "VERDICT: PASS — reference is not above the upper CI at any swept stage")


def interrupted(signum, frame):
    # selectors/SDK polling may treat InterruptedError as retryable EINTR.
    # KeyboardInterrupt escapes those loops so execute() reaches finally cleanup.
    raise KeyboardInterrupt(f"received signal {signum}")


def execute(a):
    tool_preflight(a)
    aws = clients(a)
    if aws["sts"].get_caller_identity()["Account"] != a.account:
        raise RuntimeError("AWS identity does not match CDK_DEFAULT_ACCOUNT")
    if a.backend == "hyperpod-eks" and hp_state(aws["sagemaker"]) is not None:
        raise RuntimeError("HyperPod cluster already exists; refusing initial bring-up or cleanup of that cluster")
    a.image = pin_image(a, aws["ecr"])
    print(f"Pinned evaluation image: {a.image}", flush=True)
    directory = Path(tempfile.mkdtemp(prefix=a.run_id + "-"))
    a.kubeconfig = str(directory / "kubeconfig")
    if a.backend == "eks":
        deadline = time.monotonic() + 120
        command(a, kubeconfig_command(a, aws), deadline)
        command(a, kube(a, "get", "rayclusters", "-o", "name"), deadline, capture=True)
        # This stack cannot train and evaluate concurrently. Refuse active compute
        # before arming cleanup, so a refusal cannot tear down another job.
        for page in aws["eks"].get_paginator("list_nodegroups").paginate(clusterName=a.cluster):
            for name in page["nodegroups"]:
                ng = aws["eks"].describe_nodegroup(clusterName=a.cluster, nodegroupName=name)["nodegroup"]
                if ng.get("labels", {}).get("node-role") in ("learner", "eval-learner", "rollout"):
                    names = [g["name"] for g in ng["resources"]["autoScalingGroups"]]
                    groups = aws["autoscaling"].describe_auto_scaling_groups(AutoScalingGroupNames=names)["AutoScalingGroups"]
                    if len(groups) != len(names) or not names or ng["scalingConfig"]["desiredSize"] or any(g["Instances"] or g["DesiredCapacity"] for g in groups):
                        raise RuntimeError("EKS training/eval capacity is active or unverifiable; stop the existing run first")
    # Check result read permissions and absence before acquiring compute ownership.
    for stage in a.stages:
        if contract.read(aws["s3"], a.bucket, a.account, expected(a, stage)):
            raise RuntimeError("result key already exists")
    if a.source.startswith("s3://"):
        key = a.source[len(f"s3://{a.bucket}/"):].rstrip("/")
        if a.kind == "checkpoint":
            aws["s3"].head_object(Bucket=a.bucket, Key=key, ExpectedBucketOwner=a.account)
        elif not aws["s3"].list_objects_v2(Bucket=a.bucket, Prefix=key+"/", MaxKeys=1, ExpectedBucketOwner=a.account).get("Contents"):
            raise RuntimeError("model prefix is empty")
    if input(f"Type 'eval-checkpoint' to confirm {len(a.stages)} stages on {a.workers+1} nodes, overall limit {a.max_total_runtime}s (capacity wait up to {a.capacity_wait}s) plus cleanup: ") != "eval-checkpoint":
        raise RuntimeError("confirmation mismatch")
    state_path = directory / "state.json"
    state = dict(pid=os.getpid(), child_pgid=None, released=False, phase="setup",
                 deadline=time.time()+min(a.setup_timeout, a.max_total_runtime), hard_deadline=time.time()+a.max_total_runtime, settings={**vars(a), "env": {k: v for k, v in a.env.items() if k.startswith("EKS_")}})
    save_state(state_path, state)
    with (directory / "watchdog.log").open("w") as log:
        subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--watchdog", str(state_path)],
                         stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    print(f"Watchdog armed; local evidence: {directory}", flush=True)
    old_handlers = {sig: signal.signal(sig, interrupted) for sig in (signal.SIGTERM, signal.SIGINT)}
    results = []
    overall_deadline = time.monotonic() + max(0, state["hard_deadline"]-time.time())
    try:
        deadline = set_phase(state_path, "setup", a.setup_timeout, overall_deadline)
        # CDK/deploy operate only after the watchdog and finally cleanup are armed.
        command(a, deploy_command(a), deadline, state_path=state_path)
        command(a, kubeconfig_command(a, aws), deadline, state_path=state_path)
        # KubeRay does not refresh existing Pending pods on CR template changes.
        restart_pods(a, deadline, state_path)
        if a.backend == "eks":
            for name, desired in nodegroups(a, aws):
                resize(a, aws, name, desired, deadline)
        for index, stage in enumerate(a.stages):
            deadline = set_phase(state_path, f"stage-{stage}:capacity", a.capacity_wait, overall_deadline)
            if index:
                transition(a, stage, deadline, state_path)
            wait_for_capacity(a, aws, stage, deadline, directory, state_path)
            deadline = set_phase(state_path, f"stage-{stage}:evaluation", a.max_runtime, overall_deadline)
            set_start_gate(a, stage, deadline, state_path)
            print(f"Starting stage {stage} on the acquired fleet", flush=True)
            req = expected(a, stage)
            print(f"Waiting for s3://{a.bucket}/{contract.key_for(req)}", flush=True)
            while time.monotonic() < deadline:
                doc = retry_transient(lambda: contract.read(aws["s3"], a.bucket, a.account, req), deadline)
                if doc:
                    (directory / f"stage-{stage}.json").write_text(json.dumps(doc, indent=2))
                    if doc["status"] == "failed":
                        raise RuntimeError(doc["error"])
                    results.append(doc)
                    break
                time.sleep(10)
            else:
                raise TimeoutError(f"stage {stage} exceeded its deadline")
        report(a, results)
    finally:
        # A second interrupt must not abandon cleanup; the detached watchdog still
        # has its own bounded cleanup path if this process dies.
        for sig in old_handlers:
            signal.signal(sig, signal.SIG_IGN)
        try:
            cleanup_locked(a, aws, state_path)
        finally:
            for sig, handler in old_handlers.items():
                signal.signal(sig, handler)


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    if len(args) == 2 and args[0] == "--watchdog":
        watchdog(args[1]); return
    a = settings(args)
    print(f"{'EXECUTE' if a.execute else 'DRY-RUN'}: {a.backend}, {a.workers+1} nodes, N={a.n}, stages={a.stages}, run={a.run_id}")
    if a.execute:
        execute(a)
    else:
        command(a, deploy_command(a), 0)
        for stage in a.stages:
            print(f"Stage {stage}: explicit success_stage={stage}; poll s3://{a.bucket or '<S3_DATA_BUCKET>'}/{contract.key_for(expected(a, stage))}")
        print(f"Wait up to {a.capacity_wait}s for actual capacity and Ready Ray pods; then release the evaluation gate automatically.")
        print(f"Overall deadline: {a.max_total_runtime}s across deployment, waiting and all stages; partial nodes remain allocated while waiting.")
        print("After each completed stage: close the start gate, update stage, restart Ray pods, and reopen only when ready.")
        print("Finally: delete owned HyperPod cluster and confirm absence." if a.backend == "hyperpod-eks" else "Finally: scale eval/rollout nodegroups to zero and verify instance termination.")
        print("EKS control plane, FSx and other persistent stack resources are retained.")


if __name__ == "__main__":
    try:
        main()
    except (Exception, KeyboardInterrupt) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
