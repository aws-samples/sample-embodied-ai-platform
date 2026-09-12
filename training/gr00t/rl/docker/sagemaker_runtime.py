"""Form Ray from SageMaker's resourceconfig.json, then run the shared PPO entrypoint."""
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time
import threading
import traceback

PYTHON = "/isaac-sim/python.sh"
RAY = [PYTHON, "-m", "ray.scripts.scripts"]


def topology(config):
    groups = {g["instance_group_name"]: g for g in config["instance_groups"]}
    if set(groups) != {"learner", "rollout"} or len(groups["learner"]["hosts"]) != 1:
        raise ValueError("Expected one learner host and a rollout instance group")
    head = groups["learner"]["hosts"][0]
    workers = groups["rollout"]["hosts"]
    hosts = [head, *workers]
    if not workers or len(set(hosts)) != len(hosts) or set(hosts) != set(config["hosts"]):
        raise ValueError("SageMaker host lists do not match the requested groups")
    current = config["current_host"]
    if current not in hosts:
        raise ValueError("Current host is absent from SageMaker resource configuration")
    return head, workers, "learner" if current == head else "rollout"


def resolve_host(host, timeout=300):
    end = time.monotonic() + timeout
    while True:
        try:
            return socket.gethostbyname(host)
        except socket.gaierror:
            if time.monotonic() >= end:
                raise
            time.sleep(2)


def atomic_json(path, value):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(value))
    pending.replace(path)


def failure(message):
    path = Path("/opt/ml/output/failure")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(str(message)[:1024])
    except OSError as exc:
        print(f"Could not write SageMaker failure detail: {exc}", flush=True)


def wait_result(terminal, heartbeat, deadline, startup_grace=600, stale_after=120):
    started = time.monotonic()
    while not terminal.is_file():
        if time.monotonic() >= deadline:
            raise TimeoutError("Training result deadline reached")
        if heartbeat.exists():
            stamp = json.loads(heartbeat.read_text())["time"]
            if time.time() - stamp > stale_after:
                raise RuntimeError("Learner heartbeat expired before a terminal result")
        elif time.monotonic() - started >= startup_grace:
            raise RuntimeError("Learner never published its startup heartbeat")
        time.sleep(2)
    return int(json.loads(terminal.read_text())["exit_code"])


def run():
    child = None
    role = None
    terminal = None
    ray_started = False
    pulse_stop = threading.Event()
    pulse_thread = None
    pulse_errors = []
    code = 1
    deadline = time.monotonic() + int(os.environ.get("GR00T_RUNTIME_SECONDS", "7200"))

    def stop(signum, frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        config = json.loads(Path("/opt/ml/input/config/resourceconfig.json").read_text())
        head, workers, role = topology(config)
        if len(workers) != int(os.environ["NUM_ROLLOUT_WORKERS"]):
            raise ValueError("Requested rollout count differs from SageMaker host allocation")
        os.environ.update(NODE_ROLE=role, NCCL_SOCKET_IFNAME=config["network_interface_name"],
                          COMPUTE_BACKEND="sagemaker", MODE="train", TRAIN_HOLD_AFTER_EXIT="false")
        mount = Path("/mnt/fsx")
        channel = Path("/opt/ml/input/data/training")
        if not channel.is_dir():
            raise ValueError("SageMaker training channel is not mounted")
        if not mount.exists():
            mount.parent.mkdir(parents=True, exist_ok=True)
            mount.symlink_to(channel, target_is_directory=True)
        if mount.resolve() != channel.resolve():
            raise ValueError("/mnt/fsx must resolve to the SageMaker training channel")
        workflow = mount / "workflows/rheo/scripts"
        paths = [mount / "third_party/RLinf", mount / "third_party/Isaac-GR00T",
                 mount / "third_party/embodied-ai-platform", mount / "third_party/IsaacLab/source",
                 workflow, workflow / "simulation/rl"]
        os.environ["PYTHONPATH"] = ":".join(map(str, paths)) + ":" + os.getenv("PYTHONPATH", "")
        os.environ.update(RLINF_EXT_MODULE="rlinf_ext", TORCHDYNAMO_DISABLE="1",
                          EMBODIED_PATH=str(mount / "third_party/embodied-ai-platform"))
        # SageMaker supplies this variable even without the training toolkit.
        state = mount / "rl-training/status" / os.environ["TRAINING_JOB_NAME"]
        state.mkdir(parents=True, exist_ok=True)
        terminal = state / "terminal.json"
        heartbeat = state / "heartbeat.json"
        if terminal.exists():
            terminal = None
            raise RuntimeError("A previous terminal result already exists for this job name")
        if role == "learner":
            atomic_json(heartbeat, {"time": time.time()})

            def pulse():
                while not pulse_stop.wait(5):
                    try:
                        atomic_json(heartbeat, {"time": time.time()})
                    except BaseException as exc:
                        pulse_errors.append(exc)
                        return

            pulse_thread = threading.Thread(target=pulse, daemon=True)
            pulse_thread.start()
        memory = os.statvfs("/dev/shm")
        print(f"SageMaker role={role}; /dev/shm total={memory.f_blocks * memory.f_frsize} "
              f"available={memory.f_bavail * memory.f_frsize} bytes; inspect Ray's object-store placement", flush=True)
        current_ip = resolve_host(config["current_host"])
        args = [f"--node-ip-address={current_ip}", "--disable-usage-stats"]
        if role == "learner":
            learner_gpus = int(os.environ.get("LEARNER_GPUS", "8"))
            if learner_gpus < 1:
                raise ValueError("LEARNER_GPUS must be positive")
            args += ["--head", "--port=6379", f"--num-gpus={learner_gpus}"]
        else:
            address = resolve_host(head)
            end = min(time.monotonic() + 600, deadline)
            while True:
                try:
                    with socket.create_connection((address, 6379), timeout=5):
                        break
                except OSError:
                    if time.monotonic() >= end:
                        raise TimeoutError("Ray head did not start")
                    time.sleep(2)
            args += [f"--address={address}:6379", "--num-gpus=1"]
        subprocess.run([*RAY, "start", *args], check=True, timeout=120)
        ray_started = True
        if role == "learner":
            child = subprocess.Popen(["bash", "/workspace/entrypoint-eks.sh"], start_new_session=True)
            while child.poll() is None:
                if pulse_errors:
                    raise RuntimeError(f"Learner heartbeat write failed: {pulse_errors[0]}")
                if time.monotonic() >= deadline:
                    raise TimeoutError("Training runtime limit reached")
                time.sleep(1)
            code = child.returncode
        else:
            code = wait_result(terminal, heartbeat, deadline)
        if code:
            failure(f"PPO training exited with status {code}; inspect the training log and FSx run directory")
        return code
    except BaseException as exc:
        code = exc.code if isinstance(exc, SystemExit) and isinstance(exc.code, int) else 1
        failure(f"{type(exc).__name__}: {exc}")
        raise
    finally:
        if child and child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
        pulse_stop.set()
        if pulse_thread:
            pulse_thread.join(timeout=2)
        if role == "learner" and terminal is not None:
            try:
                atomic_json(terminal, {"exit_code": code})
            except OSError as exc:
                print(f"Terminal result write failed: {exc}", flush=True)
        if ray_started:
            try:
                subprocess.run([*RAY, "stop", "--force"], timeout=30, check=False)
            except (OSError, subprocess.TimeoutExpired) as exc:
                print(f"Ray cleanup failed: {exc}", flush=True)


def main():
    try:
        return run()
    except SystemExit:
        raise
    except BaseException as exc:
        failure(f"{type(exc).__name__}: {exc}")
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
