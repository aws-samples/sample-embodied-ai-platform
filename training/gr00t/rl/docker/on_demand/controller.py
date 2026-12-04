"""Bounded orchestration of committed collect/learn phases.

This controller runs on the CPU head. Capacity adapters must confirm actual
release, and phase adapters must publish the expected immutable artifact.
"""
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time

from .store import Conflict, StoreError, canonical, publish_json, regular_path, sync_directory


def replace_json(path, value):
    path = Path(path)
    fd, temp = tempfile.mkstemp(prefix=".state-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(canonical(value))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
        sync_directory(path.parent)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


@contextmanager
def exclusive(path):
    fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise Conflict("Another controller owns this cluster") from None
        yield
    finally:
        os.close(fd)


class Budget:
    def __init__(self, store, *, wall=time.time, clock=time.monotonic):
        self.store, self.wall, self.clock = store, wall, clock
        self.limits = store.spec["limits"]
        path = regular_path(store.root, "budget.json")
        if path.exists():
            value = json.loads(path.read_text())
        else:
            deadline = min(wall() + self.limits["work_seconds"],
                           store.spec.get("hard_deadline_epoch", float("inf")))
            value = {"run_hash": store.run_hash, "started_at": wall(),
                     "deadline": deadline}
            publish_json(path, value)
        if value["run_hash"] != store.run_hash:
            raise StoreError("Budget belongs to a different run")
        self.deadline = clock() + max(0, value["deadline"] - wall())

    def phase(self, seconds):
        return min(self.deadline, self.clock() + seconds)

    def cleanup(self):
        path = regular_path(self.store.root, "cleanup-budget.json")
        if not path.exists():
            try:
                publish_json(path, {"run_hash": self.store.run_hash,
                                    "deadline": self.wall() + self.limits["cleanup_seconds"]})
            except Conflict:
                pass
        value = json.loads(path.read_text())
        if value["run_hash"] != self.store.run_hash:
            raise StoreError("Cleanup budget belongs to another run")
        return self.clock() + max(0, value["deadline"] - self.wall())


def request_stop(store, reason):
    try:
        publish_json(regular_path(store.root, "stop.json"), {"reason": str(reason)})
    except Conflict:
        pass


def process_identity(pid):
    try:
        data = Path(f"/proc/{pid}/stat").read_text()
        return data[data.rfind(")") + 2:].split()[19]
    except (FileNotFoundError, ProcessLookupError):
        return None


def stop_phase(store, *, grace_seconds=5):
    path = regular_path(store.root, "phase-process.json")
    if not path.exists():
        return
    record = json.loads(path.read_text())
    pid = record["pid"]
    if process_identity(pid) != record["start_ticks"]:
        return
    try:
        command = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
        if (b"on_demand.phase" not in command or str(store.root).encode() not in command
                or os.getpgid(pid) != pid):
            raise StoreError("Refusing to signal a process outside this run")
        os.killpg(pid, signal.SIGTERM)
        until = time.monotonic() + grace_seconds
        while process_identity(pid) == record["start_ticks"] and time.monotonic() < until:
            time.sleep(0.1)  # intentional poll or retry interval. nosemgrep: arbitrary-sleep
        if process_identity(pid) == record["start_ticks"]:
            os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        return


class SubprocessPhases:
    def __init__(self, store, *, clock=time.monotonic, sleep=time.sleep):
        self.store, self.clock, self.sleep = store, clock, sleep

    def __call__(self, phase, version, attempt, deadline):
        logs = self.store.root / "logs"
        logs.mkdir(exist_ok=True)
        executable = "/isaac-sim/python.sh"
        if not Path(executable).is_file():
            raise StoreError("Run phases with the unified container's Isaac Sim Python")
        command = [executable, "-m", "on_demand.phase", "--run-directory", str(self.store.root),
                   "--phase", phase, "--version", str(version), "--attempt", str(attempt)]
        with (logs / f"{phase}-{version:08d}-{attempt.name}.log").open("ab") as log:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)  # argument list, no shell. nosemgrep: dangerous-subprocess-use-audit
            replace_json(self.store.root / "phase-process.json",
                         {"pid": process.pid, "start_ticks": process_identity(process.pid),
                          "phase": phase, "version": version, "attempt": attempt.name})
            try:
                while process.poll() is None:
                    if self.clock() >= deadline or (self.store.root / "stop.json").exists():
                        raise TimeoutError(f"{phase} exceeded its deadline or was cancelled")
                    self.sleep(min(1, max(0, deadline - self.clock())))
                if process.returncode:
                    raise RuntimeError(f"{phase} failed with exit {process.returncode}; see its phase log")
            finally:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait(timeout=5)


class Controller:
    def __init__(self, store, capacity, phases, *, ready=None, arm_watchdog=None,
                 wall=time.time, clock=time.monotonic, sleep=time.sleep):
        self.store, self.capacity, self.phases = store, capacity, phases
        self.ready, self.arm_watchdog = ready, arm_watchdog
        self.wall, self.clock, self.sleep = wall, clock, sleep
        self.budget = Budget(store, wall=wall, clock=clock)
        self.max_attempts = store.spec.get("max_phase_attempts", 2)
        self.watchdog_process = None

    def aborted(self):
        return (self.store.root / "stop.json").exists() or self.clock() >= self.budget.deadline

    def event(self, event, **values):
        value = {"event": event, "at": self.wall(), **values}
        fd = os.open(self.store.root / "events.jsonl", os.O_CREAT | os.O_APPEND | os.O_WRONLY, 0o600)
        try:
            os.write(fd, canonical(value) + b"\n")
            os.fsync(fd)
        finally:
            os.close(fd)
        print(json.dumps(value, sort_keys=True), flush=True)

    def scale(self, group, count, deadline):
        if count and self.watchdog_process is not None and self.watchdog_process.poll() is not None:
            raise StoreError("The local deadline watchdog exited; refusing further allocation")
        return self.capacity.wait(group, count, deadline, ready=self.ready, aborted=self.aborted)

    def phase(self, name, version):
        kind, output = ("batch", version) if name == "collect" else (
            "checkpoint", 0 if name == "bootstrap" else version + 1)
        existing = self.store.load(kind, output)
        if existing:
            return existing
        deadline = self.budget.phase(self.store.spec["limits"]["phase_seconds"])
        for attempt_number in range(self.max_attempts):
            if self.aborted() or self.clock() >= deadline:
                raise TimeoutError("Run deadline expired")
            attempt = self.store.new_attempt()
            self.event("phase_started", phase=name, version=version, attempt=attempt.name)
            try:
                self.phases(name, version, attempt, deadline)
                result = self.store.load(kind, output)
                if result is None:
                    raise StoreError("Phase exited without its committed artifact")
                self.event("phase_committed", phase=name, version=output, artifact=result["id"])
                return result
            except Exception as exc:
                self.event("phase_failed", phase=name, version=version, error=str(exc))
                committed = self.store.load(kind, output)
                group = "rollout" if name == "collect" else "learner"
                count = self.store.spec["rollout_workers"] if group == "rollout" else 1
                if (isinstance(exc, StoreError) or self.aborted() or self.clock() >= deadline
                        or (committed is None and attempt_number + 1 >= self.max_attempts)):
                    raise
                # Recycle only the phase's owned group before retry/continuation.
                # This clears any simulator/worker children left by a failed driver.
                self.scale(group, 0, deadline)
                if committed is None or group == "rollout":
                    self.scale(group, count, deadline)
                if committed:
                    return committed
        raise StoreError("Phase attempts exhausted")

    def cleanup(self):
        deadline = self.budget.cleanup()
        lock = self.store.root / "cleanup.lock"
        while True:
            try:
                with exclusive(lock):
                    errors = []
                    for group in ("learner", "rollout"):
                        try:
                            self.capacity.wait(group, 0, deadline, ready=self.ready)
                        except Exception as exc:
                            errors.append(f"{group}: {exc}")
                    if errors:
                        raise StoreError("Compute release unconfirmed: " + "; ".join(errors))
                    return True
            except Conflict:
                if self.clock() >= deadline:
                    raise TimeoutError("Cleanup lock deadline expired") from None
                self.sleep(min(1, deadline - self.clock()))

    def run(self):
        result_path = self.store.root / "result.json"
        cluster_id = self.store.spec["cluster_arn"].rsplit("/", 1)[-1]
        # Cluster ARN is validated by CLI; keep this shared lock outside per-run roots.
        cluster_lock = self.store.root.parent / f"cluster-{cluster_id}.lock"
        with exclusive(cluster_lock), self.store.lock():
            if result_path.exists():
                result = json.loads(result_path.read_text())
                if not result["compute_released"]:
                    # A terminal run never acquires again. Retry only cleanup,
                    # within its original persisted deadline.
                    self.cleanup()
                    result["compute_released"] = True
                    replace_json(result_path, result)
                return result
            if self.arm_watchdog is None:
                raise StoreError("An independent deadline watchdog must be armed before acquiring capacity")
            failure = None
            released = False
            try:
                self.watchdog_process = self.arm_watchdog()
                acquire = self.store.spec["limits"]["acquire_seconds"]
                self.scale("rollout", self.store.spec["rollout_workers"], self.budget.phase(acquire))
                current = self.store.latest_checkpoint()
                if current is None:
                    self.scale("learner", 1, self.budget.phase(acquire))
                    current = self.phase("bootstrap", 0)
                    self.scale("learner", 0, self.budget.phase(acquire))
                while current["manifest"]["version"] < self.store.spec["steps"]:
                    version = current["manifest"]["version"]
                    self.scale("learner", 0, self.budget.phase(acquire))
                    self.phase("collect", version)
                    self.scale("learner", 1, self.budget.phase(acquire))
                    current = self.phase("learn", version)
                    self.scale("learner", 0, self.budget.phase(acquire))
            except BaseException as exc:
                failure = f"{type(exc).__name__}: {exc}"
                try:
                    request_stop(self.store, failure)
                    stop_phase(self.store)
                except Exception as stop_error:
                    failure += f"; stop signal: {stop_error}"
            finally:
                try:
                    released = self.cleanup()
                except Exception as exc:
                    failure = (failure + "; " if failure else "") + str(exc)
            latest = self.store.latest_checkpoint(verify=False)
            result = {
                "schema": 1, "run_id": self.store.spec["run_id"],
                "status": "success" if failure is None and released else "failed",
                "compute_released": released, "error": failure,
                "checkpoint": latest["id"] if latest else None,
                "completed_steps": latest["manifest"]["version"] if latest else 0,
            }
            publish_json(result_path, result)
            return result
