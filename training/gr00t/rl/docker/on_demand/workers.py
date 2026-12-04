"""Narrow adapters around the pinned RLinf workers.

The native rollout loop, advantage calculation and PPO update remain upstream.
Only their durable input/output boundaries are adapted here.
"""
from pathlib import Path

from rlinf.data.embodied_io_struct import Trajectory, convert_trajectories_to_batch
from rlinf.workers.actor.fsdp_actor_worker import EmbodiedFSDPActor
from rlinf.workers.env.env_worker import EnvWorker
from rlinf.workers.rollout.hf.huggingface_worker import MultiStepRolloutWorker

from .checkpoint import capture_rng, restore_rng
from .config import partition
from .store import Store, StoreError, file_digest, regular_path
from . import tensor_payload


class CollectWorker(MultiStepRolloutWorker):
    def __init__(self, cfg, spec, attempt, policy):
        super().__init__(cfg)
        self._spec = spec
        self._attempt = Path(attempt)
        self._store = Store(spec["run_directory"], spec)
        self.model_weights_id = policy
        self._policy = policy
        self._parts = []

    async def send_rollout_trajectories(self, rollout_result, channel):
        planned = [x for x in partition(self._spec["rollout_workers"], self._spec["learner_gpus"])
                   if x["producer"] == self._rank]
        trajectories = rollout_result.to_splited_trajectories(self.get_actor_split_num())
        if len(trajectories) != len(planned):
            raise StoreError("Native split count does not match the durable partition")
        for trajectory, piece in zip(trajectories, planned):
            identity = dict(run_hash=self._store.run_hash, policy=self._policy,
                            producer=piece["producer"], part=piece["part"], target=piece["target"])
            payload = tensor_payload.pack(trajectory, **identity)
            tensor_payload.validate(
                payload, **identity,
                rounds=int(self.cfg.algorithm.rollout_epoch),
                horizon=int(self.cfg.env.train.max_steps_per_rollout_epoch),
                action_chunks=int(self.cfg.actor.model.num_action_chunks),
                environments=int(self.cfg.env.train.total_num_envs) // self._spec["rollout_workers"] // len(planned),
            )
            path = regular_path(self._attempt, piece["path"])
            tensor_payload.save(path, payload)
            self._parts.append({**piece, "sha256": file_digest(path), "bytes": path.stat().st_size})

    def durable_parts(self):
        return self._parts


class CollectEnvWorker(EnvWorker):
    def close_environments(self):
        # The supported profile disables environment offload. Explicitly close
        # the native environment before terminating its Ray worker.
        for manager in self.env_list + self.eval_env_list:
            if manager.env is not None:
                # The pinned IsaacLab wrapper's close() joins without a timeout.
                # Collection has finished, so request shutdown and bound the
                # lifetime of this worker's own simulator subprocess explicitly.
                native = manager.env.env
                process = native.isaac_lab_process
                if process.is_alive():
                    try:
                        native.parent_remote.send("close")
                    except (BrokenPipeError, EOFError):
                        pass
                    process.join(timeout=10)
                if process.is_alive():
                    process.terminate()
                    process.join(timeout=5)
                if process.is_alive():
                    process.kill()
                    process.join(timeout=5)
                if process.is_alive():
                    raise StoreError("Owned simulator process did not exit")
            elif manager.process is not None and manager.process.is_alive():
                manager.stop_env()
        return True


class LearnWorker(EmbodiedFSDPActor):
    def __init__(self, cfg, spec):
        super().__init__(cfg)
        self._spec = spec
        self._store = Store(spec["run_directory"], spec)

    def restore_version(self, version):
        checkpoint = self._store.load("checkpoint", version, verify=False)
        if checkpoint is None:
            raise StoreError("The requested parent checkpoint is not committed")
        self.load_checkpoint(str(checkpoint["directory"] / "actor"))
        path = checkpoint["directory"] / f"rng/rank-{self._rank:04d}.pt"
        state = tensor_payload.load(path)
        if state["version"] != version or state["rank"] != self._rank:
            raise StoreError("Rank random-state identity mismatch")
        restore_rng(state["rng"])

    def receive_versioned_batch(self, version):
        batch = self._store.load("batch", version, verify=False)
        checkpoint = self._store.load("checkpoint", version, verify=False)
        if batch is None or checkpoint is None or batch["manifest"]["parent"] != checkpoint["id"]:
            raise StoreError("Batch and parent checkpoint do not match")
        plan = partition(self._spec["rollout_workers"], self._spec["learner_gpus"])
        parts_per_worker = len(plan) // self._spec["rollout_workers"]
        inventory = {f["path"]: f for f in batch["manifest"]["files"]}
        received = []
        for piece in plan:
            if piece["target"] != self._rank:
                continue
            path = regular_path(batch["directory"], piece["path"])
            entry = inventory.get(piece["path"])
            if entry is None or file_digest(path) != entry["sha256"]:
                raise StoreError("A committed trajectory part is missing or corrupted")
            fields = tensor_payload.validate(
                tensor_payload.load(path), run_hash=self._store.run_hash,
                policy=checkpoint["id"], producer=piece["producer"],
                part=piece["part"], target=piece["target"],
                rounds=int(self.cfg.algorithm.rollout_epoch),
                horizon=int(self.cfg.env.train.max_steps_per_rollout_epoch),
                action_chunks=int(self.cfg.actor.model.num_action_chunks),
                environments=int(self.cfg.env.train.total_num_envs) // self._spec["rollout_workers"] // parts_per_worker,
            )
            received.append(Trajectory(**fields))
        if not received:
            raise StoreError("No trajectory part assigned to this learner rank")
        self.rollout_batch = self._process_received_rollout_batch(
            convert_trajectories_to_batch(received))
        return len(received)

    def save_version(self, attempt, version):
        self.save_checkpoint(str(Path(attempt) / "actor"), step=version)
        tensor_payload.save(Path(attempt) / f"rng/rank-{self._rank:04d}.pt",
                            {"version": version, "rank": self._rank, "rng": capture_rng()})
        return self._rank
