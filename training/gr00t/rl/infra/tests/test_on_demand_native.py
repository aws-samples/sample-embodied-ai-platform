"""Pinned-source CPU contracts. Set RLINF_SOURCE to the qualified checkout.

These execute native trajectory conversion, placement and PPO input processing.
GPU construction and simulation are deliberately outside this offline test.
"""
import ast
import asyncio
import importlib.util
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "docker"))
from on_demand.config import phase_placement, partition, verify_upstream
from on_demand.store import Store, StoreError

SOURCE = os.environ.get("RLINF_SOURCE")


@unittest.skipUnless(SOURCE, "Set RLINF_SOURCE to run pinned native CPU contracts")
class NativeContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        verify_upstream(SOURCE)
        sys.path.insert(0, SOURCE)
        import torch
        from omegaconf import OmegaConf
        from rlinf.data.embodied_io_struct import EmbodiedRolloutResult, ChunkStepResult
        cls.torch, cls.omega = torch, OmegaConf
        cls.Result, cls.Step = EmbodiedRolloutResult, ChunkStepResult

        # Import the real adapters with only GPU/simulator base construction
        # replaced. All serialization and native Trajectory functions are real.
        class Base:
            def __init__(self, cfg):
                self.cfg, self._rank = cfg, 0

            def get_actor_split_num(self):
                return len(partition(2, 4)) // 2

        replaced = {}
        for module, name in [
            ("rlinf.workers.actor.fsdp_actor_worker", "EmbodiedFSDPActor"),
            ("rlinf.workers.env.env_worker", "EnvWorker"),
            ("rlinf.workers.rollout.hf.huggingface_worker", "MultiStepRolloutWorker"),
        ]:
            replaced[module] = ModuleType(module)
            setattr(replaced[module], name, Base)
        path = Path(__file__).resolve().parents[2] / "docker/on_demand/workers.py"
        spec = importlib.util.spec_from_file_location("on_demand.test_workers", path)
        cls.workers = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, replaced):
            spec.loader.exec_module(cls.workers)

        # Execute the unchanged native CPU processing method directly, without
        # importing GPU model factories and optional distributed dependencies.
        source = Path(SOURCE) / "rlinf/workers/actor/fsdp_actor_worker.py"
        tree = ast.parse(source.read_text())
        helper = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                      and n.name == "process_nested_dict_for_adv")
        actor = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                     and n.name == "EmbodiedFSDPActor")
        method = next(n for n in actor.body if isinstance(n, ast.FunctionDef)
                      and n.name == "_process_received_rollout_batch")
        from rlinf.utils.metric_utils import compute_loss_mask
        namespace = {"torch": torch, "compute_loss_mask": compute_loss_mask}
        exec(compile(ast.Module(body=[helper, method], type_ignores=[]), str(source), "exec"), namespace)
        cls.process_batch = staticmethod(namespace["_process_received_rollout_batch"])

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.spec = {"run_id": "native-test", "run_directory": self.tmp.name,
                     "rollout_workers": 2, "learner_gpus": 4}
        self.store = Store(self.tmp.name, self.spec)
        attempt = self.store.new_attempt()
        (attempt / "state").write_text("parent")
        self.parent = self.store.commit("checkpoint", 0, attempt, required=["state"])
        self.cfg = self.omega.create({
            "algorithm": {"rollout_epoch": 2, "reward_type": "action_level"},
            "env": {"train": {"max_steps_per_rollout_epoch": 4, "total_num_envs": 8,
                             "auto_reset": False, "ignore_terminations": False}},
            "actor": {"model": {"num_action_chunks": 1}},
        })

    def rollout_result(self, producer):
        t = self.torch
        result = self.Result(max_episode_length=4, model_weights_id=self.parent["id"])
        for epoch in range(2):
            for step in range(5):
                last = step == 4
                mask = t.zeros(4, 1, dtype=t.bool)
                # One environment terminates early. Its later steps must be
                # masked identically after a durable handoff.
                if step >= 2:
                    mask[0] = True
                actions = t.full((4, 2), float(producer * 100 + epoch * 10 + step))
                result.append_step_result(self.Step(
                    actions=None if last else actions,
                    prev_logprobs=None if last else actions / 10,
                    prev_values=t.ones(4, 1) * step,
                    rewards=None if step == 0 else t.ones(4, 1),
                    dones=mask, terminations=mask.clone(),
                    truncations=t.zeros_like(mask),
                    forward_inputs=None if last else {"states": actions.clone()},
                ))
        return result

    def assert_nested_equal(self, a, b):
        self.assertEqual(set(a), set(b))
        for key in a:
            if isinstance(a[key], dict):
                self.assert_nested_equal(a[key], b[key])
            else:
                self.assertTrue(self.torch.equal(a[key], b[key]), key)

    def test_native_collection_to_actor_preserves_inputs_and_loss_mask(self):
        from rlinf.data.embodied_io_struct import convert_trajectories_to_batch
        attempt = self.store.new_attempt()
        expected = {}
        for producer in range(2):
            result = self.rollout_result(producer)
            collect = self.workers.CollectWorker(self.cfg, self.spec, attempt, self.parent["id"])
            collect._rank = producer
            asyncio.run(collect.send_rollout_trajectories(result, None))
            for piece, native in zip([p for p in partition(2, 4) if p["producer"] == producer],
                                     result.to_splited_trajectories(2)):
                expected[piece["target"]] = native
        self.store.commit("batch", 0, attempt,
                          required=[p["path"] for p in partition(2, 4)])
        for rank in range(4):
            learner = self.workers.LearnWorker(self.cfg, self.spec)
            learner._rank = rank
            learner._process_received_rollout_batch = lambda data: self.process_batch(learner, data)
            self.assertEqual(learner.receive_versioned_batch(0), 1)
            direct = self.process_batch(learner, convert_trajectories_to_batch([expected[rank]]))
            self.assert_nested_equal(learner.rollout_batch, direct)
            self.assertIn("loss_mask", direct)
            self.assertEqual(direct["prev_values"].shape[0], 5)
        corrupt = self.store.load("batch", 0)["directory"] / partition(2, 4)[0]["path"]
        corrupt.write_bytes(b"corrupt")
        learner._rank = 0
        with self.assertRaises(StoreError):
            learner.receive_versioned_batch(0)

    def test_native_placement_accepts_cpu_logical_actor_during_collection(self):
        from rlinf.utils.placement import HybridComponentPlacement
        from rlinf.utils.metric_utils import compute_split_num
        nodes = [{"rank": 0, "role": "control", "gpus": 0, "accelerators": []},
                 {"rank": 1, "role": "rollout", "gpus": 1, "accelerators": [0]},
                 {"rank": 2, "role": "rollout", "gpus": 1, "accelerators": [1]}]
        node_group = SimpleNamespace(label="node", hardware_type=None, hardware_resource_count=3)
        gpu_group = SimpleNamespace(label="cluster", hardware_type="NV_GPU", hardware_resource_count=2)
        cluster = SimpleNamespace(get_node_group=lambda label=None:
                                  node_group if label == "node" else gpu_group)
        config = self.omega.create({"cluster": {"component_placement": phase_placement(nodes, "collect", 4, 2)}})
        placement = HybridComponentPlacement(config, cluster)
        self.assertEqual(placement.get_world_size("actor"), 4)
        self.assertEqual(placement.get_world_size("rollout"), 2)
        self.assertEqual(placement.get_hardware_ranks("actor"), [0])
        self.assertEqual(placement.get_hardware_ranks("rollout"), [0, 1])
        self.assertEqual(compute_split_num(4, 2), 2)


if __name__ == "__main__":
    unittest.main()
