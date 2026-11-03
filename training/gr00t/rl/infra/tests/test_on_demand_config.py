from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "docker"))
from on_demand.config import partition, phase_placement, validate_training_config
from on_demand.store import StoreError


class ConfigurationContracts(unittest.TestCase):
    def config(self):
        return {
            "actor": {"training_backend": "fsdp", "model": {"model_type": "gr00t", "num_action_chunks": 1, "add_value_head": True},
                      "fsdp_config": {"cpu_offload": False}, "global_batch_size": 2048, "micro_batch_size": 4},
            "algorithm": {"loss_type": "actor_critic", "rollout_epoch": 8, "update_epoch": 4},
            "env": {"train": {"env_type": "isaaclab", "auto_reset": False, "ignore_terminations": False, "total_num_envs": 4,
                             "max_steps_per_rollout_epoch": 256, "max_episode_steps": 256}},
            "rollout": {"pipeline_stage_num": 1},
            "runner": {"only_eval": False, "val_check_interval": -1},
        }

    def nodes(self, learner=True):
        nodes = [
            {"rank": 0, "role": "control", "gpus": 0, "accelerators": []},
            {"rank": 1, "role": "rollout", "gpus": 1, "accelerators": [0]},
            {"rank": 2, "role": "rollout", "gpus": 1, "accelerators": [1]},
        ]
        if learner:
            nodes.append({"rank": 3, "role": "learner", "gpus": 4, "accelerators": [2, 3, 4, 5]})
        return nodes

    def test_partitions_cover_every_actor_without_losing_a_piece(self):
        for workers, gpus in [(2, 4), (4, 8), (8, 8), (16, 8), (3, 8)]:
            parts = partition(workers, gpus)
            per_target = [sum(p["target"] == target for p in parts) for target in range(gpus)]
            self.assertEqual(len(set(per_target)), 1)
            self.assertTrue(all(per_target))
            self.assertEqual(len({p["path"] for p in parts}), len(parts))

    def test_phase_placement_uses_observed_roles(self):
        cfg = phase_placement(self.nodes(), "learn", 4, 2)
        self.assertEqual(cfg, {"actor": "2,3,4,5", "env,rollout": "0,1"})
        cfg = phase_placement(self.nodes(False), "collect", 4, 2)
        self.assertEqual(cfg["actor"], {"node_group": "node", "placement": "0:0-3"})
        with self.assertRaises(StoreError):
            phase_placement(self.nodes(), "collect", 4, 2)
        with self.assertRaises(StoreError):
            phase_placement(self.nodes(False), "learn", 4, 2)

    def test_minimal_profile_is_valid(self):
        self.assertEqual(validate_training_config(self.config(), 4, 2)["environments"], 4)

    def test_short_smoke_still_contains_a_complete_optimizer_batch(self):
        from on_demand.cli import parser
        args = parser().parse_args(["run", "--run-id", "smoke"])
        self.assertIsNone(args.rollout_rounds)
        cfg = self.config()
        cfg["algorithm"]["rollout_epoch"] = 2
        self.assertEqual(validate_training_config(cfg, 4, 2)["rounds"], 2)
        cfg["algorithm"]["rollout_epoch"] = 1
        with self.assertRaises(StoreError):
            validate_training_config(cfg, 4, 2)

    def test_nonfinite_phase_metrics_cannot_be_published(self):
        from on_demand.phase import plain_metrics
        self.assertEqual(plain_metrics({"loss": 0.25}), {"loss": 0.25})
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(StoreError):
                plain_metrics({"training": [{"grad_norm": value}]})

    def test_rejects_changed_algorithm_or_incompatible_batch(self):
        for section, key, value in [("algorithm", "loss_type", "decoupled_actor_critic"),
                                     ("actor", "global_batch_size", 13),
                                     ("env", "enable_offload", True),
                                     ("rollout", "pipeline_stage_num", 2),
                                     ("runner", "val_check_interval", 1)]:
            cfg = self.config()
            cfg[section][key] = value
            with self.assertRaises(StoreError):
                validate_training_config(cfg, 4, 2)


if __name__ == "__main__":
    unittest.main()
