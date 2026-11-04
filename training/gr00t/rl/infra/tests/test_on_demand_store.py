import dataclasses
import multiprocessing
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "docker"))
from on_demand.store import Conflict, Store, StoreError


def contend(path, spec, result):
    try:
        with Store(path, spec).lock():
            result.put("acquired")
    except Conflict:
        result.put("locked")


class StoreContracts(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.spec = {"run_id": "test-run", "configuration": "frozen", "max_artifact_bytes": 4096}
        self.store = Store(Path(self.tmp.name) / "run", self.spec)
        self.addCleanup(self.tmp.cleanup)

    def artifact(self, kind, version, contents=b"state"):
        attempt = self.store.new_attempt()
        (attempt / "state.bin").write_bytes(contents)
        return self.store.commit(kind, version, attempt, required=["state.bin"])

    def test_lineage_and_retry_do_not_advance_twice(self):
        initial = self.artifact("checkpoint", 0)
        batch = self.artifact("batch", 0, b"rollout")
        updated = self.artifact("checkpoint", 1, b"updated")
        retry = self.artifact("checkpoint", 1, b"recomputed")
        self.assertEqual(retry["id"], updated["id"])
        self.assertEqual(updated["manifest"]["parent"], initial["id"])
        self.assertEqual(updated["manifest"]["batch"], batch["id"])
        self.assertEqual(self.store.latest_checkpoint()["manifest"]["version"], 1)

    def test_batch_requires_parent_and_checkpoint_requires_batch(self):
        with self.assertRaises(StoreError):
            self.artifact("batch", 0)
        self.artifact("checkpoint", 0)
        with self.assertRaises(StoreError):
            self.artifact("checkpoint", 1)

    def test_partial_output_is_not_committed(self):
        attempt = self.store.new_attempt()
        (attempt / "partial").write_bytes(b"incomplete")
        with self.assertRaises(StoreError):
            self.store.commit("checkpoint", 0, attempt, required=["state.bin"])
        self.assertIsNone(self.store.latest_checkpoint())
        self.assertTrue(attempt.exists())

    def test_orphan_attempt_is_not_a_checkpoint(self):
        attempt = self.store.new_attempt()
        (attempt / "state.bin").write_bytes(b"completed but not published")
        self.assertIsNone(Store(self.store.root, self.spec).latest_checkpoint())

    def test_modified_output_is_rejected(self):
        artifact = self.artifact("checkpoint", 0)
        (artifact["directory"] / "state.bin").write_bytes(b"State")
        with self.assertRaises(StoreError):
            self.store.load("checkpoint", 0)

    def test_extra_output_is_rejected(self):
        artifact = self.artifact("checkpoint", 0)
        (artifact["directory"] / "extra").write_bytes(b"unexpected")
        with self.assertRaises(StoreError):
            self.store.load("checkpoint", 0)

    def test_configuration_cannot_change_during_resume(self):
        changed = dict(self.spec, configuration="different")
        with self.assertRaises(Conflict):
            Store(self.store.root, changed)

    def test_limits_and_symlinks(self):
        attempt = self.store.new_attempt()
        (attempt / "state.bin").write_bytes(b"x" * 4097)
        with self.assertRaises(StoreError):
            self.store.commit("checkpoint", 0, attempt, required=["state.bin"])
        attempt = self.store.new_attempt()
        outside = Path(self.tmp.name) / "outside"
        outside.write_bytes(b"state")
        (attempt / "state.bin").symlink_to(outside)
        with self.assertRaises(StoreError):
            self.store.commit("checkpoint", 0, attempt, required=["state.bin"])

    def test_foreign_attempt_is_rejected(self):
        foreign = Path(self.tmp.name) / "unowned"
        foreign.mkdir()
        (foreign / "state.bin").write_bytes(b"state")
        with self.assertRaises(StoreError):
            self.store.commit("checkpoint", 0, foreign, required=["state.bin"])

    def test_process_lock_is_exclusive_and_released(self):
        ctx = multiprocessing.get_context("spawn")
        result = ctx.Queue()
        with self.store.lock():
            p = ctx.Process(target=contend, args=(self.store.root, self.spec, result))
            p.start()
            p.join(10)
            self.assertEqual(p.exitcode, 0)
            self.assertEqual(result.get(timeout=2), "locked")
        p = ctx.Process(target=contend, args=(self.store.root, self.spec, result))
        p.start()
        p.join(10)
        self.assertEqual(p.exitcode, 0)
        self.assertEqual(result.get(timeout=2), "acquired")


try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "CPU PyTorch is needed for tensor payload contracts")
class TensorContracts(unittest.TestCase):
    def setUp(self):
        from on_demand import tensor_payload as codec
        self.codec = codec
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        # Shape includes a terminal/bootstrap entry for every rollout round.
        trajectory_type = dataclasses.make_dataclass(
            "Trajectory", [(name, object) for name in codec.FIELDS])
        fields = {"max_episode_length": 4, "model_weights_id": "policy"}
        for name in codec.TENSORS:
            count = 10 if name in {"dones", "terminations", "truncations", "prev_values"} else 8
            dtype = torch.bool if name in {"dones", "terminations", "truncations", "intervene_flags"} else torch.float32
            fields[name] = torch.zeros(count, 2, 1, dtype=dtype)
        fields.update(forward_inputs={"states": torch.arange(32).reshape(8, 2, 2)},
                      curr_obs={}, next_obs={})
        self.trajectory = trajectory_type(**fields)
        self.identity = dict(run_hash="run", policy="policy", producer=0, part=0, target=0)
        self.shape = dict(rounds=2, horizon=4, action_chunks=1, environments=2)

    def test_safe_roundtrip_preserves_bootstrap_and_exact_inputs(self):
        payload = self.codec.pack(self.trajectory, **self.identity)
        path = Path(self.tmp.name) / "part.pt"
        self.codec.save(path, payload)
        decoded = self.codec.load(path)
        fields = self.codec.validate(decoded, **self.identity, **self.shape)
        self.assertTrue(torch.equal(fields["prev_values"], self.trajectory.prev_values))
        self.assertTrue(torch.equal(fields["forward_inputs"]["states"],
                                    self.trajectory.forward_inputs["states"]))
        self.assertEqual(fields["dones"].shape[0], 10)

    def test_wrong_policy_or_missing_bootstrap_fails(self):
        payload = self.codec.pack(self.trajectory, **self.identity)
        with self.assertRaises(StoreError):
            self.codec.validate(payload, **dict(self.identity, policy="new"), **self.shape)
        payload["trajectory"]["prev_values"] = torch.zeros(8, 2, 1)
        with self.assertRaises(StoreError):
            self.codec.validate(payload, **self.identity, **self.shape)

    def gr00t_payload(self):
        self.trajectory.actions = None
        self.trajectory.intervene_flags = None
        self.trajectory.forward_inputs.update(
            chains=torch.arange(64).reshape(8, 2, 4).float(),
            denoise_inds=torch.zeros(8, 2, 1, dtype=torch.long))
        return self.codec.pack(self.trajectory, **self.identity)

    def test_gr00t_none_fields_roundtrip_without_fabricating_actions(self):
        path = Path(self.tmp.name) / "gr00t.pt"
        self.codec.save(path, self.gr00t_payload())
        fields = self.codec.validate(self.codec.load(path), **self.identity, **self.shape)
        self.assertIsNone(fields["actions"])
        self.assertIsNone(fields["intervene_flags"])
        self.assertTrue(torch.equal(fields["forward_inputs"]["chains"],
                                    self.trajectory.forward_inputs["chains"]))

    def test_absent_generic_actions_require_diffusion_inputs(self):
        payload = self.gr00t_payload()
        for name in ("chains", "denoise_inds"):
            value = payload["trajectory"]["forward_inputs"].pop(name)
            with self.assertRaisesRegex(StoreError, "diffusion"):
                self.codec.validate(payload, **self.identity, **self.shape)
            payload["trajectory"]["forward_inputs"][name] = value

    def test_optional_fields_do_not_relax_required_ppo_fields(self):
        payload = self.gr00t_payload()
        payload["trajectory"]["rewards"] = None
        with self.assertRaisesRegex(StoreError, "rewards must be a CPU tensor"):
            self.codec.validate(payload, **self.identity, **self.shape)
        payload = self.gr00t_payload()
        payload["trajectory"]["intervene_flags"] = torch.zeros(8, 2, 1, dtype=torch.bool)
        with self.assertRaisesRegex(StoreError, "present or absent together"):
            self.codec.validate(payload, **self.identity, **self.shape)

    def test_nonfinite_or_incomplete_inputs_fail(self):
        payload = self.codec.pack(self.trajectory, **self.identity)
        payload["trajectory"]["prev_logprobs"][0, 0, 0] = float("nan")
        with self.assertRaises(StoreError):
            self.codec.validate(payload, **self.identity, **self.shape)
        payload["trajectory"]["prev_logprobs"].zero_()
        payload["trajectory"]["forward_inputs"] = {}
        with self.assertRaisesRegex(StoreError, "forward inputs"):
            self.codec.validate(payload, **self.identity, **self.shape)

    def test_full_cpu_state_resume_matches_uninterrupted_update(self):
        from on_demand.checkpoint import capture_rng, restore_rng

        def new_model():
            model = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.Dropout(0.3),
                                        torch.nn.Linear(4, 1))
            optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
            scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 1, gamma=0.9)
            return model, optimizer, scheduler

        def update(model, optimizer, scheduler, inputs):
            optimizer.zero_grad()
            loss = model(inputs).square().mean()
            loss.backward()
            optimizer.step()
            scheduler.step()
            return loss.detach()

        torch.manual_seed(31)
        model, optimizer, scheduler = new_model()
        inputs = torch.arange(12, dtype=torch.float32).reshape(4, 3) / 12
        update(model, optimizer, scheduler, inputs)
        path = Path(self.tmp.name) / "full-state.pt"
        self.codec.save(path, {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                               "scheduler": scheduler.state_dict(), "rng": capture_rng(),
                               "global_step": 1})
        expected_loss = update(model, optimizer, scheduler, inputs)
        expected = {name: value.clone() for name, value in model.state_dict().items()}
        restarted, restarted_optimizer, restarted_scheduler = new_model()
        state = self.codec.load(path)
        restarted.load_state_dict(state["model"])
        restarted_optimizer.load_state_dict(state["optimizer"])
        restarted_scheduler.load_state_dict(state["scheduler"])
        restore_rng(state["rng"])
        actual_loss = update(restarted, restarted_optimizer, restarted_scheduler, inputs)
        self.assertTrue(torch.equal(expected_loss, actual_loss))
        for name, value in restarted.state_dict().items():
            self.assertTrue(torch.equal(value, expected[name]), name)
        self.assertEqual(scheduler.state_dict(), restarted_scheduler.state_dict())


if __name__ == "__main__":
    unittest.main()
