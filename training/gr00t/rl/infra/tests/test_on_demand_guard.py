from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "docker"))
from on_demand.deadline_guard import guard
from on_demand.config import fingerprint_inputs, verify_inputs
from on_demand.store import StoreError


class GuardTests(unittest.TestCase):
    def test_external_guard_only_releases_declared_groups_at_deadline(self):
        calls = []
        now = [1000]
        class Backend:
            arn = "test-arn"
            def describe(self):
                calls.append(("describe", now[0]))
            def wait(self, group, count, deadline):
                calls.append((group, count, now[0], deadline))
        def sleep(seconds):
            now[0] += seconds
        with tempfile.TemporaryDirectory() as directory:
            receipt = Path(directory) / "guard.json"
            result = guard(Backend(), 1010, 30, receipt, wall=lambda: now[0],
                           clock=lambda: now[0], sleep=sleep)
            self.assertTrue(result["compute_released"])
            self.assertEqual(calls, [("describe", 1000), ("learner", 0, 1010, 1040),
                                     ("rollout", 0, 1010, 1040)])
            self.assertTrue(receipt.is_file())

    def test_guard_still_attempts_rollout_release_after_learner_failure(self):
        calls = []
        now = [1000]
        class Backend:
            arn = "test-arn"
            def describe(self):
                pass
            def wait(self, group, count, deadline):
                calls.append(group)
                if group == "learner":
                    raise RuntimeError("release not confirmed")
        def sleep(seconds):
            now[0] += seconds
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(StoreError):
                guard(Backend(), 1001, 30, Path(directory) / "guard.json",
                      wall=lambda: now[0], clock=lambda: now[0], sleep=sleep)
            self.assertEqual(calls, ["learner", "rollout"])

    def test_source_metadata_edits_and_additions_are_detected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text('{"initial":true}')
            original = fingerprint_inputs([directory])
            verify_inputs(original)
            path.write_text('{"initial":false}')
            with self.assertRaises(StoreError):
                verify_inputs(original)
            path.write_text('{"initial":true}')
            (Path(directory) / "extra.py").write_text("pass")
            with self.assertRaises(StoreError):
                verify_inputs(original)


if __name__ == "__main__":
    unittest.main()
