from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "docker"))
from on_demand.controller import Budget, Controller
from on_demand.store import Store, StoreError


class Clock:
    def __init__(self):
        self.value = 1000.0

    def __call__(self):
        return self.value

    def sleep(self, seconds):
        self.value += seconds


class Capacity:
    def __init__(self):
        self.calls = []
        self.counts = {"learner": 0, "rollout": 0}

    def wait(self, group, count, deadline, **kwargs):
        self.calls.append((group, count, deadline))
        self.counts[group] = count
        return {"count": count}


class ControllerContracts(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.clock, self.capacity = Clock(), Capacity()
        self.spec = {
            "run_id": "controller-test", "cluster_arn": "arn:aws:sagemaker:us-east-2:123456789012:cluster/test",
            "rollout_workers": 2, "learner_gpus": 4, "steps": 2,
            "limits": {"work_seconds": 100, "acquire_seconds": 20, "phase_seconds": 30,
                       "cleanup_seconds": 15, "poll_seconds": 1},
        }
        self.store = Store(Path(self.tmp.name) / "run", self.spec)
        self.phase_calls = []
        self.armed = False

    def phases(self, phase, version, attempt, deadline):
        self.assertTrue(self.armed)
        self.phase_calls.append((phase, version))
        self.clock.sleep(1)
        kind, output = ("batch", version) if phase == "collect" else (
            "checkpoint", 0 if phase == "bootstrap" else version + 1)
        (attempt / "data").write_text(f"{kind}-{output}")
        self.store.commit(kind, output, attempt, required=["data"])

    def arm(self):
        self.armed = True

    def controller(self, phases=None, arm=True):
        return Controller(self.store, self.capacity, phases or self.phases,
                          arm_watchdog=self.arm if arm else None,
                          clock=self.clock, wall=self.clock, sleep=self.clock.sleep)

    def test_success_publishes_two_updates_and_releases_both_groups(self):
        result = self.controller().run()
        self.assertEqual(result["status"], "success")
        self.assertEqual(result["completed_steps"], 2)
        self.assertEqual(self.capacity.counts, {"learner": 0, "rollout": 0})
        self.assertEqual(self.phase_calls,
                         [("bootstrap", 0), ("collect", 0), ("learn", 0), ("collect", 1), ("learn", 1)])
        # A repeat launch must return the terminal result without allocation.
        calls = len(self.capacity.calls)
        self.assertEqual(self.controller().run(), result)
        self.assertEqual(len(self.capacity.calls), calls)

    def test_failed_uncommitted_phase_retries_from_same_parent(self):
        failed = False

        def phases(phase, version, attempt, deadline):
            nonlocal failed
            if phase == "learn" and not failed:
                failed = True
                self.clock.sleep(2)
                (attempt / "partial").write_text("unfinished")
                raise RuntimeError("worker exited")
            self.phases(phase, version, attempt, deadline)

        result = self.controller(phases).run()
        self.assertEqual(result["status"], "success")
        self.assertEqual(self.store.latest_checkpoint()["manifest"]["version"], 2)
        self.assertEqual(sum(p == ("learn", 0) for p in self.phase_calls), 1)

    def test_commit_then_process_failure_is_not_applied_twice(self):
        failed = False

        def phases(phase, version, attempt, deadline):
            nonlocal failed
            self.phases(phase, version, attempt, deadline)
            if phase == "learn" and not failed:
                failed = True
                raise RuntimeError("driver exited after durable commit")

        result = self.controller(phases).run()
        self.assertEqual(result["status"], "success")
        self.assertEqual(sum(p == ("learn", 0) for p in self.phase_calls), 1)
        self.assertEqual(result["completed_steps"], 2)

    def test_exhausted_phase_releases_resources_and_reports_failure(self):
        def phases(*args):
            raise RuntimeError("unrecoverable worker failure")

        result = self.controller(phases).run()
        self.assertEqual(result["status"], "failed")
        self.assertTrue(result["compute_released"])
        self.assertEqual(self.capacity.counts, {"learner": 0, "rollout": 0})

    def test_phase_deadline_preserves_original_failure_without_retrying_capacity(self):
        normal_wait = self.capacity.wait
        def wait(group, count, deadline, **kwargs):
            if self.clock() >= deadline:
                raise TimeoutError("capacity deadline expired")
            return normal_wait(group, count, deadline, **kwargs)
        self.capacity.wait = wait
        def phases(phase, version, attempt, deadline):
            self.clock.sleep(deadline - self.clock())
            raise TimeoutError("bootstrap deadline expired")
        result = self.controller(phases).run()
        self.assertEqual(result["status"], "failed")
        self.assertIn("bootstrap deadline expired", result["error"])
        self.assertNotIn("capacity deadline expired", result["error"])
        self.assertTrue(result["compute_released"])
        self.assertEqual(sum(count == 1 for _, count, _ in self.capacity.calls), 1)

    def test_no_watchdog_no_allocation(self):
        with self.assertRaises(StoreError):
            self.controller(arm=False).run()
        self.assertEqual(self.capacity.calls, [])

    def test_watchdog_start_failure_releases_preexisting_owned_groups(self):
        control = self.controller()
        def fails():
            raise RuntimeError("watchdog could not arm")
        control.arm_watchdog = fails
        self.capacity.counts = {"learner": 1, "rollout": 2}
        result = control.run()
        self.assertEqual(result["status"], "failed")
        self.assertTrue(result["compute_released"])
        self.assertTrue(all(count == 0 for _, count, _ in self.capacity.calls))

    def test_dead_watchdog_prevents_new_allocation(self):
        from types import SimpleNamespace
        control = self.controller()
        control.arm_watchdog = lambda: SimpleNamespace(poll=lambda: 1)
        result = control.run()
        self.assertEqual(result["status"], "failed")
        self.assertTrue(all(count == 0 for _, count, _ in self.capacity.calls))

    def test_absolute_guard_deadline_limits_work_budget(self):
        spec = {**self.spec, "hard_deadline_epoch": self.clock() + 5}
        store = Store(Path(self.tmp.name) / "short-run", spec)
        budget = Budget(store, clock=self.clock, wall=self.clock)
        self.assertEqual(budget.deadline, self.clock() + 5)

    def test_corrupt_artifact_does_not_trigger_more_paid_retries(self):
        def corrupt(*args):
            raise StoreError("checksum mismatch")
        result = self.controller(corrupt).run()
        self.assertEqual(result["status"], "failed")
        # Only the initial acquisition, then final cleanup.
        self.assertEqual(sum(count == 1 for _, count, _ in self.capacity.calls), 1)

    def test_unconfirmed_release_is_never_reported_as_success(self):
        normal = self.capacity.wait
        def wait(group, count, deadline, **kwargs):
            if count == 0 and group == "learner":
                raise TimeoutError("node remains present")
            return normal(group, count, deadline, **kwargs)
        self.capacity.wait = wait
        result = self.controller().run()
        self.assertEqual(result["status"], "failed")
        self.assertFalse(result["compute_released"])
        self.assertIn("release unconfirmed", result["error"])

    def test_work_and_cleanup_deadlines_do_not_reset(self):
        first = Budget(self.store, clock=self.clock, wall=self.clock)
        self.clock.sleep(10)
        second = Budget(self.store, clock=self.clock, wall=self.clock)
        self.assertEqual(first.deadline, second.deadline)
        cleanup = first.cleanup()
        self.clock.sleep(4)
        self.assertEqual(cleanup, second.cleanup())


if __name__ == "__main__":
    unittest.main()
