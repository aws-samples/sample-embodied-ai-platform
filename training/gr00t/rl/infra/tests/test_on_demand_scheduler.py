"""Real-Ray regression; run on an isolated cluster with the pinned RLinf source.

Set RUN_RAY_SCHEDULER_TEST=1, RLINF_SOURCE and RAY_ADDRESS. Start the Ray
cluster with the runtime package and RLinf source on its PYTHONPATH.
"""
import json
import os
from pathlib import Path
import sys
import time
import unittest
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "docker"))


@unittest.skipUnless(os.environ.get("RUN_RAY_SCHEDULER_TEST") == "1"
                     and os.environ.get("RLINF_SOURCE") and os.environ.get("RAY_ADDRESS"),
                     "Requires an isolated Ray cluster and the pinned RLinf source")
class SchedulerIntegration(unittest.TestCase):
    def test_cleanup_after_disconnect_preserves_the_primary_failure(self):
        from types import SimpleNamespace
        from on_demand.phase import cleanup_phase
        import ray

        self.addCleanup(ray.shutdown)
        ray.init(address="auto", namespace="gr00t_cleanup_" + uuid.uuid4().hex)
        @ray.remote
        class Worker:
            def ready(self):
                return True
        actor = Worker.remote()
        self.assertTrue(ray.get(actor.ready.remote(), timeout=30))
        group = SimpleNamespace(worker_info_list=[SimpleNamespace(worker=actor)])
        with self.assertRaisesRegex(ValueError, "primary worker failure"):
            try:
                # RLinf's failure signal handler disconnects before raising.
                ray.shutdown()
                raise ValueError("primary worker failure")
            finally:
                cleanup_phase([group])
        self.assertFalse(ray.is_initialized())

    def test_namespace_reaches_managers_and_dead_manager_fails_promptly(self):
        source = os.environ["RLINF_SOURCE"]
        sys.path.insert(0, source)
        from on_demand.config import verify_upstream
        from on_demand.scheduler import create_cluster, wait_for_managers
        from on_demand.store import StoreError
        import ray

        verify_upstream(source)
        self.addCleanup(ray.shutdown)
        namespace = "gr00t_scheduler_test_" + uuid.uuid4().hex
        cluster = create_cluster(namespace, startup_timeout=30)

        @ray.remote
        def namespaces():
            from rlinf.scheduler import Cluster
            return [ray.get_runtime_context().namespace, Cluster.NAMESPACE]

        # Managers likewise provide their own env_vars. That must not discard
        # the inherited setup hook or the phase namespace.
        observed = ray.get(namespaces.options(
            runtime_env={"env_vars": {"SCHEDULER_TEST_CHILD": "1"}}).remote(), timeout=15)
        self.assertEqual(observed, [namespace, namespace])
        self.assertTrue(ray.get(cluster._node_manager.get_nodes.remote(), timeout=15))
        @ray.remote(num_cpus=0)
        class CacheProbe:
            def write(self):
                from transformers.utils.hub import HF_MODULES_CACHE
                path = Path(HF_MODULES_CACHE)
                assert str(path) == os.environ["HF_MODULES_CACHE"]
                (path / "probe.txt").write_text(str(os.getpid()))
                return {"pid": os.getpid(), "cache": str(path)}
            def read(self):
                return (Path(os.environ["HF_MODULES_CACHE"]) / "probe.txt").read_text()
        actors = [CacheProbe.remote(), CacheProbe.remote()]
        caches = ray.get([actor.write.remote() for actor in actors], timeout=45)
        self.assertEqual(len({value["pid"] for value in caches}), 2)
        self.assertEqual(len({value["cache"] for value in caches}), 2)
        self.assertEqual(ray.get([actor.read.remote() for actor in actors], timeout=15),
                         [str(value["pid"]) for value in caches])
        for actor in actors:
            ray.kill(actor, no_restart=True)
        ray.kill(cluster._device_lock_manager, no_restart=True)
        started = time.monotonic()
        # ray.kill returns before the actor's death is necessarily visible.
        while time.monotonic() - started < 5:
            try:
                wait_for_managers(cluster, timeout=1)
            except StoreError as exc:
                self.assertIn("RLinf manager startup failed", str(exc))
                break
            time.sleep(0.05)
        else:
            self.fail("Killed manager still reported ready after five seconds")
        elapsed = time.monotonic() - started
        self.assertLess(elapsed, 6)
        print("SCHEDULER_TEST_RESULT " + json.dumps({
            "namespace": namespace, "remote_namespaces": observed,
            "worker_module_caches": caches,
            "manager_death_detected_seconds": elapsed,
        }), flush=True)


if __name__ == "__main__":
    unittest.main()
