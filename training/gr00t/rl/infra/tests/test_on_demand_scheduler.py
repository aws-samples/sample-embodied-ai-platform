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
        ray.kill(cluster._device_lock_manager, no_restart=True)
        started = time.monotonic()
        with self.assertRaisesRegex(StoreError, "RLinf manager startup failed"):
            wait_for_managers(cluster, timeout=5)
        elapsed = time.monotonic() - started
        self.assertLess(elapsed, 6)
        print("SCHEDULER_TEST_RESULT " + json.dumps({
            "namespace": namespace, "remote_namespaces": observed,
            "manager_death_detected_seconds": elapsed,
        }), flush=True)


if __name__ == "__main__":
    unittest.main()
