"""Initialize the pinned RLinf scheduler inside one isolated phase namespace."""
import os
import re
import tempfile

from .store import StoreError

NAMESPACE_ENV = "GR00T_RLINF_NAMESPACE"
MANAGERS = (
    "_worker_manager", "_coll_manager", "_node_manager",
    "_device_lock_manager", "_port_lock_manager",
)


def configure_worker_namespace():
    """Run before Ray tasks/actors import or construct RLinf managers."""
    namespace = os.environ.get(NAMESPACE_ENV, "")
    if not re.fullmatch(r"[A-Za-z0-9_]{1,128}", namespace):
        raise StoreError("Missing or invalid RLinf phase namespace")
    # Transformers copies trusted local Python modules into this cache without
    # a cross-process lock. Concurrent cold Eagle imports can observe a truncated
    # module. Set a private cache before importing RLinf or Transformers; model
    # weights and the shared staged source remain in their original locations.
    os.environ["HF_MODULES_CACHE"] = tempfile.mkdtemp(
        prefix=f"gr00t-hf-{namespace}-{os.getpid()}-", dir="/tmp")
    from rlinf.scheduler import Cluster

    Cluster.NAMESPACE = namespace


def wait_for_managers(cluster, timeout=60):
    """Surface failed manager constructors before workers can wait on them."""
    import ray

    if not 0 < timeout <= 300:
        raise StoreError("Manager startup timeout must be within five minutes")
    try:
        ready = [getattr(cluster, name).__ray_ready__.remote() for name in MANAGERS]
        ray.get(ready, timeout=timeout)
    except Exception as exc:
        raise StoreError(f"RLinf manager startup failed: {exc}") from exc


def create_cluster(namespace, startup_timeout=60):
    import ray
    from rlinf.scheduler import Cluster

    if not re.fullmatch(r"[A-Za-z0-9_]{1,128}", namespace):
        raise StoreError("Invalid RLinf phase namespace")
    if ray.is_initialized():
        raise StoreError("Create the phase scheduler before initializing Ray")
    Cluster.NAMESPACE = namespace
    original_init = ray.init

    def initialize(*args, **kwargs):
        if kwargs.get("namespace") != namespace:
            raise StoreError("RLinf attempted to leave the phase namespace")
        runtime = dict(kwargs.get("runtime_env") or {})
        if runtime.get("worker_process_setup_hook"):
            raise StoreError("An unexpected Ray worker setup hook is configured")
        variables = dict(runtime.get("env_vars") or {})
        variables[NAMESPACE_ENV] = namespace
        runtime.update(
            env_vars=variables,
            worker_process_setup_hook=configure_worker_namespace,
        )
        kwargs["runtime_env"] = runtime
        return original_init(*args, **kwargs)

    # The pinned Cluster constructor does not expose Ray runtime_env. Keep this
    # adaptation local to its synchronous driver initialization. Ray inherits the
    # setup hook even when managers supply their own env_vars dictionary.
    try:
        ray.init = initialize
        try:
            cluster = Cluster(num_nodes=0)
        finally:
            ray.init = original_init
        wait_for_managers(cluster, startup_timeout)
        return cluster
    except BaseException:
        try:
            ray.shutdown()
        except Exception:
            pass
        raise
