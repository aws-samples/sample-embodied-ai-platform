"""Exercise Ray's agents and a worker RPC during the image build, without GPUs."""
import importlib.metadata
import os
import tempfile

os.environ["RAY_USAGE_STATS_ENABLED"] = "0"
os.environ["RAY_memory_usage_threshold"] = "0.99"

import google.protobuf
from google.rpc import code_pb2
import ray

assert google.protobuf.__version__ == "3.20.3"
assert importlib.metadata.version("googleapis-common-protos") == "1.63.2"
assert code_pb2.OK == 0

with tempfile.TemporaryDirectory(prefix="ray-build-check-") as directory:
    try:
        ray.init(
            num_cpus=1, num_gpus=0, include_dashboard=True,
            object_store_memory=80 * 1024 * 1024, _temp_dir=directory,
        )

        @ray.remote
        def worker_rpc():
            from google.rpc import code_pb2
            return code_pb2.OK

        assert ray.get(worker_rpc.remote(), timeout=60) == 0
        print("RAY_RUNTIME_VERIFIED: dashboard agents and worker RPC", flush=True)
    finally:
        ray.shutdown()
