import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# Mirrors how RLinf starts workers: Ray actors that carry their own env_vars and
# interpreter. Each one copies a module the way Transformers does (in place, not
# atomically) and imports it while the others do the same.
DRIVER = '''
import json, os, sys
import ray

ray.init(num_cpus=4, include_dashboard=False)


@ray.remote(num_cpus=0)
class Probe:
    def resolve(self, rank):
        import importlib, time
        cache = os.environ["HF_MODULES_CACHE"]
        with open(os.path.join(cache, "probe_module.py"), "w") as stream:
            stream.write("FIRST = 1\\n")
            stream.flush()
            time.sleep(0.5)
            stream.write(f"RANK = {rank}\\n")
        sys.path.append(cache)
        module = importlib.import_module("probe_module")
        return {"pid": os.getpid(), "cache": cache, "rank": module.RANK,
                "variable": os.environ["PROBE"]}


actors = [
    Probe.options(runtime_env={
        "env_vars": {"PROBE": str(rank)}, "py_executable": sys.executable,
    }).remote()
    for rank in range(4)
]
workers = ray.get([actor.resolve.remote(rank) for rank, actor in enumerate(actors)], timeout=90)
with open(os.environ["PROBE_RESULT"], "w") as stream:
    json.dump({
        "workers": workers, "pid": os.getpid(), "cache": os.environ["HF_MODULES_CACHE"],
        "name": __name__, "file": __file__, "argv": sys.argv, "path": sys.path[0],
    }, stream)
ray.shutdown()
'''


class PrivateModuleCacheTest(unittest.TestCase):
    def launch(self, root, driver, *arguments, **environment):
        source = (ROOT / "docker/entrypoint-eks.sh").read_text()
        start = source.index("run_with_private_hf_modules() {")
        end = source.index("\nPYHFMODULES\n}\n", start) + len("\nPYHFMODULES\n}\n")
        function = source[start:end]
        self.assertIn("/tmp/gr00t-hf-modules", function)
        function = function.replace("/isaac-sim/python.sh", sys.executable)
        function = function.replace("/tmp/gr00t-hf-modules", str(root / "caches"))
        launcher = root / "launcher.sh"
        launcher.write_text(
            "#!/bin/bash\nset -euo pipefail\n" + function + 'run_with_private_hf_modules "$@"\n')
        script = root / "scripts" / "driver.py"
        script.parent.mkdir()
        script.write_text(driver)
        return script, subprocess.run(
            ["bash", str(launcher), str(script), *arguments],
            env=dict(os.environ, **environment), cwd=root,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=180,
        )

    def test_every_process_resolves_modules_in_its_own_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            caches = root / "caches"
            finished = subprocess.Popen([sys.executable, "-c", "pass"])
            finished.wait()
            stale = caches / f"{finished.pid}-stale"
            live = caches / f"{os.getpid()}-live"
            stale.mkdir(parents=True)
            live.mkdir()
            result = root / "result.json"
            script, completed = self.launch(
                root, DRIVER, "runner.max_epochs=1", PROBE_RESULT=str(result))
            self.assertEqual(completed.returncode, 0, completed.stdout)
            observed = json.loads(result.read_text())

            # The driver still looks like a directly executed script.
            self.assertEqual(observed["name"], "__main__")
            self.assertEqual(observed["file"], str(script))
            self.assertEqual(observed["argv"], [str(script), "runner.max_epochs=1"])
            self.assertEqual(observed["path"], str(script.parent))

            workers = observed["workers"]
            self.assertEqual([worker["rank"] for worker in workers], [0, 1, 2, 3])
            self.assertEqual([worker["variable"] for worker in workers], ["0", "1", "2", "3"])
            processes = [observed, *workers]
            self.assertEqual(len({process["pid"] for process in processes}), 5)
            self.assertEqual(len({process["cache"] for process in processes}), 5)
            for process in processes:
                cache = Path(process["cache"])
                self.assertEqual(cache.parent, caches)
                self.assertTrue(cache.name.startswith(f"{process['pid']}-"), cache)

            self.assertFalse(stale.exists())
            self.assertTrue(live.is_dir())

    def test_driver_exit_status_is_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            _, completed = self.launch(root, "import sys\nsys.exit(7)\n")
            self.assertEqual(completed.returncode, 7, completed.stdout)


if __name__ == "__main__":
    unittest.main()
