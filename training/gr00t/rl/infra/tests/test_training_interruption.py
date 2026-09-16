"""Exercise real shell interruption and named-run restart without cloud resources."""
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("interruption_recovery", ROOT / "scripts/auto_recover.py")
recovery = importlib.util.module_from_spec(spec)
spec.loader.exec_module(recovery)


class TrainingInterruptionTests(unittest.TestCase):
    def test_interrupted_entrypoint_cannot_publish_or_replay_success(self):
        for target in ("shell", "owned_process_group"):
            for failed_write in (False, True):
                with self.subTest(target=target, failed_write=failed_write):
                    self.exercise_interruption(target, failed_write)

    def exercise_interruption(self, target, failed_write):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fsx = root / "fsx"
            config = fsx / "workflows/rheo/scripts/simulation/rl/rlinf_ext/config"
            config.mkdir(parents=True)
            shutil.copy(
                ROOT / "workflows/simulation/rl/rlinf_ext/config/isaaclab_ppo_gr00t_assemble_trocar.yaml",
                config,
            )
            trainer = fsx / "third_party/RLinf/examples/embodiment/train_embodied_agent.py"
            trainer.parent.mkdir(parents=True)
            trainer.write_text(
                'import os,pathlib,time\n'
                'calls=pathlib.Path(os.environ["CALLS"])\n'
                'calls.write_text(calls.read_text()+"call\\n" if calls.exists() else "call\\n")\n'
                'pathlib.Path(os.environ["TRAINER_READY"]).write_text("ready")\n'
                'print("partial training output", end="", flush=True)\n'
                'time.sleep(60)\n'
            )
            python = root / "python.sh"
            python.write_text(
                '#!/bin/bash\n'
                'if [[ "${FAIL_RESULT_WRITE:-0}" == "1" && "$1" == "-" '
                '&& "$2" == *"/rl-training/results/"* && "$3" =~ ^[0-9]+$ ]]; then exit 71;\n'
                'elif [[ "$1" == "-c" && "$2" == "import ray;"* ]]; then echo 3;\n'
                'else exec ' + sys.executable + ' "$@"; fi\n'
            )
            python.chmod(0o755)
            nvidia = root / "nvidia-smi"
            nvidia.write_text("#!/bin/sh\nexec sleep 60\n")
            nvidia.chmod(0o755)
            script = root / "entrypoint.sh"
            source = (ROOT / "docker/entrypoint-eks.sh").read_text()
            source = source.replace("/isaac-sim/python.sh", str(python))
            source = source.replace('FSX_MOUNT="/mnt/fsx"', f'FSX_MOUNT="{fsx}"')
            source = source.replace("/tmp/rlinf_config_eks", str(root / "config-copy"))
            script.write_text(source)
            run_id = "interrupt-" + target
            calls, ready = root / "calls", root / "ready"
            env = dict(
                os.environ, PATH=str(root) + ":" + os.environ["PATH"],
                NODE_ROLE="learner", NUM_ROLLOUT_WORKERS="2", LEARNER_GPUS="4",
                MICRO_BATCH_SIZE="8", ENVS_PER_WORKER="2", TRAIN_RUN_ID=run_id,
                TRAIN_HOLD_AFTER_EXIT="true", PPO_MODE="sync",
                CALLS=str(calls), TRAINER_READY=str(ready),
                FAIL_RESULT_WRITE=str(int(failed_write)),
            )
            run_dir = fsx / f"rl-training/results/isaaclab_ppo_gr00t_assemble_trocar_eks_train/{run_id}"
            result = run_dir / "training-result.json"
            log = root / "first.log"
            with log.open("w") as stream:
                process = subprocess.Popen(
                    ["bash", str(script)], env=env, stdout=stream,
                    stderr=subprocess.STDOUT, start_new_session=True,
                )
            try:
                self.wait_for(ready.exists, process, log)
                if target == "shell":
                    os.kill(process.pid, signal.SIGTERM)
                else:
                    os.killpg(process.pid, signal.SIGTERM)
                self.wait_for(lambda: "Training finished" in log.read_text(), process, log)
                text = log.read_text()
                codes = re.findall(r"^TRAINING_PROCESS_EXIT ([0-9]+)$", text, re.MULTILINE)
                self.assertTrue(codes, text)
                self.assertNotEqual(int(codes[-1]), 0, text)
                if failed_write:
                    self.assertFalse(result.exists())
                    self.assertIn("terminal result could not be written", text)
                else:
                    self.assertNotEqual(json.loads(result.read_text())["exit_code"], 0)
                self.assertEqual(calls.read_text(), "call\n")
            finally:
                self.stop_owned(process)

            previous = result.read_bytes() if result.exists() else None
            restart_log = root / "restart.log"
            with restart_log.open("w") as stream:
                restarted = subprocess.Popen(
                    ["bash", str(script)], env=env, stdout=stream,
                    stderr=subprocess.STDOUT, start_new_session=True,
                )
            try:
                self.wait_for(
                    lambda: "TRAINING_RECOVERY_REQUIRED" in restart_log.read_text(),
                    restarted, restart_log,
                )
                text = restart_log.read_text()
                self.assertNotIn("TRAINING_PROCESS_EXIT 0", text)
                self.assertEqual(calls.read_text(), "call\n", "Replacement must not replay fresh training")
                self.assertEqual(result.read_bytes() if result.exists() else None, previous)
                client = Mock()
                client.call.return_value = text
                snapshot = recovery.completion_snapshot(
                    client, {"metadata": {"name": "replacement"}},
                    {"terminal": None, "pids": [], "checkpoint": "checkpoint1"},
                )
                self.assertTrue(snapshot.get("recovery_required"))
                self.assertIsNone(snapshot["terminal"])
            finally:
                self.stop_owned(restarted)

    def wait_for(self, predicate, process, log):
        deadline = time.monotonic() + 15
        while not predicate():
            self.assertIsNone(process.poll(), log.read_text())
            self.assertLess(time.monotonic(), deadline, log.read_text())
            time.sleep(.02)

    @staticmethod
    def stop_owned(process):
        # Every test child owns a separate process group created above.
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait(timeout=5)


if __name__ == "__main__":
    unittest.main()
