"""Verify a four-GPU learner really reaches node, pod and RLinf placement contracts."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import yaml
from test_bootstrap import compute_context, run_app
from test_eval_cdk import documents

ROOT = Path(__file__).resolve().parents[2]


class ResourceProfileTests(unittest.TestCase):
    def test_small_profile_fits_requested_nodes_and_saves_first_step(self):
        proc, templates, missing = run_app(compute_context("eks", resource_profile="small-node"))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertFalse(missing)
        resources = templates["GR00TRLEKSStack"]["Resources"]
        groups = [r["Properties"] for r in resources.values() if r["Type"] == "AWS::EKS::Nodegroup"]
        learner = next(g for g in groups if g["Labels"]["node-role"] == "learner")
        self.assertEqual(learner["InstanceTypes"], ["g6e.12xlarge"])
        _, _, ray = next(row for row in documents(resources) if row[2]["kind"] == "RayCluster")
        head = ray["spec"]["headGroupSpec"]
        container = head["template"]["spec"]["containers"][0]
        env = {e["name"]: e.get("value") for e in container["env"]}
        self.assertEqual(head["rayStartParams"]["num-gpus"], "4")
        self.assertEqual(container["resources"]["requests"], {"cpu": "40", "memory": "280Gi", "nvidia.com/gpu": "4"})
        for key, value in {"LEARNER_GPUS": "4", "MICRO_BATCH_SIZE": "8", "SAVE_INTERVAL": "1", "MAX_EPOCHS": "1", "ENVS_PER_WORKER": "2", "NUM_ROLLOUT_WORKERS": "2"}.items():
            self.assertEqual(env[key], value)
        self.assertEqual(ray["spec"]["workerGroupSpecs"][0]["replicas"], 2)

    def test_small_l4_learner_keeps_four_ranks_and_reduces_micro_batch(self):
        proc, templates, missing = run_app(compute_context("eks", resource_profile="small-node", learner_instance_type="g6.24xlarge"))
        self.assertEqual(proc.returncode, 0, proc.stderr); self.assertFalse(missing)
        resources = templates["GR00TRLEKSStack"]["Resources"]
        learner = next(r["Properties"] for r in resources.values() if r["Type"] == "AWS::EKS::Nodegroup" and r["Properties"]["Labels"]["node-role"] == "learner")
        self.assertEqual(learner["InstanceTypes"], ["g6.24xlarge"])
        _, _, ray = next(row for row in documents(resources) if row[2]["kind"] == "RayCluster")
        head = ray["spec"]["headGroupSpec"]
        self.assertEqual(head["rayStartParams"]["num-gpus"], "4")
        env = {e["name"]: e.get("value") for e in head["template"]["spec"]["containers"][0]["env"]}
        self.assertEqual(env["MICRO_BATCH_SIZE"], "4")
        self.assertEqual(env["LEARNER_GPUS"], "4")
        self.assertEqual(ray["spec"]["workerGroupSpecs"][0]["replicas"], 2)

    def test_rejects_incompatible_profile_overrides(self):
        for overrides in ({"resource_profile": "typo"}, {"resource_profile": "small-node", "mode": "eval"},
                          {"resource_profile": "small-node", "num_rollout_workers": "4"},
                          {"resource_profile": "small-node", "learner_instance_type": "g6.8xlarge"}):
            proc, templates, _ = run_app(compute_context("eks", **overrides))
            self.assertNotEqual(proc.returncode, 0)
            self.assertFalse(templates)

    def test_executed_entrypoint_rank_mapping_and_divisibility(self):
        script = (ROOT / "docker/entrypoint-eks.sh").read_text().split("<<'PYCONFIG'\n", 1)[1].split("\nPYCONFIG", 1)[0]
        source = ROOT / "workflows/simulation/rl/rlinf_ext/config/isaaclab_ppo_gr00t_assemble_trocar.yaml"
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "config.yaml"
            for gpus, workers, envs, micro in [(4, 2, 4, 8), (8, 4, 32, 32)]:
                config.write_text(source.read_text())
                proc = subprocess.run([sys.executable, "-", str(config), *map(str, (gpus, workers, envs, micro))], input=script, capture_output=True, text=True)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                parsed = yaml.safe_load(config.read_text())
                self.assertEqual(parsed["cluster"]["num_nodes"], workers + 1)
                self.assertEqual(parsed["cluster"]["component_placement"], {"actor": f"0-{gpus - 1}", "env,rollout": f"{gpus}-{gpus + workers - 1}"})
            config.write_text(source.read_text())
            proc = subprocess.run([sys.executable, "-", str(config), "4", "2", "4", "7"], input=script, capture_output=True, text=True)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("PPO global batch", proc.stderr)

    def test_async_config_does_not_use_synchronous_rollout_epoch(self):
        script = (ROOT / "docker/entrypoint-eks.sh").read_text().split("<<'PYCONFIG'\n", 1)[1].split("\nPYCONFIG", 1)[0]
        source = ROOT / "workflows/simulation/rl/rlinf_ext/config/isaaclab_ppo_gr00t_assemble_trocar.yaml"
        config = yaml.safe_load(source.read_text())
        config["algorithm"].pop("rollout_epoch")
        config["algorithm"]["loss_type"] = "decoupled_actor_critic"
        config["algorithm"]["rollout_store_size_per_rank"] = 2
        config["env"]["train"]["rollout_epoch"] = 1
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "async.yaml"
            path.write_text(yaml.safe_dump(config))
            proc = subprocess.run([sys.executable, "-", str(path), "8", "8", "64", "128"], input=script, text=True, capture_output=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            actual = yaml.safe_load(path.read_text())
            self.assertEqual(actual["env"]["train"]["rollout_epoch"], 1)
            self.assertNotIn("rollout_epoch", actual["algorithm"])
            self.assertEqual(actual["cluster"]["component_placement"], {"actor": "0-7", "env,rollout": "8-15"})

    def test_bounded_training_success_and_failure_publish_once_and_wait(self):
        import signal
        import time
        import shutil
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fsx = root / "fsx"
            config = fsx / "workflows/rheo/scripts/simulation/rl/rlinf_ext/config"
            config.mkdir(parents=True)
            shutil.copy(ROOT / "workflows/simulation/rl/rlinf_ext/config/isaaclab_ppo_gr00t_assemble_trocar.yaml", config)
            trainer = fsx / "third_party/RLinf/examples/embodiment/train_embodied_agent.py"
            trainer.parent.mkdir(parents=True)
            trainer.write_text('import os,pathlib\np=pathlib.Path(os.environ["CALLS"]);p.write_text(p.read_text()+"call\\n" if p.exists() else "call\\n")\nraise SystemExit(int(os.environ["TRAINER_EXIT"]))\n')
            python = root / "python.sh"
            python.write_text('#!/bin/bash\nif [[ "${FAIL_RESULT_WRITE:-0}" == "1" && "$1" == "-" && "$2" == *"/rl-training/results/"* && "$3" =~ ^[0-9]+$ ]]; then exit 71; elif [[ "$1" == "-c" && "$2" == "import ray;"* ]]; then echo 3; else exec ' + sys.executable + ' "$@"; fi\n')
            python.chmod(0o755)
            nvidia = root / "nvidia-smi"
            nvidia.write_text('#!/bin/sh\nexec sleep 60\n'); nvidia.chmod(0o755)
            script = root / "entrypoint.sh"
            text = (ROOT / "docker/entrypoint-eks.sh").read_text()
            text = text.replace('/isaac-sim/python.sh', str(python)).replace('FSX_MOUNT="/mnt/fsx"', f'FSX_MOUNT="{fsx}"').replace('/tmp/rlinf_config_eks', str(root / 'config-copy'))
            script.write_text(text)
            for exit_code, failed_write in ((0, False), (7, False), (0, True)):
                run_id = f"test-{exit_code}-{int(failed_write)}"
                calls = root / f"calls-{run_id}"
                env = dict(os.environ, PATH=str(root) + ':' + os.environ['PATH'], NODE_ROLE='learner',
                           NUM_ROLLOUT_WORKERS='2', LEARNER_GPUS='4', MICRO_BATCH_SIZE='8', ENVS_PER_WORKER='2',
                           TRAIN_RUN_ID=run_id, TRAIN_HOLD_AFTER_EXIT='true', TRAINER_EXIT=str(exit_code), CALLS=str(calls),
                           PPO_MODE='sync', FAIL_RESULT_WRITE=str(int(failed_write)))
                with (root / f'log-{exit_code}').open('w') as log:
                    proc = subprocess.Popen(['bash', str(script)], env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                try:
                    deadline = time.monotonic() + 20
                    result = fsx / f'rl-training/results/isaaclab_ppo_gr00t_assemble_trocar_eks_train/{run_id}/training-result.json'
                    while not result.exists() and proc.poll() is None and time.monotonic() < deadline:
                        if failed_write and "Training finished" in (root / f'log-{exit_code}').read_text():
                            break
                        time.sleep(.1)
                    log_text = (root / f'log-{exit_code}').read_text()
                    self.assertIn(f"TRAINING_PROCESS_EXIT {exit_code}", log_text)
                    if failed_write:
                        self.assertFalse(result.exists())
                        self.assertIn("ERROR: training terminal result could not be written", log_text)
                    else:
                        self.assertTrue(result.exists(), log_text)
                        self.assertEqual(json.loads(result.read_text())['exit_code'], exit_code)
                    self.assertIsNone(proc.poll(), 'Head must remain alive until external cleanup')
                    self.assertEqual(calls.read_text(), 'call\n')
                finally:
                    if proc.poll() is None:
                        os.killpg(proc.pid, signal.SIGTERM)
                    proc.wait(timeout=5)
                shutil.rmtree(root / 'config-copy')
                if not failed_write:
                    previous_result = result.read_bytes()
                    restart_log = root / f'restart-{exit_code}.log'
                    with restart_log.open('w') as log:
                        proc = subprocess.Popen(['bash', str(script)], env=env, stdout=log,
                                                stderr=subprocess.STDOUT, start_new_session=True)
                    try:
                        marker = "TRAINING_PROCESS_EXIT 0" if exit_code == 0 else "TRAINING_RECOVERY_REQUIRED"
                        deadline = time.monotonic() + 10
                        while marker not in restart_log.read_text() and proc.poll() is None and time.monotonic() < deadline:
                            time.sleep(.05)
                        self.assertIn(marker, restart_log.read_text())
                        self.assertIsNone(proc.poll())
                        self.assertEqual(calls.read_text(), 'call\n', "Node/pod relaunch must not train from zero")
                        self.assertEqual(result.read_bytes(), previous_result, "Relaunch must preserve the previous result")
                    finally:
                        if proc.poll() is None:
                            os.killpg(proc.pid, signal.SIGTERM)
                        proc.wait(timeout=5)

    def test_named_launch_claim_is_exclusive_and_explicit_resume_is_allowed(self):
        source = (ROOT / "docker/entrypoint-eks.sh").read_text().split("<<'PYTRAINSTATE'\n", 1)[1].split("\nPYTRAINSTATE", 1)[0]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            def invoke(resume="", model="model"):
                return subprocess.run([sys.executable, "-", directory, "run", resume, model, "config", "sync", "eks"],
                                      input=source, text=True, capture_output=True)
            self.assertEqual(invoke().stdout.strip(), "start")
            self.assertEqual(invoke().stdout.strip(), "recover")
            self.assertEqual(invoke("checkpoint").stdout.strip(), "start")
            self.assertNotEqual(invoke("checkpoint", model="different").returncode, 0)
            claim = root / "training-launch.json"
            first = json.loads(claim.read_text())
            self.assertEqual(first["resume_dir"], "")
            terminal = root / "training-result.json"
            terminal.write_text(json.dumps({"run_id": "run", "log_dir": directory, "exit_code": 0}))
            before = terminal.read_bytes()
            self.assertEqual(invoke().stdout.strip(), "completed")
            self.assertEqual(terminal.read_bytes(), before)
            self.assertEqual(invoke("checkpoint").stdout.strip(), "start")
            terminal.write_text(json.dumps({"run_id": "foreign", "log_dir": directory, "exit_code": 0}))
            before = terminal.read_bytes()
            self.assertNotEqual(invoke().returncode, 0)
            self.assertEqual(terminal.read_bytes(), before)

    def test_launch_claim_is_complete_before_publication_and_exclusive_under_race(self):
        from concurrent.futures import ThreadPoolExecutor
        source = (ROOT / "docker/entrypoint-eks.sh").read_text().split("<<'PYTRAINSTATE'\n", 1)[1].split("\nPYTRAINSTATE", 1)[0]
        with tempfile.TemporaryDirectory() as directory:
            command = [sys.executable, "-", directory, "run", "", "model", "config", "sync", "eks"]
            interrupted = subprocess.run(command, input="import os\nos.link = lambda *args: os._exit(137)\n" + source,
                                         capture_output=True, text=True)
            self.assertEqual(interrupted.returncode, 137)
            self.assertFalse((Path(directory) / "training-launch.json").exists())
            with ThreadPoolExecutor(max_workers=6) as pool:
                results = list(pool.map(lambda _: subprocess.run(command, input=source, capture_output=True, text=True), range(6)))
            self.assertTrue(all(p.returncode == 0 for p in results), [p.stderr for p in results])
            self.assertEqual([p.stdout.strip() for p in results].count("start"), 1)
            self.assertEqual([p.stdout.strip() for p in results].count("recover"), 5)
            self.assertEqual(json.loads((Path(directory) / "training-launch.json").read_text())["run_id"], "run")
