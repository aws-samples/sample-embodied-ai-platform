"""Exercise active-run discovery and recovery decisions without a live cluster."""
from datetime import datetime, timedelta, timezone
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("auto_recover", ROOT / "scripts/auto_recover.py")
recovery = importlib.util.module_from_spec(spec)
spec.loader.exec_module(recovery)
RUN_ROOT = "/mnt/fsx/rl-training/results/isaaclab_ppo_gr00t_assemble_trocar_eks_train"
RUN = RUN_ROOT + "/ppo-smoke-example"


def head(uid="old", resume=None):
    pod = {"metadata": {"name": "head-" + uid, "uid": uid},
            "spec": {"containers": [{"env": [
                {"name": "MODE", "value": "train"},
                {"name": "TRAIN_HOLD_AFTER_EXIT", "value": "true"},
                {"name": "TRAIN_RUN_ID", "value": "ppo-smoke-example"}]}]},
            "status": {"phase": "Running", "containerStatuses": [{
                "state": {"running": {"startedAt": datetime.now(timezone.utc).isoformat()}}}]}}
    if resume:
        pod["spec"]["containers"][0]["env"].extend([
            {"name": "RESUME_DIR", "value": resume}, {"name": "RESUME_LOG_DIR", "value": RUN}])
    return pod


class RecoveryTests(unittest.TestCase):
    def test_stream_errors_are_transient_but_upgrade_authorization_is_fatal(self):
        prefix = "error: unable to upgrade connection: "
        for message in ("error dialing backend: EOF", "pod does not exist"):
            self.assertTrue(recovery.transient_read(subprocess.CalledProcessError(
                1, ["kubectl"], stderr=prefix + message)))
        self.assertFalse(recovery.transient_read(subprocess.CalledProcessError(
            1, ["kubectl"], stderr=prefix + "Authorization error (user=example, verb=create, resource=pods)")))

    def test_only_pre_mutation_reads_can_retry_and_deadline_prevents_writes(self):
        client = recovery.Kubernetes("training", "selected")
        failure = subprocess.TimeoutExpired(["kubectl"], 20)
        with patch.object(client, "prepare_recovery", side_effect=failure), patch.object(client, "call") as call:
            with self.assertRaises(recovery.ReadInterrupted):
                client.recover(head(), RUN)
            call.assert_not_called()
        with patch.object(client, "prepare_recovery", return_value=([], "checkpoint")), \
             patch.object(client, "call", side_effect=failure) as call:
            with self.assertRaises(subprocess.TimeoutExpired):
                client.recover(head(), RUN)
            self.assertEqual(call.call_count, 1, "A write timeout must not be replayed")
        with patch.object(client, "prepare_recovery", return_value=([], "checkpoint")), \
             patch.object(client, "call") as call, patch.object(recovery.time, "monotonic", return_value=10):
            with self.assertRaisesRegex(TimeoutError, "before the recovery mutation"):
                client.recover(head(), RUN, deadline=9)
            call.assert_not_called()

    def test_interrupted_recovery_read_does_not_consume_a_mutation_attempt(self):
        client = Mock()
        pod = head()
        checkpoint = RUN + "/gr00t_assemble_trocar/checkpoints/global_step_1"
        client.head.side_effect = [pod, pod, head("new", checkpoint)]
        client.probe.side_effect = [
            {"terminal": {"exit_code": 7}, "pids": [], "checkpoint": checkpoint},
            {"terminal": {"exit_code": 7}, "pids": [], "checkpoint": checkpoint},
            {"terminal": {"exit_code": 0}, "pids": [], "checkpoint": checkpoint},
        ]
        client.call.return_value = ""
        client.recover.side_effect = [recovery.ReadInterrupted("head connection reset"), checkpoint]
        self.assertEqual(recovery.monitor(client, Mock(), max_recoveries=1, pause=Mock()), 0)
        self.assertEqual(client.recover.call_count, 2)

    def test_only_pod_notfound_is_transient_and_cluster_is_checked(self):
        for resource in ('namespaces "trainingg"', 'rayclusters.ray.io "typo"'):
            error = subprocess.CalledProcessError(1, ["kubectl"], stderr=f"Error from server (NotFound): {resource} not found")
            self.assertFalse(recovery.transient_read(error))
            client = Mock()
            client.head.side_effect = error
            with self.assertRaises(subprocess.CalledProcessError):
                recovery.monitor(client, Mock(), pause=Mock())
            self.assertEqual(client.head.call_count, 1)
        self.assertTrue(recovery.transient_read(subprocess.CalledProcessError(
            1, ["kubectl"], stderr='Error from server (NotFound): pods "old-head" not found')))
        client = recovery.Kubernetes("training", "selected")
        with patch.object(client, "call", side_effect=['{"metadata": {}}', '{"items": []}']) as call:
            self.assertIsNone(client.head())
        self.assertEqual(call.call_args_list[0].args, ("get", "raycluster", "selected", "-o", "json"))

    def test_completion_log_protects_success_when_result_file_is_missing(self):
        client = Mock()
        client.head.return_value = head()
        client.probe.return_value = {"terminal": None, "pids": [], "checkpoint": "unused"}
        client.call.return_value = "TRAINING_PROCESS_EXIT 0\nERROR: training terminal result could not be written\n"
        self.assertEqual(recovery.monitor(client, Mock(), pause=Mock()), 0)
        client.recover.assert_not_called()
        self.assertEqual(client.call.call_args.args, ("logs", "head-old", "--tail=2000"))

    def test_transient_reads_reacquire_head_but_authentication_failure_stops(self):
        client = Mock()
        client.head.side_effect = [subprocess.TimeoutExpired(["kubectl"], 20), head(), head()]
        client.probe.side_effect = [
            subprocess.CalledProcessError(1, ["kubectl"], stderr="container not found"),
            {"terminal": {"exit_code": 0}, "pids": [], "checkpoint": None},
        ]
        self.assertEqual(recovery.monitor(client, Mock(), pause=Mock()), 0)
        self.assertEqual(client.head.call_count, 3)
        client.recover.assert_not_called()
        client.head.side_effect = subprocess.CalledProcessError(1, ["kubectl"], stderr="Forbidden")
        with self.assertRaises(subprocess.CalledProcessError):
            recovery.monitor(client, Mock(), pause=Mock())

    def test_started_trainer_requires_three_missing_samples_before_recovery(self):
        client = Mock()
        pod = head()
        checkpoint = RUN + "/gr00t_assemble_trocar/checkpoints/global_step_1"
        client.head.side_effect = [pod, pod, pod, pod, head("new", checkpoint)]
        client.probe.side_effect = [
            {"terminal": None, "pids": [123], "checkpoint": checkpoint},
            *[{"terminal": None, "pids": [], "checkpoint": checkpoint} for _ in range(3)],
            {"terminal": {"exit_code": 0}, "pids": [], "checkpoint": checkpoint},
        ]
        client.call.return_value = ""
        client.recover.return_value = checkpoint
        self.assertEqual(recovery.monitor(client, Mock(), max_recoveries=1, pause=Mock()), 0)
        self.assertEqual(client.recover.call_count, 1)
        self.assertEqual(client.probe.call_count, 5)

    def test_run_identity_reporting_and_training_mode_are_required(self):
        pod = head()
        self.assertEqual(recovery.run_directory(pod), RUN)
        asynchronous = head()
        asynchronous["spec"]["containers"][0]["env"].append({"name": "PPO_MODE", "value": "async"})
        self.assertEqual(recovery.run_directory(asynchronous), RUN.replace("isaaclab_ppo", "isaaclab_async_ppo"))
        pod["spec"]["containers"][0]["env"].pop()
        self.assertEqual(recovery.run_directory(pod, run_override=RUN_ROOT + "/20260912-120000"),
                         RUN_ROOT + "/20260912-120000")
        with self.assertRaisesRegex(ValueError, "explicit RUN_DIR"):
            recovery.run_directory(pod)
        with self.assertRaisesRegex(ValueError, "directly under"):
            recovery.run_directory(pod, run_override="/another/run")
        pod["spec"]["containers"][0]["env"][0]["value"] = "eval"
        with self.assertRaisesRegex(ValueError, "evaluation"):
            recovery.run_directory(pod, run_override=RUN)
        pod = head()
        pod["spec"]["containers"][0]["env"] = [e for e in pod["spec"]["containers"][0]["env"]
                                               if e["name"] != "TRAIN_HOLD_AFTER_EXIT"]
        with self.assertRaisesRegex(ValueError, "TRAIN_HOLD_AFTER_EXIT"):
            recovery.run_directory(pod)

    def test_remote_probe_uses_active_run_and_skips_partial_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "ppo-name with spaces"
            root.mkdir()
            for step in (2, 10, 11):
                checkpoint = root / f"gr00t_assemble_trocar/checkpoints/global_step_{step}/actor"
                (checkpoint / "model_state_dict").mkdir(parents=True)
                (checkpoint / "model_state_dict/full_weights.pt").write_bytes(b"weights")
                if step != 11:
                    (checkpoint / "dcp_checkpoint").mkdir()
                    (checkpoint / "dcp_checkpoint/.metadata").write_bytes(b"metadata")
                    (checkpoint / "dcp_checkpoint/__0_0.distcp").write_bytes(b"shard")
            terminal = root / "training-result.json"
            terminal.write_text(json.dumps({"log_dir": str(root), "exit_code": 7}))
            os.utime(terminal, (1, 1))
            client = recovery.Kubernetes("training", "example")
            def remote(*args, input=None, **kwargs):
                self.assertEqual(args[:4], ("exec", "-i", "head-old", "--"))
                self.assertEqual(args[4:6], ("/isaac-sim/python.sh", "-"))
                return subprocess.check_output([sys.executable, "-", *args[6:]], input=input, text=True)
            with patch.object(client, "call", side_effect=remote):
                observed = client.probe(head(), str(root), 2)
            self.assertIsNone(observed["terminal"], "Previous container's marker must be ignored")
            self.assertTrue(observed["checkpoint"].endswith("/global_step_10"))
            terminal.write_text(json.dumps({"log_dir": str(root), "exit_code": 0}))
            self.assertEqual(recovery.inspect_run(str(root), 2)["terminal"]["exit_code"], 0)

    def test_process_probe_finds_actual_trainer_without_matching_probe_text(self):
        with tempfile.TemporaryDirectory() as directory:
            trainer = Path(directory) / "train_embodied_agent.py"
            trainer.write_text("import time\ntime.sleep(60)\n")
            proc = subprocess.Popen([sys.executable, str(trainer)])
            try:
                observed = recovery.inspect_run(directory, 0)
                self.assertIn(proc.pid, observed["pids"])
                self.assertNotIn(os.getpid(), observed["pids"])
            finally:
                proc.terminate()
                proc.wait(timeout=5)

    def test_successful_bounded_run_is_never_restarted(self):
        client = Mock()
        client.head.return_value = head()
        client.probe.return_value = {"terminal": {"exit_code": 0}, "pids": [], "checkpoint": "unused"}
        self.assertEqual(recovery.monitor(client, Mock(), pause=Mock()), 0)
        client.recover.assert_not_called()
        client.call.assert_not_called()

    def test_failed_named_run_recovers_once_then_stops_on_success(self):
        client = Mock()
        checkpoint = RUN + "/gr00t_assemble_trocar/checkpoints/global_step_10"
        client.head.side_effect = [head("old"), head("new", checkpoint)]
        client.probe.side_effect = [
            {"terminal": {"exit_code": 7}, "pids": [], "checkpoint": checkpoint},
            {"terminal": {"exit_code": 0}, "pids": [], "checkpoint": checkpoint},
        ]
        client.call.return_value = ""
        client.recover.return_value = checkpoint
        self.assertEqual(recovery.monitor(client, Mock(), max_recoveries=1, pause=Mock()), 0)
        self.assertEqual(client.recover.call_count, 1)
        self.assertEqual(client.recover.call_args.args[1:], (RUN,))

    def test_recovery_inserts_resume_fields_and_scopes_mutations(self):
        client = recovery.Kubernetes("training", "selected")
        pod = head()
        cluster = {"metadata": {"uid": "cluster-uid", "resourceVersion": "42"},
                   "spec": {"headGroupSpec": {"template": {"spec": {"containers": [
                       {"env": pod["spec"]["containers"][0]["env"] + [{"name": "KEEP", "value": "yes"}]}
                   ]}}}}}
        calls = []
        def call(*args, **kwargs):
            calls.append(args)
            if args[:2] == ("get", "pod"):
                return json.dumps(pod)
            if args[:2] == ("get", "raycluster"):
                return json.dumps(cluster)
            return ""
        checkpoint = RUN + "/gr00t_assemble_trocar/checkpoints/global_step_10"
        with patch.object(client, "call", side_effect=call), patch.object(client, "probe", return_value={
            "terminal": {"exit_code": 7}, "checkpoint": checkpoint}):
            self.assertEqual(client.recover(pod, RUN), checkpoint)
        patch_call = next(args for args in calls if args[0] == "patch")
        changes = json.loads(patch_call[-1])
        self.assertEqual(changes[0], {"op": "test", "path": "/metadata/resourceVersion", "value": "42"})
        values = {item["name"]: item["value"] for item in changes[-1]["value"]}
        self.assertEqual(values["RESUME_DIR"], checkpoint)
        self.assertEqual(values["RESUME_LOG_DIR"], RUN)
        self.assertEqual(values["TRAIN_HOLD_AFTER_EXIT"], "true")
        self.assertEqual(values["KEEP"], "yes")
        self.assertEqual(calls[-1], ("delete", "pods", "-l", "ray.io/cluster=selected", "--grace-period=10"))
        calls.clear()
        with patch.object(client, "call", side_effect=call), patch.object(client, "probe", return_value={
            "terminal": {"exit_code": 0}, "checkpoint": checkpoint}):
            self.assertFalse(client.recover(pod, RUN))
        self.assertFalse(any(args[0] in ("patch", "delete") for args in calls))
        cluster["spec"]["headGroupSpec"]["template"]["spec"]["containers"][0]["env"].append(
            {"name": "MODEL_PATH", "value": "/mnt/fsx/models/different-run"})
        calls.clear()
        with patch.object(client, "call", side_effect=call):
            with self.assertRaisesRegex(RuntimeError, "different run"):
                client.recover(pod, RUN)
        self.assertFalse(any(args[0] in ("patch", "delete") for args in calls))

    def test_no_checkpoint_and_exhausted_budget_do_not_mutate(self):
        client = Mock()
        client.head.return_value = head()
        client.call.return_value = ""
        client.probe.return_value = {"terminal": {"exit_code": 7}, "pids": [], "checkpoint": None}
        with self.assertRaisesRegex(RuntimeError, "No resumable checkpoint"):
            recovery.monitor(client, Mock(), pause=Mock())
        client.recover.assert_not_called()
        with self.assertRaisesRegex(RuntimeError, "MAX_RECOVERIES"):
            recovery.monitor(client, Mock(), max_recoveries=0, pause=Mock())
        client.recover.assert_not_called()

    def test_external_head_or_container_replacement_recovers_live_trainer(self):
        import copy
        checkpoint = RUN + "/gr00t_assemble_trocar/checkpoints/global_step_1"
        for same_pod in (False, True):
            with self.subTest(same_pod=same_pod):
                client = Mock()
                old = head()
                changed = copy.deepcopy(old) if same_pod else head("external")
                previous = datetime.fromisoformat(old["status"]["containerStatuses"][0]["state"]["running"]["startedAt"])
                changed["status"]["containerStatuses"][0]["state"]["running"]["startedAt"] = (previous + timedelta(seconds=1)).isoformat()
                client.head.side_effect = [old, changed, head("resumed", checkpoint)]
                client.probe.side_effect = [
                    {"terminal": None, "pids": [10], "checkpoint": checkpoint},
                    {"terminal": None, "pids": [20], "checkpoint": checkpoint},
                    {"terminal": {"exit_code": 0}, "pids": [], "checkpoint": checkpoint},
                ]
                client.call.return_value = ""
                client.recover.return_value = checkpoint
                self.assertEqual(recovery.monitor(client, Mock(), max_recoveries=1, pause=Mock()), 0)
                client.recover.assert_called_once()
                self.assertEqual(client.recover.call_args.args[0], changed)

    def test_head_change_survives_interrupted_pre_mutation_read(self):
        checkpoint = RUN + "/gr00t_assemble_trocar/checkpoints/global_step_1"
        client = Mock()
        replacement = head("external")
        client.head.side_effect = [head(), replacement, replacement, head("resumed", checkpoint)]
        client.probe.side_effect = [
            *[{"terminal": None, "pids": [10], "checkpoint": checkpoint} for _ in range(3)],
            {"terminal": {"exit_code": 0}, "pids": [], "checkpoint": checkpoint},
        ]
        client.call.return_value = ""
        client.recover.side_effect = [recovery.ReadInterrupted("temporary read"), checkpoint]
        self.assertEqual(recovery.monitor(client, Mock(), max_recoveries=1, pause=Mock()), 0)
        self.assertEqual(client.recover.call_count, 2)

    def test_monitor_stays_bound_to_original_run_and_configuration(self):
        for field in ("TRAIN_RUN_ID", "MODEL_PATH", "MAX_EPOCHS"):
            with self.subTest(field=field):
                client = Mock()
                changed = head("external")
                env = changed["spec"]["containers"][0]["env"]
                env[:] = [item for item in env if item["name"] != field]
                env.append({"name": field, "value": "different"})
                client.head.side_effect = [head(), changed]
                client.probe.return_value = {"terminal": None, "pids": [10], "checkpoint": "checkpoint"}
                client.call.return_value = ""
                with self.assertRaisesRegex(RuntimeError, "run or configuration changed"):
                    recovery.monitor(client, Mock(), pause=Mock())
                client.recover.assert_not_called()

    def test_startup_recovery_marker_is_actionable_without_observing_old_head(self):
        checkpoint = RUN + "/gr00t_assemble_trocar/checkpoints/global_step_1"
        client = Mock()
        client.head.side_effect = [head(), head("resumed", checkpoint)]
        client.probe.side_effect = [
            {"terminal": None, "pids": [], "checkpoint": checkpoint},
            {"terminal": {"exit_code": 0}, "pids": [], "checkpoint": checkpoint},
        ]
        client.call.return_value = "TRAINING_RECOVERY_REQUIRED " + RUN + "\n"
        client.recover.return_value = checkpoint
        self.assertEqual(recovery.monitor(client, Mock(), max_recoveries=1, pause=Mock()), 0)
        client.recover.assert_called_once()

    def test_recovery_wait_is_bounded_and_new_head_must_have_resume_settings(self):
        checkpoint = RUN + "/gr00t_assemble_trocar/checkpoints/global_step_1"
        client = Mock()
        client.head.return_value = head()
        client.probe.return_value = {"terminal": {"exit_code": 7}, "pids": [], "checkpoint": checkpoint}
        client.call.return_value = ""
        client.recover.return_value = checkpoint
        now = [0]
        with patch.object(recovery.time, "monotonic", side_effect=lambda: now[0]):
            with self.assertRaisesRegex(TimeoutError, "RECOVERY_START_TIMEOUT"):
                recovery.monitor(client, Mock(), max_seconds=100, recovery_start_timeout=5,
                                 pause=lambda seconds: now.__setitem__(0, now[0] + seconds))
        client.head.side_effect = [head(), head("missing-resume")]
        client.probe.side_effect = [
            {"terminal": {"exit_code": 7}, "pids": [], "checkpoint": checkpoint},
            {"terminal": {"exit_code": 0}, "pids": [], "checkpoint": checkpoint},
        ]
        with self.assertRaisesRegex(RuntimeError, "requested resume settings"):
            recovery.monitor(client, Mock(), pause=Mock())
