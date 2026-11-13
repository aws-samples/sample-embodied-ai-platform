"""Real process/lock regressions for bounded evaluation cleanup; no cloud calls."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import eval_checkpoint as controller


class LifecycleTests(unittest.TestCase):
    def test_cleanup_has_one_deadline_and_work_cannot_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.json"
            controller.save_state(path, {"phase": "stage-1:evaluation", "deadline": 5, "hard_deadline": 10})
            a = SimpleNamespace(teardown_timeout=30)
            with patch.object(controller.time, "time", return_value=100):
                first = controller.begin_cleanup(a, path, "completed")
            with patch.object(controller.time, "time", return_value=110):
                second = controller.begin_cleanup(a, path, "watchdog")
            self.assertEqual(first["cleanup_deadline"], 130)
            self.assertEqual(second["cleanup_deadline"], 130)
            self.assertEqual(second["cleanup_reason"], "completed")
            self.assertEqual(second["hard_deadline"], 10)
            self.assertEqual(second["phase"], "cleanup")
            with self.assertRaisesRegex(RuntimeError, "cannot resume"):
                controller.set_phase(path, "stage-2:capacity", 60, controller.time.monotonic() + 60)

    def test_cleanup_crossing_work_deadline_does_not_alarm_or_repeat(self):
        code = r"""
import contextlib, json, multiprocessing, os, sys, time
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0,sys.argv[1])
import eval_checkpoint as c
p=Path(sys.argv[2])/"state.json"; log=p.parent/"watchdog.log"; calls=p.parent/"calls"
a=SimpleNamespace(teardown_timeout=4)
c.save_state(p,dict(pid=os.getpid(),pid_start_ticks=c.process_start_ticks(os.getpid()),
    phase="stage-4:evaluation",released=False,deadline=time.time()+.2,
    hard_deadline=time.time()+.2,settings=vars(a)))
def cleanup(*args,**kwargs):
    with calls.open("a") as f:f.write(str(os.getpid())+"\n")
    time.sleep(.6)
c.cleanup=cleanup;c.clients=lambda a:{}
def watch():
    with log.open("w") as stream,contextlib.redirect_stdout(stream):c.watchdog(p)
c.begin_cleanup(a,p,"completed")
w=multiprocessing.get_context("fork").Process(target=watch);w.start()
c.cleanup_locked(a,{},p)
w.join(5)
assert not w.is_alive()
assert w.exitcode==0
state=json.loads(p.read_text())
assert state["released"] and state["phase"]=="complete"
assert state["cleanup_owner_pid"]==os.getpid()
assert calls.read_text().splitlines()==[str(os.getpid())]
assert "deadline" not in log.read_text().lower(),log.read_text()
"""
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run(
                [sys.executable, "-c", code, str(controller.INFRA), directory],
                text=True,
                capture_output=True,
                timeout=10,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_watchdog_recovers_after_controller_exit_with_remaining_budget(self):
        code = r"""
import contextlib,json,multiprocessing,os,sys,time
from pathlib import Path
sys.path.insert(0,sys.argv[1])
import eval_checkpoint as c
p=Path(sys.argv[2])/"state.json"; log=p.parent/"watchdog.log"
c.save_state(p,dict(pid=os.getpid(),pid_start_ticks=c.process_start_ticks(os.getpid()),
    phase="cleanup",released=False,deadline=time.time()+5,hard_deadline=time.time()-1,
    cleanup_started_at=time.time(),cleanup_deadline=time.time()+5,cleanup_reason="controller",
    settings={"teardown_timeout":5}))
c.clients=lambda a:{}
c.cleanup=lambda *args,**kwargs:None
def watch():
    with log.open("w") as stream,contextlib.redirect_stdout(stream):c.watchdog(p)
w=multiprocessing.get_context("fork").Process(target=watch);w.start()
os._exit(17)
"""
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run(
                [sys.executable, "-c", code, str(controller.INFRA), directory],
                text=True,
                capture_output=True,
                timeout=10,
            )
            self.assertEqual(result.returncode, 17, result.stdout + result.stderr)
            state = json.loads((Path(directory) / "state.json").read_text())
            self.assertTrue(state["released"])
            self.assertNotEqual(state["cleanup_owner_pid"], state["pid"])
            self.assertIn("controller exited", (Path(directory) / "watchdog.log").read_text())

    def test_dead_watchdog_stops_a_work_transition(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(
            controller, "process_alive", return_value=False
        ):
            path = Path(directory) / "state.json"
            controller.save_state(
                path,
                {
                    "hard_deadline": controller.time.time() + 60,
                    "watchdog_pid": 123,
                    "watchdog_start_ticks": "old",
                },
            )
            with self.assertRaisesRegex(RuntimeError, "Watchdog exited"):
                controller.set_phase(path, "stage-2:capacity", 10, controller.time.monotonic() + 60)

    def test_pid_reuse_cannot_receive_a_signal(self):
        with patch.object(controller, "process_start_ticks", return_value="new"), patch.object(
            controller.os, "kill"
        ) as kill:
            controller.signal_process(123, "old", 15)
            kill.assert_not_called()

    def test_released_cleanup_is_not_killed_by_a_stale_deadline_read(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(controller, "signal_process") as signal:
            path = Path(directory) / "state.json"
            controller.save_state(path, {"released": True, "cleanup_deadline": 0})
            self.assertFalse(controller.expire_cleanup(path))
            signal.assert_not_called()

    def test_cleanup_defaults_leave_managed_node_termination_margin(self):
        eks_args = ["--backend", "eks", "--model-path", "/mnt/fsx/models/example"]
        self.assertEqual(controller.settings(eks_args, env={}).teardown_timeout, 3600)
        self.assertEqual(
            controller.settings(eks_args, env={"TEARDOWN_TIMEOUT": "1800"}).teardown_timeout, 1800
        )
        hp_args = ["--backend", "hyperpod-eks", "--model-path", "/mnt/fsx/models/example"]
        hp_env = {"FSX_SUBNET_ID": "example", "KUBERNETES_VERSION": "1.35", "HYPERPOD_AMI_ID": "example"}
        self.assertEqual(controller.settings(hp_args, env=hp_env).teardown_timeout, 1800)

    def test_reference_comparison_is_optional_and_not_execution_verdict(self):
        import contextlib, io

        a = SimpleNamespace(n=8, stages=[1], refs=[])
        result = [{"metrics": {"success_once": 0.75}}]
        with contextlib.redirect_stdout(io.StringIO()) as out:
            controller.report(a, result)
        self.assertNotIn("REFERENCE", out.getvalue())
        self.assertNotIn("CONTINUE", out.getvalue())
        a.refs = [100, 100, 100, 100]
        with contextlib.redirect_stdout(io.StringIO()) as out:
            controller.report(a, result)
        self.assertIn("REFERENCE COMPARISON", out.getvalue())
        self.assertNotIn("VERDICT: PASS", out.getvalue())


if __name__ == "__main__":
    unittest.main()
