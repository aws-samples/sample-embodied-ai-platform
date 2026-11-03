"""Real local process checks for watchdog ownership; no AWS calls."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "docker"))
from on_demand import cli
from on_demand.controller import process_identity, replace_json, stop_phase
from on_demand.store import Store


@unittest.skipUnless(hasattr(os, "fork"), "Linux process-group contracts")
class ProcessContracts(unittest.TestCase):
    def test_watchdog_can_be_child_of_interpreter_wrapper(self):
        with tempfile.TemporaryDirectory() as directory:
            store = Store(directory, {"run_id": "process-test"})
            real_popen = subprocess.Popen
            fixture = r'''
import json,os,sys,time
from pathlib import Path
args=sys.argv
root=Path(args[args.index("--run-directory")+1])
token=args[args.index("--token")+1]
child=os.fork()
if child:
    os.waitpid(child,0)
else:
    (root/("watchdog-"+token+".json")).write_text(json.dumps({
        "token":token,"pid":os.getpid(),"pgid":os.getpgrp(),"run_hash":args[-1]}))
    time.sleep(30)
'''
            def launch(command, **kwargs):
                return real_popen([sys.executable, "-c", fixture, *command, store.run_hash], **kwargs)
            process = None
            try:
                with patch.object(cli.subprocess, "Popen", side_effect=launch):
                    process = cli.arm_watchdog(store)
                receipt = json.loads(next(Path(directory).glob("watchdog-*.json")).read_text())
                self.assertNotEqual(receipt["pid"], process.pid)
                self.assertEqual(receipt["pgid"], process.pid)
                self.assertIsNone(process.poll())
            finally:
                if process is not None:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait(timeout=5)

    def test_only_matching_owned_phase_process_is_signalled(self):
        with tempfile.TemporaryDirectory() as directory:
            store = Store(directory, {"run_id": "process-test"})
            process = subprocess.Popen(
                [sys.executable, "-c", "import time; time.sleep(30)",
                 "on_demand.phase", directory], start_new_session=True)
            try:
                record = {"pid": process.pid, "start_ticks": "different-process"}
                replace_json(store.root / "phase-process.json", record)
                stop_phase(store, grace_seconds=0)
                self.assertIsNone(process.poll())
                record["start_ticks"] = process_identity(process.pid)
                replace_json(store.root / "phase-process.json", record)
                stop_phase(store, grace_seconds=0)
                process.wait(timeout=5)
                self.assertLess(process.returncode, 0)
            finally:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait(timeout=5)


if __name__ == "__main__":
    unittest.main()
