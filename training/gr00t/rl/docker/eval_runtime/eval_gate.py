"""Wait for this run/stage's start signal before loading the model or simulator."""
import argparse
import json
from pathlib import Path
import time


def wait_for_start(path, run_id, stage, timeout):
    if not run_id or stage not in range(1, 5) or timeout <= 0:
        raise ValueError("start gate requires a run ID, stage 1..4 and positive timeout")
    deadline = time.monotonic() + timeout
    print(f"Waiting for evaluation start: run={run_id}, stage={stage}", flush=True)
    while time.monotonic() < deadline:
        try:
            # One JSON file keeps run/stage consistent during ConfigMap's atomic
            # symlink updates; separate files could mix two generations.
            signal = json.loads(Path(path).read_text())
        except FileNotFoundError:
            signal = {}
        if signal.get("run_id") == run_id and type(signal.get("stage")) is int and signal["stage"] == stage:
            print("Evaluation start authorized by the capacity controller.", flush=True)
            return
        time.sleep(1)  # intentional poll or retry interval. nosemgrep: arbitrary-sleep
    raise TimeoutError("evaluation start gate expired before the fleet became ready")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request-file", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--stage", required=True, type=int)
    parser.add_argument("--timeout", required=True, type=int)
    args = parser.parse_args()
    wait_for_start(args.request_file, args.run_id, args.stage, args.timeout)
