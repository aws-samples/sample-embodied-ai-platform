"""Operator-host deadline guard; releases GPU groups without depending on Ray/FSx.

Run in a separate session on an operator host that remains available. This guard
does not create resources or delete the cluster, CPU node, filesystem or network.
"""
import argparse
import json
from pathlib import Path
import time

from .cli import capacity_backend, load_settings
from .store import StoreError, publish_json


def guard(backend, deadline_epoch, cleanup_seconds, receipt, *,
          wall=time.time, clock=time.monotonic, sleep=time.sleep):
    if cleanup_seconds < 1 or deadline_epoch <= wall():
        raise StoreError("Use a future deadline and a positive cleanup limit")
    # Verify exact cluster identity before publishing the arming receipt.
    backend.describe()
    publish_json(receipt, {"cluster_arn": backend.arn, "deadline_epoch": deadline_epoch,
                           "cleanup_seconds": cleanup_seconds, "armed_at": wall()})
    remaining = deadline_epoch - wall()
    deadline = clock() + max(0, remaining)
    while clock() < deadline:
        sleep(min(1, deadline - clock()))
    release_deadline = deadline + cleanup_seconds
    errors = []
    # A cross-region deployment owns only its own role's node group.
    groups = getattr(backend, "settings", {}).get("nodegroups") or ("learner", "rollout")
    for group in groups:
        try:
            backend.wait(group, 0, release_deadline)
        except Exception as exc:
            errors.append(f"{group}: {exc}")
    result = {"cluster_arn": backend.arn, "compute_released": not errors, "errors": errors}
    publish_json(Path(str(receipt) + ".result.json"), result)
    if errors:
        raise StoreError("Deadline guard could not confirm release: " + "; ".join(errors))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--settings", required=True)
    parser.add_argument("--deadline-epoch", type=float, required=True)
    parser.add_argument("--cleanup-seconds", type=int, default=3600)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    settings = load_settings(args.settings)
    if not args.execute:
        print(json.dumps({"mode": "preview", "cluster_arn": settings["cluster_arn"],
                          "deadline_epoch": args.deadline_epoch,
                          "action": "release learner and rollout groups at the deadline"}))
        return 0
    settings["hard_deadline_epoch"] = args.deadline_epoch
    backend = capacity_backend(settings)
    result = guard(backend, args.deadline_epoch, args.cleanup_seconds, args.receipt)
    print(json.dumps(result, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
