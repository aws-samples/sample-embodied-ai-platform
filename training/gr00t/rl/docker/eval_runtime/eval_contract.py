"""Versioned evaluation results shared by the Ray head and local controller."""
import argparse
from datetime import datetime, timezone
import json
import math
import os
import re
import time
from pathlib import Path

PREFIX = "rl-eval-results/"


def request(run_id, stage, n, backend, kind, path, config, image):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", run_id):
        raise ValueError("eval_run_id must contain 1–80 letters, digits, underscores or hyphens")
    if type(stage) is not int or stage not in range(1, 5):
        raise ValueError("eval_success_stage must be 1, 2, 3 or 4")
    if type(n) is not int or n < 1:
        raise ValueError("evaluation trajectory count must be positive")
    if backend not in ("eks", "hyperpod-eks") or kind not in ("checkpoint", "model"):
        raise ValueError("invalid backend or payload kind")
    if not path.startswith("/") or not config or not image:
        raise ValueError("evaluation requires an absolute payload path, config and image")
    return dict(run_id=run_id, stage=stage, n=n, backend=backend,
                payload_kind=kind, payload_path=path, config=config, image=image)


def from_env():
    ckpt = os.getenv("EVAL_CKPT", "")
    return request(os.environ["EVAL_RUN_ID"], int(os.getenv("EVAL_SUCCESS_STAGE", "4")),
                   int(os.getenv("EVAL_TOTAL_ENVS", "64")), os.environ["COMPUTE_BACKEND"],
                   "checkpoint" if ckpt else "model", ckpt or os.environ["MODEL_PATH"],
                   os.environ["CONFIG_NAME"], os.environ["EVAL_IMAGE_URI"])


def key_for(req):
    return f"{PREFIX}{req['run_id']}/stage-{req['stage']}.json"


def result(req, metrics=None, error=None):
    doc = dict(schema_version=1, request=req, status="failed" if error else "succeeded",
               completed_at=datetime.now(timezone.utc).isoformat())
    if error:
        doc["error"] = str(error)[:2000]
    else:
        # RLinf returns NumPy scalar means and an integer trajectory count.
        doc["metrics"] = {k: v.item() if hasattr(v, "item") else v for k, v in metrics.items()}
    validate(doc, req)
    return doc


def validate(doc, req):
    if doc.get("schema_version") != 1 or doc.get("request") != req:
        raise ValueError("result schema/request mismatch; refusing stale or unrelated metrics")
    if doc.get("status") == "failed":
        if not isinstance(doc.get("error"), str) or not doc["error"]:
            raise ValueError("failed result requires an error")
        return doc
    if doc.get("status") != "succeeded":
        raise ValueError("invalid result status")
    metrics = doc.get("metrics", {})
    n, p = metrics.get("num_trajectories"), metrics.get("success_once")
    if isinstance(n, bool) or not isinstance(n, (int, float)) or n != req["n"]:
        raise ValueError(f"incomplete evaluation: observed {n} trajectories, requested {req['n']}")
    if isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p) or not 0 <= p <= 1:
        raise ValueError("success_once must be a finite fraction in [0, 1]")
    if abs(p * n - round(p * n)) > 1e-4:
        raise ValueError("success_once does not represent an integer success count")
    if metrics.get("applied_success_stage") != req["stage"]:
        raise ValueError("result lacks matching simulator stage evidence")
    # Also reject NaN in supplementary metrics; JSON must be portable.
    json.dumps(doc, allow_nan=False)
    return doc


def client(region, for_publish=False):
    import boto3
    from botocore.config import Config
    return boto3.client("s3", region_name=region, config=Config(
        connect_timeout=5, read_timeout=15, retries={"mode": "standard", "total_max_attempts": 8 if for_publish else 2}))


def read(s3, bucket, owner, req):
    key = key_for(req)
    # Keep this list probe: prefix-scoped ListBucket does not authorize HeadObject
    # absence detection. A missing-key HEAD can return 403. AccessDenied is fatal.
    objects = s3.list_objects_v2(Bucket=bucket, Prefix=key, MaxKeys=1, ExpectedBucketOwner=owner)
    if not any(obj["Key"] == key for obj in objects.get("Contents", [])):
        return None
    response = s3.get_object(Bucket=bucket, Key=key, ExpectedBucketOwner=owner)
    with response["Body"] as body:
        payload = body.read(1_048_577)
    if len(payload) > 1_048_576:
        raise ValueError("evaluation result exceeds 1 MiB")
    return validate(json.loads(payload), req)


def publish(s3, bucket, owner, req, doc):
    from botocore.exceptions import ClientError
    validate(doc, req)
    for attempt in range(2):
        try:
            s3.put_object(Bucket=bucket, Key=key_for(req), ExpectedBucketOwner=owner,
                          IfNoneMatch="*", ContentType="application/json",
                          Body=json.dumps(doc, allow_nan=False).encode())
            break
        except ClientError as exc:
            status = exc.response["ResponseMetadata"]["HTTPStatusCode"]
            if status == 409 and attempt == 0:
                time.sleep(1)  # intentional poll or retry interval. nosemgrep: arbitrary-sleep
                continue
            if status != 412:
                raise
            existing = read(s3, bucket, owner, req)
            if existing is None:
                raise RuntimeError("conditional write collided but result is absent") from exc
            return existing
    return doc


def publish_from_env(doc):
    req = from_env()
    validate(doc, req)
    # Retain the first terminal candidate across the driver's exception handler and
    # the shell fallback. A delivery failure must not downgrade computed metrics.
    candidate = Path(os.getenv("EVAL_RESULT_CANDIDATE", "/tmp/gr00t-eval-result.json"))
    try:
        with candidate.open("x") as stream:
            json.dump(doc, stream, allow_nan=False)
        print("EVAL_RESULT_CANDIDATE=" + json.dumps(doc, allow_nan=False), flush=True)
    except FileExistsError:
        doc = validate(json.loads(candidate.read_text()), req)
    return publish(client(os.environ["AWS_REGION"], for_publish=True), os.environ["EVAL_RESULTS_BUCKET"],
                   os.environ["EVAL_BUCKET_OWNER"], req, doc)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--failure", required=True)
    args = parser.parse_args()
    publish_from_env(result(from_env(), error=args.failure))
