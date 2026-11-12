"""Local tool compatibility checks. No AWS requests or infrastructure synthesis."""
import argparse
import importlib.metadata
import json
import os
import re
import subprocess


def version_tuple(value):
    match = re.match(r"^(\d+)\.(\d+)\.(\d+)(?:\s|$|\+)", value.strip())
    if not match:
        raise ValueError(f"Cannot interpret stable version: {value!r}")
    return tuple(map(int, match.groups()))


def check_cdk():
    try:
        from aws_cdk.cloud_assembly_schema import Manifest
    except ImportError as exc:
        raise RuntimeError(f"aws-cdk-lib is not importable by this Python ({exc}). "
                           "Install the infrastructure requirements: pip install -r requirements.txt") from exc
    minimum = Manifest.cli_version()
    if not minimum:
        raise RuntimeError("The CDK library cannot report its compatible CLI. Update the CDK library/CLI together and recheck.")
    library = importlib.metadata.version("aws-cdk-lib")
    remedy = (f"Upgrade the CLI to >= {minimum} (npm install -g aws-cdk@latest), or install an older "
              "aws-cdk-lib release that your CLI supports (pip install 'aws-cdk-lib==<version>'), then rerun.")
    try:
        installed = subprocess.run(["cdk", "--version"], check=True, capture_output=True, text=True, timeout=30).stdout.strip()
    except FileNotFoundError as exc:
        raise RuntimeError(f"CDK CLI 'cdk' was not found on PATH. Install CLI >= {minimum} "
                           "(npm install -g aws-cdk@latest) and rerun.") from exc
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError(f"`cdk --version` failed ({exc}). Reinstall the CDK CLI >= {minimum} "
                           "(npm install -g aws-cdk@latest) and rerun.") from exc
    try:
        too_old = version_tuple(installed) < version_tuple(minimum)
    except ValueError as exc:
        raise RuntimeError(f"Cannot compare the CDK CLI with aws-cdk-lib {library}: {exc}. {remedy}") from exc
    if too_old:
        raise RuntimeError(f"CDK CLI {installed} is too old for aws-cdk-lib {library} "
                           f"(assembly schema {Manifest.version()}); requires CLI >= {minimum}. {remedy}")
    print(f"CDK compatibility: CLI {installed}; required >= {minimum}", flush=True)


def check_hyperpod_api():
    # CLI skeleton generation is local. Dummy credentials also prevent discovery
    # of host credentials/metadata during this capability check.
    env = {**os.environ, "AWS_ACCESS_KEY_ID": "local-preflight", "AWS_SECRET_ACCESS_KEY": "local-preflight",
           "AWS_EC2_METADATA_DISABLED": "true", "AWS_PAGER": ""}
    for key in ("AWS_PROFILE", "AWS_SESSION_TOKEN", "AWS_ROLE_ARN", "AWS_WEB_IDENTITY_TOKEN_FILE"):
        env.pop(key, None)
    # Input skeletons do not validate fabricated responses. Output skeletons can
    # fail their own min-length/tagged-union validation on otherwise current CLIs.
    commands = [
        ["list-cluster-events", "--generate-cli-skeleton", "input"],
        ["describe-cluster-event", "--generate-cli-skeleton", "input"],
        ["create-cluster", "--generate-cli-skeleton", "input"],
    ]
    for args in commands:
        proc = subprocess.run(["aws", "sagemaker", *args, "--region", os.getenv("AWS_REGION", "us-east-2")],
                              env=env, capture_output=True, text=True, timeout=30)
        if proc.returncode:
            raise RuntimeError(f"AWS CLI lacks the required HyperPod API model ({args[0]}). Update AWS CLI v2. {proc.stderr.strip()}")
        result = json.loads(proc.stdout)
        if args[0] == "create-cluster":
            groups = result.get("InstanceGroups", [])
            if "NodeProvisioningMode" not in result or not groups or "ImageId" not in groups[0]:
                raise RuntimeError("AWS CLI lacks HyperPod continuous provisioning/custom-AMI inputs. Update AWS CLI v2.")
    print("AWS CLI supports HyperPod node provisioning and detailed event APIs.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hyperpod", action="store_true")
    args = parser.parse_args()
    check_cdk()
    if args.hyperpod:
        check_hyperpod_api()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        raise SystemExit(f"Preflight failed: {exc}")
