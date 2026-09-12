#!/usr/bin/env python3
"""Preview or submit a direct SageMaker CreateTrainingJob request."""
import argparse
from datetime import datetime, timezone
import json
import re

import boto3
from botocore.validate import validate_parameters
from botocore.exceptions import BotoCoreError, ClientError


def build_payload(args):
    name = args.job_name or f"gr00t-rl-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}"
    return {
        "TrainingJobName": name,
        "RoleArn": args.execution_role_arn,
        "AlgorithmSpecification": {
            "TrainingInputMode": "File", "TrainingImage": args.image_uri,
            "ContainerEntrypoint": ["/workspace/entrypoint.sh"],
        },
        "ResourceConfig": {
            "VolumeSizeInGB": args.volume_size,
            "InstanceGroups": [
                {"InstanceGroupName": "learner", "InstanceType": "ml.g6e.48xlarge", "InstanceCount": 1},
                {"InstanceGroupName": "rollout", "InstanceType": "ml.g6e.8xlarge", "InstanceCount": args.num_rollout_nodes},
            ],
        },
        "VpcConfig": {"SecurityGroupIds": args.security_group_ids.split(","),
                      "Subnets": args.subnet_ids.split(",")},
        "StoppingCondition": {"MaxRuntimeInSeconds": args.max_runtime_seconds},
        "OutputDataConfig": {"S3OutputPath": args.s3_output},
        "Environment": {
            "COMPUTE_BACKEND": "sagemaker", "MODE": "train",
            "NUM_ROLLOUT_WORKERS": str(args.num_rollout_nodes),
            "LEARNER_GPUS": "8", "CONFIG_NAME": args.config_name,
            "ENVS_PER_WORKER": str(args.envs_per_worker),
            "MAX_EPOCHS": str(args.max_epochs), "SAVE_INTERVAL": str(args.save_interval),
            "GR00T_RUNTIME_SECONDS": str(args.max_runtime_seconds),
            "NCCL_IB_DISABLE": "1", "RAY_memory_usage_threshold": "0.99",
            **({"MODEL_PATH": args.model_path} if args.model_path else {}),
        },
        "InputDataConfig": [{
            "ChannelName": "training",
            "DataSource": {"FileSystemDataSource": {
                "FileSystemId": args.fsx_id, "FileSystemType": "FSxLustre",
                "DirectoryPath": args.fsx_directory, "FileSystemAccessMode": "rw",
            }},
        }],
    }


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--region", required=True)
    p.add_argument("--from-stack", help="Read exact storage/network/image outputs from this stack")
    for name in ("image-uri", "execution-role-arn", "fsx-id", "fsx-directory",
                 "s3-output", "subnet-ids", "security-group-ids", "job-name"):
        p.add_argument("--" + name)
    p.add_argument("--num-rollout-nodes", type=int, default=4)
    p.add_argument("--envs-per-worker", type=int, default=8)
    p.add_argument("--max-epochs", type=int, default=2)
    p.add_argument("--save-interval", type=int, default=2)
    p.add_argument("--max-runtime-seconds", type=int, default=7200)
    p.add_argument("--volume-size", type=int, default=200)
    p.add_argument("--config-name", default="isaaclab_ppo_gr00t_assemble_trocar")
    p.add_argument("--model-path", help="Starting model directory inside the mounted FSx filesystem")
    p.add_argument("--execute", action="store_true", help="Submit the displayed job (billable)")
    return p


def resolve_from_stack(args):
    if not args.from_stack:
        return args
    response = boto3.client("cloudformation", region_name=args.region).describe_stacks(StackName=args.from_stack)
    outputs = {o["OutputKey"]: o["OutputValue"] for o in response["Stacks"][0].get("Outputs", [])}
    mapping = {
        "image_uri": "SageMakerTrainingImage", "execution_role_arn": "SageMakerExecutionRoleArn",
        "fsx_id": "FsxFileSystemId", "fsx_directory": "FsxDirectoryPath",
        "s3_output": "SageMakerOutputPath", "subnet_ids": "SageMakerSubnetId",
        "security_group_ids": "SageMakerSecurityGroupId",
    }
    for field, output in mapping.items():
        if not getattr(args, field):
            setattr(args, field, outputs.get(output))
    return args


def validate_args(args):
    missing = [field for field in ("image_uri", "execution_role_arn", "fsx_id", "fsx_directory",
                                   "s3_output", "subnet_ids", "security_group_ids") if not getattr(args, field)]
    if missing:
        raise ValueError("Missing " + ", ".join("--" + f.replace("_", "-") for f in missing))
    if not re.search(r"@sha256:[a-f0-9]{64}$", args.image_uri):
        raise ValueError("--image-uri must pin the verified ECR sha256 digest")
    for field in ("num_rollout_nodes", "envs_per_worker", "max_epochs", "save_interval", "max_runtime_seconds", "volume_size"):
        if getattr(args, field) < 1:
            raise ValueError(f"{field} must be positive")
    if args.max_epochs < args.save_interval:
        raise ValueError("max_epochs must reach save_interval to produce a checkpoint")
    if args.job_name and not re.fullmatch(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?", args.job_name):
        raise ValueError("--job-name must be 1..63 alphanumeric/hyphen characters and start/end with alphanumeric")
    if not args.fsx_directory.startswith("/") or not args.s3_output.startswith("s3://"):
        raise ValueError("Use an absolute FSx directory and s3:// output URI")
    if args.model_path and not args.model_path.startswith("/mnt/fsx/"):
        raise ValueError("--model-path must be a directory under /mnt/fsx/")


def main():
    p = parser()
    try:
        args = resolve_from_stack(p.parse_args())
        validate_args(args)
        payload = build_payload(args)
        client = boto3.client("sagemaker", region_name=args.region)
        validate_parameters(payload, client.meta.service_model.operation_model("CreateTrainingJob").input_shape)
    except (ValueError, BotoCoreError, ClientError) as exc:
        p.error(str(exc))
    print(json.dumps(payload, indent=2))
    if not args.execute:
        print("Preview only. Add --execute to submit this SageMaker job.")
        return
    # Reusing an explicit job name cannot create a second training job.
    response = client.create_training_job(**payload)
    print(response["TrainingJobArn"])
    name = payload["TrainingJobName"]
    print(f"aws sagemaker describe-training-job --region {args.region} --training-job-name {name}")
    print(f"aws sagemaker stop-training-job --region {args.region} --training-job-name {name}")


if __name__ == "__main__":
    main()
