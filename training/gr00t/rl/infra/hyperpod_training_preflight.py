"""Read-only hardware and quota checks for the selected HyperPod topology."""
import argparse
import math
import re

import boto3
from botocore.config import Config
from eks_preflight import training_shape
import resource_profiles


def quota_client(session):
    # SageMaker has many quota entries. Pace these read-only calls and bound
    # throttling retries independently of deployment/mutation retry settings.
    return session.client("service-quotas", config=Config(
        connect_timeout=5, read_timeout=15,
        retries={"mode": "adaptive", "total_max_attempts": 8}))


def check(args, ec2, quotas):
    if args.workers < 1:
        raise ValueError("Rollout worker count must be positive")
    if not args.learner.startswith("ml."):
        raise ValueError("HyperPod learner instance type must start with ml.")
    profile = resource_profiles.profile(args.profile, args.learner.removeprefix("ml."))
    if args.profile == "small-node":
        if args.mode != "train" or args.workers != 2 or args.training_plan:
            raise ValueError("small-node requires training, two rollout workers and no training plan")
    if args.run_id and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", args.run_id):
        raise ValueError("train_run_id must be a safe identifier of at most 80 characters")
    if args.max_epochs is not None and args.max_epochs < 1:
        raise ValueError("max_epochs must be positive")
    if args.mode == "eval" and (args.run_id or args.max_epochs is not None):
        raise ValueError("Named, bounded training settings cannot be used in evaluation")
    required = {"ml.g6e.8xlarge": args.workers + (args.mode == "eval")}
    if args.mode == "train":
        training_shape({"mode": "train", "resource_profile": args.profile,
                        "learner_instance_type": args.learner.removeprefix("ml.")}, ec2)
        if not args.training_plan:
            required[args.learner] = required.get(args.learner, 0) + 1
    returned = ec2.describe_instance_types(InstanceTypes=["g6e.8xlarge"])["InstanceTypes"]
    if len(returned) != 1 or returned[0]["InstanceType"] != "g6e.8xlarge":
        raise RuntimeError("EC2 did not return the requested rollout instance type")
    rollout = returned[0]
    if (sum(g["Count"] for g in rollout.get("GpuInfo", {}).get("Gpus", [])) < 1
            or rollout["VCpuInfo"]["DefaultVCpus"] < 24
            or rollout["MemoryInfo"]["SizeInMiB"] < 200 * 1024):
        raise RuntimeError("Rollout instance cannot fit the GPU/CPU/memory requests")
    available = {q["QuotaName"]: q for page in quotas.get_paginator("list_service_quotas").paginate(
        ServiceCode="sagemaker", PaginationConfig={"PageSize": 100}) for q in page["Quotas"]}
    for instance_type, count in required.items():
        name = instance_type + " for cluster usage"
        if name not in available:
            raise RuntimeError("No applicable HyperPod quota returned for " + instance_type)
        detail = quotas.get_service_quota(ServiceCode="sagemaker",
                                          QuotaCode=available[name]["QuotaCode"])["Quota"]
        value = detail["Value"]
        if not math.isfinite(value) or value < count:
            raise RuntimeError(f"{name}: quota {value}, required {count}")
        print(f"Quota verified: {name} = {value}, required {count}", flush=True)
    return required


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--region", required=True)
    parser.add_argument("--mode", choices=("train", "eval"), required=True)
    parser.add_argument("--profile", default="full")
    parser.add_argument("--learner", default="ml.p5.48xlarge")
    parser.add_argument("--workers", required=True, type=int)
    parser.add_argument("--training-plan", default="")
    parser.add_argument("--run-id", default="")
    parser.add_argument("--max-epochs", type=int)
    args = parser.parse_args()
    session = boto3.Session(region_name=args.region)
    check(args, session.client("ec2"), quota_client(session))
    print("Hardware fit and applicable quotas verified; capacity is not established.")


if __name__ == "__main__":
    main()
