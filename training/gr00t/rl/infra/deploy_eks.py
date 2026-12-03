#!/usr/bin/env python3
"""Deploy a pinned EKS foundation; dry-run and zero desired nodes by default."""
import argparse
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
from types import SimpleNamespace

import boto3
from botocore.config import Config
import eks_preflight
import eks_reconcile
import resource_profiles
import runbook_preflight
import platform_config as config

INFRA = Path(__file__).resolve().parent


ENV_CONTEXT = {
    "RESOURCE_PROFILE": "resource_profile", "TRAIN_RUN_ID": "train_run_id",
    "VPC_ID": "vpc_id", "S3_DATA_BUCKET": "s3_data_bucket", "IMAGE_URI": "image_uri",
    "FSX_SUBNET_ID": "fsx_subnet_id", "EKS_FSX_CAPACITY_GIB": "fsx_capacity_gib",
    "EKS_NODE_AMI_RELEASE": "node_ami_release", "KUBERNETES_VERSION": "kubernetes_version",
    "EKS_STACK_NAME": "eks_stack_name", "EKS_CLUSTER_NAME": "eks_cluster_name",
    "MODE": "mode", "NUM_ROLLOUT_WORKERS": "num_rollout_workers",
    "LEARNER_INSTANCE_TYPE": "learner_instance_type", "EKS_ROLLOUT_INSTANCE_TYPE": "rollout_instance_type",
    "EKS_ROLLOUT_SUBNET_IDS": "rollout_subnet_ids", "EKS_EVAL_LEARNER_SUBNET_IDS": "eval_learner_subnet_ids",
    "MODEL_PATH": "model_path", "EVAL_CKPT": "eval_ckpt", "EVAL_TOTAL_ENVS": "eval_total_envs",
    "EVAL_ACTOR_GBS": "eval_actor_gbs", "ENVS_PER_WORKER": "envs_per_worker",
    "MAX_EPOCHS": "max_epochs", "VAL_CHECK_INTERVAL": "val_check_interval",
    "CAPACITY_RESERVATION_ID": "capacity_reservation_id",
    "LEARNER_LIFECYCLE": "learner_lifecycle",
    "LEARNER_CAPACITY_MODE": "learner_capacity_mode",
    "CONTROL_NODE_AMI_RELEASE": "control_node_ami_release",
}


def settings(argv=None, environment=None):
    env = dict(os.environ if environment is None else environment)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--provision-nodes", action="store_true", help="Request the configured GPU fleet; otherwise create idle node groups")
    parser.add_argument("--release-nodes", action="store_true", help="Scale every node group of an existing always-on foundation to zero; EKS and FSx are kept")
    parser.add_argument("--release-timeout", type=int, default=1800, metavar="SECONDS", help="Bound on waiting for released instances to terminate")
    parser.add_argument("--upgrade", action="store_true", help="Explicitly permit one Kubernetes minor hop on an idle owned stack")
    parser.add_argument("--stack-name")
    parser.add_argument("--context", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--force", action="store_true", help="Forward CDK's force-deploy option after preflight")
    args = parser.parse_args(argv)
    context = {key: env[variable] for variable, key in ENV_CONTEXT.items() if env.get(variable)}
    allowed = set(ENV_CONTEXT.values()) | {"kuberay_version", "enable_cloudwatch_logs", "save_video",
                                         "task_description", "eval_inject_noise", "noise_level"}
    seen = set()
    for item in args.context:
        key, separator, value = item.partition("=")
        if not separator or key not in allowed or key in seen:
            raise ValueError(f"Unsupported or repeated EKS context: {item}")
        context[key] = value; seen.add(key)
    if args.stack_name:
        if "eks_stack_name" in context and context["eks_stack_name"] != args.stack_name:
            raise ValueError("--stack-name and eks_stack_name disagree")
        context["eks_stack_name"] = args.stack_name
    if not env.get("CDK_DEFAULT_ACCOUNT"):
        raise ValueError("CDK_DEFAULT_ACCOUNT is required")
    if args.release_nodes:
        # Releasing compute identifies the deployment by name only; no deployment inputs are needed.
        if args.provision_nodes or args.upgrade or args.force:
            raise ValueError("--release-nodes cannot be combined with --provision-nodes, --upgrade or --force")
        if args.release_timeout < 1:
            raise ValueError("--release-timeout must be positive")
        stack, cluster = config.deployment_names(context.get("eks_stack_name", "GR00TRLEKSStack"), context.get("eks_cluster_name", "gr00t-rl-eks"))
        region = config.region(env)
        env.update(AWS_REGION=region, AWS_DEFAULT_REGION=region, CDK_DEFAULT_REGION=region)
        return SimpleNamespace(execute=args.execute, release_nodes=True, release_timeout=args.release_timeout, env=env,
                               region=region, account=env["CDK_DEFAULT_ACCOUNT"], cluster=cluster, stack=stack)
    for key in ("vpc_id", "s3_data_bucket", "image_uri", "fsx_subnet_id", "node_ami_release"):
        if not context.get(key):
            raise ValueError(f"{key} is required (environment or --context)")
    region = config.region(env)
    minor = config.kubernetes_version(context.get("kubernetes_version"))
    release = config.node_ami_release(context["node_ami_release"], minor)
    stack, cluster = config.deployment_names(context.get("eks_stack_name", "GR00TRLEKSStack"), context.get("eks_cluster_name", "gr00t-rl-eks"))
    mode = context.get("mode", "train")
    if mode not in ("train", "eval"):
        raise ValueError("mode must be train or eval")
    if mode == "eval" and context.get("capacity_reservation_id"):
        raise ValueError("Unset capacity_reservation_id before eval deployment")
    lifecycle = context.get("learner_lifecycle", "always-on")
    if lifecycle not in ("always-on", "on-demand"):
        raise ValueError("learner_lifecycle must be always-on or on-demand")
    capacity_mode = context.get("learner_capacity_mode")
    if capacity_mode not in (None, "on-demand", "capacity-block", "spot"):
        raise ValueError("learner_capacity_mode must be on-demand, capacity-block or spot")
    reservation = context.get("capacity_reservation_id")
    capacity_mode = capacity_mode or ("capacity-block" if reservation else "on-demand")
    if capacity_mode == "spot" and (mode != "train" or lifecycle != "always-on" or reservation):
        raise ValueError("learner_capacity_mode=spot applies to always-on training without a capacity reservation; "
                         "unset it for evaluation")
    if capacity_mode == "on-demand" and reservation:
        raise ValueError("learner_capacity_mode=on-demand conflicts with capacity_reservation_id")
    if capacity_mode == "capacity-block" and mode == "train" and not reservation:
        raise ValueError("learner_capacity_mode=capacity-block requires capacity_reservation_id for a learner group")
    if lifecycle == "on-demand":
        if mode != "train":
            raise ValueError("EKS on-demand learner requires train mode")
        config.node_ami_release(context.get("control_node_ami_release"), minor)
        if args.provision_nodes:
            raise ValueError("The on-demand controller owns GPU allocation; omit --provision-nodes")
    operator = config.kuberay_version(context.get("kuberay_version") or config.operator_version(env))
    context.update(compute_backend="eks", eks_stack_name=stack, eks_cluster_name=cluster,
                   kubernetes_version=minor, node_ami_release=release, kuberay_version=operator,
                   mode=mode, learner_capacity_mode=capacity_mode,
                   provision_nodes=str(args.provision_nodes).lower())
    profile = resource_profiles.profile(context.get("resource_profile", "full"), context.get("learner_instance_type"))
    context.setdefault("num_rollout_workers", str(profile.rollout_workers)); context.setdefault("fsx_capacity_gib", "1200")
    if int(context["num_rollout_workers"]) < 1:
        raise ValueError("num_rollout_workers must be positive")
    for variable,key in ENV_CONTEXT.items():
        if key in context: env[variable] = str(context[key])
    env.update(AWS_REGION=region, AWS_DEFAULT_REGION=region, CDK_DEFAULT_REGION=region)
    options = vars(args).copy()
    options.pop("context")
    return SimpleNamespace(**options, env=env, region=region, account=env["CDK_DEFAULT_ACCOUNT"],
                           cluster=cluster, stack=stack, bucket=context["s3_data_bucket"],
                           image=context["image_uri"], kubernetes_version=minor, node_ami_release=release, context=context)


def clients(a, services):
    sdk_config = Config(connect_timeout=5, read_timeout=20, retries={"total_max_attempts": 2})
    aws = {service: boto3.client(service, region_name=a.region, config=sdk_config) for service in services}
    if aws["sts"].get_caller_identity()["Account"] != a.account:
        raise RuntimeError("AWS identity differs from CDK_DEFAULT_ACCOUNT")
    return aws


def release_nodes(a):
    print(f"{'EXECUTE' if a.execute else 'DRY-RUN'}: release the nodes of cluster {a.cluster} (stack {a.stack})")
    print(f"Sets every node group to desired size zero and waits up to {a.release_timeout}s for its instances to terminate. "
          "Running training or evaluation stops; EKS, FSx and stored results are kept. No stack deployment is performed.")
    if not a.execute:
        return
    eks_reconcile.release(a, clients(a, ("sts", "eks", "autoscaling", "cloudformation")))
    print("To start another run: deploy-eks.sh --execute --provision-nodes with a new TRAIN_RUN_ID.")


def main(argv=None):
    a = settings(argv)
    if a.release_nodes:
        return release_nodes(a)
    # A CLI older than the library's assembly schema fails only after synthesis.
    runbook_preflight.check_cdk()
    command = ["cdk", "deploy", a.stack, "--require-approval", "never"]
    for key, value in a.context.items():
        command += ["--context", f"{key}={value}"]
    if a.force:
        command.append("--force")
    print(f"{'EXECUTE' if a.execute else 'DRY-RUN'}: {a.stack}, EKS {a.kubernetes_version}, cluster {a.cluster}")
    if a.context.get("learner_lifecycle") == "on-demand":
        print("CPU control head requested; GPU groups start at zero. The controller owns GPU allocation.")
    else:
        print("GPU nodes requested." if a.provision_nodes else "Foundation only: node groups have desired size zero. EKS and FSx still incur charges.")
    print(shlex.join(command))
    if not a.execute:
        return
    aws = clients(a, ("sts", "eks", "ec2", "fsx", "autoscaling", "cloudformation", "ecr"))
    shape = eks_preflight.training_shape(a.context, aws["ec2"])
    if shape:
        print(f"EC2 training shape verified: {shape['InstanceType']} (capacity not established)")
    from eval_checkpoint import pin_image
    a.image = pin_image(a, aws["ecr"])
    a.context["image_uri"] = a.image
    command = ["cdk", "deploy", a.stack, "--require-approval", "never"]
    for key, value in a.context.items():
        command += ["--context", f"{key}={value}"]
    if a.force:
        command.append("--force")
    print(f"Pinned image: {a.image}")
    image = eks_preflight.image_and_addons(a, aws)
    print(f"Regional AMI available: {image['ImageId']} ({image['Name']}); driver still requires a runtime check")
    outputs = eks_preflight.existing(a, aws, allow_upgrade=a.upgrade)
    with tempfile.TemporaryDirectory(prefix="eks-deploy-") as directory:
        if outputs:
            kubeconfig = Path(directory) / "kubeconfig"
            subprocess.run(eks_preflight.configure_kubectl(a, outputs, kubeconfig), env=a.env, check=True, timeout=45)  # argument list, no shell. nosemgrep: dangerous-subprocess-use-audit
            eks_preflight.crd_ownership(kubeconfig, a.env)
        elif a.upgrade:
            raise RuntimeError("--upgrade requires an existing owned stack")
        subprocess.run(command, cwd=INFRA, env=a.env, check=True)  # argument list, no shell. nosemgrep: dangerous-subprocess-use-audit
        if a.provision_nodes:
            # An unchanged template size is not re-applied by the stack update, and
            # pods created from an earlier RayCluster spec are never replaced.
            try:
                eks_reconcile.after_provision(a, aws, Path(directory) / "kubeconfig")
            except Exception as exc:
                raise RuntimeError(f"The stack deployment succeeded, but the requested nodes or RayCluster pods need attention: {exc}") from exc
            if a.context["mode"] == "train" and a.context.get("train_run_id"):
                print(f"TRAIN_RUN_ID={a.context['train_run_id']} starts only as a new run. If that run already finished, the head logs "
                      "'Training already completed'; if it was interrupted or failed, 'TRAINING_RECOVERY_REQUIRED <log dir>'. "
                      "Use a new TRAIN_RUN_ID for another run.")


if __name__ == "__main__":
    try:
        main()
    except (Exception, KeyboardInterrupt) as exc:
        raise SystemExit(f"ERROR: {exc}")
