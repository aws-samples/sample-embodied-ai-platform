#!/usr/bin/env python3
"""CDK app for GR00T RL post-training infrastructure.

Selects one backend from the `compute_backend` context key: `eks` (EKS with
KubeRay, the default), `hyperpod-eks` (SageMaker HyperPod on EKS) or `network`
(an optional VPC for accounts without one). Both compute backends share
GR00TRLArtifactsStack, which owns the image repository and build pipeline.
`sagemaker` and `batch-mnp` are retired selectors that fail with a message.

Build and stage artifacts before any image exists:
  cdk deploy GR00TRLArtifactsStack --context compute_backend=eks \\
    --context artifacts_only=true \\
    --context s3_data_bucket=<your-s3-bucket>

Deploy EKS training:
  cdk deploy --context compute_backend=eks \\
    --context kubernetes_version=1.35 \\
    --context node_ami_release=<verified-1.35-node-release> \\
    --context fsx_subnet_id=<private-subnet-id> \\
    --context vpc_id=<your-vpc-id> \\
    --context s3_data_bucket=<your-s3-bucket> \\
    --context image_uri=<your-account>.dkr.ecr.<region>.amazonaws.com/<your-repo>@sha256:<digest>

Evaluate a saved checkpoint: add
    --context mode=eval \\
    --context eval_ckpt=/mnt/fsx/rl-training/results/<run>/checkpoints/global_step_N/actor/model_state_dict/full_weights.pt

Every context key, with its default, is listed in README.md in this directory. The runbooks
under ../runbooks describe the supported deployment procedures.
"""
import os
import re
import sys
import aws_cdk as cdk
from eks_kuberay_stack import EKSKubeRayStack
from artifacts_stack import GR00TRLArtifactsStack
from network_stack import GR00TRLNetworkStack
from hyperpod_eks_stack import HyperPodEKSStack
import platform_config
import resource_profiles

app = cdk.App()

# `cdk bootstrap` synthesizes this app with no deployment context. Selecting a
# stack then would require inputs that bootstrap never supplies, so emit an empty
# assembly instead. Every input of this app is a lower_snake_case context key;
# CDK feature flags, cached lookups and CLI settings contain ':', '/' or '-'.
# Supplying any app input opts into the normal routing and its validation below.
if not any(re.fullmatch(r"[a-z][a-z0-9_]*", key) for key in app.node.get_all_context()):
    print(
        "[app] No stack selected: no deployment context was supplied, so this "
        "synthesis contains only an empty placeholder stack (sufficient for "
        "`cdk bootstrap`; the CDK CLI rejects an app with no stacks). To deploy, "
        "pass --context compute_backend=<eks|hyperpod-eks|network> with "
        "that backend's inputs, e.g. `cdk deploy GR00TRLArtifactsStack --context "
        "compute_backend=eks --context artifacts_only=true --context "
        "s3_data_bucket=<bucket>`.",
        file=sys.stderr,
    )
    cdk.Stack(app, "GR00TRLNoStackSelected")
    app.synth()
    raise SystemExit(0)

if os.environ.get("DEPLOYMENT_OWNER"):
    cdk.Tags.of(app).add("DeploymentOwner", os.environ["DEPLOYMENT_OWNER"])

# The region comes from the environment and has no default: a built-in default
# would deploy to the wrong region whenever only some of the region variables are
# set. One of the three variables must be exported.
#
# Variables that disagree are rejected for the same reason. Resolving them by
# precedence could deploy to a region that does not hold the bucket, VPC or FSx.
_region_sources = {
    "CDK_DEFAULT_REGION": os.environ.get("CDK_DEFAULT_REGION"),
    "AWS_REGION": os.environ.get("AWS_REGION"),
    "AWS_DEFAULT_REGION": os.environ.get("AWS_DEFAULT_REGION"),
}
_distinct_regions = {v for v in _region_sources.values() if v}
if len(_distinct_regions) > 1:
    _detail = ", ".join(
        f"{k}={v!r}" for k, v in _region_sources.items() if v
    )
    raise SystemExit(
        "Conflicting AWS region env vars — refusing to guess. "
        f"Set them all to the SAME region (or unset the extras). Saw: {_detail}. "
        "Keep S3 + ECR + VPC + FSx all in that ONE region (the FSx DRA requires same-region S3)."
    )
_region = (
    os.environ.get("CDK_DEFAULT_REGION")
    or os.environ.get("AWS_REGION")
    or os.environ.get("AWS_DEFAULT_REGION")
)
if not _region:
    raise SystemExit(
        "No AWS region set. Export CDK_DEFAULT_REGION (or AWS_REGION / AWS_DEFAULT_REGION) "
        "to your target region before deploying, e.g. `export CDK_DEFAULT_REGION=us-east-2`. "
        "Keep S3 + ECR + VPC + FSx all in that ONE region (the FSx DRA requires same-region S3)."
    )

env = cdk.Environment(
    account=os.environ.get("CDK_DEFAULT_ACCOUNT"),
    region=_region,
)

_raw_backend = app.node.try_get_context("compute_backend")
compute_backend = _raw_backend or "eks"
learner_capacity_mode = app.node.try_get_context("learner_capacity_mode")
if learner_capacity_mode is not None and (
        compute_backend != "eks" or learner_capacity_mode not in ("on-demand", "capacity-block", "spot")):
    raise SystemExit("learner_capacity_mode requires compute_backend=eks and on-demand, capacity-block or spot")
cross_region_role = app.node.try_get_context("cross_region_role")
if cross_region_role is not None and (
        compute_backend != "eks" or cross_region_role not in ("rollout", "learner")):
    raise SystemExit("cross_region_role requires compute_backend=eks and rollout or learner")
if cross_region_role is None and any(app.node.try_get_context(key) is not None for key in (
        "cross_region_peer_bucket", "cross_region_peer_prefix")):
    raise SystemExit("Cross-region peer permissions require cross_region_role")
if compute_backend == "batch-mnp":
    raise SystemExit("AWS Batch has been removed. Choose eks or hyperpod-eks.")
if compute_backend == "sagemaker":
    raise SystemExit(
        "Direct SageMaker Training jobs have been removed. Choose eks or hyperpod-eks "
        "(SageMaker HyperPod on EKS)."
    )

# ===================================================================================
# Network selector: resolved before any artifacts or backend routing.
# ===================================================================================
# Optional network bootstrap: a separate, persistent stack that creates an EKS-ready
# VPC (two or more AZs, private and public subnets, NAT egress, EKS subnet tags) and
# outputs its VPC and subnet IDs. Deploy it once in an account with no VPC, then pass
# --context vpc_id=<VpcId> to the compute deploy. It needs no image_uri, vpc_id or
# s3_data_bucket. Selected by compute_backend=network or create_network=true.
#
# The selector is exclusive: when it is on, only GR00TRLNetworkStack is synthesized
# and the artifacts and compute stacks are never instantiated alongside it.
_create_network = str(
    app.node.try_get_context("create_network") or ""
).lower() in ("1", "true", "yes")

if _create_network or compute_backend == "network":
    if learner_capacity_mode is not None:
        raise SystemExit("learner_capacity_mode applies to EKS compute, not network bootstrap")
    # create_network with an explicit non-network backend is ambiguous and rejected.
    # An omitted compute_backend is not explicit, so the network selector applies.
    if _create_network and _raw_backend and _raw_backend != "network":
        raise SystemExit(
            "Conflicting selectors: create_network=true is mutually exclusive with "
            f"compute_backend={_raw_backend!r}. The network bootstrap is a standalone, "
            "persistent VPC stack — deploy it ALONE (use compute_backend=network, or drop "
            "the compute_backend flag), then run the backend deploy separately with "
            "--context vpc_id=<VpcId>. Pick ONE."
        )
    _network_azs = app.node.try_get_context("network_azs")
    _azs = (
        [a.strip() for a in _network_azs.split(",") if a.strip()]
        if _network_azs
        else None
    )
    GR00TRLNetworkStack(
        app,
        "GR00TRLNetworkStack",
        vpc_cidr=app.node.try_get_context("vpc_cidr") or "10.73.0.0/16",
        max_azs=int(app.node.try_get_context("network_max_azs") or 2),
        availability_zones=_azs,
        nat_gateways=int(app.node.try_get_context("network_nat_gateways") or 1),
        env=env,
    )
    app.synth()
    raise SystemExit(0)

# Shared artifacts stack: the persistent ECR repository and the GR00T-RL-Pipeline
# CodeBuild project. Both backends consume the same unified image and staged bucket,
# so both instantiate it. It is a separate stack so that these resources outlive any
# single compute deploy. Deploy it first, run infra/prepare-artifacts.sh, then deploy
# the compute stack with the resolved image_uri.
if compute_backend in ("eks", "hyperpod-eks"):
    if not app.node.try_get_context("s3_data_bucket"):
        raise SystemExit(
            f"compute_backend={compute_backend} requires --context "
            "s3_data_bucket=<bucket>: the S3 bucket for staged training data, in the "
            "deployment region. GR00TRLArtifactsStack and the compute stack both use "
            "it, e.g. `cdk deploy GR00TRLArtifactsStack --context "
            f"compute_backend={compute_backend} --context artifacts_only=true "
            "--context s3_data_bucket=<bucket>`."
        )
    GR00TRLArtifactsStack(
        app,
        "GR00TRLArtifactsStack",
        s3_data_bucket=app.node.try_get_context("s3_data_bucket"),
        image_tag=app.node.try_get_context("image_tag") or "latest",
        ecr_repository_name=app.node.try_get_context("ecr_repository_name") or "gr00t-rl-unified",
        env=env,
    )

_artifacts_only = str(
    app.node.try_get_context("artifacts_only") or ""
).lower() in ("1", "true", "yes")

if compute_backend in ("eks", "hyperpod-eks") and (
    _artifacts_only or not app.node.try_get_context("image_uri")
):
    # The compute stacks consume a pre-built image: they require an explicit
    # image_uri (preferably a digest) and never fall back to ':latest'. A missing
    # image_uri is an error and not a silent skip, which `cdk deploy --all` could
    # mistake for a complete deployment. Deploying only the artifacts stack, before
    # any image exists, requires artifacts_only=true. That flag also skips compute
    # when an image_uri is present in context.
    if _artifacts_only:
        print(
            "[app] artifacts_only=true — synthesizing GR00TRLArtifactsStack only "
            f"(compute_backend={compute_backend}; compute is skipped).",
            file=sys.stderr,
        )
    else:
        raise SystemExit(
            f"compute_backend={compute_backend} requires ONE of:\n"
            "  --context image_uri=<acct>.dkr.ecr.<region>.amazonaws.com/"
            "gr00t-rl-unified@sha256:<digest>   (deploy the compute backend), OR\n"
            "  --context artifacts_only=true   (phase-1: deploy GR00TRLArtifactsStack "
            "only, before the image exists).\n"
            "Refusing to synth ambiguously (no ':latest' fallback). Run "
            "infra/prepare-artifacts.sh to build and verify the image, then follow "
            "the backend's deployment runbook with the resolved digest."
        )
elif compute_backend == "eks":
    resource_profile = app.node.try_get_context("resource_profile") or "full"
    profile = resource_profiles.profile(resource_profile)
    stack = EKSKubeRayStack(
        app,
        app.node.try_get_context("eks_stack_name") or "GR00TRLEKSStack",
        resource_profile=resource_profile,
        train_run_id=app.node.try_get_context("train_run_id"),
        learner_lifecycle=app.node.try_get_context("learner_lifecycle") or "always-on",
        learner_capacity_mode=learner_capacity_mode,
        control_node_ami_release=app.node.try_get_context("control_node_ami_release"),
        cross_region_role=cross_region_role,
        cross_region_peer_bucket=app.node.try_get_context("cross_region_peer_bucket"),
        cross_region_peer_prefix=app.node.try_get_context("cross_region_peer_prefix"),
        cluster_name=app.node.try_get_context("eks_cluster_name") or "gr00t-rl-eks",
        kubernetes_version=app.node.try_get_context("kubernetes_version") or platform_config.DEFAULT_KUBERNETES_VERSION,
        node_ami_release=app.node.try_get_context("node_ami_release"),
        provision_nodes=str(app.node.try_get_context("provision_nodes")).lower() not in ("false", "0", "no"),
        vpc_id=app.node.try_get_context("vpc_id"),
        s3_data_bucket=app.node.try_get_context("s3_data_bucket"),
        image_uri=app.node.try_get_context("image_uri"),
        num_rollout_workers=int(
            app.node.try_get_context("num_rollout_workers") or profile.rollout_workers
        ),
        fsx_capacity_gib=int(
            app.node.try_get_context("fsx_capacity_gib") or 1200
        ),
        learner_instance_type=(
            app.node.try_get_context("learner_instance_type") or profile.learner_instance_type
        ),
        rollout_instance_type=(
            app.node.try_get_context("rollout_instance_type") or "g6e.8xlarge"
        ),
        capacity_reservation_id=app.node.try_get_context("capacity_reservation_id"),
        mode=app.node.try_get_context("mode") or "train",
        eval_ckpt=app.node.try_get_context("eval_ckpt"),
        model_path=app.node.try_get_context("model_path"),
        # None leaves in-training evaluation off.
        val_check_interval=app.node.try_get_context("val_check_interval"),
        # None uses the entrypoint default of 32 environments per rollout worker.
        # Lower it to reduce GPU memory use on the rollout nodes.
        envs_per_worker=app.node.try_get_context("envs_per_worker"),
        # None uses the entrypoint default of 1000 global steps.
        max_epochs=app.node.try_get_context("max_epochs"),
        eval_total_envs=app.node.try_get_context("eval_total_envs"),
        eval_actor_gbs=app.node.try_get_context("eval_actor_gbs"),
        eval_success_stage=app.node.try_get_context("eval_success_stage"),
        eval_run_id=app.node.try_get_context("eval_run_id"),
        eval_start_gate_timeout=app.node.try_get_context("eval_start_gate_timeout"),
        task_description=app.node.try_get_context("task_description"),
        eval_inject_noise=app.node.try_get_context("eval_inject_noise"),
        noise_level=app.node.try_get_context("noise_level"),
        # None leaves eval videos off; save_video=true writes MP4 rollouts to
        # ${LOG_DIR}/video/eval/.
        save_video=app.node.try_get_context("save_video"),
        kuberay_version=app.node.try_get_context("kuberay_version"),
        rollout_subnet_ids=app.node.try_get_context("rollout_subnet_ids"),
        eval_learner_subnet_ids=app.node.try_get_context("eval_learner_subnet_ids"),
        fsx_subnet_id=app.node.try_get_context("fsx_subnet_id"),
        # Container Insights pod logs to CloudWatch are on by default; any of
        # false/0/no disables them.
        enable_cloudwatch_logs=(
            str(app.node.try_get_context("enable_cloudwatch_logs")).lower()
            not in ("false", "0", "no")
        ),
        env=env,
    )
elif compute_backend == "hyperpod-eks":
    stack = HyperPodEKSStack(
        app,
        "GR00TRLHyperPodEKSStack",
        vpc_id=app.node.try_get_context("vpc_id"),
        s3_data_bucket=app.node.try_get_context("s3_data_bucket"),
        image_uri=app.node.try_get_context("image_uri"),
        resource_profile=app.node.try_get_context("resource_profile") or "full",
        train_run_id=app.node.try_get_context("train_run_id"),
        learner_lifecycle=app.node.try_get_context("learner_lifecycle") or "always-on",
        control_node_ami_release=app.node.try_get_context("control_node_ami_release"),
        max_epochs=app.node.try_get_context("max_epochs"),
        num_rollout_workers=(int(app.node.try_get_context("num_rollout_workers"))
                             if app.node.try_get_context("num_rollout_workers") is not None else None),
        fsx_capacity_gib=int(
            app.node.try_get_context("fsx_capacity_gib") or 1200
        ),
        # Pins FSx and both instance groups to one subnet. A Flexible Training Plan
        # reserves capacity in a single AZ, and an instance group in another AZ never
        # fills and reports no error, so use the plan's AZ.
        fsx_subnet_id=app.node.try_get_context("fsx_subnet_id"),
        # EKS control-plane minor. It also selects the kubectl Lambda layer, which
        # must stay within one minor of the control plane or manifest updates and
        # stack deletion fail. Change it together with the cluster upgrade.
        kubernetes_version=app.node.try_get_context("kubernetes_version"),
        kuberay_version=app.node.try_get_context("kuberay_version"),
        learner_instance_type=app.node.try_get_context("learner_instance_type"),
        rollout_instance_type=(
            app.node.try_get_context("rollout_instance_type") or "ml.g6e.8xlarge"
        ),
        # Flexible Training Plan for the learner, created separately with
        # `aws sagemaker create-training-plan`. None uses on-demand capacity, which
        # needs the learner instance type's cluster-usage quota. Rollout is always
        # on-demand.
        training_plan_arn=app.node.try_get_context("training_plan_arn"),
        # Two-phase deploy: SageMaker requires the HyperPod dependencies Helm chart
        # in the EKS cluster before the HyperPod cluster is created. Phase 1 (false)
        # builds EKS, FSx, KubeRay and the RayCluster; the deploy script installs the
        # chart; phase 2 (true, the default) adds the cluster.
        # Warning: false against an existing stack removes the HyperPod cluster from
        # the template, and CloudFormation then deletes the live cluster.
        create_hyperpod_cluster=(
            (app.node.try_get_context("create_hyperpod_cluster") or "true").lower()
            != "false"
        ),
        # Require an explicit AMI verified with this Kubernetes minor and Isaac Sim
        # image. The stack rejects an omitted pin instead of selecting a moving DLAMI.
        hyperpod_ami_id=app.node.try_get_context("hyperpod_ami_id"),
        mode=app.node.try_get_context("mode") or "train",
        eval_ckpt=app.node.try_get_context("eval_ckpt"),
        model_path=app.node.try_get_context("model_path"),
        eval_total_envs=app.node.try_get_context("eval_total_envs"),
        eval_actor_gbs=app.node.try_get_context("eval_actor_gbs"),
        eval_success_stage=app.node.try_get_context("eval_success_stage"),
        eval_run_id=app.node.try_get_context("eval_run_id"),
        eval_start_gate_timeout=app.node.try_get_context("eval_start_gate_timeout"),
        task_description=app.node.try_get_context("task_description"),
        eval_inject_noise=app.node.try_get_context("eval_inject_noise"),
        noise_level=app.node.try_get_context("noise_level"),
        # None leaves in-training evaluation off.
        val_check_interval=app.node.try_get_context("val_check_interval"),
        # None uses the entrypoint default of 32 environments per rollout worker.
        # Lower it (for example 8) to reduce GPU memory use on the rollout nodes.
        envs_per_worker=app.node.try_get_context("envs_per_worker"),
        # None keeps the rollout instance group on the FSx subnet. Comma-separated
        # subnet IDs place only the rollout fleet in another AZ; the learner and FSx
        # stay put and rollout nodes mount FSx across AZs.
        rollout_subnet_ids=app.node.try_get_context("rollout_subnet_ids"),
        # Container Insights pod logs to CloudWatch are on by default; any of
        # false/0/no disables them.
        enable_cloudwatch_logs=(
            str(app.node.try_get_context("enable_cloudwatch_logs")).lower()
            not in ("false", "0", "no")
        ),
        env=env,
    )
else:
    raise ValueError(
        f"Unknown compute_backend: {compute_backend}. "
        "Supported: 'eks', 'hyperpod-eks', 'network'"
    )

app.synth()
