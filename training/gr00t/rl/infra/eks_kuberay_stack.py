"""EKS + KubeRay CDK stack for GR00T RL heterogeneous training.

Deploys an EKS cluster with:
  - Learner node group: 1x g6e.48xlarge (8x L40S, 768 GB RAM) for FSDP training
  - Rollout node group: Nx g6e.8xlarge (1x L40S each) for Isaac Sim rollout workers
  - Version-matched KubeRay operator and CRDs managing RayCluster lifecycle
  - NVIDIA device plugin (Helm chart) exposing nvidia.com/gpu resources
  - FSx for Lustre (PERSISTENT_2) backed by S3 via Data Repository Association
  - RayCluster CR with heterogeneous head (8 GPU) + workers (1 GPU each)

This stack is a pure CONSUMER of the unified image + staged data bucket. The
image is built and the bucket is staged by the standalone GR00TRLArtifactsStack
(infra/artifacts_stack.py) — deploy that first, then drive it with
infra/prepare-artifacts.sh, then deploy this stack with the resolved image_uri.

Deploy an idle foundation with infra/deploy-eks.sh. Supply explicit Kubernetes,
node AMI release, placement and image pins; add --execute after the preview.
"""

import pathlib

from aws_cdk import (
    Stack,
    CfnOutput,
    CfnJson,
    RemovalPolicy,
    aws_eks as eks,
    aws_ec2 as ec2,
    aws_fsx as fsx,
    aws_s3 as s3,
    aws_iam as iam,
    aws_logs as logs,
)
from constructs import Construct
from eval_runtime import EvalRuntime
from on_demand_runtime import OnDemandRuntime
import eks_platform
import platform_config
import resource_profiles


class EKSKubeRayStack(Stack):
    """EKS cluster with KubeRay for heterogeneous GPU training.

    Architecture:
      - Head pod (g6e.48xlarge): Ray head + FSDP learner actors on 8 GPUs
      - Worker pods (g6e.8xlarge x N): Ray workers + Isaac Sim rollout on 1 GPU each
      - KubeRay operator manages Ray cluster formation (no manual ray start)
      - FSx for Lustre shared storage for code, models, checkpoints, TensorBoard logs
    """

    def __init__(
        self,
        scope: Construct,
        construct_id: str,
        vpc_id: str,
        s3_data_bucket: str,
        image_uri: str,
        num_rollout_workers: int = 4,
        fsx_capacity_gib: int = 1200,
        learner_instance_type: str = "g6e.48xlarge",
        rollout_instance_type: str = "g6e.8xlarge",
        capacity_reservation_id: str = None,
        mode: str = "train",
        eval_ckpt: str = None,
        model_path: str = None,
        val_check_interval: str = None,
        envs_per_worker: str = None,
        max_epochs: str = None,
        eval_total_envs: str = None,
        eval_actor_gbs: str = None,
        eval_success_stage: str = None,
        eval_run_id: str = None,
        eval_start_gate_timeout: str = None,
        task_description: str = None,
        eval_inject_noise: str = None,
        noise_level: str = None,
        save_video: str = None,
        kuberay_version: str = None,
        rollout_subnet_ids: str = None,
        eval_learner_subnet_ids: str = None,
        fsx_subnet_id: str = None,
        enable_cloudwatch_logs: bool = True,
        kubernetes_version: str = platform_config.DEFAULT_KUBERNETES_VERSION,
        node_ami_release: str = None,
        cluster_name: str = "gr00t-rl-eks",
        provision_nodes: bool = True,
        resource_profile: str = "full",
        train_run_id: str = None,
        learner_lifecycle: str = "always-on",
        learner_capacity_mode: str = None,
        control_node_ami_release: str = None,
        cross_region_role: str = None,
        cross_region_peer_bucket: str = None,
        cross_region_peer_prefix: str = None,
        **kwargs,
    ) -> None:
        super().__init__(scope, construct_id, **kwargs)

        # Validate mode at synth time — the entrypoint's fail-fast handles the
        # mode=eval / eval_ckpt coupling at pod startup,
        # so we only guard against typos in the mode string here.
        if mode not in ("train", "eval"):
            raise ValueError(f"Unknown mode: {mode}. Expected 'train' or 'eval'.")
        is_eval = mode == "eval"
        if learner_lifecycle not in ("always-on", "on-demand"):
            raise ValueError("learner_lifecycle must be always-on or on-demand")
        on_demand = learner_lifecycle == "on-demand"
        if cross_region_role is not None:
            import re
            if cross_region_role not in ("rollout", "learner") or not on_demand:
                raise ValueError("cross_region_role requires rollout or learner and on-demand lifecycle")
            if not re.fullmatch(r".+@sha256:[0-9a-f]{64}", image_uri or ""):
                raise ValueError("Cross-region roles require an image pinned by digest")
            if not re.fullmatch(r"[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]", cross_region_peer_bucket or ""):
                raise ValueError("Cross-region roles require an explicit peer bucket name")
            if (not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._/-]*", cross_region_peer_prefix or "")
                    or any(p in ("", ".", "..") for p in cross_region_peer_prefix.split("/"))):
                raise ValueError("Cross-region roles require a nonempty peer prefix without wildcards or traversal")
            if cross_region_peer_bucket == s3_data_bucket:
                raise ValueError("Cross-region roles require distinct regional buckets")
            if cross_region_role == "rollout" and capacity_reservation_id:
                raise ValueError("A rollout-only deployment must not specify a learner Capacity Block")
        elif cross_region_peer_bucket is not None or cross_region_peer_prefix is not None:
            raise ValueError("Peer permissions require an explicit cross_region_role")
        if learner_capacity_mode not in (None, "on-demand", "capacity-block"):
            raise ValueError("learner_capacity_mode must be on-demand or capacity-block")
        learner_capacity_mode = learner_capacity_mode or (
            "capacity-block" if capacity_reservation_id else "on-demand")
        if learner_capacity_mode == "on-demand" and capacity_reservation_id:
            raise ValueError("learner_capacity_mode=on-demand conflicts with capacity_reservation_id")
        if (learner_capacity_mode == "capacity-block" and not capacity_reservation_id
                and not is_eval and cross_region_role != "rollout"):
            raise ValueError("learner_capacity_mode=capacity-block requires capacity_reservation_id for a learner group")
        if on_demand:
            if is_eval:
                raise ValueError("EKS on-demand learner requires train mode")
            if not control_node_ami_release:
                raise ValueError("EKS on-demand learner requires a pinned control_node_ami_release")
            if not 1 <= num_rollout_workers <= 16:
                raise ValueError("EKS on-demand learner requires 1..16 rollout workers")
            if rollout_instance_type != "g6e.8xlarge":
                raise ValueError("EKS on-demand learner initially supports g6e.8xlarge rollout workers")
            if val_check_interval not in (None, "-1", -1):
                raise ValueError("EKS on-demand learner uses separate checkpoint evaluation")
            provision_nodes = False

        if train_run_id:
            import re
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", train_run_id):
                raise ValueError("train_run_id must be a safe identifier of at most 80 characters")
        profile = resource_profiles.profile(resource_profile, learner_instance_type)
        if resource_profile == "small-node":
            if is_eval:
                raise ValueError("small-node is a PPO training profile; use full for the separate evaluation fleet")
            if learner_instance_type != profile.learner_instance_type or num_rollout_workers != 2:
                raise ValueError("small-node requires its selected four-GPU learner and two rollout workers")
            envs_per_worker = envs_per_worker or "2"
            max_epochs = max_epochs or "1"
            if int(envs_per_worker) < 1 or int(max_epochs) < 1:
                raise ValueError("small-node envs_per_worker and max_epochs must be positive")

        # Effective container image. This stack only CONSUMES an image; it never
        # builds one (that is GR00TRLArtifactsStack's job). image_uri is REQUIRED and
        # must be an explicit, verified reference — ideally a digest.
        #
        # We deliberately do NOT fall back to a floating ':latest' tag. A mutable tag
        # can resolve to an unverified or half-built image, and can even resolve to a
        # DIFFERENT digest between synth and the pod's pull — quietly landing the wrong
        # image on a GPU cluster. Fail closed at synth instead. The normal path is
        # infra/prepare-artifacts.sh, which builds+verifies the image and passes the
        # pinned gr00t-rl-unified@sha256:<digest> on the deploy line; app.py also skips
        # instantiating this stack when no image_uri is in context, so the phase-1
        # artifacts-stack deploy (before any digest exists) is unaffected.
        if not image_uri:
            raise ValueError(
                "GR00TRLEKSStack requires an explicit image_uri (no ':latest' "
                "fallback). Prefer a digest: "
                "<acct>.dkr.ecr.<region>.amazonaws.com/gr00t-rl-unified@sha256:<digest>. "
                "Deploy GR00TRLArtifactsStack, then run infra/prepare-artifacts.sh to "
                "build+verify the image and deploy with the resolved digest — or pass "
                "--context image_uri=... explicitly (e.g. from "
                "scripts/build_unified_and_push.sh)."
            )
        kubernetes_version = platform_config.kubernetes_version(kubernetes_version)
        node_ami_release = platform_config.node_ami_release(node_ami_release, kubernetes_version)
        kuberay_version = platform_config.kuberay_version(kuberay_version)
        platform_config.deployment_names(construct_id, cluster_name)
        k8s_version, layer_class = eks_platform.kubernetes(kubernetes_version)

        # ==============================================================
        # region 1. Import existing VPC and S3 data bucket
        # ==============================================================
        vpc = ec2.Vpc.from_lookup(self, "VPC", vpc_id=vpc_id)
        data_bucket = s3.Bucket.from_bucket_name(
            self, "DataBucket", s3_data_bucket
        )
        # endregion

        # ==============================================================
        # region 2. EKS Cluster
        # ==============================================================
        masters_role = iam.Role(
            self,
            "ClusterAdminRole",
            assumed_by=iam.AccountRootPrincipal(),
            role_name=(f"gr00t-rl-eks-admin-{Stack.of(self).region}"
                       if cluster_name == "gr00t-rl-eks" else None),
        )

        cluster = eks.Cluster(
            self,
            "TrainingCluster",
            cluster_name=cluster_name,
            version=k8s_version,
            kubectl_layer=layer_class(self, "KubectlLayer"),
            default_capacity=0,
            vpc=vpc,
            vpc_subnets=[
                ec2.SubnetSelection(subnet_type=ec2.SubnetType.PRIVATE_WITH_EGRESS)
            ],
            masters_role=masters_role,
        )
        core_addons = eks_platform.core_addons(self, cluster, kubernetes_version)
        # endregion

        # ==============================================================
        # region 3. FSx for Lustre security group
        # ==============================================================
        fsx_sg = ec2.CfnSecurityGroup(
            self,
            "FsxLustreSG",
            vpc_id=vpc.vpc_id,
            group_description="FSx for Lustre - ports 988, 1018-1023",
            security_group_ingress=[
                ec2.CfnSecurityGroup.IngressProperty(
                    ip_protocol="tcp", from_port=988, to_port=988,
                    source_security_group_id=cluster.cluster_security_group_id,
                    description="Lustre from EKS nodes",
                ),
                ec2.CfnSecurityGroup.IngressProperty(
                    ip_protocol="tcp", from_port=1018, to_port=1023,
                    source_security_group_id=cluster.cluster_security_group_id,
                    description="Lustre from EKS nodes",
                ),
            ],
        )
        # Self-referencing rules must be added after SG creation
        fsx_ingress_988 = ec2.CfnSecurityGroupIngress(
            self, "FsxSelfIngress988",
            group_id=fsx_sg.attr_group_id,
            ip_protocol="tcp", from_port=988, to_port=988,
            source_security_group_id=fsx_sg.attr_group_id,
            description="Lustre MGS/MGC (self)",
        )
        fsx_ingress_1018 = ec2.CfnSecurityGroupIngress(
            self, "FsxSelfIngress1018",
            group_id=fsx_sg.attr_group_id,
            ip_protocol="tcp", from_port=1018, to_port=1023,
            source_security_group_id=fsx_sg.attr_group_id,
            description="Lustre OST/MDT (self)",
        )
        fsx_sg_id = fsx_sg.attr_group_id
        client_ingress = []
        if on_demand:
            for first, last in ((988, 988), (1018, 1023)):
                client_ingress.append(ec2.CfnSecurityGroupIngress(
                    self, f"OnDemandFsxClientIngress{first}",
                    group_id=cluster.cluster_security_group_id,
                    ip_protocol="tcp", from_port=first, to_port=last,
                    source_security_group_id=fsx_sg_id,
                    description="Lustre server callbacks to on-demand clients",
                ))
        # endregion

        # ==============================================================
        # region 4. FSx for Lustre filesystem + Data Repository Association
        # ==============================================================
        # FSx is single-AZ — pick one private subnet and pin node groups to it.
        # Default (fsx_subnet_id unset): first PRIVATE_WITH_EGRESS subnet, so the
        # synthesized template is byte-identical to the historical single-AZ default.
        # Set fsx_subnet_id (--context) to pin FSx + the CB/on-demand learner NG to a
        # SPECIFIC subnet (e.g. the AZ that actually has g6e/H100 capacity) instead of
        # whichever subnet lands at index 0.
        if fsx_subnet_id:
            fsx_subnet = ec2.Subnet.from_subnet_id(self, "FsxSubnet", fsx_subnet_id)
        else:
            fsx_subnet = vpc.select_subnets(
                subnet_type=ec2.SubnetType.PRIVATE_WITH_EGRESS
            ).subnets[0]

        fsx_security_group = ec2.SecurityGroup.from_security_group_id(
            self, "FsxSGImport", fsx_sg_id
        )
        lustre_fs = fsx.LustreFileSystem(
            self,
            "TrainingFsx",
            vpc=vpc,
            vpc_subnet=fsx_subnet,
            storage_capacity_gib=fsx_capacity_gib,
            lustre_configuration=fsx.LustreConfiguration(
                deployment_type=fsx.LustreDeploymentType.PERSISTENT_2,
                per_unit_storage_throughput=250,
            ),
            security_group=fsx_security_group,
            removal_policy=RemovalPolicy.DESTROY,
        )
        # FSx validates Lustre ingress during creation, before pods ever mount it.
        lustre_fs.node.add_dependency(fsx_ingress_988, fsx_ingress_1018)

        fsx_dra = fsx.CfnDataRepositoryAssociation(
            self,
            "DataDRA",
            file_system_id=lustre_fs.file_system_id,
            file_system_path="/",
            data_repository_path=f"s3://{data_bucket.bucket_name}/",
            s3=fsx.CfnDataRepositoryAssociation.S3Property(
                auto_import_policy=fsx.CfnDataRepositoryAssociation.AutoImportPolicyProperty(
                    events=["NEW", "CHANGED", "DELETED"]
                ),
                auto_export_policy=fsx.CfnDataRepositoryAssociation.AutoExportPolicyProperty(
                    events=["NEW", "CHANGED", "DELETED"]
                ),
            ),
            batch_import_meta_data_on_create=True,
        )
        # endregion

        # ==============================================================
        # region 5. Node groups (pinned to FSx subnet for single-AZ alignment)
        # ==============================================================
        # A reservation selects the Capacity Block launch template. Unreserved
        # training uses an ordinary On-Demand group; eval omits that training
        # group when no reservation is supplied.
        learner_ng = None
        if capacity_reservation_id:
            learner_ng_kwargs = dict(
                instance_types=[ec2.InstanceType(learner_instance_type)],
                ami_type=eks.NodegroupAmiType.AL2023_X86_64_NVIDIA,
                release_version=node_ami_release,
                min_size=0,
                max_size=1,
                desired_size=1 if provision_nodes and not is_eval else 0,
                disk_size=200,
                labels={"node-role": "learner"},
                subnets=ec2.SubnetSelection(subnets=[fsx_subnet]),
            )
            learner_lt = ec2.CfnLaunchTemplate(
                self,
                "LearnerLaunchTemplate",
                launch_template_data=ec2.CfnLaunchTemplate.LaunchTemplateDataProperty(
                    instance_type=learner_instance_type,
                    instance_market_options=ec2.CfnLaunchTemplate.InstanceMarketOptionsProperty(
                        market_type="capacity-block",
                    ),
                    capacity_reservation_specification=ec2.CfnLaunchTemplate.CapacityReservationSpecificationProperty(
                        capacity_reservation_target=ec2.CfnLaunchTemplate.CapacityReservationTargetProperty(
                            capacity_reservation_id=capacity_reservation_id,
                        ),
                    ),
                    block_device_mappings=[
                        ec2.CfnLaunchTemplate.BlockDeviceMappingProperty(
                            device_name="/dev/xvda",
                            ebs=ec2.CfnLaunchTemplate.EbsProperty(
                                volume_size=200,
                                volume_type="gp3",
                            ),
                        )
                    ],
                ),
            )
            learner_ng_kwargs.pop("disk_size", None)
            learner_ng_kwargs.pop("instance_types", None)
            learner_ng_kwargs["capacity_type"] = eks.CapacityType.CAPACITY_BLOCK
            learner_ng_kwargs["launch_template_spec"] = eks.LaunchTemplateSpec(
                id=learner_lt.ref,
                version=learner_lt.attr_latest_version_number,
            )
            learner_ng = cluster.add_nodegroup_capacity("LearnerNodes", **learner_ng_kwargs)
        elif not is_eval and cross_region_role != "rollout":
            # Train mode with NO capacity reservation: still create a schedulable
            # learner NG, otherwise the head pod (nodeSelector node-role=learner)
            # has nowhere to land and the RayCluster never forms. This is a plain
            # ON_DEMAND nodegroup (no capacity-block launch template) with the same
            # node-role=learner label + desired size 1. Eval mode is unaffected — it
            # routes the head pod to the eval-learner NG below.
            learner_ng = cluster.add_nodegroup_capacity(
                "LearnerNodes",
                instance_types=[ec2.InstanceType(learner_instance_type)],
                ami_type=eks.NodegroupAmiType.AL2023_X86_64_NVIDIA,
                release_version=node_ami_release,
                min_size=0,
                max_size=1,
                desired_size=1 if provision_nodes else 0,
                disk_size=200,
                labels={"node-role": "learner"},
                subnets=ec2.SubnetSelection(subnets=[fsx_subnet]),
            )

        # Eval-learner NG subnet selection (capacity-resilient eval knob, mirrors the
        # rollout_subnet_ids pattern). Default-off: when eval_learner_subnet_ids is unset,
        # this is exactly [fsx_subnet] so the synthesized template is byte-identical to
        # the single-AZ default. Set it (comma-separated private subnet IDs at deploy via
        # --context) to place the eval-learner — which runs the eval head pod — in another
        # AZ (e.g. us-east-2b) when the FSx AZ (2a) is g6e-capacity-dry. FSx stays in 2a and
        # is read cross-AZ (the static CSI PV has no topology/nodeAffinity, so a pod in
        # another AZ binds + mounts it over the VPC; cross-AZ data-transfer cost applies).
        # Pair with rollout_subnet_ids=<same subnet> so head + workers co-locate intra-AZ.
        if eval_learner_subnet_ids:
            eval_learner_subnets = [
                ec2.Subnet.from_subnet_id(self, f"EvalLearnerSubnet{i}", sid.strip())
                for i, sid in enumerate(eval_learner_subnet_ids.split(","))
            ]
        else:
            eval_learner_subnets = [fsx_subnet]

        # Eval learner NG: ON_DEMAND, no CR, no LT. Independent of the training
        # NG's capacity-block launch template — so `cdk deploy --context mode=eval`
        # can succeed even after the training NG's CR has expired. Both NGs coexist
        # in the cluster; scaling is orthogonal. Head pod nodeSelector routes by
        # is_eval (region 11).
        eval_learner_ng = None
        if cross_region_role is None:
            eval_learner_ng = cluster.add_nodegroup_capacity(
                "EvalLearnerNodes",
                instance_types=[ec2.InstanceType(rollout_instance_type)],
                ami_type=eks.NodegroupAmiType.AL2023_X86_64_NVIDIA,
                release_version=node_ami_release,
                min_size=0,
                max_size=1,
                desired_size=1 if provision_nodes and is_eval else 0,
                disk_size=200,
                labels={"node-role": "eval-learner"},
                subnets=ec2.SubnetSelection(subnets=eval_learner_subnets),
            )

        # Rollout NG subnet selection (capacity-resilient knob).
        # Default-off: when rollout_subnet_ids is unset, this list is exactly
        # [fsx_subnet] so the synthesized template is byte-identical to the
        # single-AZ default. When set (comma-separated private subnet IDs passed
        # at deploy via --context), it overrides ONLY the rollout NG subnet(s) —
        # enabling a cross-AZ rollout fleet (e.g. us-east-2b) while the learner
        # (2a Capacity-Block launch template) and FSx stay in us-east-2a.
        # Reversible by omitting the flag. IDs never committed here.
        if rollout_subnet_ids:
            rollout_subnets = [
                ec2.Subnet.from_subnet_id(self, f"RolloutSubnet{i}", sid.strip())
                for i, sid in enumerate(rollout_subnet_ids.split(","))
            ]
        else:
            rollout_subnets = [fsx_subnet]

        rollout_ng = None
        if cross_region_role != "learner":
            rollout_ng = cluster.add_nodegroup_capacity(
                "RolloutNodes",
                instance_types=[ec2.InstanceType(rollout_instance_type)],
                ami_type=eks.NodegroupAmiType.AL2023_X86_64_NVIDIA,
                release_version=node_ami_release,
                min_size=0,
                max_size=num_rollout_workers,
                desired_size=num_rollout_workers if provision_nodes else 0,
                disk_size=200,
                labels={"node-role": "rollout"},
                subnets=ec2.SubnetSelection(subnets=rollout_subnets),
            )
        for group in (learner_ng, eval_learner_ng, rollout_ng):
            if group is not None:
                group.node.add_dependency(*core_addons, *client_ingress)
        # endregion

        # ==============================================================
        # region 5.5. CloudWatch Container Insights — durable pod/application logs
        # ==============================================================
        # On by default; disable with --context enable_cloudwatch_logs=false. Installs the
        # amazon-cloudwatch-observability EKS add-on (CloudWatch agent + Fluent Bit), which
        # ships ALL container stdout/stderr to CloudWatch Logs at
        # /aws/containerinsights/<cluster>/application (+ /host, /dataplane) and enables
        # Container Insights metrics. AWS's recommended EKS pod-logging path (control-plane
        # logging captures only api/audit/scheduler, NOT pod stdout, so it would miss the
        # training/eval logs).
        #
        # Fluent Bit creates those log groups at RUNTIME (not via CloudFormation), so they
        # PERSIST after `cdk destroy` — the training/eval logs (incl. eval/success_once)
        # survive teardown for post-hoc review, which raw `kubectl logs` do not. LogRetention
        # bounds them to 30 days WITHOUT CDK owning the group (create-if-absent + set-retention
        # via a custom resource; no re-deploy collision, not deleted on teardown). The agent
        # authenticates via the node instance role (CloudWatchAgentServerPolicy below) — the
        # simplest of the two documented auth options (vs IRSA).
        if enable_cloudwatch_logs:
            _cw_node_groups = [eval_learner_ng, rollout_ng]
            if not is_eval:
                _cw_node_groups.append(learner_ng)  # train mode always creates it
            _cw_policy = iam.ManagedPolicy.from_aws_managed_policy_name(
                "CloudWatchAgentServerPolicy"
            )
            for _ng in _cw_node_groups:
                if _ng is not None:
                    _ng.role.add_managed_policy(_cw_policy)

            cw_addon = eks.CfnAddon(
                self,
                "CloudWatchObservabilityAddon",
                addon_name="amazon-cloudwatch-observability",
                addon_version=platform_config.addon_version(kubernetes_version, "amazon-cloudwatch-observability"),
                cluster_name=cluster.cluster_name,
                resolve_conflicts="OVERWRITE",
            )
            # The agent/Fluent Bit DaemonSet needs nodes present to schedule onto.
            if rollout_ng is not None:
                cw_addon.node.add_dependency(rollout_ng)
            if eval_learner_ng is not None:
                cw_addon.node.add_dependency(eval_learner_ng)

            # Bound retention on the (runtime-created, non-CFN) Container Insights log
            # groups. LogRetention creates the group if absent + sets retention via a
            # custom resource; it does NOT delete the group on teardown, so logs persist.
            for _suffix in ("application", "host", "dataplane"):
                logs.LogRetention(
                    self,
                    f"CILogRetention{_suffix.capitalize()}",
                    log_group_name=f"/aws/containerinsights/{cluster_name}/{_suffix}",
                    retention=logs.RetentionDays.ONE_MONTH,
                )
        # endregion

        # ==============================================================
        # region 6. FSx CSI driver addon (IRSA)
        # ==============================================================
        oidc_issuer = cluster.open_id_connect_provider.open_id_connect_provider_issuer
        fsx_csi_conditions = CfnJson(
            self,
            "FsxCsiOidcCondition",
            value={
                f"{oidc_issuer}:sub": "system:serviceaccount:kube-system:fsx-csi-controller-sa",
                f"{oidc_issuer}:aud": "sts.amazonaws.com",
            },
        )
        fsx_csi_sa_role = iam.Role(
            self,
            "FsxCsiDriverRole",
            assumed_by=iam.FederatedPrincipal(
                cluster.open_id_connect_provider.open_id_connect_provider_arn,
                conditions={"StringEquals": fsx_csi_conditions},
                assume_role_action="sts:AssumeRoleWithWebIdentity",
            ),
            managed_policies=[
                iam.ManagedPolicy.from_aws_managed_policy_name("AmazonFSxFullAccess"),
            ],
        )

        fsx_addon = eks.CfnAddon(
            self,
            "FSxCSIAddon",
            addon_name="aws-fsx-csi-driver",
            addon_version=platform_config.addon_version(kubernetes_version, "aws-fsx-csi-driver"),
            cluster_name=cluster.cluster_name,
            resolve_conflicts="OVERWRITE",
            service_account_role_arn=fsx_csi_sa_role.role_arn,
        )
        # endregion

        # ==============================================================
        # region 7. NVIDIA device plugin Helm chart
        # ==============================================================
        nvidia_chart = cluster.add_helm_chart(
            "NvdpChart",
            chart_asset=eks_platform.packaged_chart(
                self, "NvidiaDevicePluginAsset", "nvidia-device-plugin",
                platform_config.NVIDIA_PLUGIN_VERSION,
            ),
            release="nvidia-device-plugin",
            namespace="nvidia",
            create_namespace=True,
            values={
                "gfd": {"enabled": True},
                "mofedEnabled": False,
            },
        )
        if learner_ng is not None:
            nvidia_chart.node.add_dependency(learner_ng)
        if eval_learner_ng is not None:
            nvidia_chart.node.add_dependency(eval_learner_ng)
        if rollout_ng is not None:
            nvidia_chart.node.add_dependency(rollout_ng)
        # endregion

        # ==============================================================
        # region 8. KubeRay operator Helm chart
        # ==============================================================
        kuberay_chart = eks_platform.kuberay(self, cluster, kuberay_version)
        # endregion

        # ==============================================================
        # region 9. Training namespace
        # ==============================================================
        training_ns = cluster.add_manifest(
            "TrainingNamespace",
            {
                "apiVersion": "v1",
                "kind": "Namespace",
                "metadata": {"name": "training"},
            },
        )
        # endregion

        # ==============================================================
        # region 10. FSx StorageClass + PV + PVC (static provisioning)
        # ==============================================================
        fsx_sc = cluster.add_manifest(
            "FsxStorageClass",
            {
                "apiVersion": "storage.k8s.io/v1",
                "kind": "StorageClass",
                "metadata": {"name": "fsx-sc"},
                "provisioner": "fsx.csi.aws.com",
            },
        )

        fsx_pv = cluster.add_manifest(
            "FsxPersistentVolume",
            {
                "apiVersion": "v1",
                "kind": "PersistentVolume",
                "metadata": {"name": "fsx-training-pv"},
                "spec": {
                    "capacity": {"storage": f"{fsx_capacity_gib}Gi"},
                    "volumeMode": "Filesystem",
                    "accessModes": ["ReadWriteMany"],
                    "persistentVolumeReclaimPolicy": "Retain",
                    "storageClassName": "fsx-sc",
                    "csi": {
                        "driver": "fsx.csi.aws.com",
                        "volumeHandle": lustre_fs.file_system_id,
                        "volumeAttributes": {
                            "dnsname": lustre_fs.dns_name,
                            "mountname": lustre_fs.mount_name,
                        },
                    },
                },
            },
        )
        fsx_pv.node.add_dependency(fsx_sc)
        fsx_pv.node.add_dependency(fsx_addon)

        fsx_pvc = cluster.add_manifest(
            "FsxPersistentVolumeClaim",
            {
                "apiVersion": "v1",
                "kind": "PersistentVolumeClaim",
                "metadata": {
                    "name": "fsx-training-pvc",
                    "namespace": "training",
                },
                "spec": {
                    "accessModes": ["ReadWriteMany"],
                    "storageClassName": "fsx-sc",
                    "resources": {"requests": {"storage": f"{fsx_capacity_gib}Gi"}},
                },
            },
        )
        fsx_pvc.node.add_dependency(training_ns)
        fsx_pvc.node.add_dependency(fsx_pv)
        # endregion

        # ==============================================================
        # region 10b. Entrypoint ConfigMap (mounted into head pod)
        # ==============================================================
        entrypoint_path = (
            pathlib.Path(__file__).parent.parent / "docker" / "entrypoint-eks.sh"
        )
        entrypoint_content = entrypoint_path.read_text()

        entrypoint_cm = cluster.add_manifest(
            "EntrypointConfigMap",
            {
                "apiVersion": "v1",
                "kind": "ConfigMap",
                "metadata": {
                    "name": "entrypoint-eks",
                    "namespace": "training",
                },
                "data": {"entrypoint-eks.sh": entrypoint_content},
            },
        )
        entrypoint_cm.node.add_dependency(training_ns)
        # endregion

        # ==============================================================
        # region 11. RayCluster CR (heterogeneous head + workers)
        # ==============================================================
        # W5-revision: the mode branch is consolidated to a single dict-selection.
        # Every downstream field that varies between train and eval reads from
        # head_pod_shape["key"] — no scattered per-field ternaries inside the
        # manifest literal. A future third mode (e.g., train-with-eval) is a
        # one-branch addition here, not six sprinkled ternaries.
        train_head_pod = {
            "num_gpus": str(profile.learner_gpus),
            "node_role": "learner",
            "requests": {
                "cpu": profile.cpu_request,
                "memory": profile.memory_request,
                "nvidia.com/gpu": str(profile.learner_gpus),
            },
            # No memory limit for training — matches the training head pod's resources.
            "limits": {
                "cpu": profile.cpu_limit,
                "nvidia.com/gpu": str(profile.learner_gpus),
            },
            "num_rollout_workers_env_value": str(num_rollout_workers),
            # Additive + reversible (mirrors the eval_head_pod train
            # pattern): when model_path is set, train FROM that checkpoint (e.g.
            # the SFT base) instead of the entrypoint's RL-checkpoint default;
            # when val_check_interval is set, stream in-flight aggregate eval to
            # TensorBoard every N global_steps; when envs_per_worker is set, it
            # overrides the entrypoint default (32) that drives
            # env.train.total_num_envs = num_rollout_workers * ENVS_PER_WORKER —
            # lowering it shrinks the co-located rollout L40S GPU footprint (the
            # Eagle/Qwen3 lm_head logits AND the Isaac Sim allocation both scale
            # with envs/GPU; 32 envs/GPU OOM'd a 46 GiB L40S in testing).
            # When max_epochs is set, it bounds the run to N global_steps
            # (overrides the entrypoint default of 1000 -> runner.max_epochs=N),
            # giving a cost-bounded, deterministic stop for short/plumbing runs.
            # All unset => extra_env is empty and the train head env is
            # byte-identical to historical behavior.
            "extra_env": [
                *([{"name": "TRAIN_RUN_ID", "value": train_run_id},
                   {"name": "TRAIN_HOLD_AFTER_EXIT", "value": "true"}] if train_run_id and resource_profile == "full" else []),
                *([{"name": "TRAIN_RUN_ID", "value": train_run_id}] if train_run_id and resource_profile == "small-node" else []),
                *([{"name": "LEARNER_GPUS", "value": "4"},
                   {"name": "MICRO_BATCH_SIZE", "value": str(profile.micro_batch_size)},
                   {"name": "SAVE_INTERVAL", "value": "1"},
                   {"name": "TRAIN_HOLD_AFTER_EXIT", "value": "true"}] if resource_profile == "small-node" else []),
                *([{"name": "MODEL_PATH", "value": model_path}] if model_path else []),
                *([{"name": "VAL_CHECK_INTERVAL", "value": str(val_check_interval)}] if val_check_interval else []),
                *([{"name": "ENVS_PER_WORKER", "value": str(envs_per_worker)}] if envs_per_worker else []),
                *([{"name": "MAX_EPOCHS", "value": str(max_epochs)}] if max_epochs else []),
            ],
            "worker_replicas": num_rollout_workers,
        }
        eval_head_pod = {
            "num_gpus": "1",
            "node_role": "eval-learner",
            "requests": {
                "cpu": "24",
                "memory": "100Gi",
                "nvidia.com/gpu": "1",
            },
            "limits": {
                "cpu": "32",
                "memory": "200Gi",
                "nvidia.com/gpu": "1",
            },
            # Eval-mode worker count follows the top-level `num_rollout_workers`
            # context param. Default 1 is a 2-pod head+worker smoke fleet; for the
            # benchmark `total_num_envs=64` topology set num_rollout_workers=7 so
            # 64 ÷ (1 + 7) = 8 envs/GPU across an 8-node fleet. The entrypoint's
            # Ray-wait loop keys off NUM_ROLLOUT_WORKERS to expect the right count.
            "num_rollout_workers_env_value": str(num_rollout_workers),
            "extra_env": [
                {"name": "MODE", "value": "eval"},
                {"name": "EVAL_CKPT", "value": eval_ckpt or ""},
                *([{"name": "MODEL_PATH", "value": model_path}] if model_path else []),
                *([{"name": "EVAL_TOTAL_ENVS", "value": str(eval_total_envs)}] if eval_total_envs else []),
                *([{"name": "EVAL_ACTOR_GBS", "value": str(eval_actor_gbs)}] if eval_actor_gbs else []),
                *([{"name": "TASK_DESCRIPTION", "value": task_description}] if task_description else []),
                *([{"name": "EVAL_INJECT_NOISE", "value": str(eval_inject_noise)}] if eval_inject_noise else []),
                *([{"name": "NOISE_LEVEL", "value": str(noise_level)}] if noise_level else []),
                # Eval MP4 rollout videos are OFF by default (entrypoint SAVE_VIDEO:-False);
                # set --context save_video=true to write them to ${LOG_DIR}/video/eval/.
                *([{"name": "SAVE_VIDEO", "value": str(save_video)}] if save_video else []),
            ],
            "worker_replicas": num_rollout_workers,
        }
        head_pod_shape = eval_head_pod if is_eval else train_head_pod

        eval_runtime = EvalRuntime(
            self, cluster, training_ns, enabled=is_eval, stage=eval_success_stage,
            gate_timeout=eval_start_gate_timeout,
            run_id=eval_run_id, bucket=s3_data_bucket, image=image_uri, backend="eks",
        )
        on_demand_runtime = OnDemandRuntime(
            self, cluster, training_ns, enabled=on_demand, subnet=fsx_subnet,
            enable_cloudwatch_logs=enable_cloudwatch_logs,
            control_node_ami_release=control_node_ami_release,
            kubernetes_version=kubernetes_version,
            eks_nodegroups={name: group for name, group in
                            (("learner", learner_ng), ("rollout", rollout_ng))
                            if group is not None} if on_demand else None,
            cross_region_role=cross_region_role,
            local_bucket=s3_data_bucket,
            peer_bucket=cross_region_peer_bucket,
            peer_prefix=cross_region_peer_prefix,
            settings={
                "image_uri": image_uri, "node_ami_release": node_ami_release,
                "kubernetes_version": kubernetes_version,
                "capacity_reservation_id": capacity_reservation_id,
                "learner_capacity_mode": learner_capacity_mode,
                "learner_instance_type": learner_instance_type,
                "rollout_instance_type": rollout_instance_type,
                "learner_gpus": profile.learner_gpus,
                "rollout_workers": num_rollout_workers,
                "micro_batch_size": 4,
                "envs_per_worker": int(envs_per_worker or "4"),
                "model_path": model_path or "/mnt/fsx/models/GR00T-N1.5-RL-Rheo-AssembleTrocar",
                "task_description": task_description,
            },
        )
        for resource in on_demand_runtime.resources:
            resource.node.add_dependency(*client_ingress)
        raycluster = cluster.add_manifest(
            "RayClusterTraining",
            on_demand_runtime.configure(eval_runtime.configure({
                "apiVersion": "ray.io/v1",
                "kind": "RayCluster",
                "metadata": {
                    "name": "gr00t-rl-training",
                    "namespace": "training",
                    "annotations": {
                        "ray.io/overwrite-container-cmd": "true",
                    },
                },
                "spec": {
                    # Match the Ray shipped in the unified image (2.47.0). A stale
                    # rayVersion here trips KubeRay's version-compat checks / GCS
                    # handshake against the real ray binary in the container.
                    "rayVersion": platform_config.RAY_VERSION,
                    "headGroupSpec": {
                        "rayStartParams": {
                            "dashboard-host": "0.0.0.0",
                            "num-gpus": head_pod_shape["num_gpus"],
                        },
                        "template": {
                            "metadata": {"labels": {"ray-role": "head"}},
                            "spec": {
                                "nodeSelector": {
                                    "node-role": head_pod_shape["node_role"]
                                },
                                "containers": [
                                    {
                                        "name": "ray-head",
                                        "image": image_uri,
                                        "command": ["/bin/bash", "-lc", "--"],
                                        "args": [
                                            "ulimit -n 65536; RAY_START_CMD=$(echo $KUBERAY_GEN_RAY_START_CMD | sed 's/--block//g'); eval $RAY_START_CMD; /opt/entrypoint-eks.sh"
                                        ],
                                        "resources": {
                                            "requests": head_pod_shape["requests"],
                                            "limits": head_pod_shape["limits"],
                                        },
                                        "env": [
                                            {
                                                "name": "PATH",
                                                "value": "/isaac-sim/kit/python/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
                                            },
                                            {
                                                "name": "RLINF_EXT_MODULE",
                                                "value": "rlinf_ext",
                                            },
                                            {
                                                "name": "TORCHDYNAMO_DISABLE",
                                                "value": "1",
                                            },
                                            {
                                                "name": "NCCL_IB_DISABLE",
                                                "value": "1",
                                            },
                                            {
                                                "name": "NCCL_SOCKET_IFNAME",
                                                "value": "eth0",
                                            },
                                            {
                                                "name": "NODE_ROLE",
                                                "value": "learner",
                                            },
                                            {
                                                "name": "RAY_memory_usage_threshold",
                                                "value": "0.99",
                                            },
                                            {
                                                "name": "NUM_ROLLOUT_WORKERS",
                                                "value": head_pod_shape[
                                                    "num_rollout_workers_env_value"
                                                ],
                                            },
                                            {
                                                "name": "PYTHONPATH",
                                                "value": "/mnt/fsx/third_party/RLinf:/mnt/fsx/third_party/Isaac-GR00T:/mnt/fsx/third_party/embodied-ai-platform:/mnt/fsx/third_party/IsaacLab/source:/mnt/fsx/workflows/rheo/scripts:/mnt/fsx/workflows/rheo/scripts/simulation/rl",
                                            },
                                            *head_pod_shape["extra_env"],
                                        ],
                                        "volumeMounts": [
                                            {
                                                "name": "fsx-storage",
                                                "mountPath": "/mnt/fsx",
                                            },
                                            {
                                                "name": "dshm",
                                                "mountPath": "/dev/shm",
                                            },
                                            {
                                                "name": "entrypoint",
                                                "mountPath": "/opt/entrypoint-eks.sh",
                                                "subPath": "entrypoint-eks.sh",
                                            },
                                        ],
                                    }
                                ],
                                "volumes": [
                                    {
                                        "name": "fsx-storage",
                                        "persistentVolumeClaim": {
                                            "claimName": "fsx-training-pvc"
                                        },
                                    },
                                    {
                                        "name": "dshm",
                                        "emptyDir": {
                                            "medium": "Memory",
                                            "sizeLimit": profile.shm,
                                        },
                                    },
                                    {
                                        "name": "entrypoint",
                                        "configMap": {
                                            "name": "entrypoint-eks",
                                            "defaultMode": 0o755,
                                        },
                                    },
                                ],
                            },
                        },
                    },
                    "workerGroupSpecs": [
                        {
                            "groupName": "rollout-workers",
                            "replicas": head_pod_shape["worker_replicas"],
                            "minReplicas": head_pod_shape["worker_replicas"],
                            "maxReplicas": head_pod_shape["worker_replicas"],
                            "rayStartParams": {"num-gpus": "1"},
                            "template": {
                                "metadata": {"labels": {"ray-role": "worker"}},
                                "spec": {
                                    "nodeSelector": {"node-role": "rollout"},
                                    "containers": [
                                        {
                                            "name": "ray-worker",
                                            "image": image_uri,
                                            "command": [
                                                "/bin/bash",
                                                "-lc",
                                                "--",
                                            ],
                                            "args": [
                                                # Run KubeRay's generated ray-start command WITH its --block
                                                # (do NOT strip --block + sleep infinity like the head does).
                                                # --block keeps `ray start` in the foreground so it EXITS when
                                                # the head restarts and re-keys the Ray GCS; KubeRay then
                                                # recreates this worker and it reconnects to the CURRENT head.
                                                # Stripping --block + `sleep infinity` defeats that self-healing:
                                                # the worker's Ray gets orphaned on the old GCS id while the
                                                # container sleeps on, requiring a manual `kubectl delete pod`
                                                # (the head then loops on its "waiting for N nodes" timeout).
                                                # The worker has no post-ray-start work, so just block on it.
                                                "ulimit -n 65536; eval $KUBERAY_GEN_RAY_START_CMD"
                                            ],
                                            "resources": {
                                                "requests": {
                                                    "cpu": "24",
                                                    "memory": "200Gi",
                                                    "nvidia.com/gpu": "1",
                                                },
                                                "limits": {
                                                    "cpu": "32",
                                                    "memory": "240Gi",
                                                    "nvidia.com/gpu": "1",
                                                },
                                            },
                                            "env": [
                                                {
                                                    "name": "PATH",
                                                    "value": "/isaac-sim/kit/python/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
                                                },
                                                {
                                                    "name": "RLINF_EXT_MODULE",
                                                    "value": "rlinf_ext",
                                                },
                                                {
                                                    "name": "TORCHDYNAMO_DISABLE",
                                                    "value": "1",
                                                },
                                                {
                                                    # Rollout L40S (46 GiB) hosts co-located Isaac Sim
                                                    # (~22 GiB) + GR00T Eagle/Qwen3 policy inference on
                                                    # one GPU. The first predict_action_batch OOM'd at
                                                    # the Eagle-VLM lm_head in testing. The
                                                    # expandable-segments allocator reduces fragmentation
                                                    # so the transient logits allocation can fit.
                                                    "name": "PYTORCH_CUDA_ALLOC_CONF",
                                                    "value": "expandable_segments:True",
                                                },
                                                {
                                                    "name": "NCCL_IB_DISABLE",
                                                    "value": "1",
                                                },
                                                {
                                                    "name": "NCCL_SOCKET_IFNAME",
                                                    "value": "eth0",
                                                },
                                                {
                                                    "name": "NODE_ROLE",
                                                    "value": "rollout",
                                                },
                                                {
                                                    "name": "PYTHONPATH",
                                                    "value": "/mnt/fsx/third_party/RLinf:/mnt/fsx/third_party/Isaac-GR00T:/mnt/fsx/third_party/embodied-ai-platform:/mnt/fsx/third_party/IsaacLab/source:/mnt/fsx/workflows/rheo/scripts:/mnt/fsx/workflows/rheo/scripts/simulation/rl",
                                                },
                                            ],
                                            "volumeMounts": [
                                                {
                                                    "name": "fsx-storage",
                                                    "mountPath": "/mnt/fsx",
                                                },
                                                {
                                                    "name": "dshm",
                                                    "mountPath": "/dev/shm",
                                                },
                                            ],
                                        }
                                    ],
                                    "volumes": [
                                        {
                                            "name": "fsx-storage",
                                            "persistentVolumeClaim": {
                                                "claimName": "fsx-training-pvc"
                                            },
                                        },
                                        {
                                            "name": "dshm",
                                            "emptyDir": {
                                                "medium": "Memory",
                                                "sizeLimit": "16Gi",
                                            },
                                        },
                                    ],
                                },
                            },
                        }
                    ],
                },
            })),
        )
        for resource in eval_runtime.dependencies:
            raycluster.node.add_dependency(resource)

        # endregion

        # ==============================================================
        # region 12. CDK dependency ordering
        # ==============================================================
        raycluster.node.add_dependency(kuberay_chart)
        raycluster.node.add_dependency(nvidia_chart)
        raycluster.node.add_dependency(fsx_pvc)
        raycluster.node.add_dependency(training_ns)
        raycluster.node.add_dependency(entrypoint_cm)
        # The FSx Data Repository Association must exist before the RayCluster pods
        # start, or the first pod to read /mnt/fsx mounts an un-linked filesystem and
        # sees none of the S3-staged code/model (the DRA is what lazily imports it).
        raycluster.node.add_dependency(fsx_dra)
        on_demand_runtime.dependencies(raycluster, [])
        # endregion

        # NOTE: the image build + S3 staging pipeline (ECR repo gr00t-rl-unified +
        # the GR00T-RL-Pipeline CodeBuild project) formerly lived here. It has been
        # extracted into the standalone GR00TRLArtifactsStack (infra/artifacts_stack.py)
        # so it OWNS those resources persistently — this stack only consumes the
        # resulting image_uri + the DRA-linked bucket. See that stack's docstring.

        # ==============================================================
        # region 13. CfnOutputs
        # ==============================================================
        CfnOutput(
            self,
            "ClusterName",
            value=cluster.cluster_name,
            description="EKS cluster name",
        )
        CfnOutput(
            self,
            "ClusterEndpoint",
            value=cluster.cluster_endpoint,
            description="EKS cluster API endpoint",
        )
        if learner_ng is not None:
            CfnOutput(
                self,
                "LearnerNodeGroupArn",
                value=learner_ng.nodegroup_arn,
                description=f"Learner node group ARN ({learner_instance_type})",
            )
        if eval_learner_ng is not None:
            CfnOutput(
                self,
                "EvalLearnerNodeGroupArn",
                value=eval_learner_ng.nodegroup_arn,
                description=f"Eval-mode learner node group ARN ({rollout_instance_type}, ON_DEMAND, no CR)",
            )
        if rollout_ng is not None:
            CfnOutput(
                self,
                "RolloutNodeGroupArn",
                value=rollout_ng.nodegroup_arn,
                description=f"Rollout node group ARN ({rollout_instance_type})",
            )
        CfnOutput(
            self,
            "KubeconfigCommand",
            value=f"aws eks update-kubeconfig --name {cluster.cluster_name} --region {Stack.of(self).region} --role-arn {masters_role.role_arn}",
            description="Command to configure kubectl (assumes admin role)",
        )
        CfnOutput(
            self,
            "FsxFileSystemId",
            value=lustre_fs.file_system_id,
            description="FSx for Lustre filesystem ID",
        )
        CfnOutput(
            self,
            "FsxMountName",
            value=lustre_fs.mount_name,
            description="FSx mount name",
        )
        CfnOutput(
            self,
            "DataBucketName",
            value=data_bucket.bucket_name,
            description="S3 data bucket (DRA-linked to FSx)",
        )
        CfnOutput(
            self,
            "Mode",
            value=mode,
            description="Deployment mode (train or eval)",
        )
        # endregion
