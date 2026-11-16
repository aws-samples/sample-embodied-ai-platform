"""SageMaker HyperPod with EKS orchestration for GR00T RL training.

HyperPod manages separate learner and rollout instance groups joined to the
stack's EKS cluster. KubeRay schedules the shared learner and simulation runtime
using their role labels. Resource profiles select the learner size and rollout
count; the learner can use a supplied training plan or on-demand capacity.

Initial deployment uses deploy-hyperpod-eks.sh in two passes: create EKS, FSx
and the operators; install the HyperPod dependencies and stage on_create.sh;
then create the HyperPod cluster. The dependencies provide GPU/EFA device plugins
and health agents. Do not install the standard-EKS device plugin on these nodes.

Required inputs include an image URI, regional HyperPod AMI, Kubernetes version,
private FSx subnet and sufficient SageMaker cluster-usage quotas. EKS and
HyperPod use separate compute provisioning rules and share runtime components.

Automatic node replacement restores capacity. Application training recovery
requires a saved checkpoint and the separate operator-host recovery monitor.
Delete HyperPod compute and verify release before destroying its foundation.
The stack retains network and IAM dependencies until their consumers are deleted.

Deployment and update procedures: ../runbooks/hyperpod-eks.md.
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
    aws_sagemaker as sagemaker,
)
from constructs import Construct
from eval_runtime import EvalRuntime
from on_demand_runtime import OnDemandRuntime
import eks_platform
from eks_platform import KUBECTL_LAYERS
import platform_config




class HyperPodEKSStack(Stack):
    """SageMaker HyperPod (EKS-orchestrated) cluster for heterogeneous GPU training.

    Architecture (delta from EKSKubeRayStack):
      - EKS control plane (owns orchestration, add-ons, RBAC).
      - HyperPod CfnCluster contributes the worker compute as two instance groups:
          learner (ml.p5.48xlarge, training-plan capacity) labeled node-role=learner
          rollout (ml.g6e.8xlarge x N, on-demand)         labeled node-role=rollout
      - FSx for Lustre (PERSISTENT_2) + DRA/S3 + FSx CSI driver — reused as-is.
      - KubeRay operator manages the RayCluster; head pod runs the FSDP learner on
        the p5 node, worker pods run Isaac Sim rollout on the g6e nodes.
    """

    def __init__(
        self,
        scope: Construct,
        construct_id: str,
        vpc_id: str,
        s3_data_bucket: str,
        image_uri: str,
        num_rollout_workers: int = None,
        fsx_capacity_gib: int = 1200,
        # Explicit structural pins are required even during the infrastructure-only
        # deployment, so subsequent passes cannot silently change placement/version.
        fsx_subnet_id: str = None,
        kubernetes_version: str = None,
        learner_instance_type: str = None,
        rollout_instance_type: str = "ml.g6e.8xlarge",
        training_plan_arn: str = None,
        create_hyperpod_cluster: bool = True,
        hyperpod_ami_id: str = None,
        mode: str = "train",
        eval_ckpt: str = None,
        model_path: str = None,
        eval_total_envs: str = None,
        eval_actor_gbs: str = None,
        eval_success_stage: str = None,
        eval_run_id: str = None,
        eval_start_gate_timeout: str = None,
        task_description: str = None,
        eval_inject_noise: str = None,
        noise_level: str = None,
        val_check_interval: str = None,
        envs_per_worker: str = None,
        rollout_subnet_ids: str = None,
        enable_cloudwatch_logs: bool = True,
        kuberay_version: str = None,
        resource_profile: str = "full",
        train_run_id: str = None,
        max_epochs: str = None,
        learner_lifecycle: str = "always-on",
        control_node_ami_release: str = None,
        **kwargs,
    ) -> None:
        super().__init__(scope, construct_id, **kwargs)

        # Validate mode at synth time — same fail-fast contract as the eks path.
        if mode not in ("train", "eval"):
            raise ValueError(f"Unknown mode: {mode}. Expected 'train' or 'eval'.")
        is_eval = mode == "eval"
        if learner_lifecycle not in ("always-on", "on-demand"):
            raise ValueError("learner_lifecycle must be always-on or on-demand")
        on_demand = learner_lifecycle == "on-demand"
        if on_demand and (is_eval or training_plan_arn):
            raise ValueError("on-demand learner requires training without a reserved training plan")
        if on_demand and not control_node_ami_release:
            raise ValueError("on-demand learner requires an explicit control_node_ami_release")
        import resource_profiles
        import re
        if train_run_id and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", train_run_id):
            raise ValueError("train_run_id must be a safe identifier of at most 80 characters")
        if resource_profile == resource_profiles.SINGLE_NODE:
            raise ValueError("resource_profile=single-node is available on the EKS backend only")
        profile = resource_profiles.profile(resource_profile)
        learner_instance_type = learner_instance_type or (
            "ml." + profile.learner_instance_type if resource_profile == "small-node" else "ml.p5.48xlarge")
        if not learner_instance_type.startswith("ml."):
            raise ValueError("HyperPod learner_instance_type must start with ml.")
        profile = resource_profiles.profile(resource_profile, learner_instance_type.removeprefix("ml."))
        num_rollout_workers = num_rollout_workers if num_rollout_workers is not None else (
            profile.rollout_workers if resource_profile == "small-node" else 8)
        if num_rollout_workers < 1:
            raise ValueError("num_rollout_workers must be positive")
        if on_demand:
            if num_rollout_workers > 16:
                raise ValueError("on-demand learner supports at most 16 rollout workers")
            envs_per_worker = envs_per_worker or ("2" if resource_profile == "small-node" else "8")
            if not str(envs_per_worker).isdigit() or int(envs_per_worker) < 1:
                raise ValueError("on-demand envs_per_worker must be positive")
            if val_check_interval and int(val_check_interval) > 0:
                raise ValueError("on-demand learner uses separate checkpoint evaluation")
        if resource_profile == "small-node":
            if is_eval:
                raise ValueError("small-node is a PPO training profile; use full for evaluation")
            if num_rollout_workers != 2:
                raise ValueError("small-node requires two rollout workers")
            if training_plan_arn:
                raise ValueError("small-node uses on-demand G instances without a training plan")
            envs_per_worker = envs_per_worker or "2"
            max_epochs = max_epochs or "1"
        if is_eval and (train_run_id or max_epochs):
            raise ValueError("train_run_id and max_epochs apply only to training")
        if max_epochs is not None and (not str(max_epochs).isdigit() or int(max_epochs) < 1):
            raise ValueError("max_epochs must be a positive integer")
        if resource_profile == "small-node" and (
                not str(envs_per_worker).isdigit() or int(envs_per_worker) < 1):
            raise ValueError("small-node envs_per_worker must be a positive integer")

        # Reject an empty image_uri at synth instead of writing a blank image
        # reference into the RayCluster manifest.
        if not image_uri:
            raise ValueError(
                "GR00TRLHyperPodEKSStack requires a non-empty image_uri (prefer a digest: "
                "<acct>.dkr.ecr.<region>.amazonaws.com/gr00t-rl-unified@sha256:<digest>). "
                "Pass --context image_uri=... (e.g. the pre-built training image)."
            )

        for name, value in (
            ("fsx_subnet_id", fsx_subnet_id),
            ("kubernetes_version", kubernetes_version),
            ("hyperpod_ami_id", hyperpod_ami_id),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f"HyperPod compute requires --context {name}=... . "
                    "Pin the private FSx subnet, Kubernetes minor, and a compatible "
                    "regional AMI on every deploy, including create_hyperpod_cluster=false."
                )
        if kubernetes_version not in KUBECTL_LAYERS:
            raise ValueError(
                f"kubernetes_version={kubernetes_version!r} is not supported. "
                f"Choose one of: {sorted(KUBECTL_LAYERS)}. Adding a newer minor means "
                "adding its aws-cdk.lambda-layer-kubectl-vNN dependency as well."
            )
        k8s_version, k8s_layer_cls = KUBECTL_LAYERS[kubernetes_version]
        kuberay_version = platform_config.kuberay_version(kuberay_version)

        # ==============================================================
        # region 1. Import existing VPC and S3 data bucket  (mirrors eks region 1)
        # ==============================================================
        vpc = ec2.Vpc.from_lookup(self, "VPC", vpc_id=vpc_id)
        data_bucket = s3.Bucket.from_bucket_name(
            self, "DataBucket", s3_data_bucket
        )
        # endregion

        # ==============================================================
        # region 2. EKS Cluster  (mirrors eks region 2)
        # ==============================================================
        # authentication_mode=API_AND_CONFIG_MAP is required so HyperPod nodes can
        # join via an EKS access entry (HyperPod supports API / API_AND_CONFIG_MAP;
        # see sagemaker-hyperpod-eks-prerequisites).
        masters_role = iam.Role(
            self,
            "ClusterAdminRole",
            assumed_by=iam.AccountRootPrincipal(),
            role_name=f"gr00t-rl-hyperpod-eks-admin-{Stack.of(self).region}",
        )

        cluster = eks.Cluster(
            self,
            "TrainingCluster",
            cluster_name="gr00t-rl-hyperpod-eks",
            version=k8s_version,
            kubectl_layer=k8s_layer_cls(self, "KubectlLayer"),
            default_capacity=0,
            vpc=vpc,
            vpc_subnets=[
                ec2.SubnetSelection(subnet_type=ec2.SubnetType.PRIVATE_WITH_EGRESS)
            ],
            masters_role=masters_role,
            authentication_mode=eks.AuthenticationMode.API_AND_CONFIG_MAP,
        )
        # endregion

        # ==============================================================
        # region 3. FSx for Lustre security group  (mirrors eks region 3)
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
        fsx_self_ingress_988 = ec2.CfnSecurityGroupIngress(
            self, "FsxSelfIngress988",
            group_id=fsx_sg.attr_group_id,
            ip_protocol="tcp", from_port=988, to_port=988,
            source_security_group_id=fsx_sg.attr_group_id,
            description="Lustre MGS/MGC (self)",
        )
        fsx_self_ingress_1018 = ec2.CfnSecurityGroupIngress(
            self, "FsxSelfIngress1018",
            group_id=fsx_sg.attr_group_id,
            ip_protocol="tcp", from_port=1018, to_port=1023,
            source_security_group_id=fsx_sg.attr_group_id,
            description="Lustre OST/MDT (self)",
        )
        # Preserve cluster-SG Lustre access for EKS nodes. The equivalent inline
        # ingress rules already exist above; standalone duplicates are rejected.
        fsx_sg_id = fsx_sg.attr_group_id

        # HyperPod EFA health checks require self-referencing ingress and egress.
        # Keep both egress resources below: CloudFormation can remove a security
        # group's default outbound rule when explicit egress is introduced.
        # The cluster group also serves kubectl/provider Lambdas and GPU nodes,
        # which need outbound access to AWS APIs and runtime dependencies.
        # Declaring all-outbound explicitly preserves that access alongside the
        # self-referencing EFA rule. A CIDR rule alone does not satisfy the EFA
        # self-reference requirement.
        all_outbound = ec2.CfnSecurityGroupEgress(
            self, "HyperPodClusterSgAllOutbound",
            group_id=cluster.cluster_security_group_id,
            ip_protocol="-1",
            cidr_ip="0.0.0.0/0",
            description="Restore default all-outbound (EC2 drops it once any explicit egress is added)",
        )
        efa_self_egress = ec2.CfnSecurityGroupEgress(
            self, "HyperPodEfaSelfEgress",
            group_id=cluster.cluster_security_group_id,
            ip_protocol="-1",
            destination_security_group_id=cluster.cluster_security_group_id,
            description="Mandatory self-referencing egress for EFA (p5 32-interface)",
        )
        self._efa_self_egress = efa_self_egress
        # CloudFormation deletes in reverse dependency order. Kubectl resources
        # and the HyperPod cluster depend on both rules so their deletion can
        # finish while the provider and nodes still have outbound access.
        self._sg_egress_rules = [all_outbound, efa_self_egress]
        # endregion

        # ==============================================================
        # region 4. FSx for Lustre filesystem + DRA  (mirrors eks region 4)
        # ==============================================================
        # Pin FSx, the learner, and the default rollout placement.
        # A rollout_subnet_ids override can place only rollout in another AZ.
        # With a training plan, the FSx/learner subnet must match the reserved AZ.
        fsx_subnet = ec2.Subnet.from_subnet_id(self, "FsxSubnet", fsx_subnet_id)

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
        # FSx validates Lustre connectivity during creation. A reference to the
        # security group does not wait for these separately declared rules.
        # Keep them installed until after the filesystem has been deleted too.
        lustre_fs.node.add_dependency(fsx_self_ingress_988, fsx_self_ingress_1018)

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
        # Data repository association behavior to rely on (per the FSx documentation):
        #
        # 1. Auto-export is not a live mirror. A file's content reaches S3 only after
        #    the file is closed. TensorBoard event files stay open for the life of a
        #    run, so they do not appear in S3 while it is in flight. Read live metrics
        #    from the FSx mount. Checkpoints are unaffected: torch.save closes the file.
        #
        # 2. Deleting the filesystem or the association discards any export backlog.
        #    Wait for the CloudWatch metric AgeOfOldestQueuedMessage (dimension
        #    AutoExport) to reach zero before `cdk destroy`, or the tail of a run
        #    never reaches S3.
        #
        # 3. Bidirectional sync has no defined write precedence. If the same file is
        #    modified in S3 and on FSx, either side may overwrite the other. Edit
        #    FSx-mounted files from the FSx side only; auto-import has no per-object
        #    readiness signal, so writing a config to S3 and waiting for it races.
        #
        # 4. Attaching an association disables FSx filesystem backups. S3 is the
        #    durable copy of this filesystem.
        # endregion

        # ==============================================================
        # region 5. HyperPod instance-group compute  (replaces eks region 5)
        # ==============================================================
        # This stack defines no EKS node groups for GPU compute. HyperPod owns the
        # worker instance lifecycle (its AMI and node recovery). Capacity comes
        # from a Flexible Training Plan (learner) and on-demand (rollout).

        # HyperPod instance execution role: must carry
        # AmazonSageMakerClusterInstanceRolePolicy (S3 scoped to sagemaker-* buckets).
        hyperpod_execution_role = iam.Role(
            self,
            "HyperPodInstanceRole",
            assumed_by=iam.ServicePrincipal("sagemaker.amazonaws.com"),
            role_name=f"gr00t-rl-hyperpod-instance-{Stack.of(self).region}",
            managed_policies=[
                iam.ManagedPolicy.from_aws_managed_policy_name(
                    "AmazonSageMakerClusterInstanceRolePolicy"
                ),
                # VPC CNI (aws-node) ENI/IP management. The HyperPod instance role does
                # not include it by default. Without it aws-node crash-loops at
                # "Checking for IPAM connectivity", every pod sandbox fails with
                # "failed to find plugin aws-cni", and no GPU becomes allocatable.
                iam.ManagedPolicy.from_aws_managed_policy_name("AmazonEKS_CNI_Policy"),
                # ECR pull. AmazonSageMakerClusterInstanceRolePolicy grants no ecr:*
                # actions, so without this every image pull (EKS add-on images, the
                # device plugins and the training image) fails with
                # "no basic auth credentials" and pods stay in ImagePullBackOff.
                iam.ManagedPolicy.from_aws_managed_policy_name(
                    "AmazonEC2ContainerRegistryReadOnly"
                ),
            ],
        )
        # Custom-VPC permissions. EKS-orchestrated HyperPod requires a VPC config, and
        # SageMaker uses this role to resolve the VPC's subnets and manage ENIs.
        # AmazonSageMakerClusterInstanceRolePolicy has no EC2 access, so without these
        # actions cluster creation fails with "Unable to retrieve subnets". The action
        # list follows the AWS documentation ("Additional permissions for using
        # SageMaker HyperPod with Amazon VPC").
        # This is a standalone iam.Policy, not add_to_policy, so that the HyperPod
        # cluster can depend on it. SageMaker deletes the cluster's ENIs asynchronously
        # with this role; the dependency makes CloudFormation delete the cluster before
        # the policy, so ec2:DeleteNetworkInterface stays available until the ENIs are
        # gone. Otherwise cluster deletion can hang.
        hyperpod_vpc_eni_policy = iam.Policy(
            self,
            "HyperPodVpcEniPolicy",
            roles=[hyperpod_execution_role],
            statements=[
                iam.PolicyStatement(
                    effect=iam.Effect.ALLOW,
                    actions=[
                        "ec2:CreateNetworkInterface",
                        "ec2:CreateNetworkInterfacePermission",
                        "ec2:DeleteNetworkInterface",
                        "ec2:DeleteNetworkInterfacePermission",
                        "ec2:DetachNetworkInterface",
                        "ec2:DescribeNetworkInterfaces",
                        "ec2:DescribeVpcs",
                        "ec2:DescribeDhcpOptions",
                        "ec2:DescribeSubnets",
                        "ec2:DescribeSecurityGroups",
                        "ec2:DescribeAvailabilityZones",
                    ],
                    resources=["*"],
                )
            ],
        )
        # S3 read for the lifecycle scripts. AmazonSageMakerClusterInstanceRolePolicy
        # grants S3 read only to buckets named "sagemaker-*", so node bootstrap needs
        # explicit read access to the lifecycle prefix of the data bucket to fetch
        # on_create.sh.
        hyperpod_execution_role.add_to_policy(
            iam.PolicyStatement(
                effect=iam.Effect.ALLOW,
                actions=["s3:GetObject", "s3:ListBucket"],
                resources=[
                    f"arn:aws:s3:::{s3_data_bucket}",
                    f"arn:aws:s3:::{s3_data_bucket}/hyperpod/lifecycle/*",
                ],
            )
        )

        # EKS access entry so HyperPod nodes (assuming the execution role) can
        # register as Kubernetes worker nodes. The HYPERPOD_LINUX access-entry type
        # is the purpose-built node-join mechanism.
        hyperpod_access_entry = eks.AccessEntry(
            self,
            "HyperPodAccessEntry",
            cluster=cluster,
            principal=hyperpod_execution_role.role_arn,
            access_entry_type=eks.AccessEntryType.HYPERPOD_LINUX,
            access_policies=[],
        )
        # endregion

        # ==============================================================
        # region 6. FSx CSI driver addon (IRSA)  (mirrors eks region 6)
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

        # ==============================================================
        # Managed add-on versions change with the selected Kubernetes minor.
        # Existing self-managed installations need an explicit adoption review.
        eks_platform.core_addons(self, cluster, kubernetes_version)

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
        # region 6.5. CloudWatch Container Insights — durable pod/application logs
        # ==============================================================
        # On by default; disable with --context enable_cloudwatch_logs=false. The
        # amazon-cloudwatch-observability add-on ships pod stdout/stderr to CloudWatch
        # (/aws/containerinsights/<cluster>/application), where it outlives the cluster.
        # The agent runs on HyperPod instance-group nodes, so it authenticates with the
        # HyperPod instance execution role; CloudWatchAgentServerPolicy is attached there.
        # LogRetention sets 30-day retention without making the log groups stack-owned,
        # so a redeploy does not collide with groups that already exist.
        if enable_cloudwatch_logs:
            hyperpod_execution_role.add_managed_policy(
                iam.ManagedPolicy.from_aws_managed_policy_name(
                    "CloudWatchAgentServerPolicy"
                )
            )
            eks.CfnAddon(
                self,
                "CloudWatchObservabilityAddon",
                addon_name="amazon-cloudwatch-observability",
                addon_version=platform_config.addon_version(kubernetes_version, "amazon-cloudwatch-observability"),
                cluster_name=cluster.cluster_name,
                resolve_conflicts="OVERWRITE",
            )
            for _suffix in ("application", "host", "dataplane"):
                logs.LogRetention(
                    self,
                    f"CILogRetention{_suffix.capitalize()}",
                    log_group_name=f"/aws/containerinsights/gr00t-rl-hyperpod-eks/{_suffix}",
                    retention=logs.RetentionDays.ONE_MONTH,
                )
        # endregion

        # ==============================================================
        # region 7. NVIDIA device plugin  (omitted; compare eks region 7)
        # ==============================================================
        # Not installed here. On HyperPod the NVIDIA driver ships with the AMI, and
        # the GPU/EFA device plugins come from the HyperPod dependencies Helm chart
        # that deploy-hyperpod-eks.sh installs. A second nvidia-device-plugin would
        # conflict with it.
        # endregion

        # ==============================================================
        # region 8. KubeRay operator Helm chart  (mirrors eks region 8)
        # ==============================================================
        kuberay_chart = eks_platform.kuberay(
            self, cluster, kuberay_version, dependencies=self._sg_egress_rules,
        )
        # endregion

        # ==============================================================
        # region 9. Training namespace  (mirrors eks region 9)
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
        # region 10. FSx StorageClass + PV + PVC  (mirrors eks region 10)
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
        # region 10b. Entrypoint ConfigMap  (same as eks region 10b)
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

        # Make CloudFormation delete every kubectl-managed resource before the
        # cluster security-group egress rules (see region 3). If the rules went
        # first, the kubectl provider Lambda would lose outbound access and stack
        # deletion would stall on the Kubernetes resources.
        for _kubectl_res in (
            kuberay_chart, training_ns, fsx_sc, fsx_pv, fsx_pvc, entrypoint_cm,
        ):
            for _egress in self._sg_egress_rules:
                _kubectl_res.node.add_dependency(_egress)

        # ==============================================================
        # region HP. SageMaker HyperPod CfnCluster (no eks counterpart)
        # ==============================================================
        # Two instance groups carry the node-role labels that the RayCluster manifest
        # selects on. Learner capacity comes from a Flexible Training Plan when
        # training_plan_arn is set; rollout is on-demand (the HyperPod default when
        # no training plan or capacity requirement is given).
        #
        # Deep health checks are disabled in both modes because this topology cannot
        # pass them:
        # - Eval uses single-GPU nodes. "InstanceStress" runs a diagnostic pod that
        #   reserves the node's only GPU, leaving the Ray pod Pending, and
        #   "InstanceConnectivity" has no peer node in a one-node group.
        # - Train has a single learner node (no connectivity peer), and EFA cannot
        #   span Availability Zones when rollout_subnet_ids places rollout elsewhere.
        #   The workload uses NCCL over TCP (NCCL_IB_DISABLE=1) and does not use EFA.
        # A failing check keeps the node-health taint in place, which also blocks
        # system pods, and can put nodes into a replacement loop.
        # The value must be None (property omitted): SageMaker rejects an empty list.
        DEEP_HEALTH_CHECKS = None

        # Every instance group on an EKS-orchestrated cluster requires a
        # LifeCycleConfig; creation fails without one. It points at the S3 prefix
        # holding on_create.sh, which deploy-hyperpod-eks.sh uploads (see
        # hyperpod_lifecycle/on_create.sh). The HYPERPOD_LINUX access entry handles
        # node join, so the script only needs to exit successfully.
        lifecycle_config = sagemaker.CfnCluster.ClusterLifeCycleConfigProperty(
            source_s3_uri=f"s3://{s3_data_bucket}/hyperpod/lifecycle",
            on_create="on_create.sh",
        )

        # The first instance group hosts the Ray head pod. In train mode it is the
        # learner, whose capacity can come from a Flexible Training Plan. In eval mode
        # the head pod needs one GPU and selects node-role=eval-learner, so the group
        # becomes a single on-demand node of the rollout instance type with that
        # label and no training plan.
        if is_eval:
            head_group_name = "eval-learner"
            head_instance_type = rollout_instance_type
            head_node_role = "eval-learner"
            head_training_plan_arn = None
        else:
            head_group_name = "learner"
            head_instance_type = learner_instance_type
            head_node_role = "learner"
            head_training_plan_arn = training_plan_arn

        # The required AMI pin applies to both groups, keeping the driver and
        # kubelet configuration consistent across head and rollout.
        learner_group = sagemaker.CfnCluster.ClusterInstanceGroupProperty(
            instance_group_name=head_group_name,
            instance_type=head_instance_type,
            instance_count=0 if on_demand else 1,
            min_instance_count=0 if on_demand else None,
            execution_role=hyperpod_execution_role.role_arn,
            life_cycle_config=lifecycle_config,
            on_start_deep_health_checks=DEEP_HEALTH_CHECKS,
            image_id=hyperpod_ami_id,
            kubernetes_config=sagemaker.CfnCluster.ClusterKubernetesConfigProperty(
                labels={"node-role": head_node_role},
            ),
            # Flexible Training Plan created separately with create-training-plan.
            # None means on-demand capacity; always None in eval mode.
            training_plan_arn=head_training_plan_arn,
        )

        # Optional cross-AZ rollout placement. On-demand rollout capacity can be
        # unavailable in the FSx AZ while another AZ has it. When rollout_subnet_ids
        # is set, only the rollout group moves to those subnets; the learner group
        # and the cluster-level vpc_config stay on the FSx subnet, and rollout nodes
        # mount the single-AZ filesystem across AZs. Security groups are VPC-wide, so
        # the same groups apply. Unset leaves override_vpc_config as None.
        rollout_override_vpc = None
        if rollout_subnet_ids:
            _rollout_subnets = [s.strip() for s in rollout_subnet_ids.split(",") if s.strip()]
            rollout_override_vpc = sagemaker.CfnCluster.VpcConfigProperty(
                security_group_ids=[cluster.cluster_security_group_id, fsx_sg_id],
                subnets=_rollout_subnets,
            )

        rollout_group = sagemaker.CfnCluster.ClusterInstanceGroupProperty(
            instance_group_name="rollout",
            instance_type=rollout_instance_type,
            instance_count=0 if on_demand else num_rollout_workers,
            min_instance_count=0 if on_demand else None,
            execution_role=hyperpod_execution_role.role_arn,
            life_cycle_config=lifecycle_config,
            on_start_deep_health_checks=DEEP_HEALTH_CHECKS,
            image_id=hyperpod_ami_id,
            kubernetes_config=sagemaker.CfnCluster.ClusterKubernetesConfigProperty(
                labels={"node-role": "rollout"},
            ),
            # None means the rollout group inherits the cluster-level FSx subnet.
            override_vpc_config=rollout_override_vpc,
            # No training_plan_arn or capacity requirement, so rollout is on-demand.
            # Only the learner group can attach a training plan in this stack.
        )

        # Two-phase deploy ordering. SageMaker checks when the HyperPod cluster is
        # created that the EKS cluster already has the HyperPod dependencies Helm
        # chart installed; otherwise creation fails with "missing one or more
        # required dependencies". The chart is installed by the deploy script, which
        # needs the EKS cluster to exist first. create_hyperpod_cluster therefore
        # gates this resource: phase 1 (False) builds EKS, FSx, KubeRay and the
        # RayCluster; the script installs the chart; phase 2 (True) adds the HyperPod
        # cluster. The cluster-ARN output is gated the same way.
        hyperpod_cluster = None
        if create_hyperpod_cluster:
            hyperpod_cluster = sagemaker.CfnCluster(
                self,
                "HyperPodCluster",
                cluster_name="gr00t-rl-hyperpod",
                orchestrator=sagemaker.CfnCluster.OrchestratorProperty(
                    eks=sagemaker.CfnCluster.ClusterOrchestratorEksConfigProperty(
                        cluster_arn=cluster.cluster_arn,
                    ),
                ),
                instance_groups=[learner_group, rollout_group],
                node_recovery="Automatic",
                node_provisioning_mode="Continuous",
                vpc_config=sagemaker.CfnCluster.VpcConfigProperty(
                    security_group_ids=[
                        cluster.cluster_security_group_id,
                        fsx_sg_id,
                    ],
                    subnets=[fsx_subnet.subnet_id],
                ),
            )
            # HyperPod nodes need the EKS cluster reachable and the access entry present
            # before they can register.
            hyperpod_cluster.node.add_dependency(hyperpod_access_entry)
            # The on-demand head's scoped IAM policy references the HyperPod ARN.
            # Its EKS ARN/access entry already establish the required cluster
            # dependency; a blanket construct dependency would create a cycle.
            if not on_demand:
                hyperpod_cluster.node.add_dependency(cluster)
            # Depend on the VPC/ENI policy so the permissions exist before the cluster
            # is created and outlive its asynchronous ENI cleanup on deletion (see the
            # policy definition above).
            hyperpod_cluster.node.add_dependency(hyperpod_vpc_eni_policy)
            # Depend on both egress rules. The EFA self-egress rule must exist before
            # the cluster provisions EFA interfaces, and all-outbound must be in place
            # before nodes start and remain until cluster deletion, which needs the
            # AWS APIs, has finished.
            for _egress in self._sg_egress_rules:
                hyperpod_cluster.node.add_dependency(_egress)
        # endregion

        # ==============================================================
        # region 11. RayCluster CR  (mirrors eks region 11, plus a toleration)
        # ==============================================================
        # Head and worker pods tolerate the sagemaker.amazonaws.com/node-health-status
        # taint that HyperPod applies to faulted nodes. It has no effect on healthy
        # nodes, where pods schedule by node-role label as on the eks path.
        HEALTH_TAINT_TOLERATION = {
            "key": "sagemaker.amazonaws.com/node-health-status",
            "operator": "Equal",
            "value": "Unschedulable",
            "effect": "NoSchedule",
        }

        train_head_pod = {
            "num_gpus": str(profile.learner_gpus),
            "node_role": "learner",
            "requests": {
                "cpu": profile.cpu_request,
                "memory": profile.memory_request,
                "nvidia.com/gpu": str(profile.learner_gpus),
            },
            "limits": {
                "cpu": profile.cpu_limit,
                "nvidia.com/gpu": str(profile.learner_gpus),
            },
            "num_rollout_workers_env_value": str(num_rollout_workers),
            # Each optional variable is emitted only when its input is set; the
            # entrypoint applies its own default otherwise. MODEL_PATH, for example,
            # points training at another base model such as
            # /mnt/fsx/models/GR00T-N1.5-3B_Assemble_Trocar.
            "extra_env": [
                *([{"name": "TRAIN_RUN_ID", "value": train_run_id},
                   {"name": "TRAIN_HOLD_AFTER_EXIT", "value": "true"}] if train_run_id else []),
                *([{"name": "LEARNER_GPUS", "value": str(profile.learner_gpus)},
                   {"name": "MICRO_BATCH_SIZE", "value": str(profile.micro_batch_size)},
                   {"name": "SAVE_INTERVAL", "value": "1"},
                   *([] if train_run_id else [{"name": "TRAIN_HOLD_AFTER_EXIT", "value": "true"}])]
                  if resource_profile == "small-node" else []),
                *([{"name": "MAX_EPOCHS", "value": str(max_epochs)}] if max_epochs else []),
                *([{"name": "MODEL_PATH", "value": model_path}] if model_path else []),
                # Optional in-training evaluation cadence. Unset leaves the
                # entrypoint's VAL_CHECK_INTERVAL at -1 (off).
                *([{"name": "VAL_CHECK_INTERVAL", "value": str(val_check_interval)}] if val_check_interval else []),
                # Environments per rollout worker pod (total_num_envs =
                # num_rollout_workers * ENVS_PER_WORKER); the entrypoint default is 32.
                # Lower it (for example 8) when the rollout policy shares the worker's
                # 46 GiB L40S GPU with the simulator: 32 environments per GPU runs out
                # of GPU memory in the policy's first action batch.
                *([{"name": "ENVS_PER_WORKER", "value": str(envs_per_worker)}] if envs_per_worker else []),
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
            ],
            "worker_replicas": num_rollout_workers,
        }
        head_pod_shape = eval_head_pod if is_eval else train_head_pod

        eval_runtime = EvalRuntime(
            self, cluster, training_ns, enabled=is_eval, stage=eval_success_stage,
            gate_timeout=eval_start_gate_timeout,
            run_id=eval_run_id, bucket=s3_data_bucket, image=image_uri, backend="hyperpod-eks",
        )
        on_demand_runtime = OnDemandRuntime(
            self, cluster, training_ns, enabled=on_demand, subnet=fsx_subnet,
            enable_cloudwatch_logs=enable_cloudwatch_logs,
            control_node_ami_release=control_node_ami_release,
            kubernetes_version=kubernetes_version,
            hyperpod_cluster=hyperpod_cluster, hyperpod_role=hyperpod_execution_role,
            settings={
                "image_uri": image_uri, "image_id": hyperpod_ami_id,
                "learner_instance_type": learner_instance_type,
                "rollout_instance_type": rollout_instance_type,
                "learner_gpus": profile.learner_gpus,
                "rollout_workers": num_rollout_workers,
                "envs_per_worker": int(envs_per_worker or "8") if on_demand else None,
                "micro_batch_size": profile.micro_batch_size,
                "model_path": model_path or "/mnt/fsx/models/GR00T-N1.5-RL-Rheo-AssembleTrocar",
                "task_description": task_description,
            },
        )

        def configure_runtime(manifest):
            return on_demand_runtime.configure(eval_runtime.configure(manifest))

        raycluster = cluster.add_manifest(
            "RayClusterTraining",
            configure_runtime({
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
                                "tolerations": [HEALTH_TAINT_TOLERATION],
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
                                                # Expose the graphics/Vulkan driver capabilities that
                                                # Isaac Sim's RTX renderer (cameras) needs. This does
                                                # not make an unsupported host driver work: the AMI
                                                # selected by hyperpod_ami_id must carry an NVIDIA
                                                # driver that Isaac Sim supports, or the renderer
                                                # crashes at stage creation.
                                                "name": "NVIDIA_DRIVER_CAPABILITIES",
                                                "value": "all",
                                            },
                                            {
                                                # entrypoint-eks.sh puts this in the results
                                                # directory name (<config>_hyperpod-eks_<mode>/)
                                                # to distinguish HyperPod runs from eks runs.
                                                "name": "COMPUTE_BACKEND",
                                                "value": "hyperpod-eks",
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
                                            "sizeLimit": profile.shm if not is_eval else "128Gi",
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
                                    "tolerations": [HEALTH_TAINT_TOLERATION],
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
                                                # Keep KubeRay's --block on the worker; only the head strips
                                                # it. With --block, `ray start` exits when the head restarts
                                                # with a new GCS, so KubeRay recreates the worker and it joins
                                                # the current head. Without it the worker would stay attached
                                                # to the old GCS and the head would wait for nodes that never
                                                # arrive. The worker runs nothing after `ray start`.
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
                                                    # Graphics/Vulkan driver capabilities for Isaac Sim
                                                    # on the rollout worker (see the head container).
                                                    "name": "NVIDIA_DRIVER_CAPABILITIES",
                                                    "value": "all",
                                                },
                                                {
                                                    "name": "COMPUTE_BACKEND",
                                                    "value": "hyperpod-eks",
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
            }),
        )
        for resource in eval_runtime.dependencies:
            raycluster.node.add_dependency(resource)
            for rule in self._sg_egress_rules:
                resource.node.add_dependency(rule)

        # Same teardown-ordering guard as the other kubectl resources above.
        for _egress in self._sg_egress_rules:
            raycluster.node.add_dependency(_egress)

        # endregion

        # ==============================================================
        # region 12. CDK dependency ordering  (mirrors eks region 12; no nvidia_chart)
        # ==============================================================
        raycluster.node.add_dependency(kuberay_chart)
        raycluster.node.add_dependency(fsx_pvc)
        raycluster.node.add_dependency(training_ns)
        raycluster.node.add_dependency(entrypoint_cm)
        on_demand_runtime.dependencies(raycluster, self._sg_egress_rules)
        # endregion

        # ==============================================================
        # region 13. CfnOutputs  (mirrors eks region 13, + HyperPod outputs)
        # ==============================================================
        CfnOutput(
            self,
            "ClusterName",
            value=cluster.cluster_name,
            description="EKS cluster name (HyperPod orchestrator)",
        )
        CfnOutput(
            self,
            "ClusterEndpoint",
            value=cluster.cluster_endpoint,
            description="EKS cluster API endpoint",
        )
        if hyperpod_cluster is not None:
            CfnOutput(
                self,
                "HyperPodClusterArn",
                value=hyperpod_cluster.attr_cluster_arn,
                description="SageMaker HyperPod cluster ARN",
            )
        CfnOutput(
            self,
            "HyperPodExecutionRoleArn",
            value=hyperpod_execution_role.role_arn,
            description="HyperPod instance-group execution role ARN",
        )
        CfnOutput(
            self,
            "LearnerInstanceGroup",
            value=(
                f"{head_instance_type} x1 (node-role={head_node_role}, training-plan)"
                if training_plan_arn and not is_eval
                else f"{head_instance_type} x1 (node-role={head_node_role}, on-demand)"
            ),
            description=(
                "HyperPod eval-learner instance group (g6e, no p5)"
                if is_eval
                else "HyperPod learner instance group"
            ),
        )
        CfnOutput(
            self,
            "RolloutInstanceGroup",
            value=f"{rollout_instance_type} x{num_rollout_workers} (node-role=rollout, on-demand)",
            description="HyperPod rollout instance group",
        )
        CfnOutput(
            self,
            "TrainingPlanArn",
            value=training_plan_arn or "(none — learner runs on-demand)",
            description="Flexible Training Plan ARN attached to the learner group",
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
