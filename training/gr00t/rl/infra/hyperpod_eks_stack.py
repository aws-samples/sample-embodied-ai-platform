"""SageMaker HyperPod-on-EKS CDK stack for GR00T RL heterogeneous training.

This is the THIRD, ADDITIVE compute backend (`compute_backend=hyperpod-eks`),
alongside `batch-mnp`, `sagemaker`, and `eks`. It is a DELTA from
`EKSKubeRayStack` (eks_kuberay_stack.py), but is a fully independent stack:
by design it NEVER imports EKSKubeRayStack, so the
existing `eks` flow stays byte-for-byte untouched. Construct duplication is the
accepted cost of that isolation.

What HyperPod-on-EKS changes vs the `eks` path:
  - Compute is provisioned by a SageMaker HyperPod ``CfnCluster`` (L1) whose
    ``orchestrator.eks.cluster_arn`` points at this stack's EKS cluster. HyperPod
    launches its own DLAMI-backed EC2 instances and registers them as ordinary
    EKS worker nodes (region 5's self-managed capacity-block / on-demand
    nodegroups are GONE).
  - Two instance groups: a training-plan-backed ``ml.p5.48xlarge`` learner and an
    on-demand ``ml.g6e.8xlarge`` rollout fleet. Both carry ``node-role`` labels via
    ``kubernetes_config.labels`` so the RayCluster manifest schedules
    UNCHANGED.
  - ``node_recovery="Automatic"`` + ``node_provisioning_mode="Continuous"`` give
    self-healing nodes.
  - The NVIDIA driver + GPU/EFA device plugins come from the HyperPod DLAMI + the
    mandatory HyperPod Helm chart, so the `eks` path's self-installed
    nvidia-device-plugin (region 7) is NOT installed here.
  - The RayCluster head + worker pods gain a toleration for the
    ``sagemaker.amazonaws.com/node-health-status`` taint — the single
    manifest addition vs the `eks` path; it only bites on faulted nodes.

STATUS: validated end-to-end on a real deploy — PPO training ran from an SFT base
across a p5 learner + a cross-AZ g6e rollout fleet, wrote periodic checkpoints to
FSx, and a checkpoint was then evaluated in ``mode=eval``.

PREREQUISITES (deploy fails without these — all are one-time, human-gated):
  1. HyperPod "for cluster usage" service quotas must be > 0 in your region. They
     start at 0.0 and are SEPARATE from ordinary EC2 quotas:
       ``ml.p5.48xlarge for cluster usage``   (needed only for an on-demand learner)
       ``ml.g6e.8xlarge for cluster usage``   (needed for the rollout fleet)
     The g6e one typically needs a support case.
  2. The mandatory HyperPod dependencies Helm chart must be installed into
     ``kube-system``. It is auto-installed only by the CloudFormation/console path,
     NOT by the CDK/API path, so it is a step in ``deploy-hyperpod-eks.sh`` and is
     deliberately NOT wired through CDK. Without it, nodes join but have no GPU/EFA
     device plugins or health agent and never become schedulable.
  3. Every instance group needs a LifeCycleConfig ``on_create.sh`` on S3 (mandatory
     for EKS-orchestrated clusters). A minimal succeed-and-exit script suffices; the
     deploy script stages one.

CAPACITY MODEL (hybrid, and the reason this backend exists): ``ml.p5.48xlarge`` is
Flexible-Training-Plan eligible, so the learner can hold reserved capacity instead of
fighting for on-demand H100s. ``ml.g6e.8xlarge`` is NOT plan-eligible, so the rollout
fleet is on-demand. A single reservation covering the whole heterogeneous cluster is
not achievable today — a documented limitation, not an oversight.

Deploy — use ``deploy-hyperpod-eks.sh`` (it enforces the ordering above and is
dry-run by default). The equivalent raw synth/deploy is:
  cdk deploy --context compute_backend=hyperpod-eks \\
    --context vpc_id=<your-vpc-id> \\
    --context s3_data_bucket=<your-s3-bucket> \\
    --context image_uri=<your-account>.dkr.ecr.<region>.amazonaws.com/<your-repo>:<tag> \\
    --context training_plan_arn=<arn-of-flexible-training-plan-for-learner>
  # omit training_plan_arn => the learner falls back to on-demand.

TEARDOWN: ``aws sagemaker delete-cluster --cluster-name <name>`` BEFORE
``cdk destroy``. Deleting the stack while the HyperPod cluster still exists can hang
for hours (the cluster deletes its VPC ENIs asynchronously using the execution role,
so CFN must not remove that role's EC2 permissions first — hence the explicit
policy + ``add_dependency`` in this stack).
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
from aws_cdk.lambda_layer_kubectl_v31 import KubectlV31Layer
from aws_cdk.lambda_layer_kubectl_v32 import KubectlV32Layer
from aws_cdk.lambda_layer_kubectl_v33 import KubectlV33Layer
from aws_cdk.lambda_layer_kubectl_v34 import KubectlV34Layer
from aws_cdk.lambda_layer_kubectl_v35 import KubectlV35Layer
from constructs import Construct

# Label that pins the FSx helper pod to non-HyperPod capacity. Must stay in sync with
# the nodeSelector in infra/fsx-helper-pod.yaml — placement is enforced affirmatively,
# because healthy HyperPod nodes are untainted and would otherwise accept the pod.
FSX_HELPER_LABEL_KEY = "workload.i4h/fsx-helper"
FSX_HELPER_LABEL_VALUE = "true"


# EKS control-plane version -> (CDK enum, matching kubectl Lambda-layer class).
#
# The kubectl layer is NOT cosmetic. Every CDK-managed Kubernetes object in this
# stack (namespace, StorageClass, PV/PVC, entrypoint ConfigMap, RayCluster, the
# KubeRay Helm release) is applied by a Lambda running this layer's kubectl binary.
# AWS supports kubectl only within ONE minor of the control plane, so if the cluster
# is upgraded past the pinned layer, later manifest updates -- AND TEARDOWN, which
# also shells out to kubectl -- start failing. A stack pinned to 1.31 against a 1.35
# cluster is the documented way to strand a stack in DELETE_FAILED.
#
# Upgrading a live cluster is one minor at a time; bump kubernetes_version in step
# with it so the layer follows the control plane.
KUBECTL_LAYERS = {
    "1.31": (eks.KubernetesVersion.V1_31, KubectlV31Layer),
    "1.32": (eks.KubernetesVersion.V1_32, KubectlV32Layer),
    "1.33": (eks.KubernetesVersion.V1_33, KubectlV33Layer),
    "1.34": (eks.KubernetesVersion.V1_34, KubectlV34Layer),
    "1.35": (eks.KubernetesVersion.V1_35, KubectlV35Layer),
}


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
        num_rollout_workers: int = 8,
        fsx_capacity_gib: int = 1200,
        # Pins FSx + every instance group to ONE subnet/AZ. Mandatory when the learner
        # draws on an AZ-scoped Flexible Training Plan (see region 4).
        fsx_subnet_id: str = None,
        # EKS control-plane minor. Default "1.31" keeps synth byte-identical to the
        # validated stack. Must be a key of KUBECTL_LAYERS so the kubectl Lambda layer
        # tracks the control plane (see the map's comment).
        kubernetes_version: str = "1.31",
        learner_instance_type: str = "ml.p5.48xlarge",
        rollout_instance_type: str = "ml.g6e.8xlarge",
        # Non-HyperPod capacity for the FSx helper pod (region 4b). Created at
        # desired=0 so it is free between runs; eval-checkpoint.sh scales it.
        utility_instance_type: str = "m5.large",
        training_plan_arn: str = None,
        create_hyperpod_cluster: bool = True,
        hyperpod_ami_id: str = None,
        mode: str = "train",
        eval_ckpt: str = None,
        model_path: str = None,
        eval_total_envs: str = None,
        eval_actor_gbs: str = None,
        task_description: str = None,
        eval_inject_noise: str = None,
        noise_level: str = None,
        val_check_interval: str = None,
        envs_per_worker: str = None,
        rollout_subnet_ids: str = None,
        enable_cloudwatch_logs: bool = True,
        **kwargs,
    ) -> None:
        super().__init__(scope, construct_id, **kwargs)

        # Validate mode at synth time — same fail-fast contract as the eks path.
        if mode not in ("train", "eval"):
            raise ValueError(f"Unknown mode: {mode}. Expected 'train' or 'eval'.")
        is_eval = mode == "eval"

        # image_uri is REQUIRED — fail closed at synth on an empty/None value rather
        # than baking a blank image reference into the RayCluster manifest (mirrors eks).
        if not image_uri:
            raise ValueError(
                "GR00TRLHyperPodEKSStack requires a non-empty image_uri (prefer a digest: "
                "<acct>.dkr.ecr.<region>.amazonaws.com/gr00t-rl-unified@sha256:<digest>). "
                "Pass --context image_uri=... (e.g. the pre-built training image)."
            )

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
        # see sagemaker-hyperpod-eks-prerequisites). This is additive vs the eks
        # path and lives only in this stack.
        masters_role = iam.Role(
            self,
            "ClusterAdminRole",
            assumed_by=iam.AccountRootPrincipal(),
            role_name=f"gr00t-rl-hyperpod-eks-admin-{Stack.of(self).region}",
        )

        if kubernetes_version not in KUBECTL_LAYERS:
            raise ValueError(
                f"kubernetes_version={kubernetes_version!r} is not supported. "
                f"Choose one of: {sorted(KUBECTL_LAYERS)}. Adding a newer minor means "
                "adding its aws-cdk.lambda-layer-kubectl-vNN dependency as well."
            )
        k8s_version, k8s_layer_cls = KUBECTL_LAYERS[kubernetes_version]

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
        ec2.CfnSecurityGroupIngress(
            self, "FsxSelfIngress988",
            group_id=fsx_sg.attr_group_id,
            ip_protocol="tcp", from_port=988, to_port=988,
            source_security_group_id=fsx_sg.attr_group_id,
            description="Lustre MGS/MGC (self)",
        )
        ec2.CfnSecurityGroupIngress(
            self, "FsxSelfIngress1018",
            group_id=fsx_sg.attr_group_id,
            ip_protocol="tcp", from_port=1018, to_port=1023,
            source_security_group_id=fsx_sg.attr_group_id,
            description="Lustre OST/MDT (self)",
        )
        # NOTE ON EKS-CLUSTER-SG INGRESS (do not re-add it as separate rules).
        # The UtilityNodes managed node group needs Lustre access and, having no custom
        # launch template, carries the EKS CLUSTER security group rather than fsx_sg. That
        # access is ALREADY granted by the two INLINE `security_group_ingress` rules on
        # fsx_sg above, whose source is cluster.cluster_security_group_id. Adding equivalent
        # standalone CfnSecurityGroupIngress resources duplicates them exactly, and EC2
        # rejects duplicate rules -> phase 1 fails with InvalidPermission.Duplicate. The
        # FsxSelfIngress* rules are the separate self-referencing pair the HyperPod nodes
        # use (the cluster vpc_config attaches fsx_sg_id to them further down); they are
        # additive, not a substitute, and both pairs are required.
        fsx_sg_id = fsx_sg.attr_group_id

        # EFA self-referencing EGRESS (a real root cause we hit). The EKS-managed
        # cluster SG ships a self-referencing ALL-traffic INGRESS rule + a 0.0.0.0/0
        # egress, but NOT a self-referencing all-traffic EGRESS rule. AWS's EFA
        # prerequisites require BOTH inbound AND outbound rules in SELF-REFERENCING
        # form (a CIDR egress does NOT satisfy the EFA admission check). g6e (1 EFA
        # interface) slips through, but the p5.48xlarge learner exercises all 32 EFA
        # interfaces and FAILS HyperPod's non-disableable EFA health check
        # ("EFA health checks did not run successfully") -> instance replaced -> loop.
        # This rule is a strict subset of the existing 0.0.0.0/0 egress (no new real
        # access) and cannot be turned off via OnStartDeepHealthChecks.
        # ---------------------------------------------------------------------
        # MUST COME WITH THE SELF-EGRESS RULE BELOW. DO NOT DELETE.
        #
        # When CloudFormation manages egress on a security group, declaring an explicit
        # egress rule causes it to revoke the group's default all-outbound rules
        # (0.0.0.0/0 and ::/0) -- CloudTrail shows the revoke happening as the
        # standalone egress resource is created. The self-referencing EFA rule below is
        # such a rule, so adding it alone silently strips all-outbound from the
        # EKS-managed cluster security group -- and that group is attached to the CDK
        # kubectl/provider Lambdas, every managed node, and every HyperPod node.
        # (This is a CloudFormation-semantics effect, NOT a blanket EC2 rule: calling
        # AuthorizeSecurityGroupEgress directly only adds.)
        #
        # Observed failure (2026-09-05): with only the EFA self-egress present, phase 1
        # wedged for over an hour. The kubectl provider Lambda could not reach STS, the
        # EKS API or the Lambda API, so it was never even invoked: four
        # Custom::AWSCDK-EKS-* resources sat in CREATE_IN_PROGRESS, the handler produced
        # no log group at all, and the NAT gateway showed literally zero bytes from the
        # VPC. There is no error message anywhere -- the connections just hang -- which
        # makes this extremely expensive to diagnose after the fact.
        #
        # So restore explicitly what the default rule used to provide. This is not a
        # widening: it is the same all-outbound access the group had before any explicit
        # egress rule existed.
        #
        # TIGHTER ALTERNATIVE, not taken here: put the self-referencing EFA ingress and
        # egress on a DEDICATED security group attached alongside the EKS cluster SG.
        # The cluster SG then keeps its untouched defaults and the EFA group needs no
        # internet egress at all. Worth doing if this rule pair ever causes trouble
        # again; it changes the SG topology, so it is a deliberate follow-up rather than
        # a drive-by edit.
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
        # TEARDOWN ORDERING — load-bearing, learned the hard way on 2026-09-05.
        #
        # CloudFormation deletes in reverse dependency order, and by default these two
        # egress rules have NO relationship to the kubectl-managed resources. On the
        # first successful teardown CFN deleted BOTH egress rules first, which stripped
        # all outbound from the cluster SG while `Custom::AWSCDK-EKS-*` deletes were
        # still pending -- so the kubectl provider Lambda lost its route to STS/EKS and
        # the stack sat in DELETE_IN_PROGRESS on aws-auth and the RayCluster until the
        # 0.0.0.0/0 rule was re-added by hand. Exactly the create-time failure, mirrored.
        #
        # Making every kubectl resource depend on the egress rules forces CFN to delete
        # the kubectl resources FIRST and tear the rules down afterwards. Same trick the
        # CfnCluster already uses for its VPC/ENI policy below.
        self._sg_egress_rules = [all_outbound, efa_self_egress]
        # endregion

        # ==============================================================
        # region 4. FSx for Lustre filesystem + DRA  (mirrors eks region 4)
        # ==============================================================
        # FSx is single-AZ — pick one private subnet and pin the HyperPod instance
        # groups to it (a HyperPod job's nodes land in one AZ; AWS's HyperPod-on-EKS guidance).
        # Default (fsx_subnet_id unset): first PRIVATE_WITH_EGRESS subnet, so the
        # synthesized template is byte-identical to the historical default. Set
        # fsx_subnet_id (--context) to pin FSx AND both instance groups AND the
        # UtilityNodes group to a SPECIFIC subnet. This is REQUIRED, not cosmetic, when
        # the learner draws on a Flexible Training Plan: an FTP reserves capacity in ONE
        # AZ, so if index 0 resolves to a different AZ the instance group can never fill
        # and the cluster sits InService at 0/1 with no FailureMessage. Index 0 depends
        # on the cached VPC lookup order — do not rely on it.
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
        # DRA SEMANTICS YOU MUST KNOW BEFORE RELYING ON THIS (all per the FSx docs):
        #
        # 1. AUTO-EXPORT IS NOT A LIVE MIRROR. A file's CONTENT is propagated to S3 only
        #    after it is CLOSED. Long-lived append-only files — TensorBoard tfevents
        #    being the case that matters here — are held open for the life of a run and
        #    therefore do NOT appear in S3 while that run is in flight. Read live metrics
        #    from the FSx mount, never from S3. (Checkpoints are fine: torch.save closes.)
        #
        # 2. DELETING THE FILESYSTEM WITH AN EXPORT BACKLOG LOSES THAT BACKLOG. If the
        #    CloudWatch metric AgeOfOldestQueuedMessage (dimension AutoExport) is > 0 when
        #    the filesystem or the DRA is deleted, the not-yet-exported changes never
        #    reach S3 — i.e. `cdk destroy` can silently drop the tail of a run. Drain it
        #    to zero before destroying anything you care about.
        #
        # 3. BIDIRECTIONAL DRA HAS NO DEFINED WRITE PRECEDENCE. With BOTH auto-import and
        #    auto-export enabled (as here), AWS states that if the same file is modified
        #    in both places either side may overwrite the other, and a later edit is NOT
        #    guaranteed to win. The rule this repo follows: FSx-mounted files are edited
        #    ONLY from the FSx side. Never "optimize" a config write by putting the object
        #    in S3 and waiting for import — auto-import is best-effort with no
        #    per-object readiness signal, so that is a silent-wrong-config race.
        #
        # 4. ATTACHING A DRA DISABLES FSx FILESYSTEM BACKUPS. S3 is the durability story
        #    for this filesystem; there are no FSx-native backups to fall back on.
        # endregion

        # ==============================================================
        # region 4b. UtilityNodes — non-HyperPod capacity for the FSx helper
        # ==============================================================
        # WHY THIS EXISTS. eval-checkpoint.sh --backend hyperpod-eks needs a pod with
        # the FSx PVC mounted that SURVIVES the HyperPod cluster the eval creates and
        # then deletes (it patches a config before the cluster exists and reads the
        # metric after). HyperPod instance groups are the only other compute here, and
        # they are exactly the wrong place: they die with the cluster. So the stack owns
        # a tiny non-HyperPod node group for that helper and nothing else.
        #
        # An earlier iteration tried to solve this by omission — no health-taint
        # toleration, no node-role selector — on the theory that would keep the helper
        # off HyperPod nodes. It does not: the sagemaker health taint marks UNHEALTHY
        # nodes, so a healthy HyperPod node is untainted and accepts the pod. Placement
        # must be affirmative, hence the label below and the matching nodeSelector in
        # fsx-helper-pod.yaml.
        #
        # NOT Fargate: EKS Fargate cannot mount FSx for Lustre (the CSI driver is
        # unsupported there; statically-provisioned EFS is its only persistent
        # filesystem) and it force-deletes long-lived pods during OS patching.
        #
        # COST. Created at min=0/desired=0/max=1, so it costs NOTHING between runs.
        # eval-checkpoint.sh scales it to 1 before helper preflight and back to 0 in its
        # EXIT trap, after the HyperPod cluster is confirmed gone. Left at desired=1 an
        # m5.large is roughly $0.10/hr. Pinned to the FSx subnet so the mount is in-AZ.
        utility_nodes = cluster.add_nodegroup_capacity(
            "UtilityNodes",
            instance_types=[ec2.InstanceType(utility_instance_type)],
            min_size=0,
            max_size=1,
            desired_size=0,
            subnets=ec2.SubnetSelection(subnets=[fsx_subnet]),
            labels={FSX_HELPER_LABEL_KEY: FSX_HELPER_LABEL_VALUE},
            capacity_type=eks.CapacityType.ON_DEMAND,
        )
        utility_nodes.node.add_dependency(lustre_fs)

        # ==============================================================
        # region 5. HyperPod instance-group compute  (REPLACES eks region 5)
        # ==============================================================
        # NO self-managed EKS nodegroups here — no capacity-block launch template,
        # no AL2023_X86_64_NVIDIA AMI, no on-demand eval NG. HyperPod owns the
        # worker EC2 lifecycle (its DLAMI + Node Recovery System). Capacity comes
        # from a Flexible Training Plan (learner) + on-demand (rollout).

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
                # VPC CNI (aws-node) ENI/IP management. WITHOUT this the aws-node ipamd
                # crash-loops at "Checking for IPAM connectivity", the aws-cni plugin never
                # comes up, and EVERY pod sandbox fails "failed to find plugin aws-cni" ->
                # nvidia.com/gpu never becomes allocatable and no workload can schedule.
                # Standard EKS managed nodegroups attach this to the node role; the HyperPod
                # instance role does not get it by default. (learned from a real deploy)
                iam.ManagedPolicy.from_aws_managed_policy_name("AmazonEKS_CNI_Policy"),
                # ECR pull. AmazonSageMakerClusterInstanceRolePolicy grants NO ecr:* actions,
                # so the kubelet credential provider gets no auth token and every image pull
                # (the EKS-managed 602401143452 registry for aws-node/CoreDNS/EFA/nvidia
                # plugins AND our own app image) fails "no basic auth credentials". This is
                # the ACTUAL cause of the device-plugin ImagePullBackOff — NOT the chart
                # region (a real deploy was a red herring: the us-west-2 EFA image pulls fine
                # once ECR auth works cross-region). (learned from a real deploy)
                iam.ManagedPolicy.from_aws_managed_policy_name(
                    "AmazonEC2ContainerRegistryReadOnly"
                ),
            ],
        )
        # Custom-VPC permissions (REQUIRED). VPC config is MANDATORY for EKS-orchestrated
        # HyperPod, and AmazonSageMakerClusterInstanceRolePolicy alone (CloudWatch/S3/SSM)
        # has no EC2 access -> AWS::SageMaker::Cluster CREATE fails at ~18min with
        # "Unable to retrieve subnets ... has all the permissions required to create a
        # cluster" when SageMaker uses this role to resolve the customer VPC subnets/ENIs.
        # Exact set per AWS docs (sagemaker-hyperpod-prerequisites-iam.html, "Additional
        # permissions for using SageMaker HyperPod with Amazon VPC"). (learned from a real deploy)
        # Defined as an EXPLICIT iam.Policy (not add_to_policy) so the CfnCluster can take a
        # deletion-ordering dependency on it below (see hyperpod_cluster.node.add_dependency).
        # TEARDOWN-RACE FIX: on stack delete, CFN was removing this policy BEFORE
        # the cluster delete finished — but SageMaker deletes the cluster's VPC ENIs
        # asynchronously using this exact role, so the ENI cleanup lost ec2:DeleteNetworkInterface
        # mid-teardown and the cluster hung in Deleting for ~14h ("Failed to delete Network
        # Interfaces because ... does not have permission to perform ec2:DeleteNetworkInterface").
        # Making the cluster depend on this policy forces CFN to delete the cluster (and its
        # ENIs) FIRST, so the delete perms survive until the ENIs are gone.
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
        # S3 read for the LifeCycleConfig scripts. AmazonSageMakerClusterInstanceRolePolicy
        # only grants S3 read to buckets whose name starts with "sagemaker-"; our data
        # bucket does NOT match that prefix, so node bootstrap would fail fetching
        # on_create.sh. Grant explicit read to the lifecycle prefix. (learned from a real deploy)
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
        # CORE COMPONENTS AS MANAGED ADD-ONS — REQUIRED FOR UPGRADABILITY.
        #
        # eks.Cluster provisions kube-proxy, CoreDNS and the VPC CNI as plain
        # EKS-managed WORKLOADS, not as add-ons. That distinction is invisible until you
        # upgrade: `update-addon` has nothing to update, so they stay pinned at the
        # version the cluster was CREATED with while the control plane advances.
        #
        # Measured 2026-09-07 on a live 1.31 -> 1.35 walk: by the 1.34 hop kube-proxy was
        # still v1.31.14 (three minors behind) and the managed node group upgrade FAILED
        # with `NodeCreationFailure: Couldn't proceed with upgrade process as new nodes are
        # not joining node group` — new nodes launched and never registered. The error
        # never mentions version skew, so it reads like a capacity or bootstrap problem.
        # Adopting these three as managed add-ons and updating them made the IDENTICAL
        # node group update succeed, with the new node joining in about a minute.
        #
        # addon_version is deliberately NOT pinned: omitting it makes EKS pick the default
        # for the cluster's Kubernetes version AT CREATE TIME, so a fresh deploy at any
        # supported kubernetes_version gets a matching set without a second place to bump.
        # OVERWRITE lets the add-on adopt the existing self-managed DaemonSet/Deployment
        # rather than colliding with it.
        #
        # WHAT THIS DOES *NOT* DO: it does not auto-track later cluster upgrades. EKS never
        # updates add-ons on its own, and because AddonVersion is absent the CFN resource's
        # properties do not change when kubernetes_version changes -- so CFN takes no action
        # and the add-on stays where it was. Upgrading a LIVE cluster therefore still
        # requires updating each add-on per hop (`aws eks update-addon --addon-version
        # <default for the target minor> --resolve-conflicts OVERWRITE`), which is exactly
        # the step whose omission caused the NodeCreationFailure described above. Declaring
        # them as add-ons is what makes that update POSSIBLE; it is not what makes it
        # automatic.
        for _core_addon in ("kube-proxy", "coredns", "vpc-cni"):
            eks.CfnAddon(
                self,
                f"CoreAddon{_core_addon.replace('-', '').title()}",
                addon_name=_core_addon,
                cluster_name=cluster.cluster_name,
                resolve_conflicts="OVERWRITE",
            )

        fsx_addon = eks.CfnAddon(
            self,
            "FSxCSIAddon",
            addon_name="aws-fsx-csi-driver",
            cluster_name=cluster.cluster_name,
            resolve_conflicts="OVERWRITE",
            service_account_role_arn=fsx_csi_sa_role.role_arn,
        )
        # endregion

        # ==============================================================
        # region 6.5. CloudWatch Container Insights — durable pod/application logs
        # ==============================================================
        # On by default; disable with --context enable_cloudwatch_logs=false. Same rationale
        # as the eks path: the amazon-cloudwatch-observability add-on ships pod stdout/stderr
        # to CloudWatch (/aws/containerinsights/<cluster>/application), persisting past teardown.
        # HyperPod worker compute comes from the CfnCluster instance groups (NOT eks managed
        # node groups), so the CloudWatch agent authenticates via the HyperPod INSTANCE
        # EXECUTION ROLE — attach CloudWatchAgentServerPolicy there. Retention bounded to 30d
        # via LogRetention (create-if-absent, not CFN-owned, no re-deploy collision).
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
        # region 7. NVIDIA device plugin  (OMITTED vs eks region 7)
        # ==============================================================
        # DELIBERATELY NOT INSTALLED. On HyperPod the NVIDIA driver ships with the
        # DLAMI and the GPU/EFA device plugins are installed by the mandatory
        # HyperPod Helm chart (a deploy-script step, NOT wired through
        # CDK). Self-installing nvidia-device-plugin here would double-install and
        # conflict. See the deploy script.
        # endregion

        # ==============================================================
        # region 8. KubeRay operator Helm chart  (mirrors eks region 8)
        # ==============================================================
        # NOTE: AWS's "Ray jobs on SageMaker HyperPod" guidance
        # recommends KubeRay >= v1.2.0 for automatic Ray-pod eviction/replacement
        # after HyperPod node recovery. The bump is SPEC'D there but pinned to
        # 1.1.0 here to mirror the eks path exactly; applying the bump is an
        # execution-time step, not this synth-only phase.
        kuberay_chart = cluster.add_helm_chart(
            "KubeRayChart",
            chart="kuberay-operator",
            release="kuberay-operator",
            repository="https://ray-project.github.io/kuberay-helm/",
            namespace="kuberay-system",
            create_namespace=True,
            version="1.1.0",
            values={},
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
        # region 10b. Entrypoint ConfigMap  (mirrors eks region 10b — byte-for-byte)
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

        # Force CFN to delete every kubectl-managed resource BEFORE the cluster-SG
        # egress rules (see the teardown-ordering note in region 3). Without this the
        # rules go first, the provider Lambda loses outbound, and the stack strands in
        # DELETE_IN_PROGRESS on aws-auth / the RayCluster.
        for _kubectl_res in (
            kuberay_chart, training_ns, fsx_sc, fsx_pv, fsx_pvc, entrypoint_cm,
        ):
            for _egress in self._sg_egress_rules:
                _kubectl_res.node.add_dependency(_egress)

        # ==============================================================
        # region HP. SageMaker HyperPod CfnCluster (NET-NEW — no eks analog)
        # ==============================================================
        # Two instance groups labeled with the SAME node-role labels the RayCluster
        # manifest selects on, so the manifest schedules unchanged. Learner
        # capacity comes from a Flexible Training Plan (training_plan_arn, a
        # passthrough context param — may be None for synth); rollout is on-demand
        # (the HyperPod default when no training plan / capacity_requirements set).
        # Deep health checks are for large multi-GPU TRAINING clusters. In EVAL mode
        # (single-GPU g6e nodes, 1 per group) they are actively harmful (learned from a real deploy): "InstanceStress" spawns a DCGM diagnostic pod that reserves nvidia.com/gpu=1
        # — the ONLY GPU on the node — so the Ray head/worker can't get a GPU and stay
        # Pending; and "InstanceConnectivity" has no peer node to test against. The health
        # agent also keeps the node-health taint until the checks pass, which (with no
        # untainted system nodegroup) blocks coredns/fsx-csi/kuberay-operator too. So run
        # NO deep health checks in eval; ALSO none for THIS train topology. Observed
        # Observed: with DHC on, train nodes churned in a replace loop —
        # "EFA health checks did not run successfully" + DCGM "NvidiaGPUUnhealthy" ->
        # HMA Replace -> repeat (the p5 learner itself got recycled). Root cause: our
        # train topology defeats these checks — the learner IG is a SINGLE p5 with no
        # InstanceConnectivity peer; when rollout_subnet_ids places rollout in another AZ,
        # EFA cannot span that AZ boundary, so EFA
        # (which cannot span AZs) can't pass, and the workload uses NCCL-over-TCP
        # (NCCL_IB_DISABLE=1) so EFA is never exercised anyway. So DHC is inapplicable
        # here regardless of mode. MUST be None (property omitted), NOT [] — SageMaker
        # rejects an empty list ("... Member must have length >= 1", 400 InvalidRequest).
        DEEP_HEALTH_CHECKS = None

        # LifeCycleConfig is MANDATORY for every instance group on EKS-orchestrated
        # clusters (and for node_provisioning_mode="Continuous") — without it CREATE
        # fails "LifeCycleConfig is required for instance group <name>". It points at an
        # S3 prefix containing on_create.sh (uploaded out-of-band by the deploy script;
        # see hyperpod_lifecycle/on_create.sh in this repo). For EKS orchestration node
        # join is handled by the HYPERPOD_LINUX access entry, so the script is a minimal
        # succeed-and-exit bootstrap. (learned from a real deploy)
        lifecycle_config = sagemaker.CfnCluster.ClusterLifeCycleConfigProperty(
            source_s3_uri=f"s3://{s3_data_bucket}/hyperpod/lifecycle",
            on_create="on_create.sh",
        )

        # The "head" instance group hosts the Ray head pod. In TRAIN mode this is the
        # p5 learner (FSDP actor, 8xH100) whose capacity comes from a Flexible Training
        # Plan. In EVAL mode (MODE=eval — no learner needed) we repurpose it as a
        # single g6e "eval-learner", mirroring the eks path's eval_learner_ng: the eval
        # head pod's nodeSelector is node-role=eval-learner and it needs only 1 GPU, so
        # provisioning a scarce/expensive p5 would be pure waste (and p5 on-demand may
        # never fill — a real deploy). No training plan => g6e on-demand (g6e is not
        # plan-eligible anyway). Without this, eval mode was un-runnable: the head
        # pod selected node-role=eval-learner but no instance group carried that label.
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

        # Optional pinned AMI (learned from a real deploy). The default HyperPod DLAMI
        # ships NVIDIA driver 595.71.05, which crashes Isaac Sim 5.1's RTX renderer.
        # Pin an AL2023 HyperPod base AMI with driver 580.159.04 (matches the working
        # eks path) via hyperpod_ami_id so camera-based eval renders. None => stock
        # (latest) DLAMI. Applied to BOTH groups so head + rollout run the same driver.
        learner_group = sagemaker.CfnCluster.ClusterInstanceGroupProperty(
            instance_group_name=head_group_name,
            instance_type=head_instance_type,
            instance_count=1,
            execution_role=hyperpod_execution_role.role_arn,
            life_cycle_config=lifecycle_config,
            on_start_deep_health_checks=DEEP_HEALTH_CHECKS,
            image_id=hyperpod_ami_id,
            kubernetes_config=sagemaker.CfnCluster.ClusterKubernetesConfigProperty(
                labels={"node-role": head_node_role},
            ),
            # Flexible Training Plan attach. Passthrough — created
            # out-of-band via create-training-plan; None => on-demand at deploy.
            # Forced None in eval mode (g6e is not plan-eligible).
            training_plan_arn=head_training_plan_arn,
        )

        # Optional cross-AZ rollout placement (capacity resilience — mirrors the eks
        # rollout_subnet_ids knob). g6e.8xlarge is on-demand and one AZ can be
        # capacity-dry while another has capacity.
        # When set, OVERRIDE just the rollout IG's VPC placement to those subnet(s);
        # the learner IG + cluster-level vpc_config stay on the single-AZ FSx subnet, and
        # FSx is read cross-AZ (single-AZ FS; same as the proven eks cross-AZ path).
        # SGs are VPC-wide (not AZ-scoped) so the cluster + FSx SGs work in either AZ.
        # Unset => override_vpc_config=None => byte-identical single-AZ synth.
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
            instance_count=num_rollout_workers,
            execution_role=hyperpod_execution_role.role_arn,
            life_cycle_config=lifecycle_config,
            on_start_deep_health_checks=DEEP_HEALTH_CHECKS,
            image_id=hyperpod_ami_id,
            kubernetes_config=sagemaker.CfnCluster.ClusterKubernetesConfigProperty(
                labels={"node-role": "rollout"},
            ),
            # Cross-AZ rollout placement when rollout_subnet_ids is set (default None =>
            # omitted => rollout inherits the cluster-level FSx subnet, byte-identical).
            override_vpc_config=rollout_override_vpc,
            # No training_plan_arn / capacity_requirements => on-demand. g6e.8xlarge
            # is NOT training-plan-eligible , hence the hybrid
            # capacity model: only the learner benefits from a training plan.
        )

        # TWO-PHASE DEPLOY ORDERING (learned from a real deploy).
        # SageMaker now validates at CfnCluster CREATE time that the EKS orchestrator
        # already has the HyperPod dependencies Helm chart installed — otherwise the
        # cluster CREATE fails "missing one or more required dependencies ... install
        # -packages-using-helm-chart" and never stabilizes (NotStabilized). Our Helm
        # install runs in the deploy SCRIPT, AFTER cdk deploy — too late, since
        # cdk deploy blocks on this CfnCluster. So the AWS-documented order (EKS -> helm
        # deps -> HyperPod cluster) is enforced by GATING the CfnCluster behind
        # create_hyperpod_cluster: phase-1 cdk deploy (=False) builds EKS+FSx+KubeRay+
        # RayCluster; the deploy script then helm-installs the deps; phase-2 cdk deploy
        # (=True) adds the cluster once the deps are present. Nothing else references
        # hyperpod_cluster except the cluster-ARN output (also gated).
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
            hyperpod_cluster.node.add_dependency(cluster)
            # TEARDOWN-RACE FIX: make the cluster depend on the VPC/ENI policy so
            # CFN deletes the cluster (and its async ENI cleanup) BEFORE removing the
            # ec2:Delete* permissions. Without this, CFN removed the policy first and the
            # cluster hung ~14h in Deleting unable to delete its ENIs. Also keeps CREATE
            # ordering correct (perms exist before the cluster is created).
            hyperpod_cluster.node.add_dependency(hyperpod_vpc_eni_policy)
            # EFA self-egress must exist BEFORE the cluster provisions p5 EFA
            # interfaces, else the p5's 32-interface EFA health check fails.
            # BOTH egress rules, not just the EFA one. Depending on self-egress alone
            # leaves a window on a fresh single-phase deploy where HyperPod starts after
            # self-egress but before all-outbound is restored, and symmetrically lets
            # teardown revoke all-outbound while cluster deletion (which needs the AWS
            # APIs) is still in flight.
            for _egress in self._sg_egress_rules:
                hyperpod_cluster.node.add_dependency(_egress)
        # endregion

        # ==============================================================
        # region 11. RayCluster CR  (mirrors eks region 11 — byte-for-byte + toleration)
        # ==============================================================
        # The ONLY manifest delta vs the eks path: head + worker pods add a
        # toleration for the sagemaker.amazonaws.com/node-health-status taint, which
        # HyperPod applies to faulted nodes. On healthy nodes it is a no-op, so the
        # RayCluster schedules exactly as on the eks path via node-role labels.
        HEALTH_TAINT_TOLERATION = {
            "key": "sagemaker.amazonaws.com/node-health-status",
            "operator": "Equal",
            "value": "Unschedulable",
            "effect": "NoSchedule",
        }

        train_head_pod = {
            "num_gpus": "8",
            "node_role": "learner",
            "requests": {
                "cpu": "90",
                "memory": "600Gi",
                "nvidia.com/gpu": "8",
            },
            "limits": {
                "cpu": "192",
                "nvidia.com/gpu": "8",
            },
            "num_rollout_workers_env_value": str(num_rollout_workers),
            # Additive + reversible (mirrors eval_head_pod below):
            # when model_path is set, point the TRAIN head pod at it (e.g. the SFT
            # base /mnt/fsx/models/GR00T-N1.5-3B_Assemble_Trocar). When model_path is
            # None the list is EMPTY — byte-identical to the historical `[]`, so the
            # entrypoint falls back to its RL-checkpoint default (reversibility).
            "extra_env": [
                *([{"name": "MODEL_PATH", "value": model_path}] if model_path else []),
                # Additive + default-off: optional in-TB eval cadence. Unset => not
                # emitted => entrypoint's VAL_CHECK_INTERVAL stays -1 (off) => launch
                # byte-identical to today.
                *([{"name": "VAL_CHECK_INTERVAL", "value": str(val_check_interval)}] if val_check_interval else []),
                # Additive + default-off: environments per rollout worker pod
                # (total_num_envs = num_rollout_workers * ENVS_PER_WORKER). Unset =>
                # entrypoint default 32/worker. LOWER it (e.g. 8) to shrink the
                # co-located rollout L40S GPU footprint — 32/GPU CUDA-OOMs the 46 GiB
                # g6e L40S at the Eagle-VLM lm_head on the first predict_action_batch
                # (root cause of a real failure). Mirrors the eks path's envs_per_worker knob.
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

        raycluster = cluster.add_manifest(
            "RayClusterTraining",
            {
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
                    "rayVersion": "2.9.0",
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
                                                # Force graphics/Vulkan driver caps for Isaac Sim's
                                                # RTX renderer (cameras). Good practice / harmless on
                                                # both paths. NOTE: live testing (learned from a real deploy) showed HyperPod DOES honor this (ICD, libGLX,
                                                # caps all present) — it is NOT the eval blocker. The
                                                # real blocker is the HyperPod DLAMI's NVIDIA driver
                                                # 595.71.05 being too new for Isaac Sim 5.1
                                                # (recommended 535.161.07) -> RTX renderer native
                                                # crash at omni.usd stage/scene creation. Unresolved
                                                # on the current DLAMI (see the driver note in the skill runbook).
                                                "name": "NVIDIA_DRIVER_CAPABILITIES",
                                                "value": "all",
                                            },
                                            {
                                                # Provenance: entrypoint-eks.sh puts this in the
                                                # results dir name (<config>_hyperpod-eks_<mode>/)
                                                # so hyperpod runs are distinguishable from eks.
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
                                            "sizeLimit": "128Gi",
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
                                                # Keep KubeRay's --block on the worker (do NOT strip it +
                                                # sleep infinity like the head does). --block makes `ray start`
                                                # exit when the head restarts + re-keys the Ray GCS, so KubeRay
                                                # recreates this worker and it reconnects to the current head.
                                                # Stripping --block + sleeping orphans the worker on the old GCS
                                                # id (head then loops on its "waiting for N nodes" timeout,
                                                # needing a manual `kubectl delete pod`). Worker has no
                                                # post-ray-start work, so just block on it.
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
                                                    # Graphics/Vulkan caps for the sim (rollout worker
                                                    # runs Isaac Sim). Set as good practice; confirmed
                                                    # NOT the crash cause (the DLAMI driver
                                                    # 595 is too new for Isaac Sim 5.1's RTX renderer).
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
            },
        )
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
        CfnOutput(
            self,
            "UtilityNodegroupName",
            value=utility_nodes.nodegroup_name,
            description=(
                "Managed nodegroup that hosts the FSx helper pod (desired=0 by default). "
                "Pass to eval-checkpoint.sh as UTILITY_NODEGROUP to skip discovery."
            ),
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
                f"{head_instance_type} x1 (node-role={head_node_role}, on-demand)"
                if is_eval
                else f"{head_instance_type} x1 (node-role={head_node_role}, training-plan)"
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
