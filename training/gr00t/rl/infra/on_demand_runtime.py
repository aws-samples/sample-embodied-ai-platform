"""Opt-in CPU control head and separate learner worker for Kubernetes PPO."""
import copy
import json
from pathlib import Path

from aws_cdk import Stack, aws_ec2 as ec2, aws_eks as eks, aws_iam as iam

import platform_config


class OnDemandRuntime:
    def __init__(self, scope, cluster, namespace, *, enabled, subnet=None,
                 control_node_ami_release=None, kubernetes_version=None,
                 hyperpod_cluster=None, hyperpod_role=None, settings=None,
                 eks_nodegroups=None, enable_cloudwatch_logs=False,
                 cross_region_role=None, local_bucket=None, peer_bucket=None, peer_prefix=None):
        self.enabled = enabled
        self.cross_region_role = cross_region_role
        self.resources = []
        if not enabled:
            return
        platform_config.node_ami_release(control_node_ami_release, kubernetes_version)
        shell = ec2.UserData.for_linux()
        shell.add_commands("set -euxo pipefail", "dnf install -y lustre-client", "modprobe lustre")
        user_data = ec2.MultipartUserData()
        user_data.add_part(ec2.MultipartBody.from_user_data(shell))
        launch_template = ec2.LaunchTemplate(
            scope, "OnDemandControlLaunchTemplate", user_data=user_data,
            block_devices=[ec2.BlockDevice(
                device_name="/dev/xvda",
                volume=ec2.BlockDeviceVolume.ebs(200, encrypted=True),
            )],
        )
        control = cluster.add_nodegroup_capacity(
            "OnDemandControlNodes",
            instance_types=[ec2.InstanceType("m7i.2xlarge")],
            ami_type=eks.NodegroupAmiType.AL2023_X86_64_STANDARD,
            release_version=control_node_ami_release,
            min_size=1, max_size=1, desired_size=1,
            labels={"node-role": "on-demand-control"},
            subnets=ec2.SubnetSelection(subnets=[subnet]),
            launch_template_spec=eks.LaunchTemplateSpec(
                id=launch_template.launch_template_id,
                version=launch_template.latest_version_number,
            ),
        )
        if enable_cloudwatch_logs:
            control.role.add_managed_policy(iam.ManagedPolicy.from_aws_managed_policy_name(
                "CloudWatchAgentServerPolicy"))
        service_account = eks.ServiceAccount(
            scope, "OnDemandControllerAccount", cluster=cluster,
            name="gr00t-on-demand-controller", namespace="training",
        )
        service_account.node.add_dependency(namespace)
        if hyperpod_cluster is not None:
            service_account.add_to_principal_policy(iam.PolicyStatement(
                actions=["sagemaker:DescribeCluster", "sagemaker:ListClusterNodes", "sagemaker:UpdateCluster"],
                resources=[hyperpod_cluster.attr_cluster_arn],
            ))
            # HyperPod validates its EKS association when processing UpdateCluster.
            service_account.add_to_principal_policy(iam.PolicyStatement(
                actions=["eks:DescribeCluster"], resources=[cluster.cluster_arn],
            ))
            service_account.add_to_principal_policy(iam.PolicyStatement(
                actions=["iam:PassRole"], resources=[hyperpod_role.role_arn],
                conditions={"StringEquals": {"iam:PassedToService": "sagemaker.amazonaws.com"}},
            ))
        if eks_nodegroups is not None:
            service_account.add_to_principal_policy(iam.PolicyStatement(
                actions=["eks:DescribeCluster"], resources=[cluster.cluster_arn],
            ))
            service_account.add_to_principal_policy(iam.PolicyStatement(
                actions=["eks:DescribeNodegroup", "eks:UpdateNodegroupConfig"],
                resources=[group.nodegroup_arn for group in eks_nodegroups.values()],
            ))
            describe_actions = ["ec2:DescribeInstances", "ec2:DescribeCapacityReservations",
                                "ec2:DescribeLaunchTemplateVersions",
                                "autoscaling:DescribeAutoScalingGroups"]
            if cross_region_role == "rollout":
                describe_actions = ["ec2:DescribeInstances", "autoscaling:DescribeAutoScalingGroups"]
            service_account.add_to_principal_policy(iam.PolicyStatement(
                actions=describe_actions,
                resources=["*"],
            ))
        if cross_region_role is not None:
            # Both regional endpoints use this explicit artifact prefix. The
            # local role publishes only locally; its peer is read-only.
            for bucket, writable in ((local_bucket, True), (peer_bucket, False)):
                bucket_arn = f"arn:{Stack.of(scope).partition}:s3:::{bucket}"
                service_account.add_to_principal_policy(iam.PolicyStatement(
                    actions=["s3:ListBucket"], resources=[bucket_arn],
                    conditions={"StringLike": {"s3:prefix": [peer_prefix, f"{peer_prefix}/*"]}},
                ))
                actions = ["s3:GetObject"]
                if writable:
                    actions += ["s3:PutObject", "s3:AbortMultipartUpload", "s3:ListMultipartUploadParts"]
                service_account.add_to_principal_policy(iam.PolicyStatement(
                    actions=actions, resources=[f"{bucket_arn}/{peer_prefix}/*"],
                ))
        payload = Path(__file__).resolve().parent.parent / "docker" / "on_demand"
        data = {p.name: p.read_text() for p in payload.iterdir() if p.suffix in {".py", ".json"}}
        deployment = {
            **settings,
            "cluster_arn": hyperpod_cluster.attr_cluster_arn if hyperpod_cluster is not None else "",
            "cluster_name": "gr00t-rl-hyperpod",
            "eks_cluster_arn": cluster.cluster_arn,
            "region": Stack.of(scope).region,
            "account": Stack.of(scope).account,
            "ppo_mode": "sync",
        }
        if eks_nodegroups is not None:
            deployment.update(
                backend="eks-capacity-block", cluster_arn=cluster.cluster_arn,
                cluster_name=cluster.cluster_name,
                nodegroups={name: {"name": group.node.default_child.attr_nodegroup_name,
                                  "arn": group.nodegroup_arn}
                            for name, group in eks_nodegroups.items()},
            )
        if cross_region_role is not None:
            deployment.update(
                role=cross_region_role, namespace="training",
                head_service="gr00t-rl-training-head-svc",
                ray_address="gr00t-rl-training-head-svc:6379",
                ray_jobs_address="http://gr00t-rl-training-head-svc:8265",
                service_account=service_account.service_account_name,
                runtime_config_map="gr00t-on-demand-runtime",
                pvc_name="fsx-training-pvc",
                python_executable="/isaac-sim/python.sh",
                python_path=(
                    "/opt/gr00t-runtime:/mnt/fsx/third_party/RLinf:"
                    "/mnt/fsx/third_party/Isaac-GR00T:"
                    "/mnt/fsx/third_party/embodied-ai-platform:"
                    "/mnt/fsx/third_party/IsaacLab/source:"
                    "/mnt/fsx/workflows/rheo/scripts:"
                    "/mnt/fsx/workflows/rheo/scripts/simulation/rl"
                ),
                bucket=local_bucket, prefix=peer_prefix,
                peer_bucket=peer_bucket, peer_prefix=peer_prefix,
            )
            if cross_region_role == "rollout":
                deployment.pop("capacity_reservation_id", None)
                deployment.pop("learner_instance_type", None)
            else:
                deployment.pop("rollout_instance_type", None)
        data["deployment.json"] = json.dumps(deployment, sort_keys=True)
        config_map = cluster.add_manifest("OnDemandRuntimeConfigMap", {
            "apiVersion": "v1", "kind": "ConfigMap",
            "metadata": {"name": "gr00t-on-demand-runtime", "namespace": "training"},
            "data": data,
        })
        config_map.node.add_dependency(namespace)
        self.resources = [config_map, service_account, control]
        self.service_account = service_account

    def configure(self, manifest):
        if not self.enabled:
            return manifest
        manifest = copy.deepcopy(manifest)
        spec = manifest["spec"]
        head = spec["headGroupSpec"]
        head_template = head["template"]
        original_head = copy.deepcopy(head_template)
        rollout_group = spec["workerGroupSpecs"][0]

        learner = {
            "groupName": "learner-workers", "replicas": 1, "minReplicas": 1, "maxReplicas": 1,
            "rayStartParams": {"num-gpus": head["rayStartParams"]["num-gpus"]},
            "template": original_head,
        }
        learner["template"]["metadata"]["labels"] = {"ray-role": "learner"}
        learner_container = learner["template"]["spec"]["containers"][0]
        learner_container["name"] = "ray-worker"
        learner_container["args"] = copy.deepcopy(rollout_group["template"]["spec"]["containers"][0]["args"])

        head["rayStartParams"]["num-gpus"] = "0"
        if self.cross_region_role is not None:
            head["rayStartParams"].update({
                "include-dashboard": "true",
                "dashboard-host": "0.0.0.0",
                "dashboard-port": "8265",
            })
        head_template["spec"]["nodeSelector"] = {"node-role": "on-demand-control"}
        head_template["spec"]["serviceAccountName"] = self.service_account.service_account_name
        head_container = head_template["spec"]["containers"][0]
        if self.cross_region_role is not None:
            # Let regional preflight associate filesystem reads with the actual
            # head pod without granting its service account Kubernetes API access.
            head_template["spec"]["volumes"].append({
                "name": "on-demand-podinfo",
                "downwardAPI": {"items": [
                    {"path": field, "fieldRef": {"fieldPath": "metadata." + field}}
                    for field in ("name", "uid", "namespace")
                ]},
            })
            head_container["volumeMounts"].append({
                "name": "on-demand-podinfo", "mountPath": "/etc/gr00t-podinfo",
                "readOnly": True,
            })
        head_container["args"] = ["ulimit -n 65536; $KUBERAY_GEN_RAY_START_CMD"]
        head_container["resources"] = {
            "requests": {"cpu": "2", "memory": "8Gi"},
            "limits": {"cpu": "6", "memory": "16Gi"},
        }
        for volume in head_template["spec"]["volumes"]:
            if volume["name"] == "dshm":
                volume["emptyDir"]["sizeLimit"] = "8Gi"
        for env in head_container["env"]:
            if env["name"] == "NODE_ROLE":
                env["value"] = "control"
        if self.cross_region_role == "learner":
            spec["workerGroupSpecs"] = [learner]
        elif self.cross_region_role != "rollout":
            spec["workerGroupSpecs"].append(learner)
        for template in [head_template] + [g["template"] for g in spec["workerGroupSpecs"]]:
            pod = template["spec"]
            if self.cross_region_role is not None:
                pod["serviceAccountName"] = self.service_account.service_account_name
            pod["volumes"].append({
                "name": "on-demand-runtime",
                "configMap": {"name": "gr00t-on-demand-runtime", "defaultMode": 0o444},
            })
            for container in pod["containers"]:
                container["volumeMounts"].append({
                    "name": "on-demand-runtime", "mountPath": "/opt/gr00t-runtime/on_demand",
                    "readOnly": True,
                })
                for env in container["env"]:
                    if env["name"] == "PYTHONPATH":
                        env["value"] = "/opt/gr00t-runtime:" + env["value"]
        manifest["metadata"]["annotations"]["gr00t.aws/learner-lifecycle"] = "on-demand"
        return manifest

    def dependencies(self, raycluster, egress_rules):
        for resource in self.resources:
            raycluster.node.add_dependency(resource)
            for egress in egress_rules:
                resource.node.add_dependency(egress)
