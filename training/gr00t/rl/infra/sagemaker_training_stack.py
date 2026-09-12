"""Persistent storage and execution permissions for direct SageMaker Training jobs."""
from aws_cdk import (
    Stack, CfnOutput, RemovalPolicy, ArnFormat,
    aws_ec2 as ec2, aws_fsx as fsx, aws_iam as iam, aws_s3 as s3,
)
from constructs import Construct


class SageMakerTrainingStack(Stack):
    """Consumes the shared image and staged bucket; jobs are submitted separately."""

    def __init__(self, scope: Construct, construct_id: str, *,
                 vpc_id: str, s3_data_bucket: str, image_uri: str,
                 fsx_subnet_id: str, fsx_capacity_gib: int = 1200, **kwargs):
        super().__init__(scope, construct_id, **kwargs)
        for key, value in {
            "vpc_id": vpc_id, "s3_data_bucket": s3_data_bucket,
            "image_uri": image_uri, "fsx_subnet_id": fsx_subnet_id,
        }.items():
            if not value:
                raise ValueError(f"sagemaker requires {key}")
        vpc = ec2.Vpc.from_lookup(self, "VPC", vpc_id=vpc_id)
        private = vpc.select_subnets(subnet_type=ec2.SubnetType.PRIVATE_WITH_EGRESS)
        if fsx_subnet_id not in private.subnet_ids:
            raise ValueError("fsx_subnet_id must be a private subnet in vpc_id")
        subnet = next(s for s in private.subnets if s.subnet_id == fsx_subnet_id)
        bucket = s3.Bucket.from_bucket_name(self, "DataBucket", s3_data_bucket)
        training_sg = ec2.SecurityGroup(
            self, "TrainingSG", vpc=vpc, allow_all_outbound=True,
            description="SageMaker Training Ray and NCCL communication",
        )
        training_sg.add_ingress_rule(training_sg, ec2.Port.all_traffic())
        fsx_sg = ec2.SecurityGroup(
            self, "FsxSG", vpc=vpc, allow_all_outbound=True,
            disable_inline_rules=True,
        )
        for port in (ec2.Port.tcp(988), ec2.Port.tcp_range(1018, 1023)):
            fsx_sg.add_ingress_rule(fsx_sg, port)
            fsx_sg.add_ingress_rule(training_sg, port)
            training_sg.add_ingress_rule(fsx_sg, port)
        filesystem = fsx.LustreFileSystem(
            self, "TrainingFsx", vpc=vpc, vpc_subnet=subnet,
            storage_capacity_gib=fsx_capacity_gib, security_group=fsx_sg,
            lustre_configuration=fsx.LustreConfiguration(
                deployment_type=fsx.LustreDeploymentType.PERSISTENT_2,
                per_unit_storage_throughput=250,
            ),
            removal_policy=RemovalPolicy.DESTROY,
        )
        filesystem.node.add_dependency(fsx_sg)
        fsx.CfnDataRepositoryAssociation(
            self, "DataDRA", file_system_id=filesystem.file_system_id,
            file_system_path="/", data_repository_path=f"s3://{s3_data_bucket}/",
            batch_import_meta_data_on_create=True,
            s3=fsx.CfnDataRepositoryAssociation.S3Property(
                auto_import_policy=fsx.CfnDataRepositoryAssociation.AutoImportPolicyProperty(
                    events=["NEW", "CHANGED", "DELETED"]),
                auto_export_policy=fsx.CfnDataRepositoryAssociation.AutoExportPolicyProperty(
                    events=["NEW", "CHANGED", "DELETED"]),
            ),
        )
        role = iam.Role(self, "TrainingRole",
                        assumed_by=iam.ServicePrincipal("sagemaker.amazonaws.com"))
        bucket.grant_read_write(role)
        role.add_to_policy(iam.PolicyStatement(
            actions=["ecr:GetAuthorizationToken", "ecr:BatchGetImage",
                     "ecr:BatchCheckLayerAvailability", "ecr:GetDownloadUrlForLayer",
                     "fsx:DescribeFileSystems", "fsx:DescribeDataRepositoryAssociations",
                     "ec2:CreateNetworkInterface", "ec2:CreateNetworkInterfacePermission",
                     "ec2:DeleteNetworkInterface", "ec2:DeleteNetworkInterfacePermission",
                     "ec2:DescribeNetworkInterfaces", "ec2:DescribeVpcs",
                     "ec2:DescribeDhcpOptions", "ec2:DescribeSubnets",
                     "ec2:DescribeSecurityGroups"], resources=["*"]))
        role.add_to_policy(iam.PolicyStatement(
            actions=["logs:CreateLogGroup", "logs:CreateLogStream",
                     "logs:PutLogEvents", "logs:DescribeLogStreams"],
            resources=[self.format_arn(service="logs", resource="log-group",
                                      resource_name="/aws/sagemaker/TrainingJobs*",
                                      arn_format=ArnFormat.COLON_RESOURCE_NAME)]))
        outputs = {
            "VpcId": vpc_id, "DataBucketName": s3_data_bucket,
            "SageMakerExecutionRoleArn": role.role_arn,
            "SageMakerTrainingImage": image_uri,
            "SageMakerSecurityGroupId": training_sg.security_group_id,
            "SageMakerSubnetId": subnet.subnet_id,
            "SageMakerOutputPath": f"s3://{s3_data_bucket}/sagemaker-output/",
            "FsxFileSystemId": filesystem.file_system_id,
            "FsxDirectoryPath": f"/{filesystem.mount_name}",
        }
        for key, value in outputs.items():
            CfnOutput(self, key, value=value)
