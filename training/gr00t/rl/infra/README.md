# Deployment settings (CDK context parameters)

`app.py` reads every input as a CDK context key. Pass each one as
`--context key=value` on the `cdk` command line. The deployment region comes
from the environment: export `CDK_DEFAULT_REGION`, `AWS_REGION` or
`AWS_DEFAULT_REGION` (they must agree if more than one is set).

"EKS" below means `compute_backend=eks`; "HyperPod" means
`compute_backend=hyperpod-eks`. A key with no backend noted applies to both. A
default of "none" means the key is optional and unset.

## Selection and artifacts

| Key | Description | Default |
| --- | --- | --- |
| `compute_backend` | Stack to deploy: `eks`, `hyperpod-eks` or `network`. | `eks` |
| `artifacts_only` | `1`, `true` or `yes` deploys only `GR00TRLArtifactsStack` (ECR repository and build pipeline) and skips compute, even when `image_uri` is set. Use it before an image exists. | off |
| `s3_data_bucket` | S3 bucket that holds the staged code, models and results, in the deployment region. FSx for Lustre is linked to it. Required for both compute backends. | none |
| `image_uri` | Unified container image in ECR, preferably pinned by digest (`...@sha256:<digest>`). Required to deploy compute; `prepare-artifacts.sh` builds the image and prints the URI. There is no `:latest` fallback. | none |
| `image_tag` | Tag that the build pipeline pushes in addition to its per-build tag. | `latest` |
| `ecr_repository_name` | Name of the ECR repository the artifacts stack creates. Use another name if a retained repository already exists, and export the same value as `ECR_REPO` for `prepare-artifacts.sh`. | `gr00t-rl-unified` |
| `vpc_id` | Existing VPC to deploy compute into. | none (required for compute) |

## Network bootstrap

These keys apply only when the network stack is selected. It creates a VPC for
accounts that do not have one; read its `VpcId` output and pass it as `vpc_id`.

| Key | Description | Default |
| --- | --- | --- |
| `create_network` | `1`, `true` or `yes` selects `GR00TRLNetworkStack`, the same as `compute_backend=network`. Cannot be combined with another explicit `compute_backend`. | off |
| `vpc_cidr` | CIDR block of the new VPC. | `10.73.0.0/16` |
| `network_azs` | Comma-separated Availability Zone names for the VPC, for example `us-west-2a,us-west-2c`. Choose zones that support EKS and FSx for Lustre and have GPU capacity. | first zones in the region |
| `network_max_azs` | Number of zones to use when `network_azs` is not set. | `2` |
| `network_nat_gateways` | Number of NAT gateways. Set `2` for one per zone. | `1` |

## EKS

| Key | Description | Default |
| --- | --- | --- |
| `kubernetes_version` | EKS control-plane minor: `1.31` to `1.35`. It also selects the matching kubectl layer and managed add-on versions. Required for HyperPod. | `1.35` (EKS) |
| `node_ami_release` | EKS only, required. AL2023 NVIDIA node AMI release, `<minor>.<patch>-<date>`, matching `kubernetes_version`. | none |
| `kuberay_version` | KubeRay operator version. Only the packaged version is accepted. | `1.2.2` |
| `eks_stack_name` | EKS only. CloudFormation stack name. | `GR00TRLEKSStack` |
| `eks_cluster_name` | EKS only. EKS cluster name. | `gr00t-rl-eks` |
| `provision_nodes` | EKS only. `false`, `0` or `no` creates the GPU node groups at desired size zero. `deploy-eks.sh` passes `false` unless run with `--provision-nodes`. | `true` |
| `fsx_subnet_id` | Private subnet for FSx for Lustre and the nodes placed with it. Required for HyperPod. With a Capacity Block or training plan, use the subnet in the reserved Availability Zone. Keep the same value on every redeploy. | first private subnet (EKS) |
| `fsx_capacity_gib` | FSx for Lustre storage capacity in GiB. | `1200` |
| `rollout_subnet_ids` | Comma-separated private subnet IDs for the rollout nodes only, to use GPU capacity in another Availability Zone. The learner and FSx stay in the FSx subnet. | FSx subnet |
| `eval_learner_subnet_ids` | EKS only. Comma-separated private subnet IDs for the evaluation head node. Usually set to the same subnet as `rollout_subnet_ids`. | FSx subnet |
| `capacity_reservation_id` | EKS only. Capacity Block reservation for the learner node group. | none (On-Demand learner) |
| `learner_capacity_mode` | EKS only. `on-demand`, `capacity-block` or `spot`. `on-demand` and `spot` cannot be combined with `capacity_reservation_id`. `spot` requests Spot capacity for the learner node group in always-on training; EC2 can reclaim it with a two-minute notice, so use it for short runs. | `capacity-block` if a reservation is set, otherwise `on-demand` |
| `enable_cloudwatch_logs` | `false`, `0` or `no` disables Container Insights and pod log shipping to CloudWatch. | on |

## HyperPod

| Key | Description | Default |
| --- | --- | --- |
| `hyperpod_ami_id` | Required. Regional HyperPod AMI for both instance groups, verified with the selected Kubernetes minor and the Isaac Sim image. | none |
| `training_plan_arn` | Flexible Training Plan for the learner instance group. `fsx_subnet_id` must be in the plan's Availability Zone. | none (on-demand learner) |
| `create_hyperpod_cluster` | `false` deploys EKS, FSx and the operators without the HyperPod cluster, for the first pass of `deploy-hyperpod-eks.sh`. Passing `false` to an existing stack deletes its HyperPod cluster. | `true` |

`kubernetes_version` and `fsx_subnet_id` (see [EKS](#eks)) are also required for
HyperPod, on every deploy.

## Training

| Key | Description | Default |
| --- | --- | --- |
| `mode` | `train` or `eval`. | `train` |
| `resource_profile` | `full`; `small-node` for a short run on a four-GPU learner and two rollout nodes that checks the pipeline end to end; or `single-node` (EKS only) to run four learner GPUs and four rollout workers on one `g6e.48xlarge` or `g7e.48xlarge`. | `full` |
| `learner_instance_type` | Learner instance type. HyperPod types start with `ml.`. | EKS: `g6e.48xlarge` (`g6e.12xlarge` for `small-node`). HyperPod: `ml.p5.48xlarge` (`ml.g6e.12xlarge` for `small-node`) |
| `rollout_instance_type` | Rollout instance type. A rollout pod requests 24 vCPU and 200 GiB of memory. | `g6e.8xlarge` (EKS), `ml.g6e.8xlarge` (HyperPod) |
| `num_rollout_workers` | Number of rollout worker pods, one per rollout node. | EKS: `4`. HyperPod: `8`. `small-node`: `2` |
| `envs_per_worker` | Simulation environments per rollout worker. Lower values use less GPU memory on the rollout nodes. | `32` (`2` for `small-node`; with `learner_lifecycle=on-demand`, `4` on EKS and `8` on HyperPod) |
| `max_epochs` | Train only. Number of global steps to run. | `1000` (`1` for `small-node`) |
| `val_check_interval` | Train only. Run an evaluation every N global steps and log it to TensorBoard. The checkpoint save interval must be divisible by N. Not available with `learner_lifecycle=on-demand`. | off |
| `model_path` | Model directory under `/mnt/fsx` to train from or to evaluate. | `/mnt/fsx/models/GR00T-N1.5-RL-Rheo-AssembleTrocar` |
| `train_run_id` | Train only. Name of the run, up to 80 letters, digits, `_`, `.` or `-`. It names the results directory, and the head pod then holds after training exits and does not start the same run again from scratch. | timestamped directory |

## Evaluation

These keys apply with `mode=eval`.

| Key | Description | Default |
| --- | --- | --- |
| `eval_ckpt` | Full path under `/mnt/fsx` to an actor checkpoint (`.pt`). Leave unset to evaluate the model at `model_path` alone. | none |
| `eval_total_envs` | Number of evaluation environments (and episodes). Must be divisible by `1 + num_rollout_workers`. | `64` |
| `eval_success_stage` | Task stage that counts as success, `1` to `4`. | `4` |
| `eval_run_id` | Unique evaluation ID, up to 80 letters, digits, `_` or `-`. When set, the result is written to S3 under `rl-eval-results/<id>/`. | none |
| `eval_start_gate_timeout` | Positive number of seconds the evaluation head waits for the evaluation controller's start signal before it loads the model or simulator. The controller sends the signal once the GPU nodes and Ray pods are ready. Requires `eval_run_id`. | none (no gate) |
| `eval_actor_gbs` | Overrides `actor.global_batch_size` so the configuration validates at unusual node counts: it must be divisible by 128 times the node count (for example `1280` for ten nodes). | `2048` |
| `task_description` | Language instruction given to the policy. | `install trocar from box` |
| `eval_inject_noise` | `true` samples actions with training-time noise. Requires a patched RLinf on FSx; has no effect otherwise. | off (deterministic) |
| `noise_level` | Noise level used with `eval_inject_noise=true`. | `0.3` |
| `save_video` | EKS only. `true` writes MP4 rollout videos to the results directory under `video/eval/`. | off |

## On-demand learner and cross-region

See [`../runbooks/on-demand-ppo-learner.md`](../runbooks/on-demand-ppo-learner.md)
and [`../runbooks/cross-region-ppo.md`](../runbooks/cross-region-ppo.md).

| Key | Description | Default |
| --- | --- | --- |
| `learner_lifecycle` | `always-on`, or `on-demand` (experimental): a CPU node hosts the Ray head, both GPU groups start at zero and a separate controller allocates them. Train only; at most 16 rollout workers. | `always-on` |
| `control_node_ami_release` | Required with `learner_lifecycle=on-demand`. EKS AL2023 standard AMI release for the CPU head node, matching `kubernetes_version`. | none |
| `cross_region_role` | EKS only, with `learner_lifecycle=on-demand`. `rollout` or `learner`: the half of a cross-region run that this region hosts. Requires `image_uri` pinned by digest. | none |
| `cross_region_peer_bucket` | Required with `cross_region_role`. The other region's data bucket; it must differ from `s3_data_bucket`. | none |
| `cross_region_peer_prefix` | Required with `cross_region_role`. Key prefix used in both buckets for the data the regions exchange. This region writes under it in its own bucket and reads it in the peer bucket. | none |

## Retired selectors

`compute_backend=sagemaker` and `compute_backend=batch-mnp` are no longer
supported and fail with a message that names the supported backends.
