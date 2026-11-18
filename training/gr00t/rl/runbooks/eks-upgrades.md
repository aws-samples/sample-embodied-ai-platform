# EKS versions and upgrades

Use Kubernetes 1.35 for new EKS-family deployments. The shared version manifest is
[`infra/platform-versions.json`](../infra/platform-versions.json); it pins each minor's add-ons and the KubeRay version.
Older minors remain available for staged migrations. The evaluation controller
never upgrades an existing control plane.

## Select a node image

Standard EKS requires `EKS_NODE_AMI_RELEASE` (`node_ami_release` in CDK). Inspect
the current regional recommendation, then review the corresponding release:

```bash
aws ssm get-parameter --region "$AWS_REGION" \
  --name "/aws/service/eks/optimized-ami/${KUBERNETES_VERSION}/amazon-linux-2023/x86_64/nvidia/recommended" \
  --query Parameter.Value --output text | jq .
```

The returned `release_version` is the managed-node pin. Check component versions
in the matching `awslabs/amazon-eks-ami` release notes before selecting it. Do not
automatically accept a moving recommendation. Deploy a small fleet and verify
its actual kubelet, driver and simulator execution with the unified image.

HyperPod instead requires `HYPERPOD_AMI_ID` (`hyperpod_ami_id`). Find a regional
AL2023 HyperPod base for the intended Kubernetes minor; include deprecated images
when inspecting availability. An image name or date does not establish its exact
driver. The tested 1.35 HyperPod configuration used kubelet 1.35.2
and driver 580.167.08. Recorded 595-driver configurations crashed Isaac Sim 5.1.
The evaluation controller checks branch 580; a new patch still needs a real render
and task run. Image changes on existing HyperPod groups require a separate
replacement plan; do not assume an in-place `ImageId` update is supported.

## Existing standard-EKS clusters

Before upgrading, finish the workload, verify checkpoint export, and scale every
managed node group to zero. Retain the existing stack/cluster names, bucket, FSx
subnet and capacity. Save the deployed template, add-on configuration, Kubernetes
manifests and the original inputs.

Run the commands below from `training/gr00t/rl/infra`. Advance one minor at a time. For each hop, set `KUBERNETES_VERSION` and the matching
`EKS_NODE_AMI_RELEASE`, then preview and execute:

```bash
./deploy-eks.sh --upgrade
./deploy-eks.sh --upgrade --execute
```

The wrapper permits only one minor hop on an idle owned stack. CDK changes the
control plane and kubectl layer, then the explicitly pinned core add-ons before
the managed node groups. The other managed add-ons also have explicit pins.
Review any existing custom add-on settings: this stack uses `OVERWRITE` conflict
resolution. Pause if those settings need preservation or translation.

Inspect the EKS update status and actual add-on versions after each hop. Before
accepting the final target, launch the intended GPU profile and check DNS, VPC
networking, FSx read/write, GPU registration and task execution. An idle add-on
can report degraded health because it has no schedulable nodes; recheck actual
pods once capacity joins. A successful synthesis is not an upgrade test.

Changing between train and eval intentionally changes the learner node-group
layout. For evaluation-only foundations, set `MODE=eval` before deployment.
`--provision-nodes` explicitly starts the selected fleet; omit it for upgrades.

## KubeRay CRD migration

Fresh stacks install two CDK-managed Helm releases in `kuberay-system`:
`kuberay-crds` and `kuberay-operator`, both from the configured version 1.2.2.
The operator skips its built-in CRD installation. The companion chart renders
unaltered upstream CRDs as managed resources, allowing a matched upgrade.

Older installations may have CRDs installed by Helm's `crds/` directory without
release ownership. Preflight refuses to adopt them implicitly. Before migration:

1. Export all three CRDs and inventory RayClusters, RayJobs and RayServices across
   all namespaces. Check whether another application owns or uses them.
2. Compare their schemas and stored versions with the packaged definitions.
   Resolve incompatible schemas and preserve application data before proceeding.
3. For compatible CRDs that this deployment is authorized to manage, explicitly
   assign ownership to the companion release. This changes who will delete them
   during stack teardown; it is not just a cosmetic label.

```bash
kubectl get crd rayclusters.ray.io rayjobs.ray.io rayservices.ray.io -o yaml > ray-crds-before.yaml
kubectl get rayclusters,rayjobs,rayservices -A -o yaml > ray-resources-before.yaml
# Only after reviewing compatibility and ownership:
kubectl label crd rayclusters.ray.io rayjobs.ray.io rayservices.ray.io \
  app.kubernetes.io/managed-by=Helm --overwrite
kubectl annotate crd rayclusters.ray.io rayjobs.ray.io rayservices.ray.io \
  meta.helm.sh/release-name=kuberay-crds \
  meta.helm.sh/release-namespace=kuberay-system --overwrite
```

Redeploy with the same pins, then inspect both Helm releases, CRD schemas and
Ray resources. Do not delete CRDs as a shortcut: Kubernetes also deletes their
custom resources. For a shared cluster whose CRDs belong elsewhere, keep the
existing owner and design a separate integration instead of adopting them.

Changing the packaged version means replacing the archive and its provenance
record, updating `platform-versions.json`, and testing both backends. The ZIP contains a chart directory with `Chart.yaml` at its root, as required
by CDK's Helm provider; it is not a Helm `.tgz` package. It includes the
upstream license. Its recorded checksum is checked during synthesis.
