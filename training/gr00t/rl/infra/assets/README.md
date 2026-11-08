# Helm chart assets

CDK uploads these charts to its bootstrap S3 bucket before creating the cluster.
The Helm provider installs the staged files, avoiding public chart-repository
downloads during CloudFormation operations. Nodes still pull the container images
referenced by the charts.

| Chart | Version | Purpose |
| --- | --- | --- |
| KubeRay CRDs | 1.2.2 | Manage the matching upstream CRDs as Helm resources. |
| KubeRay operator | 1.2.2 | Run the operator with CRD installation skipped. |
| NVIDIA device plugin | 0.20.0 | Expose GPUs on standard EKS nodes. |

Each ZIP has `Chart.yaml` at its root, as required by the CDK provider.
Its adjacent JSON records the checksum and provenance. The operator and device
plugin packages preserve every upstream chart file's contents.

To rebuild those packages, download the archives identified in their JSON files,
then run from `infra/`:

```bash
python vendor-helm-charts.py kuberay-operator \
  --archive /path/to/kuberay-operator-1.2.2.tgz
python vendor-helm-charts.py nvidia-device-plugin \
  --archive /path/to/nvidia-device-plugin-0.20.0.tgz
python -m unittest discover -s tests -p test_helm_assets.py -v
```

The vendor script checks the pinned upstream checksum before writing files.
When upgrading, update `platform-versions.json`, the script's pins, and the
associated licenses and notices. Update the KubeRay CRD companion package with
`vendor-kuberay-crds.py` at the same time as the operator.

Upstream license and notice files are retained in [licenses](licenses/), with
their source URLs and checksums in [SOURCES.json](licenses/SOURCES.json).
