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

Synthesis verifies each archive against its recorded checksum. The chart
versions are fixed with `platform-versions.json`; changing one means replacing
the archive, its JSON record and the associated licenses and notices together.

Upstream license and notice files are retained in [licenses](licenses/), with
their source URLs and checksums in [SOURCES.json](licenses/SOURCES.json).
