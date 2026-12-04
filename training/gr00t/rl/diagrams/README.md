# Architecture views

The [architecture guide](../ARCHITECTURE.md#backend-architecture-views) displays
the rendered PNGs for standard EKS and HyperPod with EKS orchestration. SVG
exports are included for larger displays.

- `eks-architecture`: standard EKS managed GPU node groups, preparation,
  storage, logs and the customer VPC's subnet and egress layout.
- `hyperpod-architecture`: CodeBuild and ECR preparation, HyperPod learner and
  rollout instance groups, EKS orchestration, customer network interfaces, FSx
  with its S3 data repository association, and CloudWatch monitoring.

The HyperPod cluster box is a management boundary. The diagrams show logical
workflow connections, not every packet route or network interface. They are
reference layouts, not inventories of a live account.

The artwork uses the official
[AWS Architecture Icons](https://aws.amazon.com/architecture/icons/). HyperPod
is shown with the SageMaker AI icon and an explicit label because the icon set
has no separate HyperPod glyph.
