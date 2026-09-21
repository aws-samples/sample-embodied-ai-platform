# Architecture views

The [architecture guide](../ARCHITECTURE.md#backend-architecture-views) displays
the rendered PNGs for standard EKS and HyperPod with EKS orchestration.
SVG exports and Mermaid source are included for editing and larger displays.

- `part2-03-architecture`: standard EKS managed GPU node groups, preparation,
  storage, logs and the customer VPC's subnet/egress layout.
- `part2-03b-hyperpod`: CodeBuild/ECR preparation, HyperPod learner and rollout
  instance groups, EKS orchestration, customer ENIs and FSx/S3 DRA storage,
  and CloudWatch infrastructure/application monitoring.

The HyperPod cluster box is a management boundary. The diagrams show logical
workflow connections, not every packet route or network interface. They are
reference layouts, not inventories of a live account.

## AWS icon sources

The artwork comes from the official
[AWS Architecture Icons](https://aws.amazon.com/architecture/icons/) package
dated July31,2026. `aws-icons-source.json` records the package URL and source
hashes; `aws-icons/` retains the selected originals. `aws-icons.json` packages
those glyphs for Mermaid, with internal SVG IDs namespaced to avoid collisions.
HyperPod uses the SageMaker AI icon with an explicit label because the package
does not provide a separate HyperPod glyph.

## Render

The helper uses Mermaid CLI11.16.0 with its ELK layout and the bundled icon pack.
Run it from this directory after installing a compatible Mermaid CLI/Chromium:

```bash
python3 render-diagrams.py
```

To render only the HyperPod view:

```bash
python3 render-diagrams.py --diagram part2-03b-hyperpod
```

If Chromium needs additional settings, pass a local Puppeteer configuration:

```bash
python3 render-diagrams.py --puppeteer-config /path/to/puppeteer.json
```

The helper serves the local icon pack on a temporary loopback HTTP endpoint and
closes it after rendering. It does not upload or deploy the diagrams. Markdown
hosts without custom icon-pack support should use the rendered PNGs rather than
trying to render the raw Mermaid source.
