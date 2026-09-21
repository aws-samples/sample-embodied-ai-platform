# Standalone DCV Workstation Module

A reusable AWS CDK module for deploying GPU EC2 instances with Amazon DCV,
NVIDIA drivers and a containerized IsaacLab simulation environment.

## Overview

This module can be used in two ways:

1. **Standalone** — Deploy independently from `workstation/` with its own VPC
2. **Integrated** — Import the `DcvWorkstation` construct into another CDK app (e.g., gr00t training pipeline)

## Quick Start (Standalone)

```bash
cd workstation
pip install -r requirements.txt

# Bootstrap CDK (one-time per account/region)
AWS_DEFAULT_REGION=us-west-2 cdk bootstrap --profile '<your-profile>'

# Deploy with defaults (IsaacSim 5.1.0, IsaacLab v2.3.0, g6.4xlarge)
AWS_DEFAULT_REGION=us-west-2 cdk deploy --profile '<your-profile>'
```

CloudFormation waits for the bootstrap signal. The instance then automatically
reboots to activate the driver; wait for it to reconnect before starting
simulation. Stack outputs include:

| Output | Description |
|--------|-------------|
| `InstancePublicIP` | Elastic IP address |
| `DCVWebURL` | `https://<ip>:8443` — open in browser |
| `DCVCredentials` | `ubuntu` / `dcv<account_id>` |
| `InstanceId` | For SSM Session Manager access |

## Configuration

The standalone app accepts these optional CDK context values:

```bash
AWS_DEFAULT_REGION=us-west-2 cdk deploy --profile '<your-profile>' \
  --context instance_type=g6.2xlarge \
  --context isaac_sim_version=5.1.0 \
  --context isaac_lab_version=v2.3.0 \
  --context vpc_id=vpc-12345 \
  --context efs_id=fs-12345 \
  --context efs_sg_id=sg-12345
```

### Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `instance_type` | `g6.4xlarge` | EC2 instance type (must be GPU: g4dn, g5, g6, p-series) |
| `isaac_sim_version` | `5.1.0` | Informational; does not select or validate a separate host installation |
| `isaac_lab_version` | `v2.3.0` | Selects the container from the supported version manifest |
| `vpc_id` | Auto-create | Existing VPC ID (if omitted, creates a new VPC) |
| `efs_id` | None | Existing EFS file system ID for persistent storage |
| `efs_sg_id` | None | EFS security group ID (required if `efs_id` is set) |
| `availability_zone` | Unset | Constrain instance subnet selection to an availability zone |

### Supported Version Combinations

The module validates `isaac_lab_version` at synthesis. The current
[version manifest](versions.py) contains one supported container:

| IsaacLab context | Container | Isaac Sim |
|---|---|---|
| `v2.3.0` | `nvcr.io/nvidia/isaac-lab:2.3.0` | 5.1 |

Python and framework packages come from the container. The helper initializes
the pinned LeIsaac package and scene assets on first launch; the legacy
`leisaac_enabled` value does not gate that helper behavior.

## Integrated Usage (Importing into Another CDK App)

To use the DCV workstation in another CDK app (e.g., alongside a Batch training stack):

```python
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../.."))

from workstation import DcvWorkstation, DcvWorkstationProps

class MyTrainingDcvStack(Stack):
    def __init__(self, scope, id, batch_stack, **kwargs):
        super().__init__(scope, id, **kwargs)

        props = DcvWorkstationProps(
            vpc=batch_stack.vpc,              # Share VPC
            efs_id=batch_stack.efs_id,        # Share EFS
            efs_sg_id=batch_stack.efs_sg_id,  # Share security group
            instance_type="g6.4xlarge",
            isaac_sim_version="5.1.0",
            isaac_lab_version="v2.3.0",
            leisaac_enabled=True,
        )

        self.dcv = DcvWorkstation(self, "DCV", props)
```

### Exposed Properties

The `DcvWorkstation` construct exposes these properties for further customization:

| Property | Type | Description |
|----------|------|-------------|
| `vpc` | `ec2.IVpc` | Resolved VPC |
| `instance` | `ec2.Instance` | EC2 instance |
| `security_group` | `ec2.SecurityGroup` | Security group (add custom rules) |
| `instance_role` | `iam.Role` | IAM role (attach custom policies) |
| `elastic_ip` | `str` | Elastic IP address |

## What Gets Installed

The bootstrap script (`configure_dcv_instance.sh`) installs the following on Ubuntu 22.04:

1. NVIDIA 580 open-driver packages (`nvidia-driver-580-open` and matching AWS kernel modules)
2. Ubuntu Desktop + GDM (Wayland disabled for DCV)
3. Amazon DCV server with auto-session creation
4. AWS CLI v2
5. Amazon EFS utilities (for TLS-encrypted mounting)
6. Docker + NVIDIA Container Toolkit
7. The pinned NVIDIA IsaacLab container from NGC
8. `/usr/local/bin/run-isaaclab.sh` for GPU access, display forwarding and persistent caches
9. A host venv at `/home/ubuntu/.venv` containing TensorBoard and the W&B CLI
10. Firefox browser

Launch `run-isaaclab.sh` from a DCV terminal to start the simulation container.
On first use it installs the pinned LeIsaac package and downloads scene assets
into persistent guest directories. GR00T training and policy serving use their
separate training containers.

### Bootstrap Features

- **Idempotent**: State markers in `/var/lib/dcv-bootstrap/` — safe to re-run after failures
- **Retry logic**: Network operations (apt, downloads) retry up to 5 times
- **Structured logging**: Summary at `/var/log/dcv-bootstrap.summary`, detailed log at `/var/log/dcv-bootstrap.log`
- **Graceful degradation**: Critical steps (GPU driver, DCV) fail deployment; non-critical steps (leisaac, Firefox) log warnings and continue

## Monitoring Bootstrap Progress

After deployment, check bootstrap status via SSM:

```bash
aws ssm start-session --target '<instance-id>' --profile '<your-profile>' --region us-west-2
# Then:
sudo cat /var/log/dcv-bootstrap.summary
```

Each step shows `STEP_OK`, `STEP_WARN`, or `STEP_FAIL`. See the script header for detailed troubleshooting commands.

## Cleanup

```bash
AWS_DEFAULT_REGION=us-west-2 cdk destroy --profile '<your-profile>' --force
```

## Module Structure

```
workstation/
├── __init__.py              # Exports DcvWorkstation, DcvWorkstationProps
├── dcv_construct.py         # L3 CDK Construct (core infrastructure logic)
├── dcv_stack.py             # Thin Stack wrapper for standalone deployment
├── versions.py              # Version compatibility matrix + validation
├── configure_dcv_instance.sh # Parameterized host bootstrap
├── run-isaaclab.sh.tpl       # Container launch and LeIsaac setup template
├── app.py                   # Standalone CDK app entry point
├── cdk.json                 # CDK app configuration
├── requirements.txt         # Pinned Python dependencies
└── README.md                # This file
```

## Network Access

By default, the construct allows inbound IPv4 traffic on:

| Port | Protocol | Purpose |
|------|----------|---------|
| 8443 | TCP | Amazon DCV (remote desktop) |
| 6006 | TCP | TensorBoard |
| 8080 | TCP | W&B local server, when started |

For integration in a CDK app, set `DcvWorkstationProps(public_dcv_access=False)`
to omit those public ingress rules and use SSH port forwarding over SSM.
The GR00T SFT app exposes this as `--context public_dcv_access=false`.
The standalone wrapper does not currently forward that context option.
To restrict source IPs, disable the public rules in the integrating app and add
the intended rules through the exposed `security_group` property.
