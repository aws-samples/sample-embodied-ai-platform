# Troubleshooting

## Bootstrap Issues

**Bootstrap failed partway:** The script is idempotent — re-running skips completed steps.
SSH in and check `sudo cat /var/lib/cloud/instance/scripts/part-001` for the full script.
Re-run with `sudo bash /var/lib/cloud/instance/scripts/part-001`.

**SSM "TargetNotConnected":** The instance is booting or the SSM agent is still registering.
Wait 3-5 minutes after instance start and retry — the SSM agent retries credential acquisition
on boot, so `TargetNotConnected` is transient and not a sign of a broken instance.

**CDK destroy "Cannot delete export":** Happens when destroying Batch before DCV.
Always destroy DCV first.

## GPU and Driver Issues

**nvidia-smi fails after first deploy:** The NVIDIA kernel module can't load via `modprobe`
on the same boot that installs the driver. Run `sudo reboot` and reconnect after ~60
seconds. This only affects the first deploy.

## Container Issues

**"No CUDA GPUs are available" in isaac-lab:2.3.0:** Likely caused by stale kit cache
from a previous IsaacSim version mounted into the 2.3.0 container. Clear the cache:
```bash
rm -rf ~/docker/isaac-sim/cache/*
docker run --rm --gpus all --entrypoint nvidia-smi nvcr.io/nvidia/isaac-lab:2.3.0
```

**`--shm-size=8g` required:** Both open-loop eval and policy server need this flag or
DataLoader workers crash with a bus error.

**Container command fails to start:** Use the entrypoint from the matching
version's guide: `/bin/sh` for the N1.6/N1.7 shell commands, and `python` for the
N1.5 inference command. Select the image from that version's deployment outputs;
a mutable `latest` tag alone does not identify the GR00T version.

**Helper script not found:** If `run-isaaclab.sh` doesn't exist, check the bootstrap
summary for `create-helper-script` status. If missing, the container setup step failed —
check detailed logs: `grep -A 50 "pull-isaaclab-container" /var/log/dcv-bootstrap.log`.

**IsaacLab container cache dirs owned by root:** `run-isaaclab.sh` creates cache dirs
(`~/docker/isaac-sim/cache/...`) on first run; if a prior `docker run` created them as root,
subsequent runs fail with "permission denied". Fix:
```bash
sudo chown -R ubuntu:ubuntu ~/docker/ ~/isaaclab-pkgs/
```

## Policy Server Issues

**Select the server for the training version:**
- **N1.5:** `inference_service.py --server` with lowercase `--embodiment_tag new_embodiment`
  and `--data_config so100_dualcam`. Uses the pinned LeIsaac N1.5 client and flat observations.
- **N1.6:** `run_gr00t_server.py` with uppercase `--embodiment_tag NEW_EMBODIMENT` (tyro
  parses enum names). Uses `--entrypoint /bin/sh`.
- **N1.7:** Uses the same server module and nested format as N1.6, with
  `HF_TOKEN` and access to the gated backbone required at server startup.

## LeIsaac / Eval Issues

**Policy request rejected or `KeyError: 0` during eval:** Inspect the server's
original error and compare the request with the checkpoint's modality config.
The pinned LeIsaac clients and this sample's N16/N17 SO-101 configs use
`annotation.human.task_description`. Do not add an `.action.` segment without
evidence that the checkpoint expects it. N1.5 uses flat observations; N1.6/N1.7
use nested observations. See [the format reference](eval-format.md) and run the
[direct policy-server test](policy-server-test.md) with the matching image.
The workstation helper patches headless keyboard handling, not language keys.

**LeIsaac import fails inside container:** Verify the persistent package dir is mounted:
`ls /workspace/isaaclab-pkgs/.leisaac-installed`. If missing, the auto-install didn't run —
exit the container and run `run-isaaclab.sh` again (it retries on each launch).

## EFS and DCV Issues

**EFS not mounted after instance stop/start:** The `efs-ensure-mount.service` systemd unit
(installed by the bootstrap) retries the mount after `network-online.target`. If you deployed
before this fix was added, mount manually:
```bash
sudo mount -t nfs4 -o nfsvers=4.1 'fs-<ID>.efs.us-west-2.amazonaws.com:/' /mnt/efs
```
New deployments use `nofail` in fstab (boot doesn't hang) plus `efs-ensure-mount.service`
(retries up to 10 x 10s after the network is ready).

**DCV "no session available" after stop/start:** For new deployments, `dcv_construct.py`
writes `create-session = true` under `[session-management/automatic-console-session]` in
`/etc/dcv/dcv.conf`, so DCV auto-creates a console session on every server start. For
existing instances, apply manually then restart:
```bash
sudo sed -i '/\[session-management\/automatic-console-session\]/,/\[/{s/^#create-session = true/create-session = true/}' /etc/dcv/dcv.conf
# If the section is absent entirely:
printf '\n[session-management/automatic-console-session]\ncreate-session = true\nowner = ubuntu\n' | sudo tee -a /etc/dcv/dcv.conf
sudo systemctl restart dcvserver
```

## CodeBuild Issues

**N1.6 CodeBuild fails: `cc1plus` killed (OOM):** PyTorch3D's C++ compilation exhausts
CodeBuild LARGE's 15 GB RAM when all 8 ninja workers run in parallel. The fix
(`MAX_JOBS=2` in `N16/Dockerfile`) limits concurrent compilation. If you see
`fatal error: Killed signal terminated program cc1plus`, confirm the build uses
that Dockerfile and rebuild with the configured limit.
