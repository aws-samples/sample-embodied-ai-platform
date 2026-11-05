# Cross-region durable-batch PPO

This optional path runs collection and learning in separate regional EKS/Ray
clusters. The native synchronous PPO phases, artifact IDs and checkpoint lineage
are retained. The default same-region controller is unchanged.

The sequence is `C0 → B0 → C1 → B1 → C2` for two updates. Learner jobs export the
full checkpoint to their own S3 bucket, then publish its policy profile. Rollout
jobs import only policy weights and their original manifest/ID. They publish full
batches. Learner jobs import those batches and restore the full checkpoint already
on learner FSx, including optimizer and per-rank RNG state. A policy cache cannot
be used for learner restoration.

## Prepare the regional deployments

Use the opt-in `cross_region_role=learner|rollout` deployment settings, with
explicit `cross_region_peer_bucket` and `cross_region_peer_prefix`. Each regional
deployment keeps a CPU head and starts only its role's GPU node group at zero.
The learner can use ordinary On-Demand G capacity or an existing Capacity Block;
the rollout region does not require the learner's reservation. Runtime settings
use canonical `backend=eks` and `learner_capacity_mode=on-demand|capacity-block`.
An omitted mode infers block capacity from a supplied reservation ID, otherwise
On-Demand. The old `eks-capacity-block` backend name remains an alias. See the
[EKS lifecycle runbook](eks-capacity-block-learner.md) for four- and eight-GPU
profiles and deployment inputs; no component purchases a reservation.

Each runtime exports `on_demand/deployment.json`. Preserve the entire resolved envelope:
role, region, EKS identity, namespace, local head service, Ray address and
`ray_jobs_address` (`http://<head_service>:8265`), service
account, runtime ConfigMap, PVC, digest-pinned image, `python_executable` and
`python_path`. Both images must have the same digest; their registry URLs can differ.

Both filesystems need the same logical `/mnt/fsx/...` paths and matching input
fingerprints. Stage the pinned native runtime, source and input model in each
region before running. The runtime ConfigMap must include `regional_job.py`,
`cross_region.py`, `transport.py` and `cross_region_store.py`.
Each regional CPU head exposes its own pod name, UID and namespace as read-only
files under `/etc/gr00t-podinfo` through the Kubernetes Downward API. A parent
preflight can associate filesystem reads with that actual head and its mount
without adding Kubernetes API permissions to the pod's service account.

The Job service accounts need regional S3 access. Rollout reads the learner policy
objects and writes its batches/results; learner reads rollout batches and writes
full checkpoints, policies and results. Both read the canonical learner authority
and request records. The operator writes authority/request records and reads both
regions' results and receipts. Prefix-scoped grants must cover the configured
prefix and run hash. Verify connectivity to both regions' S3 endpoints; a local
S3 endpoint alone is not evidence of cross-region access.

The parent supervisor owns capacity changes and independent deadline guards.
This coordinator does not create infrastructure or purchase capacity.
The outer configuration's bucket/prefix must exactly match the corresponding
deployment envelope. Each deployment's peer bucket/prefix must name the other
deployment. These deployed locations anchor the authority, outputs and imports;
changing an outer prefix cannot establish a second owner for the same deployment.

## Configuration and capacity hook

Save one native specification with training configuration, input fingerprints,
worker counts, limits, steps and an absolute `hard_deadline_epoch`. When starting
from the existing CLI's prepared spec, use
`on_demand.cross_region.shared_spec(prepared_spec)` to remove only top-level
`cluster_arn`, `capacity` and `image_uri`. Do not independently prepare regional
specifications: the complete spec must hash identically in both regions.

Create the operator JSON once, using resolved deployment envelopes:

```python
import json
from pathlib import Path
from on_demand.cross_region import shared_spec

spec = shared_spec(json.loads(Path("prepared-native-spec.json").read_text()))
learner = json.loads(Path("learner-deployment.json").read_text())
rollout = json.loads(Path("rollout-deployment.json").read_text())
config = {
    "schema": 1,
    "spec": spec,
    "journal_directory": "/srv/gr00t/operator-journal/example-run",
    "cleanup_deadline_epoch": GPU_RELEASE_DEADLINE_EPOCH,
    "capacity_factory": "regional_capacity:make_capacity",
    "learner": {
        "context": "learner-context",
        "kubeconfig": "/srv/gr00t/learner-kubeconfig",
        "deployment": learner,
        "bucket": learner["bucket"],
        "prefix": learner["prefix"],
        "deadline_epoch": LEARNER_WORK_DEADLINE_EPOCH,
    },
    "rollout": {
        "context": "rollout-context",
        "kubeconfig": "/srv/gr00t/rollout-kubeconfig",
        "deployment": rollout,
        "bucket": rollout["bucket"],
        "prefix": rollout["prefix"],
        "deadline_epoch": ROLLOUT_WORK_DEADLINE_EPOCH,
    },
}
Path("cross-region.json").write_text(json.dumps(config, indent=2))
```

Replace the uppercase deadline constants with the supervisor's existing absolute
cutoffs. Role work cutoffs must be at or before `spec.hard_deadline_epoch`.
`cleanup_deadline_epoch` is the fixed **GPU release** cutoff, not a later
foundation teardown deadline. Never regenerate these times on restart.

`regional_capacity.make_capacity(config)` must return an adapter implementing:

```python
class RegionalCapacity:
    def wait(self, role, count, deadline_epoch):
        # Route to the role's EKS adapter and its configured capacity mode.
        # Return only after actual instance AND local Ray readiness/release.
        # Convert epoch to monotonic at the existing adapter boundary.
        # Raise on failure or deadline expiry.
        ...
```

This is an executable dependency: `--execute` loads the factory and every phase
uses its `wait` method before dispatch. Programmatic integration is
`Coordinator(config, capacity).run()`. Bootstrap waits for learner=1; collection
waits for learner=0 and rollout=N; learning waits for learner=1. Every successful
learner checkpoint is followed by learner=0 at the next fresh collection
transition or final cleanup. Cached phase traversal never changes capacity,
so restarting during an active learn phase cannot release its learner.
The `finally` path attempts both learner=0 and rollout=0 even if the first
release fails.

The parent adapter must enforce the original deadlines, check the independent
guard, and confirm remote Ray readiness with short calls. The coordinator cannot
enforce an adapter deadline if the adapter blocks forever. Capacity acquisition
and phase deadlines are persisted and bounded by the role/run cutoffs.
The phase clock starts before capacity acquisition. Its budget must cover
release/recycling, readiness, input transfer, native execution and output export.
`acquire_seconds` is a sublimit within that clock, not additional execution time.
Measure cold node startup separately from a CPU-head preflight, and allow for
replacement nodes to pull the runtime image again.

## Preview, execute and resume

From `training/gr00t/rl`, with the parent adapter on `PYTHONPATH`:

```bash
PYTHONPATH=docker:$PYTHONPATH python -m on_demand.cross_region --config cross-region.json
PYTHONPATH=docker:$PYTHONPATH python -m on_demand.cross_region --config cross-region.json --execute
```

Preview validates configuration and renders the initial Job/immutable request
ConfigMap without accessing AWS or Kubernetes. Execution uses 10-second kubectl
request timeouts and 15-second subprocess timeouts, with explicit regional context
and namespace. It never relies on a long-running `kubectl exec` or log stream.

Each CPU Job mounts the regional runtime and PVC, uses the S3-authorized service
account and `/isaac-sim/python.sh`, and explicitly sets `RAY_ADDRESS` to its local
head service. It submits the native phase asynchronously through that head's
Ray Jobs HTTP API, using a deterministic submission ID and calls bounded to
five seconds. It does not initialize Ray in the separate Kubernetes Job pod.
All CPU, GPU, memory and custom resource arguments are omitted so pinned Ray
2.47 runs the driver on the existing head. Preflight must confirm the dashboard
serves Ray 2.47.0 and that worker-node driver placement has not been enabled.
No additional Ray node is created.
Temporary dashboard connection failures, including the initial version check,
retry within the original deadline. If a submission response is lost, the
driver reconciles the same ID; it resends the identical payload only while the
job remains absent and has never been acknowledged or observed. An incompatible
Ray version or a conflicting job identity stops dispatch.

The head driver reads the request and writes its log on the shared regional FSx
path. Ray Jobs supplies its local GCS address; the driver checks it against the
head's existing local Ray session. The submission does not propagate a control
`NODE_ROLE` through the job-wide runtime environment to GPU workers.
Kubernetes Jobs have `restartPolicy=Never`, `backoffLimit=0`, bounded active
deadlines and deterministic request-derived names. Their drivers independently
check the absolute work deadline, including after delayed scheduling, import
inputs before phase execution and publish outputs before success. Native child
termination uses the matching Ray submission's stop API with bounded confirmation.
The head driver has its own deadline alarm and bounded cleanup, plus an exclusive
driver lock that survives loss of the Kubernetes supervisor. The parent capacity guard is
still required if a process is forcibly killed.

Resume using the exact same command, host, configuration and journal. Ownership
is established by conditional S3 creation at
`<learner-prefix>/<run-hash>/authority.json`, bound to a random persisted authority
ID, machine identity, canonical journal path, configuration and original deadlines.
The journal also holds an exclusive local lock. Other hosts or journals cannot
take ownership. There is no automatic takeover, lease stealing or migration.
Do not delete the authority, request records, journal or Kubernetes Jobs to retry.

The coordinator reconciles existing Jobs by full request and saved execution
manifest, and reuses successful published results without recollection or
relearning. It never infers success from Kubernetes completion alone.
When a Job appears terminal, it rereads and validates its S3 result before
declaring that result missing, allowing publication between the two observations.
If a terminated failed Job needs an explicit retry within its original deadline:

```bash
PYTHONPATH=docker:$PYTHONPATH python -m on_demand.cross_region \
  --config cross-region.json --execute --retry learn:0
```

This increments and persists the attempt only after confirming the old Job is
failed. Inputs, authority and original phase/acquisition deadlines remain fixed.
Committed outputs are verified and republished instead of recomputed. An expired
phase cannot be revived this way. Unknown or still-active Jobs require
reconciliation, not a new request.

## Evidence and qualification

The local journal preserves authority, requests, rendered manifests and terminal
regional results. `coordinator-result.json` reports the latest coordinator outcome
and whether both GPU roles were confirmed released. Regional immutable terminal
results are at
`<role-prefix>/<run-hash>/requests/<request-id>/result.json` and on regional FSx
under `regional-requests/<request-id>/result.json`; the native child log is adjacent.
Missing or invalid results mean unknown. Each learner success requires both its
full export receipt and policy receipt with the same native artifact ID.
Temporary S3 service or connection failures retry publication of the committed
output. Authorization, configuration and local file errors fail immediately
with their original error; they do not restart native training.

Focused offline qualification:

```bash
python -m unittest discover -s infra/tests -p 'test_cross_region_coordinator.py' -v
```

The tests use real Store manifests, the real transport and isolated regional
filesystems with synthetic native payloads. They cover two-update lineage,
full exports, policy isolation, original-host ownership, deadline expiry,
disconnects at each phase boundary, duplicate creates, explicit failed-job retry,
release failures and Jobs rendered from synthesized deployment envelopes.
They do not execute native GPU training.

Before FSx teardown, the parent must independently verify full checkpoint
receipts and all referenced S3 bytes, as well as batches, metrics and logs needed
for audit/replay. A policy export is insufficient for teardown.

Live acceptance remains a separate gate: two real PPO updates, observed native
input fingerprints and lineage, exact transferred bytes and timings, isolated
same-batch replay with recorded numerical tolerance, disconnect/deadline behavior,
and independently audited cleanup in both regions. Offline tests or transport
success alone do not establish that the training goal is complete.
The new G-family cross-region path has not yet been exercised live. Qualification
on a G profile would validate its wiring and state lifecycle, not H100/H200
performance or Capacity Block allocation/reacquisition.
