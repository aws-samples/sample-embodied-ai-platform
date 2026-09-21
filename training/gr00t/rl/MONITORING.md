# Monitoring GR00T post-training

Use the CloudWatch operator dashboard for fleet activity and checkpoint health,
and [TensorBoard](#tensorboard) for the training scalars exported by RLinf.

## CloudWatch operator dashboard

The optional operator-host collector combines RLinf measurements with the
Container Insights and FSx metrics already produced by either EKS backend.
It reads the named Ray training head and publishes structured records using
CloudWatch Embedded Metric Format. It does not start, stop or recover training.

| Operator question | Dashboard measurements |
|---|---|
| Is simulation feeding the learner? | GPU activity by node, logged trajectories per collection second, collection duration. |
| Is the learner keeping up? | Per-device GPU utilization and memory, complete PPO iteration duration. |
| Is communication expensive? | Policy-weight synchronization duration and node network traffic. |
| Is policy improving? | Training episode return and `success_once` for the configured environment. Evaluate checkpoints consistently for a quality comparison. |
| Is progress protected? | Checkpoint files verified against S3, FSx export-queue age, native checkpoint/recovery/completion logs. |

The overview shows GPU 0 on each node; the detailed panels retain all learner
devices. Missing data stays missing. A quiet GPU is not by itself evidence of a
bottleneck: synchronous PPO alternates rollout and learning work.
The overview displays trajectory rate per collection minute for readability;
the stored metric uses trajectories per collection second.

## Prepare a run

Use a named training run with CloudWatch logging enabled. Keep the deployment's
Kubernetes context and Python environment available on the operator host:

```bash
cd training/gr00t/rl/infra
python -m pip install -r ../scripts/requirements-monitoring.txt
mkdir -p .monitoring
```

Create `.monitoring/run.json` with the actual values for your deployment:

```json
{
  "run_id": "<TRAIN_RUN_ID>",
  "region": "<AWS_REGION>",
  "cluster_name": "<EKS cluster name>",
  "backend": "hyperpod-eks",
  "ppo_mode": "sync",
  "learner_gpus": 4,
  "filesystem_id": "<FSx file system ID>",
  "s3_run_uri": "s3://<bucket>/rl-training/results/isaaclab_ppo_gr00t_assemble_trocar_hyperpod-eks_train/<TRAIN_RUN_ID>",
  "dashboard_name": "GR00T-RL-PostTraining"
}
```

For standard EKS, set `backend` to `eks` and use the matching cluster and exported
run prefix. `ppo_mode` must match the head pod's actual environment. This example
uses the synchronous configuration. Custom configuration names need their matching
run prefix. The S3 directory must end in the exact run ID.

Optional fields include `kubernetes_namespace` (`training`), `raycluster`
(`gr00t-rl-training`), `log_group` (`/gr00t/rl/monitoring`) and `metric_namespace`
(`GR00T/RL`). Use separate run IDs and cursor files for separate experiments.

## Preview before publishing

Once a named training head is running, inspect its measurements and collect its
node identities. This performs read-only Kubernetes requests:

```bash
python ../scripts/cloudwatch_monitor.py \
  --config .monitoring/run.json --kubernetes \
  --state .monitoring/state.json \
  --output .monitoring/records-preview.json \
  --runtime-config-out .monitoring/observed-run.json
```

The preview can be empty before the first PPO iteration finishes. The collector
waits for the core scalar record rather than publishing a partially flushed
iteration. Preview the dashboard after Container Insights has emitted node metrics:

```bash
python ../scripts/cloudwatch_dashboard.py \
  --config .monitoring/observed-run.json \
  --discover --expected-account "$CDK_DEFAULT_ACCOUNT" \
  --output .monitoring/dashboard.json
```

`--discover` reads CloudWatch metric metadata and updates the selected local
configuration. It does not create the dashboard. The account assertion must be an
account you intend to use; do not substitute a different profile just to bypass
an identity mismatch.

## Publish and follow training

After reviewing the configuration and preview, start the bounded collector:

```bash
python ../scripts/cloudwatch_monitor.py \
  --config .monitoring/observed-run.json --kubernetes \
  --watch --interval 60 --max-seconds 21600 \
  --state .monitoring/state.json \
  --expected-account "$CDK_DEFAULT_ACCOUNT" \
  --update-dashboard --execute
```

The process creates its monitoring log group with 30-day retention when absent.
It writes only the selected monitoring stream and dashboard. The operator needs
CloudWatch dashboard/metric read access, Logs create/write/retention access, and
S3 list access to the run's checkpoint prefix, in addition to the existing
Kubernetes read/exec access.

Keep this process separate from the recovery monitor and the compute teardown
deadline. It observes new Ray heads after replacement, preserves previous node
identities, and refreshes dashboard sources as metrics become available. It
refuses a different run or changed training image/configuration. It stops after
successful training and the configured checkpoint-export checks, or at its own
time limit. Repeated Kubernetes read failures also stop it with an error.

The dashboard overview and detailed panels are available in **CloudWatch →
Dashboards → GR00T-RL-PostTraining**. A live configuration defaults to the last
three hours. Optional ISO `start` and `end` fields select a historical window.

To apply a prepared dashboard independently:

```bash
python ../scripts/cloudwatch_dashboard.py \
  --config .monitoring/observed-run.json \
  --output .monitoring/dashboard.json \
  --expected-account "$CDK_DEFAULT_ACCOUNT" --execute
```

If an owned dashboard already exists with different inputs, review the new JSON
and add `--replace`. A dashboard without this sample's ownership marker is never
overwritten. Dashboard identity and body are checked again after applying it.

## Retained records

To prepare metrics from original TensorBoard files already downloaded to the
operator host, replace `--kubernetes` with `--events <local-run-directory>`.
The optional `--output` file can be reviewed and then supplied through
`--records <file>` with `--execute`. Original event timestamps are retained.
CloudWatch Logs rejects timestamps outside its ingestion window; the publisher
fails rather than moving old measurements to the present.

For a historical dashboard, its query end time must also be after the log group's
creation time. To show older measurements in their original window, select an
existing training log group that predates them through `log_group`. The collector
creates a separate run-named stream and preserves the group's existing retention.
Application queries filter that exact stream as well as the run ID.

The publisher emits both structured log fields and EMF custom metrics.
Application panels query the structured logs, which also makes them useful for
retained records whose custom metrics may not become queryable immediately.
The publication cursor avoids normal replays. A crash after AWS accepts a batch
but before the cursor is saved can duplicate delivery; dashboard queries use
per-minute maxima of gauge values rather than summing duplicate events.
Native GPU curves use one-minute averages. Inspect individual log records when
several PPO iterations fall within one minute.

## Interpretation and limits

- `TrajectoriesPerCollectionSecond` divides the logged trajectory count by the
  matching rollout timer within the same synchronous iteration. It is not
  simulator frames per second, unique training samples, or a sync/async speedup.
- `PpoStepSeconds` includes the complete outer iteration. Nested timers must not
  be added as independent phases, and subtracting rollout time does not establish
  learner-only compute time.
- `TrainingSuccessOncePercent` uses the training environment's selected success
  threshold. It is not the four-stage checkpoint evaluation. The known unreliable
  `success_at_end` metric is excluded.
- Nonfinite monitored scalars are counted in `NonfiniteScalarCount` and named in
  the structured record. They are not replaced by zeros.
- Checkpoint verification requires weights, distributed metadata and the
  recorded shards, with matching nonzero S3 object sizes after a native completed
  iteration. This is an export check, not a model-quality or cryptographic
  integrity test. FSx queue age alone cannot replace it.
- The collector itself needs an available operator host. CloudWatch logging,
  custom metrics, queries and dashboards have their own charges and retention.
  Keep the collector duration and log retention appropriate for the experiment.

Run the local contract checks with:

```bash
python -m unittest discover -s ../scripts/tests -v
```

## TensorBoard

Use TensorBoard to inspect rollout returns and policy and value losses.
Retained event files can be viewed after training compute has stopped.
The training configuration enables the TensorBoard logger; the EKS/HyperPod
entrypoint sets its output directory to:

```text
/mnt/fsx/rl-training/results/<config>_<backend>_train/<run-id-or-timestamp>/tensorboard/
```

FSx exports this directory to the matching S3 prefix. Use the deployment's actual
results bucket, which may differ from a bucket in an older shell environment.
From the repository root, prepare a local Python environment and list retained
runs using your configured AWS CLI credentials with S3 list/read access:

```bash
cd training/gr00t/rl/infra
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r ../scripts/requirements-monitoring.txt

export AWS_REGION='<AWS_REGION>'
export S3_DATA_BUCKET='<BUCKET_WITH_RETAINED_RESULTS>'
RUN_GROUP='isaaclab_ppo_gr00t_assemble_trocar_hyperpod-eks_train'
aws s3 ls "s3://${S3_DATA_BUCKET}/rl-training/results/${RUN_GROUP}/"
```

The example selects synchronous HyperPod training. For standard EKS, use the
`_eks_train` suffix; for an async or custom configuration, use its actual config
name. Select the run ID or timestamp directory from the listing. It must match
the training head's logged `Log dir`; a resume using `RESUME_LOG_DIR` keeps the
original prefix.

Download all event files for that one run, inspect the available tags, and start
TensorBoard bound to loopback:

```bash
TRAIN_RUN_ID='<RUN_ID_OR_TIMESTAMP>'
S3_RUN_URI="s3://${S3_DATA_BUCKET}/rl-training/results/${RUN_GROUP}/${TRAIN_RUN_ID}"
TB_DIR="$PWD/.monitoring/tensorboard/${RUN_GROUP}/${TRAIN_RUN_ID}"
mkdir -p "$TB_DIR"
aws s3 sync "${S3_RUN_URI}/tensorboard/" "$TB_DIR/" \
  --exclude "*" --include "events.out.tfevents.*"
tensorboard --inspect --logdir "$TB_DIR"
tensorboard --logdir "$TB_DIR" --host 127.0.0.1 --port 6006
```

Open `http://127.0.0.1:6006`. If the commands run on a remote operator host,
keep TensorBoard running there and open this tunnel from your laptop:

```bash
ssh -N -o ExitOnForwardFailure=yes \
  -L 127.0.0.1:6006:127.0.0.1:6006 '<USER>@<OPERATOR_HOST>'
```

Then open the same local address on your laptop. In **Scalars**, select the
downloaded run and these tags:

- `env/return`
- `train/actor/policy_loss`
- `train/actor/total_loss`
- `train/critic/value_loss`

Set the horizontal axis to **Step**, **Smoothing** to **0**, and turn off
**Ignore outliers in chart scaling** to view the recorded values without smoothing.
Your curves reflect your selected run's measurements.

To refresh during training, rerun the `aws s3 sync` command in another terminal
with the same variables, then reload the Scalars view. This refreshes the local
copy; it does not force an FSx export. Allow for event flushing and FSx-to-S3
export delay if files or recent steps are missing.
Keep all event files from the selected prefix together, including files created
after a restart. Use a separate local directory for each run and match its run ID,
configuration and PPO mode when comparing TensorBoard with the dashboard or
checkpoint/recovery logs.
