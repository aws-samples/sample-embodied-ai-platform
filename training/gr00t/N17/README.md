# NVIDIA Isaac GR00T N1.7 Training Component

Fine-tune GR00T N1.7 on demonstration datasets with AWS Batch, then evaluate
checkpoints using the shared DCV workstation.

## Links

- [Shared training and job guide](../README.md)
- [Infrastructure and deployment](../infra/README.md)
- [N1.7 deployment and evaluation workflow](SKILL.md)
- [Environment variables](env.example) and [SO-101 modality configuration](so101_modality_config.py)
- [Observation/response format](../references/eval-format.md) and [troubleshooting](../references/troubleshooting.md)

## Prerequisites

> **HuggingFace token required:** N1.7's VLM backbone (`nvidia/Cosmos-Reason2-2B`) is a gated model on HuggingFace. Before running training or evaluation, each user must:
> 1. Create a free account at https://huggingface.co/join
> 2. Accept the license at https://huggingface.co/nvidia/Cosmos-Reason2-2B
> 3. Generate a token at https://huggingface.co/settings/tokens
> 4. Pass `HF_TOKEN` as an environment variable when submitting jobs and starting the policy server

This is different from N1.6, which used the Eagle backbone (not gated, no token needed).

## Deployment

Follow the [shared prerequisites](../infra/README.md#prerequisites), then select
this version when deploying from the repository root:

```bash
cd training/gr00t/infra
cdk deploy IsaacGr00tBatchStack IsaacLabDcvStack --context build_target=n17
```

Retain `build_target=n17` on subsequent deployments of either stack. The
DCV stack depends on Batch, whose default build target is N1.5. The workstation
uses the same IsaacLab container for all three GR00T training versions.

This directory contains the version's Dockerfile, build/workflow scripts,
`env.example`, modality configuration and deployment skill. Infrastructure is
shared in [`../infra/`](../infra/); workstation code is in
[`../../../workstation/`](../../../workstation/).

## Submitting Jobs

Use the [shared Batch job instructions](../README.md#submitting-jobs) after
building the N1.7 image. For N1.7, use `GLOBAL_BATCH_SIZE` in place of the
N1.5 `BATCH_SIZE` setting. The default modality configuration is
`/workspace/scripts/so101_modality_config.py`.

Pass `HF_TOKEN` to every training job, including jobs with custom GPU/resource
overrides. With the token exported in your shell:

```bash
aws batch submit-job \
  --job-name "IsaacGr00tN17Finetuning" \
  --job-queue "IsaacGr00tJobQueue" \
  --job-definition "IsaacGr00tJobDefinition" \
  --container-overrides "$(jq -n --arg token "$HF_TOKEN" \
    '{environment: [{name: "HF_TOKEN", value: $token}]}')"
```

Training defaults to 6000 steps and saves every 2000 steps under
`/mnt/efs/gr00t/checkpoints/<JOB_ID>/`. See the shared guide for dataset format,
GPU/shared-memory sizing and CloudWatch job logs.

## Loss Curve Visualization (W&B Offline)

Training runs log to W&B in **offline mode** by default. Run data is written
to `WANDB_DIR` (defaults to `OUTPUT_DIR` on EFS), so it persists after the
Batch container exits. No server is needed during training.

### Viewing results after training

1. **Start the W&B local server** on the DCV instance:

       ssh 'ubuntu@<DCV_IP>'
       docker run -d --name wandb-local -p 8080:8080 -v wandb-data:/vol wandb/local:latest

2. **Create a local account** at `http://<DCV_IP>:8080` and generate an API key
   from Settings → API Keys.

3. **Sync offline runs** from EFS into the local server:

       export WANDB_BASE_URL=http://localhost:8080
       export WANDB_API_KEY='<your-local-api-key>'
       source ~/.venv/bin/activate
       wandb sync '/mnt/efs/gr00t/checkpoints/<JOB_ID>/wandb/'offline-run-*

4. **View loss curves** at `http://<DCV_IP>:8080` in your browser.

> **Tip:** The W&B server only needs to run when you want to view results.
> Stop it with `docker stop wandb-local` and restart anytime with
> `docker start wandb-local` — data is persisted in the `wandb-data` volume.

### Online mode (optional)

Set `WANDB_MODE=online`, `WANDB_BASE_URL` and `WANDB_API_KEY` in the job's
container overrides. Use the DCV instance's private IP for Batch-to-server
traffic. Follow the [W&B workflow](SKILL.md#phase-7a-visualize-training-metrics-wb)
for server setup and access.

Retain `HF_TOKEN` in N1.7 job overrides alongside the W&B settings.

## Evaluation

### Open-loop evaluation

Start the policy server below, then follow the
[open-loop evaluation workflow](SKILL.md#phase-8a-open-loop-evaluation-optional)
to prepare the dataset metadata and run `gr00t.eval.open_loop_eval`. It reports
MSE and MAE against the selected dataset.

### Closed-loop evaluation (policy server)

Serve a trained checkpoint as a ZMQ policy server for real-time robot control.
On the DCV instance:

```bash
# Authenticate to ECR (instance profile provides credentials)
aws ecr get-login-password --region us-west-2 | \
  docker login --username AWS --password-stdin '<ACCOUNT_ID>.dkr.ecr.us-west-2.amazonaws.com'

# Pull the training image (contains gr00t eval server)
docker pull '<ACCOUNT_ID>.dkr.ecr.us-west-2.amazonaws.com/gr00t-finetune:latest'

# Start the policy server
CHECKPOINT_PATH='/mnt/efs/gr00t/checkpoints/<JOB_ID>/checkpoint-6000'
ECR_URI='<ACCOUNT_ID>.dkr.ecr.us-west-2.amazonaws.com/gr00t-finetune:latest'
docker run --gpus all -d \
  --name gr00t-policy-server \
  --shm-size=8g \
  --network host \
  --entrypoint /bin/sh \
  -e HF_TOKEN=$HF_TOKEN \
  -v "$CHECKPOINT_PATH:/workspace/checkpoint" \
  $ECR_URI \
  -c 'cd /workspace/gr00t-repo && python3 -m gr00t.eval.run_gr00t_server \
    --model-path /workspace/checkpoint \
    --embodiment-tag NEW_EMBODIMENT \
    --host 0.0.0.0'
```

> [!IMPORTANT]
> - **HF_TOKEN is required** — the policy server loads the Cosmos-Reason2-2B backbone at startup, which is gated on HuggingFace.
> - Use `--entrypoint /bin/sh` for the documented container command.
> - `NEW_EMBODIMENT` selects the sample's SO-101 embodiment.
> - `--host 0.0.0.0` listens on all container interfaces; control access with the workstation network settings.

Ensure the DCV security group allows inbound TCP 5555 from the client IP. Clients send observations as msgpack-serialized numpy arrays over ZMQ REQ/REP. See the [SKILL.md](SKILL.md) evaluation section for the full observation/response format specification.

### Closed-loop evaluation with LeIsaac

[LeIsaac](https://github.com/LightwheelAI/leisaac) drives an IsaacSim environment and
feeds observations to the policy server in a closed loop. The `run-isaaclab.sh` helper
auto-installs the leisaac package, downloads scene assets, and clones the evaluation
scripts repo on first launch — no manual prerequisites are needed.

> [!IMPORTANT]
> **Scene assets**: The `leisaac` pip package only ships empty placeholder directories.
> USD scenes (`kitchen_with_orange/scene.usd`) and robot models (`so101_follower.usd`)
> are downloaded automatically by `run-isaaclab.sh` from
> [GitHub releases v0.1.0](https://github.com/LightwheelAI/leisaac/releases/tag/v0.1.0)
> and persisted at `~/leisaac-assets/`. They are mounted at `/assets` inside the container.

**Run the evaluation** (requires a DCV desktop session for the IsaacSim GUI):

```bash
# Launch the IsaacLab container from a DCV terminal
run-isaaclab.sh

# Inside the container:
/workspace/isaaclab/_isaac_sim/python.sh /workspace/scripts/evaluation/policy_inference.py \
    --task=LeIsaac-SO101-PickOrange-v0 \
    --eval_rounds=10 \
    --policy_type=gr00tn1.6 \
    --policy_host=localhost \
    --policy_port=5555 \
    --policy_action_horizon=16 \
    --policy_language_instruction="Pick up the orange and place it on the plate" \
    --device=cuda \
    --enable_cameras
```

> [!NOTE]
> **LeIsaac client:** Use `gr00tn1.6` for this sample's N1.7 SO-101 configuration.
> The pinned LeIsaac revision selects `Gr00t16ServicePolicyClient` and has no
> `gr00tn1.7` selector. See the [format reference](../references/eval-format.md)
> for the source pin and shared nested request format.

See [SKILL.md](SKILL.md) for detailed setup instructions and troubleshooting.

## Configuration (env vars)

See [env.example](env.example) for configuring the training job parameters:
- Dataset sources: `DATASET_LOCAL_DIR`, `DATASET_S3_URI`, `HF_DATASET_ID`
- Uploads: `UPLOAD_TARGET` (hf|s3|none), `HF_TOKEN`, `HF_MODEL_REPO_ID`, `S3_UPLOAD_URI`
- Training: `MAX_STEPS`, `SAVE_STEPS`, `NUM_GPUS`, `GLOBAL_BATCH_SIZE`, `LEARNING_RATE`, `GRADIENT_ACCUMULATION_STEPS`
- Model/data: `BASE_MODEL_PATH`, `MODALITY_CONFIG_PATH`, `EMBODIMENT_TAG`
- Tuning: `TUNE_LLM`, `TUNE_VISUAL`, `TUNE_PROJECTOR`, `TUNE_DIFFUSION_MODEL`
