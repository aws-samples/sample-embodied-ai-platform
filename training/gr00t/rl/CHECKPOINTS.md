# Checkpoints and evaluation metrics

Use this reference with the [deployment guide](README.md) and the
[pinned runtime revisions](ARCHITECTURE.md#rlinf-and-workflow-revisions).

## Starting checkpoint files

An SFT-to-RL experiment starts from the task's supervised fine-tuning checkpoint.
The default preparation pipeline stages an already RL-trained model, so select
your SFT directory explicitly through `MODEL_PATH` or the `model_path` context.

The task SFT export used with this runtime has the following core layout:

```text
gr00t-trocar-sft/
├── config.json
├── experiment_cfg/
│   └── metadata.json
├── model.safetensors.index.json
├── model-00001-of-00002.safetensors
└── model-00002-of-00002.safetensors
```

Treat this as an example of the selected task export, not a universal VLA file
layout. Before staging:

- Keep the model configuration and experiment metadata with their matching
  weights. The metadata includes the task/embodiment information used by the
  model's input and output transformations.
- Check that every weight shard referenced by `model.safetensors.index.json`
  exists and is nonempty. Other exports can use a different shard count.
- Preserve additional processor or tokenizer files when they are part of the
  selected export. Do not borrow files from another GR00T version or add an
  assumed `processor_config.json` that is absent from the original package.
- Keep the task configuration overlay from the same repository revision.
  Scene assets and code are staged separately from the model weights.

Set the directory once for the commands below:

```bash
export SFT_LOCAL_DIR='<complete-local-SFT-directory>'
```

### Match the camera resolution in the model metadata

The simulator renders 640×480 camera images, and the model checks incoming
frames against the resolution recorded in `experiment_cfg/metadata.json`. The
public task checkpoint
[`nvidia/GR00T-N1.5-3B_Assemble_Trocar`](https://huggingface.co/nvidia/GR00T-N1.5-3B_Assemble_Trocar)
records 224×224 for its three cameras, so training or evaluation from an
unmodified copy stops with a resolution mismatch reported by
`VideoToTensor.check_input`. Set the recorded resolution to the rendered size
before uploading. The model still resizes frames to its own input size, so its
weights and behaviour are unchanged. The RL model staged by default already
records 640×480.

```bash
python3 - "$SFT_LOCAL_DIR/experiment_cfg/metadata.json" <<'PY'
import json, shutil, sys
path = sys.argv[1]
shutil.copyfile(path, path + ".orig")
metadata = json.load(open(path))
for embodiment in metadata.values():
    for camera in embodiment["modalities"]["video"].values():
        camera["resolution"] = [640, 480]
json.dump(metadata, open(path, "w"), indent=4)
PY
```

Upload the complete selected directory to a distinct prefix:

```bash
aws s3 sync "${SFT_LOCAL_DIR%/}/" \
  "s3://${S3_DATA_BUCKET}/models/gr00t-trocar-sft/" \
  --exclude '.cache/*' --exclude '.git/*'
export MODEL_PATH='/mnt/fsx/models/gr00t-trocar-sft'
```

The FSx data repository association maps that S3 prefix to the filesystem path.
Retain the source revision, checkpoint identity and model metadata so a later
evaluation uses the same inputs. Consult the model and asset terms for the exact
package you select.

## Training checkpoints and exports

The consolidated actor weights used by the evaluation helper are saved under
`actor/model_state_dict/full_weights.pt` within a checkpoint directory.
Evaluation also needs the matching base-model configuration and metadata
selected through `MODEL_PATH`.

Application recovery needs the complete training checkpoint directory, including
the distributed state written by the runtime. Preserve the other checkpoint
files even when evaluating only the consolidated actor weights. A resumed run
is equivalent to a fresh one only up to run-to-run variation; do not expect
bitwise-identical checkpoints (see
[resume equivalence](runbooks/on-demand-ppo-learner.md#resume-equivalence)).

FSx exports modified files through its S3 data repository association
asynchronously after the application finishes writing them. Before deleting the
training filesystem, verify the weights, distributed metadata and shards in S3.
The [monitoring collector](MONITORING.md) can compare their exported sizes with
the filesystem files. Export-queue health alone is not proof that a complete
checkpoint is available.

## Evaluation metric definitions

The [stage-sweep script](infra/eval-checkpoint.sh) evaluates a selected checkpoint
with one success threshold at a time:

| Stage | Task milestone |
|---|---|
| 1 | Lift both trocar components from the tray. |
| 2 | Align their tips. |
| 3 | Insert one component into the other. |
| 4 | Place the assembled trocar in the stand. |

`success_once` reports whether an episode reached the selected threshold at least
once. The task's stage tracker retains achieved progress. This metric does not
require the final simulator state to remain at that threshold.

Each stage is a separate evaluation. Its episode count is its own denominator;
stage results are not successive filters applied to one common set of episodes.
Compare checkpoints using the same stage, episode count and task settings.
An eight-episode sweep is a small functional check, not a reliable estimate of
policy improvement.

### Known limitation of success_at_end

In the pinned synchronous RLinf adapter, `success_at_end` aliases the termination
tensor. With `ignore_terminations` enabled, that tensor is cleared in place.
The resulting logged zeros are unsuitable for interpreting final-state task
success. `success_once` is copied before this clearing operation and is the
metric used for the stage results.

Raw result JSON can retain both emitted fields. Do not use `success_at_end` for
policy comparisons until the adapter is corrected and the metric is validated.
This limitation does not turn a zero into a measured final-state failure.

## Read the result separately from process completion

Results are stored under `rl-eval-results/<run-id>/stage-<N>.json`. Read the
checkpoint identity, selected stage, observed episode count and success metric
together. The script's successful exit means the requested stages completed and
its compute-release check passed; task success is a separate measured result.
