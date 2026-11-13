#!/bin/bash
# =============================================================================
# GR00T RL Training Entrypoint — EKS/KubeRay Mode
# =============================================================================
# This entrypoint runs on the head pod after KubeRay's generated command
# ($KUBERAY_GEN_RAY_START_CMD) has started Ray. Worker pods run only that
# command, as set in the RayCluster container args, and never run this script.
#
# KubeRay forms the Ray cluster, so this script does not run `ray start`. It
# sets up paths, waits for workers to join, then launches training or evaluation.
# =============================================================================

set -euo pipefail

# ==============================================================
# Section 1: Banner/logging
# ==============================================================
echo "=== GR00T RL Training — EKS/KubeRay Mode ==="
echo "Hostname: $(hostname)"
echo "Date: $(date -u)"
echo "NODE_ROLE: ${NODE_ROLE:-unset}"

# ==============================================================
# Section 2: Path setup (FSx for Lustre mounted via PVC at /mnt/fsx)
# ==============================================================
FSX_MOUNT="/mnt/fsx"

# --- RLinf checkout selection ------------------------------------------------
# PPO_MODE=async uses a separate RLinf checkout with native async PPO at
# ${FSX_MOUNT}/third_party/RLinf-async. The default sync mode uses
# ${FSX_MOUNT}/third_party/RLinf, which infra/stage-s3-eks.sh stages with
# patches/RLinf-649e7579-broadcast-raise.patch applied. RLINF_PATH is chosen
# here, before PYTHONPATH is built, so that train_async.py and its imports
# resolve from the async checkout and not the sync one.
if [ "${PPO_MODE:-sync}" = "async" ]; then
    RLINF_PATH="${FSX_MOUNT}/third_party/RLinf-async"
else
    RLINF_PATH="${FSX_MOUNT}/third_party/RLinf"
fi
GROOT_PATH="${FSX_MOUNT}/third_party/Isaac-GR00T"
EMBODIED_PATH="${FSX_MOUNT}/third_party/embodied-ai-platform"
ISAACLAB_PATH="${FSX_MOUNT}/third_party/IsaacLab"
WORKFLOW_PATH="${FSX_MOUNT}/workflows/rheo/scripts"
MODEL_PATH="${MODEL_PATH:-${FSX_MOUNT}/models/GR00T-N1.5-RL-Rheo-AssembleTrocar}"

export PYTHONPATH="${RLINF_PATH}:${GROOT_PATH}:${EMBODIED_PATH}:${ISAACLAB_PATH}/source:${WORKFLOW_PATH}:${WORKFLOW_PATH}/simulation/rl:${PYTHONPATH:-}"

echo "PYTHONPATH: ${PYTHONPATH}"
echo "MODEL_PATH: ${MODEL_PATH}"

# ==============================================================
# Section 3: Environment variables (redundant with CR env but ensures
# propagation to subprocesses spawned by training script)
# ==============================================================
export RLINF_EXT_MODULE=rlinf_ext
if [ "${MODE:-train}" = "eval" ]; then
    export RLINF_EXT_MODULE=gr00t_eval_ext
    export MODEL_PATH
fi
export TORCHDYNAMO_DISABLE=1
export RAY_DISABLE_VERSION_CHECK=1
export EMBODIED_PATH="${FSX_MOUNT}/third_party/embodied-ai-platform"

if [ "${MODE:-train}" = "eval" ] && [ -n "${EVAL_RUN_ID:-}" ]; then
    export CONFIG_NAME="${CONFIG_NAME:-isaaclab_ppo_gr00t_assemble_trocar}"
    if [ -n "${EVAL_START_GATE_PATH:-}" ]; then
        # Waiting for allocation is not an evaluation attempt. Install the failure
        # publisher only after this request's start signal arrives.
        /isaac-sim/python.sh /opt/gr00t-eval/eval_gate.py \
            --request-file "$EVAL_START_GATE_PATH" --run-id "$EVAL_RUN_ID" \
            --stage "${EVAL_SUCCESS_STAGE:-4}" \
            --timeout "${EVAL_START_GATE_TIMEOUT:?Set EVAL_START_GATE_TIMEOUT when EVAL_START_GATE_PATH is set}"
    fi
    eval_exit() {
        local rc=$?
        trap - EXIT
        if [ "$rc" -ne 0 ]; then
            /isaac-sim/python.sh /opt/gr00t-eval/eval_contract.py \
                --failure "Eval head exited with status ${rc}; inspect pod logs" \
                || echo "ERROR: terminal result delivery failed; candidate remains in /tmp/gr00t-eval-result.json" >&2
        fi
        # Preserve the Ray GCS and terminal result until the controller transitions
        # stages or tears down. KubeRay must not restart a completed one-shot eval.
        sleep infinity
    }
    trap eval_exit EXIT
fi

# Transformers copies a model's trusted Python modules into HF_MODULES_CACHE
# without a cross-process lock, and every process on a pod shares that cache by
# default, so a cold process can import a module another one is still writing.
# Ray worker processes inherit the raylet's environment, which predates this
# script and exists on rollout pods that never run it. Run the driver through a
# launcher that registers a Ray worker setup hook instead: Ray ships the hook
# to every pod and runs it in each worker process before any actor code, so
# each process resolves dynamic modules in a directory of its own.
run_with_private_hf_modules() {
    /isaac-sim/python.sh - "$@" <<'PYHFMODULES'
import os
import runpy
import shutil
import sys
import tempfile

import ray


def private_hf_modules(root="/tmp/gr00t-hf-modules"):
    """Point this process at its own pod-local dynamic-module cache."""
    os.makedirs(root, exist_ok=True)
    # Pods outlive runs; drop the caches of processes that no longer exist.
    for entry in os.listdir(root):
        pid = entry.split("-", 1)[0]
        if not pid.isdigit():
            continue
        try:
            os.kill(int(pid), 0)
        except ProcessLookupError:
            shutil.rmtree(os.path.join(root, entry), ignore_errors=True)
        except OSError:
            pass
    os.environ["HF_MODULES_CACHE"] = tempfile.mkdtemp(prefix=f"{os.getpid()}-", dir=root)


ray_init = ray.init


def init(*args, **kwargs):
    # The RLinf scheduler does not expose Ray's runtime_env. Actors inherit the
    # job's setup hook even when they supply their own env_vars or interpreter.
    runtime_env = dict(kwargs.get("runtime_env") or {})
    runtime_env.setdefault("worker_process_setup_hook", private_hf_modules)
    kwargs["runtime_env"] = runtime_env
    return ray_init(*args, **kwargs)


ray.init = init
private_hf_modules()
script = sys.argv[1]
sys.argv = sys.argv[1:]
sys.path[0] = os.path.dirname(os.path.realpath(script))
runpy.run_path(script, run_name="__main__")
PYHFMODULES
}

# ==============================================================
# Section 4: Wait for FSx mount availability
# ==============================================================
echo "Waiting for FSx mount at ${FSX_MOUNT}/third_party..."
if timeout 120 bash -c "until [ -d '${FSX_MOUNT}/third_party' ]; do sleep 2; done"; then
    echo "FSx mounted successfully."
else
    echo "ERROR: FSx mount not available after 120s"
    exit 1
fi

# ==============================================================
# === MODE fork ================================================
# Sections 1-4 are shared by both modes. Each mode branch checks
# NODE_ROLE=learner itself; any other role blocks with `sleep
# infinity` (Section 7). An unknown MODE exits 1 regardless of
# role.
# ==============================================================
if [ "${MODE:-train}" = "train" ]; then
    if [ "${NODE_ROLE:-}" = "learner" ]; then
        # ==============================================================
        # Section 5: Wait for Ray workers (train mode, learner pod)
        # ==============================================================
        NUM_EXPECTED_WORKERS=${NUM_ROLLOUT_WORKERS:-4}
        TOTAL_EXPECTED=$((NUM_EXPECTED_WORKERS + 1))
        TIMEOUT=600
        ELAPSED=0

        echo "Waiting for ${TOTAL_EXPECTED} Ray nodes (1 head + ${NUM_EXPECTED_WORKERS} workers)..."

        while true; do
            CONNECTED=$(/isaac-sim/python.sh -c "import ray; ray.init(address='auto'); n=len([x for x in ray.nodes() if x['Alive']]); print(n)" 2>/dev/null || echo "0")
            if [ "${CONNECTED}" -ge "${TOTAL_EXPECTED}" ]; then
                echo "All ${TOTAL_EXPECTED} nodes connected to Ray cluster."
                break
            fi
            sleep 10
            ELAPSED=$((ELAPSED + 10))
            if [ ${ELAPSED} -ge ${TIMEOUT} ]; then
                echo "ERROR: Timed out waiting for Ray workers (${CONNECTED}/${TOTAL_EXPECTED} after ${TIMEOUT}s)"
                exit 1
            fi
            echo "  Waiting... ${CONNECTED}/${TOTAL_EXPECTED} nodes connected (${ELAPSED}s/${TIMEOUT}s)"
        done

        # ==============================================================
        # Section 6: Launch training (train mode, learner pod)
        # ==============================================================
        # Training parameters; set the container environment variable to override
        # a default. The defaults depend on PPO_MODE: sync uses the sync config
        # with micro batch 32 and gradient checkpointing on; async uses the async
        # config with micro batch 128 and gradient checkpointing off. These are
        # passed as Hydra overrides below, so the async defaults repeat the values
        # in the async config. rollout_epoch is left to the config.
        if [ "${PPO_MODE:-sync}" = "async" ]; then
            _DEFAULT_CONFIG_NAME="isaaclab_async_ppo_gr00t_assemble_trocar"
            _DEFAULT_MICRO_BATCH_SIZE="128"
            _DEFAULT_GRADIENT_CHECKPOINTING="False"
            _DEFAULT_TRAIN_SCRIPT="${RLINF_PATH}/examples/embodiment/train_async.py"
        else
            _DEFAULT_CONFIG_NAME="isaaclab_ppo_gr00t_assemble_trocar"
            _DEFAULT_MICRO_BATCH_SIZE="32"
            _DEFAULT_GRADIENT_CHECKPOINTING="True"
            _DEFAULT_TRAIN_SCRIPT="${RLINF_PATH}/examples/embodiment/train_embodied_agent.py"
        fi
        CONFIG_NAME="${CONFIG_NAME:-${_DEFAULT_CONFIG_NAME}}"
        MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE:-${_DEFAULT_MICRO_BATCH_SIZE}}"
        GRADIENT_CHECKPOINTING="${GRADIENT_CHECKPOINTING:-${_DEFAULT_GRADIENT_CHECKPOINTING}}"
        ENVS_PER_WORKER="${ENVS_PER_WORKER:-32}"
        MAX_EPOCHS="${MAX_EPOCHS:-1000}"
        SAVE_INTERVAL="${SAVE_INTERVAL:-2}"
        # Optional in-training evaluation every N steps. -1 (the default) is off
        # and emits no Hydra override. runner.save_interval must be divisible by
        # the interval.
        VAL_CHECK_INTERVAL="${VAL_CHECK_INTERVAL:--1}"

        TRAIN_SCRIPT="${_DEFAULT_TRAIN_SCRIPT}"
        EXT_CONFIG_PATH="/tmp/rlinf_config_eks"
        if [ -n "${RESUME_DIR:-}" ] && [ -n "${RESUME_LOG_DIR:-}" ]; then
            LOG_DIR="${RESUME_LOG_DIR}"
            echo "Resuming run, reusing existing log dir: ${LOG_DIR}"
        else
            # Results path: <config>_<backend>_<mode>/<run id or timestamp>. The
            # RayCluster manifest sets COMPUTE_BACKEND (default eks), so the path
            # identifies the backend and separates train from eval results.
            LOG_DIR="${FSX_MOUNT}/rl-training/results/${CONFIG_NAME}_${COMPUTE_BACKEND:-eks}_train/${TRAIN_RUN_ID:-$(date +'%Y%m%d-%H%M%S')}"
        fi
        TOTAL_ENVS=$((NUM_EXPECTED_WORKERS * ENVS_PER_WORKER))

        # A named run survives pod/node generations. Only its first launch may
        # start from zero; later launches await an explicit monitor/operator resume.
        if [ "${TRAIN_HOLD_AFTER_EXIT:-false}" = "true" ] && [ -n "${TRAIN_RUN_ID:-}" ]; then
            RUN_START_STATE=$(/isaac-sim/python.sh - "$LOG_DIR" "$TRAIN_RUN_ID" "${RESUME_DIR:-}" \
                "$MODEL_PATH" "$CONFIG_NAME" "${PPO_MODE:-sync}" "${COMPUTE_BACKEND:-eks}" <<'PYTRAINSTATE'
import json, os, pathlib, sys, time, uuid
directory, run_id, resume, model, config, ppo, backend = sys.argv[1:]
root = pathlib.Path(directory)
root.mkdir(parents=True, exist_ok=True)
configuration = {"model_path": model, "config_name": config, "ppo_mode": ppo, "backend": backend}
claim = root / "training-launch.json"
if claim.exists():
    first = json.loads(claim.read_text())
    if (first.get("run_id") != run_id or first.get("log_dir") != directory
            or first.get("configuration") != configuration):
        raise ValueError("Training launch record belongs to another run or model configuration")
terminal = root / "training-result.json"
if terminal.exists():
    result = json.loads(terminal.read_text())
    if (result.get("run_id") != run_id or result.get("log_dir") != directory
            or type(result.get("exit_code")) is not int):
        raise ValueError("Existing training result belongs to another run or is malformed")
    if not resume and result["exit_code"] == 0:
        print("completed")
        raise SystemExit(0)
record = {"run_id": run_id, "log_dir": directory, "hostname": os.uname().nodename,
          "started_at": time.time(), "launch_id": uuid.uuid4().hex, "resume_dir": resume,
          "configuration": configuration}
pending = root / ("training-launch-" + record["launch_id"] + ".tmp")
try:
    with pending.open("x") as stream:
        stream.write(json.dumps(record))
        stream.flush()
        os.fsync(stream.fileno())
    os.link(pending, claim)
    previous = False
except FileExistsError:
    first = json.loads(claim.read_text())
    if (first.get("run_id") != run_id or first.get("log_dir") != directory
            or first.get("configuration") != configuration):
        raise ValueError("Training launch record belongs to another run")
    previous = True
finally:
    pending.unlink(missing_ok=True)
with (root / "training-launches.jsonl").open("a") as stream:
    stream.write(json.dumps(record) + "\n")
print("recover" if previous and not resume else "start")
PYTRAINSTATE
            )
            case "${RUN_START_STATE##*$'\n'}" in
                completed)
                    echo "TRAINING_PROCESS_EXIT 0"
                    echo "Training already completed; waiting for compute teardown."
                    sleep infinity
                    ;;
                recover)
                    echo "TRAINING_RECOVERY_REQUIRED ${LOG_DIR}"
                    # Preserve the previous result: an old generation may still
                    # be reporting success while Kubernetes replaces its pod.
                    sleep infinity
                    ;;
                start) ;;
                *) echo "ERROR: unexpected training launch state" >&2; exit 1 ;;
            esac
        fi

        if [ "${TRAIN_HOLD_AFTER_EXIT:-false}" = "true" ]; then
            # A RayCluster is long-lived: exiting normally would restart the head
            # and repeat this bounded training run. Publish once, then await teardown.
            TRAINING_COMMAND_COMPLETED=false
            train_exit() {
                local rc=$?
                trap - EXIT
                # Bash can expose status zero to an EXIT trap during SIGTERM,
                # even while its foreground training command is still running.
                # Success requires that command to have returned successfully.
                if [ "$rc" -eq 0 ] && [ "${TRAINING_COMMAND_COMPLETED:-false}" != "true" ]; then
                    rc=1
                    echo "Training was interrupted before successful completion."
                fi
                if [ -n "${DMON_PID:-}" ]; then kill "$DMON_PID" 2>/dev/null || true; fi
                # Report completion before FSx I/O, which can fail or block.
                printf '\nTRAINING_PROCESS_EXIT %s\n' "$rc"
                if /isaac-sim/python.sh - "$LOG_DIR" "$rc" "${TRAIN_RUN_ID:-}" <<'PYRESULT'
import json, os, pathlib, sys
log, code, run_id = sys.argv[1:]
root = pathlib.Path(log)
root.mkdir(parents=True, exist_ok=True)
result = {"run_id": run_id or root.name, "exit_code": int(code), "log_dir": log}
pending = root / "training-result.tmp"
pending.write_text(json.dumps(result))
os.replace(pending, root / "training-result.json")
print("TRAINING_RESULT " + json.dumps(result), flush=True)
PYRESULT
                then
                    :
                else
                    echo "ERROR: training terminal result could not be written" >&2
                fi
                echo "Training finished (exit ${rc}); waiting for compute teardown."
                sleep infinity
            }
            trap train_exit EXIT
        fi

        # Wait for config to be available on FSx (DRA lazy-loads from S3)
        CONFIG_SRC="${FSX_MOUNT}/workflows/rheo/scripts/simulation/rl/rlinf_ext/config"
        echo "Waiting for training config on FSx..."
        for i in $(seq 1 30); do
            if [ -f "${CONFIG_SRC}/${CONFIG_NAME}.yaml" ]; then
                echo "Config ready."
                break
            fi
            echo "  Config not ready yet (attempt $i/30)..."
            sleep 10
        done

        # Copy config to /tmp and modify for EKS topology (avoids mutating shared FSx)
        cp -r "${CONFIG_SRC}" "${EXT_CONFIG_PATH}"

        # Resolve the heterogeneous rank map from the actual learner GPU count.
        # Assign the mapping directly so an unfamiliar upstream layout cannot silently
        # retain stale ranks. Validate PPO divisibility before starting a simulator.
        LEARNER_GPUS="${LEARNER_GPUS:-8}"
        CFG_FILE="${EXT_CONFIG_PATH}/${CONFIG_NAME}.yaml"
        /isaac-sim/python.sh - "$CFG_FILE" "$LEARNER_GPUS" "$NUM_EXPECTED_WORKERS" "$TOTAL_ENVS" "$MICRO_BATCH_SIZE" <<'PYCONFIG'
import sys
import yaml
path, gpus, workers, envs, micro = sys.argv[1:]
gpus, workers, envs, micro = map(int, (gpus, workers, envs, micro))
if min(gpus, workers, envs, micro) < 1:
    raise ValueError("GPU, worker, environment and micro-batch counts must be positive")
with open(path) as source:
    cfg = yaml.safe_load(source)
global_batch = int(cfg["actor"]["global_batch_size"])
if global_batch % (micro * gpus):
    raise ValueError("PPO global batch must be divisible by micro batch times learner GPUs")
# Async PPO consumes a continuous trajectory store. Its per-update sample count
# is not determined by the synchronous algorithm.rollout_epoch setting.
if cfg["algorithm"].get("loss_type") != "decoupled_actor_critic":
    samples = envs * int(cfg["algorithm"]["rollout_epoch"]) * int(cfg["env"]["train"]["max_steps_per_rollout_epoch"])
    if samples % global_batch:
        raise ValueError("PPO global batch must divide synchronous rollout samples")
cfg["cluster"]["num_nodes"] = workers + 1
cfg["cluster"]["component_placement"] = {
    "actor": f"0-{gpus - 1}" if gpus > 1 else "0",
    "env,rollout": f"{gpus}-{gpus + workers - 1}" if workers > 1 else str(gpus),
}
with open(path, "w") as output:
    yaml.safe_dump(cfg, output, sort_keys=False)
PYCONFIG

        # Start GPU monitoring in background (logs to FSx for post-run analysis)
        GPU_LOG_DIR="${LOG_DIR}/gpu_metrics"
        mkdir -p "${GPU_LOG_DIR}"
        nvidia-smi dmon -s uct -d 30 -f "${GPU_LOG_DIR}/gpu_dmon.csv" &
        DMON_PID=$!
        echo "GPU monitoring started (PID ${DMON_PID}, logging every 30s to ${GPU_LOG_DIR}/gpu_dmon.csv)"

        echo "Launching training..."
        echo "  Config: ${CONFIG_NAME}"
        echo "  Nodes: ${TOTAL_EXPECTED}"
        echo "  Total envs: ${TOTAL_ENVS}"
        echo "  Micro batch size: ${MICRO_BATCH_SIZE}"
        echo "  Gradient checkpointing: ${GRADIENT_CHECKPOINTING}"
        echo "  Max epochs: ${MAX_EPOCHS}"
        echo "  Log dir: ${LOG_DIR}"

        RESUME_ARGS=()
        if [ -n "${RESUME_DIR:-}" ]; then
            echo "  Resume dir: ${RESUME_DIR}"
            RESUME_ARGS+=("runner.resume_dir=${RESUME_DIR}")
        fi

        # Emit runner.val_check_interval only when VAL_CHECK_INTERVAL is not -1.
        VAL_CHECK_ARGS=()
        if [ "${VAL_CHECK_INTERVAL}" != "-1" ]; then
            echo "  Val check interval: ${VAL_CHECK_INTERVAL} (in-TB eval every N steps)"
            echo "  NOTE: ensure runner.save_interval=${SAVE_INTERVAL} is divisible by ${VAL_CHECK_INTERVAL}."
            VAL_CHECK_ARGS+=("runner.val_check_interval=${VAL_CHECK_INTERVAL}")
        fi

        if run_with_private_hf_modules "${TRAIN_SCRIPT}" \
            --config-path "${EXT_CONFIG_PATH}" \
            --config-name "${CONFIG_NAME}" \
            "actor.model.model_path=${MODEL_PATH}" \
            "rollout.model.model_path=${MODEL_PATH}" \
            "env.train.total_num_envs=${TOTAL_ENVS}" \
            "runner.logger.log_path=${LOG_DIR}" \
            "runner.max_epochs=${MAX_EPOCHS}" \
            "runner.save_interval=${SAVE_INTERVAL}" \
            "hydra.searchpath=[file://${RLINF_PATH}/examples/embodiment/config]" \
            "actor.micro_batch_size=${MICRO_BATCH_SIZE}" \
            "actor.fsdp_config.gradient_checkpointing=${GRADIENT_CHECKPOINTING}" \
            "${RESUME_ARGS[@]}" \
            "${VAL_CHECK_ARGS[@]}"; then
            TRAINING_COMMAND_COMPLETED=true
        else
            exit "$?"
        fi

        # Cleanup GPU monitoring
        kill $DMON_PID 2>/dev/null || true
        unset DMON_PID
    else
        # ==============================================================
        # Section 7 (inlined): Fallback for non-learner in train mode
        # ==============================================================
        echo "Worker mode (NODE_ROLE=${NODE_ROLE:-unset}) — blocking."
        echo "Ray is managed by KubeRay. This process blocks until pod termination."
        sleep infinity
    fi
elif [ "${MODE}" = "eval" ]; then
    if [ "${NODE_ROLE:-}" = "learner" ]; then
        # ==============================================================
        # Section 5b: EVAL_CKPT validation (eval mode)
        # Empty EVAL_CKPT is a legitimate case (base-model eval — no RL
        # overlay, just the HF snapshot at rollout.model.model_path).
        # If EVAL_CKPT is set, the file must exist (fail-fast). If unset
        # or empty, warn and continue — Hydra `++runner.ckpt_path` is
        # skipped below so rollout worker uses base weights only.
        # ==============================================================
        if [ -z "${EVAL_CKPT:-}" ]; then
            echo "WARN: EVAL_CKPT unset — running base-model eval (no RL checkpoint overlay)"
        elif [ ! -f "${EVAL_CKPT}" ]; then
            echo "ERROR: EVAL_CKPT file not found: ${EVAL_CKPT}" >&2
            exit 1
        else
            echo "EVAL_CKPT validated: ${EVAL_CKPT}"
        fi

        # ==============================================================
        # Section 5b: Wait for Ray workers (eval mode; 2-pod default)
        # Eval branch defaults NUM_EXPECTED_WORKERS to 1 so TOTAL_EXPECTED=2 matches
        # the 2-pod eval fleet (1 head + 1 worker).
        # ==============================================================
        NUM_EXPECTED_WORKERS=${NUM_ROLLOUT_WORKERS:-1}
        TOTAL_EXPECTED=$((NUM_EXPECTED_WORKERS + 1))
        TIMEOUT=600
        ELAPSED=0

        echo "Waiting for ${TOTAL_EXPECTED} Ray nodes (1 head + ${NUM_EXPECTED_WORKERS} workers) [eval]..."

        while true; do
            CONNECTED=$(/isaac-sim/python.sh -c "import ray; ray.init(address='auto'); n=len([x for x in ray.nodes() if x['Alive']]); print(n)" 2>/dev/null || echo "0")
            if [ "${CONNECTED}" -ge "${TOTAL_EXPECTED}" ]; then
                echo "All ${TOTAL_EXPECTED} nodes connected to Ray cluster [eval]."
                break
            fi
            sleep 10
            ELAPSED=$((ELAPSED + 10))
            if [ ${ELAPSED} -ge ${TIMEOUT} ]; then
                echo "ERROR: Timed out waiting for Ray workers (${CONNECTED}/${TOTAL_EXPECTED} after ${TIMEOUT}s)"
                exit 1
            fi
            echo "  Waiting... ${CONNECTED}/${TOTAL_EXPECTED} nodes connected (${ELAPSED}s/${TIMEOUT}s)"
        done

        # ==============================================================
        # Section 6b: Launch eval (eval mode, learner pod)
        # ==============================================================
        CONFIG_NAME="${CONFIG_NAME:-isaaclab_ppo_gr00t_assemble_trocar}"
        # Results path: <config>_<backend>_eval/<timestamp> (see the train branch).
        LOG_DIR="${FSX_MOUNT}/rl-training/results/${CONFIG_NAME}_${COMPUTE_BACKEND:-eks}_eval/$(date +'%Y%m%d-%H%M%S')"
        EVAL_SCRIPT="/opt/gr00t-eval/eval_driver.py"

        # Video sink parent must exist before Hydra evaluates env.eval.video_cfg.
        mkdir -p "${LOG_DIR}/video/eval"

        # Wait for the config to be available on FSx (the data repository
        # association loads it from S3 lazily).
        CONFIG_SRC="${FSX_MOUNT}/workflows/rheo/scripts/simulation/rl/rlinf_ext/config"
        echo "Waiting for eval config on FSx..."
        for i in $(seq 1 30); do
            if [ -f "${CONFIG_SRC}/${CONFIG_NAME}.yaml" ]; then
                echo "Config ready."
                break
            fi
            echo "  Config not ready yet (attempt $i/30)..."
            sleep 10
        done

        # Eval mode does not copy or edit the config. Every difference from the
        # training YAML is a Hydra override below, so the shared file on FSx is
        # not modified.

        # Start GPU monitoring in background (logs to FSx for post-run analysis)
        GPU_LOG_DIR="${LOG_DIR}/gpu_metrics"
        mkdir -p "${GPU_LOG_DIR}"
        nvidia-smi dmon -s uct -d 30 -f "${GPU_LOG_DIR}/gpu_dmon.csv" &
        DMON_PID=$!
        echo "GPU monitoring started (PID ${DMON_PID}, logging every 30s to ${GPU_LOG_DIR}/gpu_dmon.csv)"

        echo "Launching eval..."
        echo "  Config: ${CONFIG_NAME}"
        echo "  Ckpt:   ${EVAL_CKPT:-<none — base-model eval>}"
        echo "  Log dir: ${LOG_DIR}"
        echo "  Video sink: ${LOG_DIR}/video/eval/"

        # Hydra overrides for evaluation:
        #   cluster.component_placement       Cleared with `~`, then re-added as one
        #                                     rank range per component for this
        #                                     cluster, whatever layout the YAML has.
        #   cluster.num_nodes                 1 head + NUM_ROLLOUT_WORKERS workers.
        #   env.eval.total_num_envs           EVAL_TOTAL_ENVS, default 64 (the YAML
        #                                     value). Must be divisible by
        #                                     cluster.num_nodes.
        #   actor.global_batch_size           EVAL_ACTOR_GBS, default 2048 (the YAML
        #                                     value). RLinf validates that it is
        #                                     divisible by actor.micro_batch_size
        #                                     times the node count. With micro batch
        #                                     128 the default allows 1, 2, 4, 8 or 16
        #                                     nodes; ten nodes need 1280. Evaluation
        #                                     starts no trainer, so the value only
        #                                     has to satisfy the validator.
        #   env.eval.init_params.task_description
        #                                     TASK_DESCRIPTION, default "install
        #                                     trocar from box" (the YAML value, which
        #                                     is the prompt the RL model was trained
        #                                     with). Override to evaluate a model
        #                                     trained with another prompt.
        #   algorithm.eval_rollout_epoch=1    One episode per environment.
        #   env.eval.ignore_terminations, use_fixed_reset_state_ids,
        #   max_episode_steps                 Set explicitly to the YAML values.
        #   rollout.model.model_path          Base model snapshot.
        #   actor.model.model_path            Read for the config schema only.
        #   runner.only_eval=True             Selects the evaluation runner.
        #   runner.ckpt_path                  RL checkpoint loaded over the base model.
        #   runner.logger.log_path            Results directory (parent of video/).
        #   env.eval.video_cfg.save_video     SAVE_VIDEO, default False.
        #   hydra.searchpath                  Resolves RLinf's shared config files.
        #
        # `++key=val` sets or adds a key. RLinf's config is a strict struct, so a
        # plain `key=val` fails for a key the YAML does not define.
        #
        # EVAL_INJECT_NOISE has no Hydra override. A patched RLinf
        # gr00t_action_model.py reads the variable at inference time and, when it
        # is "true", samples actions in eval mode with the train-mode noise formula
        # instead of deterministically. It has no effect without that patch.
        #
        # `++runner.ckpt_path` is emitted only when EVAL_CKPT is non-empty, so the
        # rollout worker never tries to load an empty path. An empty EVAL_CKPT
        # evaluates the base model at rollout.model.model_path.
        CKPT_ARG=()
        if [ -n "${EVAL_CKPT:-}" ]; then
            CKPT_ARG+=("++runner.ckpt_path=${EVAL_CKPT}")
        fi

        # RLinf placement values must be resource-rank ranges such as "0-7". A
        # scalar `env=1` means one process on GPU rank 1, which would put every
        # environment on a single worker and exhaust its GPU memory. "0-N" gives
        # one worker per GPU across N+1 Ray nodes. The actor range exists only
        # because RLinf's config validation requires it; evaluation starts no
        # actor worker.
        RANK_RANGE="0-$((TOTAL_EXPECTED - 1))"

        # NOISE_LEVEL overrides actor.rl_head_config.noise_level (YAML default 0.3).
        # It matters only with EVAL_INJECT_NOISE=true and the RLinf patch described
        # above; evaluation is otherwise deterministic. Unset emits no override.
        NOISE_LEVEL_ARG=()
        if [ -n "${NOISE_LEVEL:-}" ]; then
            NOISE_LEVEL_ARG+=("++actor.rl_head_config.noise_level=${NOISE_LEVEL}")
        fi

        run_with_private_hf_modules "${EVAL_SCRIPT}" \
            --config-path "${CONFIG_SRC}" \
            --config-name "${CONFIG_NAME}" \
            '~cluster.component_placement' \
            "+cluster.component_placement.actor=${RANK_RANGE}" \
            "+cluster.component_placement.rollout=${RANK_RANGE}" \
            "+cluster.component_placement.env=${RANK_RANGE}" \
            "cluster.num_nodes=${TOTAL_EXPECTED}" \
            "env.eval.total_num_envs=${EVAL_TOTAL_ENVS:-64}" \
            "++env.eval.init_params.success_stage=${EVAL_SUCCESS_STAGE:-4}" \
            "actor.global_batch_size=${EVAL_ACTOR_GBS:-2048}" \
            "++env.eval.init_params.task_description=${TASK_DESCRIPTION:-install trocar from box}" \
            "${NOISE_LEVEL_ARG[@]}" \
            "algorithm.eval_rollout_epoch=1" \
            "++env.eval.ignore_terminations=True" \
            "++env.eval.use_fixed_reset_state_ids=True" \
            "++env.eval.max_episode_steps=256" \
            "rollout.model.model_path=${MODEL_PATH}" \
            "actor.model.model_path=${MODEL_PATH}" \
            "++runner.only_eval=True" \
            "${CKPT_ARG[@]}" \
            "runner.logger.log_path=${LOG_DIR}" \
            "++env.eval.video_cfg.save_video=${SAVE_VIDEO:-False}" \
            "hydra.searchpath=[file://${RLINF_PATH}/examples/embodiment/config]"

        # Cleanup GPU monitoring
        kill $DMON_PID 2>/dev/null || true
    else
        # ==============================================================
        # Section 7 (inlined): Fallback for non-learner in eval mode
        # ==============================================================
        echo "Worker mode (NODE_ROLE=${NODE_ROLE:-unset}) — blocking."
        echo "Ray is managed by KubeRay. This process blocks until pod termination."
        sleep infinity
    fi
else
    # ==============================================================
    # Top-level unknown-MODE guard — dies at pod startup regardless of role.
    # ==============================================================
    echo "ERROR: unknown MODE: ${MODE}" >&2
    exit 1
fi
