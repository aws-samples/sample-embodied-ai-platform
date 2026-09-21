# Observation and Response Format Reference

Use the client matching the training container and checkpoint. The workstation
pins LeIsaac in [versions.py](../../../workstation/versions.py). At that revision,
the [client implementations](https://github.com/LightwheelAI/leisaac/blob/ef16f985e3bb2bf6f3012d0a40c2ca5c17c31cb6/source/leisaac/leisaac/policy/service_policy_clients.py)
and [simulation selectors](https://github.com/LightwheelAI/leisaac/blob/ef16f985e3bb2bf6f3012d0a40c2ca5c17c31cb6/scripts/evaluation/policy_inference.py)
support N1.5 and N1.6 clients. This sample uses the N1.6 client for its N1.7
SO-101 configuration; there is no `gr00tn1.7` selector in the pinned source.

## Observation Format

N1.6 and N1.7 policy servers accept nested dictionaries. The sample's
[N1.6](../N16/so101_modality_config.py) and
[N1.7](../N17/so101_modality_config.py) configurations declare the same keys:

| Modality | Keys | Shape | Dtype |
|---|---|---|---|
| `video` | `front`, `wrist` | `(B, T, H, W, C)` | `uint8` |
| `state` | `single_arm`, `gripper` | `(B, T, D)` | `float32` |
| `language` | `annotation.human.task_description` | `list[list[str]]` | text |

`B` is batch size, `T` is the observation window, and `H`, `W`, `C` describe an
image. The sample uses five arm joints and one gripper value. Consult the
checkpoint's modality configuration when using another embodiment.

The N1.5 client instead sends flat keys: `video.front`, `video.wrist`,
`state.single_arm`, `state.gripper` and `annotation.human.task_description`.
Its image/state inputs omit the additional batch axis used by the nested client,
and its language value is a list of strings.

## Response Format

N1.6/N1.7 `PolicyClient.get_action()` returns `(action_dict, info_dict)`; msgpack
transmits the pair as a list. For this SO-101 configuration, the action keys are
`single_arm` and `gripper`, with shapes `(B, 16, 5)` and `(B, 16, 1)`.

N1.5 `RobotInferenceClient.get_action()` returns the action dictionary directly,
with keys such as `action.single_arm` and `action.gripper`. Do not index its
response with `[0]` as if it were the N1.6 pair.

Use the version's GR00T client to serialize numpy arrays and wrap requests.
See the [direct policy-server test](policy-server-test.md) for both APIs.

## N1.6 vs N1.5 Key Differences

The distinction is the request/response structure and client API, not an
extra `.action.` segment in the language key. The pinned LeIsaac clients and
this sample's N16/N17 modality configurations use
`annotation.human.task_description`.

If evaluation fails, compare the client payload with the actual checkpoint's
configuration before changing keys. A custom or older checkpoint may have a
different schema; a version label alone does not establish compatibility.

## LeIsaac Client Abstraction

The LeIsaac clients accept simulation observations with `front`, `wrist`,
`joint_pos` and `task_description`. They convert joint conventions and construct
the appropriate GR00T request. `policy_inference.py` selects the client through
`--policy_type`.

## LeIsaac API Reference

| Client | Protocol | Sample use |
|---|---|---|
| `Gr00tServicePolicyClient` | ZMQ | N1.5, `gr00tn1.5` |
| `Gr00t16ServicePolicyClient` | ZMQ | N1.6 and this N1.7 SO-101 configuration, `gr00tn1.6` |
| `LeRobotServicePolicyClient` | gRPC | LeRobot |
| `OpenPIServicePolicyClient` | WebSocket | OpenPI |

N1.7's policy server still requires `HF_TOKEN` and access to its gated backbone;
using the shared client does not remove those requirements.

## Eval Parameters

Parameters from the pinned `policy_inference.py`:

| Parameter | Use / default |
|---|---|
| `--task` | Select the task, for example `LeIsaac-SO101-PickOrange-v0` |
| `--eval_rounds` | Select the episode count; 0 runs until stopped |
| `--policy_type` | `gr00tn1.5` for N1.5; `gr00tn1.6` for the sample's N1.6/N1.7 configuration |
| `--policy_host` | `localhost` |
| `--policy_port` | `5555` |
| `--policy_timeout_ms` | `15000` |
| `--policy_action_horizon` | `16` |
| `--policy_language_instruction` | Supply the task instruction |
| `--device` | Select the simulation device, for example `cuda` |
| `--enable_cameras` | Required for vision-based policies |
