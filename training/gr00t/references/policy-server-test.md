# Direct Policy Server Test

Run these commands on the DCV host after starting the matching policy server.
Set `ECR_URI` to the same training image used by that server. The test sends
synthetic observations to check connectivity and request format; it does not
measure policy quality. See the [format reference](eval-format.md) for the
version-specific APIs.

## N1.6 and N1.7 Test

The N1.7 server must already have its model-access token. This client test does
not load the model itself.

```bash
ECR_URI='<matching-N16-or-N17-training-image-uri>'
docker run --rm -i --network host \
  --entrypoint /bin/sh "$ECR_URI" \
  -c 'cd /workspace/gr00t-repo && python3 -' <<'PY'
import numpy as np
from gr00t.policy.server_client import PolicyClient

client = PolicyClient(host="localhost", port=5555)
obs = {
    "video": {
        "front": np.zeros((1, 1, 480, 640, 3), dtype=np.uint8),
        "wrist": np.zeros((1, 1, 480, 640, 3), dtype=np.uint8),
    },
    "state": {
        "single_arm": np.zeros((1, 1, 5), dtype=np.float32),
        "gripper": np.zeros((1, 1, 1), dtype=np.float32),
    },
    "language": {
        "annotation.human.task_description": [["pick up the orange"]],
    },
}
actions, info = client.get_action(obs)
for key, value in actions.items():
    print(f"{key}: shape={value.shape}, dtype={value.dtype}")
print("Policy server test PASSED")
PY
```

## N1.5 Test

N1.5 uses `RobotInferenceClient` with flat observations and a direct dictionary
response. Its API is defined in the
[pinned GR00T source](https://github.com/NVIDIA/Isaac-GR00T/blob/4af2b622892f7dcb5aae5a3fb70bcb02dc217b96/gr00t/eval/robot.py).

```bash
ECR_URI='<matching-N15-training-image-uri>'
docker run --rm -i --network host \
  --entrypoint python "$ECR_URI" - <<'PY'
import numpy as np
from gr00t.eval.robot import RobotInferenceClient

client = RobotInferenceClient(host="localhost", port=5555)
obs = {
    "video.front": np.zeros((1, 480, 640, 3), dtype=np.uint8),
    "video.wrist": np.zeros((1, 480, 640, 3), dtype=np.uint8),
    "state.single_arm": np.zeros((1, 5), dtype=np.float64),
    "state.gripper": np.zeros((1, 1), dtype=np.float64),
    "annotation.human.task_description": ["pick up the orange"],
}
actions = client.get_action(obs)
for key, value in actions.items():
    print(f"{key}: shape={value.shape}, dtype={value.dtype}")
print("Policy server test PASSED")
PY
```

## Expected output

The test prints the action-array keys, shapes and dtypes, then
`Policy server test PASSED`. The checkpoint determines the action dimensions.
Inspect server logs if the request is rejected or the connection times out.

## Why use the GR00T client here?

The standalone test uses the training image's client without launching Isaac
Sim. LeIsaac's simulation client is used by `policy_inference.py` inside the
IsaacLab container, where its simulation dependencies are available.
