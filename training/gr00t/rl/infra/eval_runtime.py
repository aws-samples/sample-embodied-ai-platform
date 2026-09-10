"""Eval-only pod configuration and S3 permissions for both EKS backends."""
from pathlib import Path
import re
import json
from aws_cdk import Stack, aws_iam as iam


class EvalRuntime:
    def __init__(self, scope, cluster, namespace, *, enabled, stage, run_id, bucket, image, backend, gate_timeout=None):
        self.dependencies = []
        self.enabled = enabled
        self.stage = str(stage or "4")
        self.run_id = run_id or ""
        self.gate_timeout = int(gate_timeout or 0)
        if self.gate_timeout < 0 or (self.gate_timeout and (not enabled or not self.run_id)):
            raise ValueError("eval_start_gate_timeout requires mode=eval and eval_run_id")
        if self.stage not in ("1", "2", "3", "4"):
            raise ValueError("eval_success_stage must be 1, 2, 3 or 4")
        if self.run_id and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", self.run_id):
            raise ValueError("eval_run_id must contain 1–80 letters, digits, underscores or hyphens")
        if not enabled:
            if self.run_id:
                raise ValueError("eval_run_id requires mode=eval")
            return
        self.env = {"HYDRA_FULL_ERROR": "1", "COMPUTE_BACKEND": backend, "EVAL_SUCCESS_STAGE": self.stage, "EVAL_RUN_ID": self.run_id,
                    "EVAL_RESULTS_BUCKET": bucket, "EVAL_IMAGE_URI": image,
                    "EVAL_BUCKET_OWNER": Stack.of(scope).account,
                    "AWS_REGION": Stack.of(scope).region, "AWS_DEFAULT_REGION": Stack.of(scope).region}
        runtime_dir = Path(__file__).resolve().parents[1] / "docker" / "eval_runtime"
        cm = cluster.add_manifest("EvalRuntimeConfigMap", {
            "apiVersion": "v1", "kind": "ConfigMap",
            "metadata": {"name": "gr00t-eval-runtime", "namespace": "training"},
            "data": {file.name: file.read_text() for file in sorted(runtime_dir.glob("*.py"))},
        })
        cm.node.add_dependency(namespace)
        self.dependencies.append(cm)
        if self.gate_timeout:
            gate = cluster.add_manifest("EvalStartGateConfigMap", {
                "apiVersion": "v1", "kind": "ConfigMap",
                "metadata": {"name": "gr00t-eval-start", "namespace": "training"},
                "data": {"request.json": json.dumps({"run_id": self.run_id, "stage": None})},
            })
            gate.node.add_dependency(namespace)
            self.dependencies.append(gate)
            self.env.update(EVAL_START_GATE_PATH="/opt/gr00t-eval-start/request.json",
                            EVAL_START_GATE_TIMEOUT=str(self.gate_timeout))
        self.service_account = None
        if self.run_id:
            sa = cluster.add_service_account("EvalResultWriter", name="gr00t-eval-result-writer", namespace="training")
            sa.node.add_dependency(namespace)
            arn = f"arn:{Stack.of(scope).partition}:s3:::{bucket}"
            sa.add_to_principal_policy(iam.PolicyStatement(
                actions=["s3:GetObject", "s3:PutObject"], resources=[arn + "/rl-eval-results/*"]))
            sa.add_to_principal_policy(iam.PolicyStatement(
                actions=["s3:ListBucket"], resources=[arn],
                conditions={"StringLike": {"s3:prefix": ["rl-eval-results/*"]}}))
            self.service_account = sa.service_account_name
            self.dependencies.append(sa)

    def configure(self, manifest):
        if not self.enabled:
            return manifest
        spec = manifest["spec"]
        head = spec["headGroupSpec"]["template"]["spec"]
        workers = [group["template"]["spec"] for group in spec["workerGroupSpecs"]]
        if self.service_account:
            head["serviceAccountName"] = self.service_account
        if self.gate_timeout:
            head["volumes"].append({"name": "eval-start", "configMap": {"name": "gr00t-eval-start"}})
            head["containers"][0]["volumeMounts"].append({"name": "eval-start", "mountPath": "/opt/gr00t-eval-start", "readOnly": True})
        for pod in [head, *workers]:
            pod["volumes"].append({"name": "eval-runtime", "configMap": {"name": "gr00t-eval-runtime"}})
            container = pod["containers"][0]
            container["volumeMounts"].append({"name": "eval-runtime", "mountPath": "/opt/gr00t-eval", "readOnly": True})
            env = container["env"]
            if not {"RLINF_EXT_MODULE", "PYTHONPATH"}.issubset({item["name"] for item in env}):
                raise ValueError("eval pods require RLINF_EXT_MODULE and PYTHONPATH")
            for item in env:
                if item["name"] == "RLINF_EXT_MODULE":
                    item["value"] = "gr00t_eval_ext"
                elif item["name"] == "PYTHONPATH":
                    item["value"] = "/opt/gr00t-eval:" + item["value"]
            if pod is head:
                env[:] = [item for item in env if item["name"] not in self.env]
                env.extend({"name": key, "value": value} for key, value in self.env.items())
        return manifest
