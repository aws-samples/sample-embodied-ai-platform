"""Synth checks for runtime distribution, least-privilege result writes and train isolation."""

import json
import unittest
from test_bootstrap import compute_context, run_app


def documents(resources):
    for logical_id, resource in resources.items():
        if resource["Type"] == "Custom::AWSCDK-EKS-KubernetesResource":
            manifest = resource["Properties"]["Manifest"]
            if isinstance(manifest, str):
                for doc in json.loads(manifest):
                    yield logical_id, resource, doc


class EvalCdkTests(unittest.TestCase):
    def test_both_backends_ship_runtime_to_all_pods_and_scope_writer(self):
        for backend, stack in [("eks", "GR00TRLEKSStack"), ("hyperpod-eks", "GR00TRLHyperPodEKSStack")]:
            with self.subTest(backend=backend):
                proc, templates, missing = run_app(
                    compute_context(
                        backend,
                        mode="eval",
                        eval_run_id="test-run",
                        eval_success_stage="2",
                        eval_start_gate_timeout="10800",
                        num_rollout_workers="1",
                    )
                )
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertFalse(missing)
                resources = templates[stack]["Resources"]
                docs = list(documents(resources))
                ray_id, ray_resource, ray = next(x for x in docs if x[2]["kind"] == "RayCluster")
                cm_id, cm_resource, cm = next(
                    x
                    for x in docs
                    if x[2]["kind"] == "ConfigMap" and x[2]["metadata"]["name"] == "gr00t-eval-runtime"
                )
                self.assertEqual(
                    set(cm["data"]),
                    {"eval_contract.py", "eval_driver.py", "gr00t_eval_ext.py", "eval_gate.py"},
                )
                self.assertIn(cm_id, ray_resource["DependsOn"])
                head = ray["spec"]["headGroupSpec"]["template"]["spec"]
                self.assertEqual(head["serviceAccountName"], "gr00t-eval-result-writer")
                workers = [x["template"]["spec"] for x in ray["spec"]["workerGroupSpecs"]]
                for pod in [head, *workers]:
                    env = {v["name"]: v.get("value") for v in pod["containers"][0]["env"]}
                    self.assertEqual(env["RLINF_EXT_MODULE"], "gr00t_eval_ext")
                    self.assertTrue(env["PYTHONPATH"].startswith("/opt/gr00t-eval:"))
                    self.assertTrue(any(v["name"] == "eval-runtime" for v in pod["volumes"]))
                env = {v["name"]: v.get("value") for v in head["containers"][0]["env"]}
                self.assertEqual(env["COMPUTE_BACKEND"], backend)
                self.assertEqual(env["EVAL_SUCCESS_STAGE"], "2")
                self.assertEqual(env["EVAL_RUN_ID"], "test-run")
                self.assertEqual(env["EVAL_START_GATE_TIMEOUT"], "10800")
                self.assertEqual(env["EVAL_START_GATE_PATH"], "/opt/gr00t-eval-start/request.json")
                gate_id, _, gate = next(
                    x
                    for x in docs
                    if x[2]["kind"] == "ConfigMap" and x[2]["metadata"]["name"] == "gr00t-eval-start"
                )
                self.assertEqual(
                    json.loads(gate["data"]["request.json"]), {"run_id": "test-run", "stage": None}
                )
                self.assertIn(gate_id, ray_resource["DependsOn"])
                self.assertFalse(any("UtilityNodes" in key for key in resources))
                policies = [
                    r["Properties"]["PolicyDocument"]["Statement"]
                    for key, r in resources.items()
                    if r["Type"] == "AWS::IAM::Policy" and "EvalResultWriter" in key
                ]
                self.assertEqual(len(policies), 1)
                statements = policies[0]
                writes = [s for s in statements if "s3:PutObject" in s["Action"]]
                self.assertEqual(len(writes), 1)
                self.assertIn("/rl-eval-results/*", json.dumps(writes[0]["Resource"]))
                listing = next(
                    s for s in statements if s["Action"] == "s3:ListBucket" or "s3:ListBucket" in s["Action"]
                )
                self.assertEqual(listing["Condition"]["StringLike"]["s3:prefix"], ["rl-eval-results/*"])
                if backend == "hyperpod-eks":
                    egress = [
                        key for key, r in resources.items() if r["Type"] == "AWS::EC2::SecurityGroupEgress"
                    ]
                    self.assertTrue(egress)
                    self.assertTrue(set(egress).issubset(set(cm_resource["DependsOn"])))

    def test_training_has_no_eval_resources_or_runtime_env(self):
        for backend, stack in [("eks", "GR00TRLEKSStack"), ("hyperpod-eks", "GR00TRLHyperPodEKSStack")]:
            with self.subTest(backend=backend):
                proc, templates, missing = run_app(compute_context(backend))
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertFalse(missing)
                resources = templates[stack]["Resources"]
                self.assertFalse(
                    any("EvalResultWriter" in key or "EvalRuntimeConfigMap" in key for key in resources)
                )
                _, _, ray = next(x for x in documents(resources) if x[2]["kind"] == "RayCluster")
                env = {
                    v["name"]: v.get("value")
                    for v in ray["spec"]["headGroupSpec"]["template"]["spec"]["containers"][0]["env"]
                }
                self.assertEqual(env["RLINF_EXT_MODULE"], "rlinf_ext")
                self.assertNotIn("EVAL_RUN_ID", env)
