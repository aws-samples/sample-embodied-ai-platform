"""Direct SageMaker contract and Batch retirement checks; no cloud mutations."""
import importlib.util
from pathlib import Path
import unittest
import tempfile
import time
import json
from unittest.mock import patch, Mock
import os
from botocore.session import Session
from botocore.validate import validate_parameters
from test_bootstrap import compute_context, run_app, IMAGE

ROOT = Path(__file__).resolve().parents[2]


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


submit = module("submit_sagemaker", ROOT / "scripts/submit_sagemaker_training.py")
runtime = module("sagemaker_runtime", ROOT / "docker/sagemaker_runtime.py")


class SageMakerTests(unittest.TestCase):
    def test_direct_stack_has_no_batch_ecs_or_efs(self):
        process, templates, missing = run_app(compute_context("sagemaker"))
        self.assertEqual(process.returncode, 0, process.stderr)
        self.assertFalse(missing)
        self.assertEqual(set(templates), {"GR00TRLArtifactsStack", "GR00TRLSageMakerStack"})
        resources = templates["GR00TRLSageMakerStack"]["Resources"]
        self.assertFalse(any(r["Type"].startswith(("AWS::Batch::", "AWS::ECS::", "AWS::EFS::")) for r in resources.values()))
        role = next(r for key, r in resources.items() if key.startswith("TrainingRole") and r["Type"] == "AWS::IAM::Role")
        self.assertEqual(role["Properties"]["AssumeRolePolicyDocument"]["Statement"][0]["Principal"], {"Service": "sagemaker.amazonaws.com"})
        logs_policy = next(r for r in resources.values() if r["Type"] == "AWS::IAM::Policy")
        self.assertIn("log-group:/aws/sagemaker/TrainingJobs*", json.dumps(logs_policy))
        self.assertNotIn("log-group//", json.dumps(logs_policy))
        filesystem = next(r for r in resources.values() if r["Type"] == "AWS::FSx::FileSystem")
        self.assertEqual(filesystem["DeletionPolicy"], "Delete")
        self.assertTrue(filesystem.get("DependsOn"))
        outputs = templates["GR00TRLSageMakerStack"]["Outputs"]
        for key in ("FsxFileSystemId", "FsxDirectoryPath", "SageMakerSubnetId", "SageMakerSecurityGroupId"):
            self.assertIn(key, outputs)

    def test_sagemaker_artifacts_require_no_compute(self):
        process, templates, missing = run_app({"compute_backend": "sagemaker", "artifacts_only": "true", "s3_data_bucket": "example-data"})
        self.assertEqual(process.returncode, 0, process.stderr)
        self.assertFalse(missing)
        self.assertEqual(set(templates), {"GR00TRLArtifactsStack"})

    def test_batch_selector_fails_before_synthesis(self):
        process, templates, _ = run_app({"compute_backend": "batch-mnp"})
        self.assertNotEqual(process.returncode, 0)
        self.assertIn("AWS Batch has been removed", process.stderr)
        self.assertFalse(templates)

    def test_payload_matches_installed_create_training_job_shape(self):
        args = submit.parser().parse_args([
            "--region", "us-east-2", "--image-uri", IMAGE,
            "--execution-role-arn", "arn:aws:iam::" + "1" * 12 + ":role/training",
            "--fsx-id", "fs-" + "1" * 17, "--fsx-directory", "/mountname",
            "--s3-output", "s3://example-output/jobs/", "--subnet-ids", "subnet-" + "2" * 17,
            "--security-group-ids", "sg-" + "3" * 17,
        ])
        submit.validate_args(args)
        payload = submit.build_payload(args)
        shape = Session().get_service_model("sagemaker").operation_model("CreateTrainingJob").input_shape
        validate_parameters(payload, shape)
        self.assertEqual(payload["ResourceConfig"]["VolumeSizeInGB"], 200)
        self.assertEqual(payload["InputDataConfig"][0]["ChannelName"], "training")
        self.assertEqual(payload["InputDataConfig"][0]["DataSource"]["FileSystemDataSource"]["FileSystemType"], "FSxLustre")
        self.assertNotIn("HyperParameters", payload)
        self.assertEqual(payload["Environment"]["NUM_ROLLOUT_WORKERS"], "4")
        self.assertFalse(args.execute)
        self.assertEqual(payload["Environment"]["RAY_memory_usage_threshold"], "0.99")
        self.assertNotIn("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", payload["Environment"])
        self.assertNotIn("SM_JOB_NAME", payload["Environment"])
        self.assertNotIn("MODEL_PATH", payload["Environment"])
        args.model_path = "/mnt/fsx/models/example-sft"
        submit.validate_args(args)
        self.assertEqual(submit.build_payload(args)["Environment"]["MODEL_PATH"], args.model_path)
        args.model_path = "relative/model"
        with self.assertRaisesRegex(ValueError, "model-path"):
            submit.validate_args(args)
        args.model_path = None
        args.job_name = "-invalid-name"
        with self.assertRaisesRegex(ValueError, "job-name"):
            submit.validate_args(args)

    def test_host_assignment_uses_groups_not_lexical_host_order(self):
        config = {"current_host": "algo-1", "hosts": ["algo-1", "algo-2", "algo-3"],
                  "instance_groups": [
                      {"instance_group_name": "learner", "hosts": ["algo-3"]},
                      {"instance_group_name": "rollout", "hosts": ["algo-1", "algo-2"]}]}
        self.assertEqual(runtime.topology(config), ("algo-3", ["algo-1", "algo-2"], "rollout"))
        config["current_host"] = "algo-3"
        self.assertEqual(runtime.topology(config)[2], "learner")
        config["instance_groups"][0]["hosts"].append("algo-2")
        with self.assertRaises(ValueError):
            runtime.topology(config)

    def test_artifacts_can_use_an_isolated_repository(self):
        process, templates, missing = run_app({'compute_backend': 'sagemaker', 'artifacts_only': 'true',
            's3_data_bucket': 'example-data', 'ecr_repository_name': 'example-rl-image'})
        self.assertEqual(process.returncode, 0, process.stderr)
        self.assertFalse(missing)
        resources = templates['GR00TRLArtifactsStack']['Resources'].values()
        repository = next(r for r in resources if r['Type'] == 'AWS::ECR::Repository')
        self.assertEqual(repository['Properties']['RepositoryName'], 'example-rl-image')
        project = next(r for r in resources if r['Type'] == 'AWS::CodeBuild::Project')
        env = {v['Name']: v['Value'] for v in project['Properties']['Environment']['EnvironmentVariables']}
        self.assertEqual(env['ECR_REPOSITORY_NAME'], {'Ref': next(key for key, r in templates['GR00TRLArtifactsStack']['Resources'].items() if r['Type'] == 'AWS::ECR::Repository')})

    def test_worker_terminal_deadlines_and_learner_loss(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); terminal = root / 'terminal.json'; heartbeat = root / 'heartbeat.json'
            runtime.atomic_json(terminal, {'exit_code': 7})
            self.assertEqual(runtime.wait_result(terminal, heartbeat, time.monotonic() + 10), 7)
            terminal.unlink()
            with self.assertRaisesRegex(TimeoutError, 'deadline'):
                runtime.wait_result(terminal, heartbeat, time.monotonic() - 1)
            with self.assertRaisesRegex(RuntimeError, 'never published'):
                runtime.wait_result(terminal, heartbeat, time.monotonic() + 10, startup_grace=0)
            runtime.atomic_json(heartbeat, {'time': time.time() - 200})
            with self.assertRaisesRegex(RuntimeError, 'heartbeat expired'):
                runtime.wait_result(terminal, heartbeat, time.monotonic() + 10)

    def test_learner_nonzero_exit_reaches_workers_and_sagemaker_failure_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config_path = root / 'opt/ml/input/config/resourceconfig.json'
            config_path.parent.mkdir(parents=True)
            config_path.write_text(json.dumps({'current_host': 'algo-3', 'hosts': ['algo-1', 'algo-2', 'algo-3'],
                'network_interface_name': 'eth0', 'instance_groups': [
                    {'instance_group_name': 'learner', 'hosts': ['algo-3']},
                    {'instance_group_name': 'rollout', 'hosts': ['algo-1', 'algo-2']}]}))
            channel = root / 'opt/ml/input/data/training'; channel.mkdir(parents=True)
            def local_path(value):
                value = str(value)
                return root / value.lstrip('/') if value.startswith(('/opt/ml/', '/mnt/fsx')) else Path(value)
            child = Mock(); child.poll.return_value = 7; child.returncode = 7
            with patch.object(runtime, 'Path', side_effect=local_path), patch.object(runtime.signal, 'signal'), \
                 patch.object(runtime, 'resolve_host', return_value='127.0.0.1'), \
                 patch.object(runtime.subprocess, 'run') as run_command, patch.object(runtime.subprocess, 'Popen', return_value=child), \
                 patch.dict(os.environ, {'NUM_ROLLOUT_WORKERS': '2', 'TRAINING_JOB_NAME': 'example-job',
                                         'GR00T_RUNTIME_SECONDS': '30', 'LEARNER_GPUS': '4'}):
                self.assertEqual(runtime.main(), 7)
            self.assertEqual((root / 'mnt/fsx').resolve(), channel)
            self.assertEqual(json.loads((channel / 'rl-training/status/example-job/terminal.json').read_text())['exit_code'], 7)
            self.assertIn('status 7', (root / 'opt/ml/output/failure').read_text())
            self.assertEqual(run_command.call_count, 2)  # Ray start and stop
            self.assertIn("--num-gpus=4", run_command.call_args_list[0].args[0])
            self.assertNotIn("--num-gpus=8", run_command.call_args_list[0].args[0])

    def test_startup_failure_is_reported_without_shared_filesystem(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            def local_path(value):
                return root / str(value).lstrip('/')
            with patch.object(runtime, 'Path', side_effect=local_path), patch.object(runtime.signal, 'signal'):
                self.assertEqual(runtime.main(), 1)
            self.assertIn('FileNotFoundError', (root / 'opt/ml/output/failure').read_text())
