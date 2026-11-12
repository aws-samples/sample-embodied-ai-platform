"""Retired backend selectors fail before synthesis; artifacts stay backend-neutral."""
import unittest

from test_bootstrap import run_app


class RetiredBackendTests(unittest.TestCase):
    def test_retired_selectors_fail_before_synthesis(self):
        cases = [
            ({"compute_backend": "batch-mnp"}, "AWS Batch has been removed"),
            ({"compute_backend": "sagemaker"}, "Direct SageMaker Training jobs have been removed"),
            ({"compute_backend": "sagemaker", "artifacts_only": "true", "s3_data_bucket": "example-data"},
             "Direct SageMaker Training jobs have been removed"),
        ]
        for context, expected in cases:
            with self.subTest(context=context):
                process, templates, _ = run_app(context)
                self.assertNotEqual(process.returncode, 0)
                self.assertIn(expected, process.stderr)
                self.assertFalse(templates)

    def test_artifacts_can_use_an_isolated_repository(self):
        process, templates, missing = run_app({
            "compute_backend": "eks", "artifacts_only": "true",
            "s3_data_bucket": "example-data", "ecr_repository_name": "example-rl-image"})
        self.assertEqual(process.returncode, 0, process.stderr)
        self.assertFalse(missing)
        self.assertEqual(set(templates), {"GR00TRLArtifactsStack"})
        resources = templates["GR00TRLArtifactsStack"]["Resources"]
        name = next(key for key, r in resources.items() if r["Type"] == "AWS::ECR::Repository")
        self.assertEqual(resources[name]["Properties"]["RepositoryName"], "example-rl-image")
        project = next(r for r in resources.values() if r["Type"] == "AWS::CodeBuild::Project")
        env = {v["Name"]: v["Value"] for v in project["Properties"]["Environment"]["EnvironmentVariables"]}
        self.assertEqual(env["ECR_REPOSITORY_NAME"], {"Ref": name})
