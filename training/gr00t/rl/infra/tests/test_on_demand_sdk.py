from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "docker"))
from on_demand.aws_sdk import contract, validate_model
from on_demand.cli import capacity_client
from on_demand.store import StoreError


class SDKContracts(unittest.TestCase):
    def test_installed_api_model_supports_lifecycle(self):
        info = contract()
        self.assertEqual(info["service_api_version"], "2017-07-24")
        self.assertTrue(info["botocore"])

    def test_old_describe_model_fails_with_actionable_error(self):
        import botocore.session
        model = botocore.session.get_session().get_service_model("sagemaker")
        wrapped = Mock(wraps=model)
        def operation(name):
            op = model.operation_model(name)
            if name == "DescribeCluster":
                fields = dict(op.output_shape.members)
                fields.pop("NodeProvisioningMode")
                return SimpleNamespace(output_shape=SimpleNamespace(members=fields))
            return op
        wrapped.operation_model.side_effect = operation
        with self.assertRaisesRegex(StoreError, "Container AWS SDK lacks"):
            validate_model(wrapped)

    def test_incompatible_sdk_cannot_create_aws_client(self):
        with patch("on_demand.cli.sdk_contract", side_effect=StoreError("old SDK")), \
                patch("boto3.Session") as session:
            with self.assertRaises(StoreError):
                capacity_client({})
            session.assert_not_called()


if __name__ == "__main__":
    unittest.main()
