"""Quota reads must tolerate throttling without changing mutation clients."""
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import boto3

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import hyperpod_training_preflight as preflight


class QuotaRetryTests(unittest.TestCase):
    def test_quota_client_overrides_small_environment_retry_limit(self):
        with patch.dict(os.environ, {
            "AWS_ACCESS_KEY_ID": "testing", "AWS_SECRET_ACCESS_KEY": "testing",
            "AWS_EC2_METADATA_DISABLED": "true",
            "AWS_MAX_ATTEMPTS": "2", "AWS_RETRY_MODE": "standard",
        }):
            session = boto3.Session(region_name="us-east-2")
            quotas = preflight.quota_client(session)
            ec2 = session.client("ec2")
            self.assertEqual(quotas.meta.config.retries,
                             {"mode": "adaptive", "total_max_attempts": 8})
            self.assertEqual(ec2.meta.config.retries["total_max_attempts"], 2)
            quotas.close()
            ec2.close()


if __name__ == "__main__":
    unittest.main()
