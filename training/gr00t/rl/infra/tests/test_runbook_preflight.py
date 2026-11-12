"""Local CDK CLI/library compatibility checks. No tools or AWS are contacted."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

INFRA = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(INFRA))

from aws_cdk.cloud_assembly_schema import Manifest  # noqa: E402
import runbook_preflight as preflight  # noqa: E402

MINIMUM = "2.1100.0"


class CdkCompatibilityTests(unittest.TestCase):
    def check(self, **run):
        with patch.object(Manifest, "cli_version", return_value=MINIMUM), \
                patch.object(preflight.subprocess, "run", **run) as command:
            try:
                preflight.check_cdk()
            finally:
                if command.called:
                    self.assertEqual(command.call_args.args[0], ["cdk", "--version"])

    def test_compatible_cli_passes(self):
        for version in (MINIMUM, "2.1100.1 (build example)", "3.0.0"):
            with self.subTest(version=version):
                self.check(return_value=NS(stdout=version + "\n"))

    def test_old_cli_names_both_remedies(self):
        with self.assertRaises(RuntimeError) as raised:
            self.check(return_value=NS(stdout="2.1099.9 (build example)\n"))
        message = str(raised.exception)
        self.assertIn("CDK CLI 2.1099.9 (build example) is too old", message)
        self.assertIn(f"requires CLI >= {MINIMUM}", message)
        self.assertIn("npm install -g aws-cdk@latest", message)
        self.assertIn("pip install 'aws-cdk-lib==<version>'", message)

    def test_missing_cli_is_actionable(self):
        with self.assertRaises(RuntimeError) as raised:
            self.check(side_effect=FileNotFoundError("cdk"))
        message = str(raised.exception)
        self.assertIn("not found on PATH", message)
        self.assertIn(f">= {MINIMUM}", message)
        self.assertIn("npm install -g aws-cdk@latest", message)

    def test_broken_cli_is_actionable(self):
        failures = (
            {"side_effect": subprocess.CalledProcessError(1, ["cdk", "--version"])},
            {"side_effect": subprocess.TimeoutExpired(["cdk", "--version"], 30)},
            {"return_value": NS(stdout="")},
        )
        for failure in failures:
            with self.subTest(failure=failure), self.assertRaises(RuntimeError) as raised:
                self.check(**failure)
            self.assertIn("npm install -g aws-cdk@latest", str(raised.exception))

    def test_library_without_cli_version_is_rejected(self):
        with patch.object(Manifest, "cli_version", return_value=None), \
                patch.object(preflight.subprocess, "run") as command:
            with self.assertRaisesRegex(RuntimeError, "cannot report its compatible CLI"):
                preflight.check_cdk()
            command.assert_not_called()

    def test_command_line_reports_failure_without_traceback(self):
        # The library runtime needs node; expose it without any CDK CLI beside it.
        with tempfile.TemporaryDirectory() as directory:
            os.symlink(shutil.which("node"), Path(directory) / "node")
            process = subprocess.run(
                [sys.executable, "-B", str(INFRA / "runbook_preflight.py")],
                env={"PATH": directory}, capture_output=True, text=True, timeout=60,
            )
        self.assertNotEqual(process.returncode, 0)
        self.assertIn("Preflight failed: CDK CLI 'cdk' was not found on PATH", process.stderr)
        self.assertNotIn("Traceback", process.stderr)


if __name__ == "__main__":
    unittest.main()
