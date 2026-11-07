"""Portable contracts for unavailable diagnostics in native phase metrics."""
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "docker"))
from on_demand.phase import metric_record, plain_metrics
from on_demand.store import StoreError, canonical, publish_json


class MetricContracts(unittest.TestCase):
    def record(self, metrics, phase="learn"):
        return metric_record(metrics, phase=phase, version=1, elapsed_seconds=2.5)

    def test_rejected_critical_metric_identifies_its_path(self):
        with self.assertRaises(StoreError) as caught:
            self.record({"training": [{"actor/total_loss": float("nan")}]})
        self.assertIn("metrics/training/0/actor/total_loss", str(caught.exception))
        self.assertIn("(nan)", str(caught.exception))

    def test_undefined_variance_is_null_with_exact_per_rank_diagnostics(self):
        metrics = {
            "advantages": [{"mean": 0.25} for _ in range(4)],
            "training": tuple({
                "critic/explained_variance": float("nan") if rank in (0, 3) else -3.0,
                "critic/value_loss": 0.125,
                "actor/grad_norm": 0.5,
            } for rank in range(4)),
        }
        result = self.record(metrics)
        self.assertEqual(result["phase"], "learn")
        self.assertEqual(result["version"], 1)
        self.assertEqual(result["elapsed_seconds"], 2.5)
        self.assertEqual(result["metric_diagnostics"], [{
            "path": ["metrics", "training", rank, "critic/explained_variance"],
            "original_value": "NaN",
            "reason": "upstream_explained_variance_undefined",
        } for rank in (0, 3)])
        for rank, row in enumerate(result["metrics"]["training"]):
            if rank in (0, 3):
                self.assertIsNone(row["critic/explained_variance"])
                self.assertTrue(math.isnan(metrics["training"][rank]["critic/explained_variance"]))
            else:
                self.assertEqual(row["critic/explained_variance"], -3.0)
            self.assertEqual(row["critic/value_loss"], 0.125)
            self.assertEqual(row["actor/grad_norm"], 0.5)
        self.assertEqual(result["metrics"]["advantages"], metrics["advantages"])
        self.assertIsInstance(metrics["training"], tuple)

    def test_finite_scores_are_not_clamped_or_reclassified(self):
        for score in (-3.0, -0.5, 0.0, 0.75, 1.0):
            with self.subTest(score=score):
                metrics = {"training": [{"critic/explained_variance": score}]}
                result = self.record(metrics)
                self.assertEqual(result["metrics"], metrics)
                self.assertNotIn("metric_diagnostics", result)

    def test_missing_diagnostic_metric_is_not_invented(self):
        metrics = {"training": [{"actor/total_loss": 0.25}]}
        result = self.record(metrics)
        self.assertEqual(result["metrics"], metrics)
        self.assertNotIn("metric_diagnostics", result)
        self.assertNotIn("critic/explained_variance", result["metrics"]["training"][0])

    def test_nan_is_rejected_outside_the_exact_training_rank_path(self):
        nan = float("nan")
        cases = (
            {"critic/explained_variance": nan},
            {"advantages": [{"critic/explained_variance": nan}]},
            {"checkpoint": {"critic/explained_variance": nan}},
            {"training": {"critic/explained_variance": nan}},
            {"training": {"0": {"critic/explained_variance": nan}}},
            {"training": [{"nested": {"critic/explained_variance": nan}}]},
            {"training": [[{"critic/explained_variance": nan}]]},
            {"training": [{"critic": {"explained_variance": nan}}]},
            {"training": [{"other/explained_variance": nan}]},
        )
        for index, metrics in enumerate(cases):
            with self.subTest(case=index):
                with self.assertRaises(StoreError):
                    self.record(metrics)

    def test_nan_exception_is_limited_to_the_learning_phase(self):
        metrics = {"training": [{"critic/explained_variance": float("nan")}]}
        for phase in ("bootstrap", "collect"):
            with self.subTest(phase=phase):
                with self.assertRaises(StoreError):
                    self.record(metrics, phase)

    def test_infinite_explained_variance_remains_fatal(self):
        for value in (float("inf"), -float("inf")):
            with self.subTest(value=value):
                with self.assertRaises(StoreError):
                    self.record({"training": [{"critic/explained_variance": value}]})

    def test_critical_and_unknown_nonfinite_metrics_remain_fatal(self):
        names = ("actor/total_loss", "critic/value_loss", "actor/grad_norm",
                 "actor/lr", "critic/lr", "actor/entropy_loss", "unknown/metric")
        for name in names:
            for value in (float("nan"), float("inf"), -float("inf")):
                with self.subTest(metric=name, value=str(value)):
                    metrics = {"training": [{
                        "critic/explained_variance": float("nan"),
                        name: value,
                    }]}
                    with self.assertRaises(StoreError):
                        self.record(metrics)

    def test_plain_conversion_cannot_silently_drop_diagnostic_metadata(self):
        with self.assertRaises(StoreError):
            plain_metrics({"training": [{"critic/explained_variance": float("nan")}]})

    def test_public_json_boundary_rejects_raw_nonfinite_and_roundtrips_null_record(self):
        def reject_nonstandard_constant(value):
            raise AssertionError("Nonstandard JSON numeric constant: " + value)

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "metrics.json"
            for value in (float("nan"), float("inf"), -float("inf")):
                with self.subTest(raw=value):
                    with self.assertRaises(ValueError):
                        canonical({"metrics": {"loss": value}})
                    with self.assertRaises(ValueError):
                        publish_json(path, {"metrics": {"loss": value}})
                    self.assertFalse(path.exists())
            result = self.record({"training": [{
                "critic/explained_variance": float("nan"), "actor/total_loss": 0.25,
            }]})
            publish_json(path, result)
            self.assertEqual(path.read_bytes(), canonical(result))
            restored = json.loads(path.read_text(), parse_constant=reject_nonstandard_constant)
            self.assertEqual(restored, result)
            self.assertIsNone(restored["metrics"]["training"][0]["critic/explained_variance"])
            self.assertEqual(restored["metric_diagnostics"][0]["original_value"], "NaN")
            self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)


if __name__ == "__main__":
    unittest.main()
