"""Contracts for source fidelity, replay safety and run-scoped dashboards."""
from datetime import datetime, timezone
import copy
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cloudwatch_monitor as monitor
import cloudwatch_dashboard as dashboard

CONFIG = {
    "run_id": "example-run", "backend": "hyperpod-eks", "ppo_mode": "sync",
    "region": "us-east-2", "cluster_name": "example-cluster",
    "log_group": "/example/monitoring", "metric_namespace": "Example/RL",
    "native_log_group": "/example/application", "dashboard_name": "Example-RL",
    "learner_gpus": 2, "s3_run_uri": "s3://example-bucket/runs/example-run",
}
NOW = datetime(2026, 1, 2, tzinfo=timezone.utc)
STAMP = datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp()


def snapshot(step=0, stamp=STAMP):
    values = {"time/step": 100, "time/generate_rollouts": 25, "time/sync_weights": 2,
              "env/num_trajectories": 10, "env/return": 3, "env/success_once": .5,
              "train/actor/grad_norm": 4}
    return {"scalars": {k: [{"step": step, "wall_time": stamp, "value": v}]
                        for k, v in values.items()}}


class Logs:
    def __init__(self, rejected=False):
        self.calls = []
        self.rejected = rejected

    def describe_log_groups(self, **kwargs):
        return {"logGroups": []}

    def create_log_group(self, **kwargs):
        self.calls.append(("group", kwargs))

    def put_retention_policy(self, **kwargs):
        self.calls.append(("retention", kwargs))

    def create_log_stream(self, **kwargs):
        self.calls.append(("stream", kwargs))

    def put_log_events(self, **kwargs):
        self.calls.append(("events", kwargs))
        return {"rejectedLogEventsInfo": {"tooOldLogEventEndIndex": 0}} if self.rejected else {}


class S3:
    def __init__(self, files):
        self.files = files

    def get_paginator(self, name):
        return self

    def paginate(self, Bucket, Prefix):
        yield {"Contents": [{"Key": Prefix + k, "Size": v} for k, v in self.files.items()]}


class MetricContracts(unittest.TestCase):
    def test_exact_values_and_honest_derivation(self):
        record = monitor.training_records(snapshot(), CONFIG)[0]
        self.assertEqual(record["PpoStepSeconds"], 100)
        self.assertEqual(record["TrajectoriesPerCollectionSecond"], .4)
        self.assertEqual(record["TrainingSuccessOncePercent"], 50)
        self.assertEqual(record["LoggedStep"], 0)
        self.assertNotIn("ActorTrainingSeconds", record)
        self.assertEqual(monitor.emf(record, CONFIG)["_aws"]["Timestamp"], int(STAMP * 1000))

    def test_no_rate_for_async_or_zero_collection_time(self):
        source = snapshot()
        source["scalars"]["time/generate_rollouts"][0]["value"] = 0
        self.assertNotIn("TrajectoriesPerCollectionSecond", monitor.training_records(source, CONFIG)[0])
        self.assertNotIn("TrajectoriesPerCollectionSecond",
                         monitor.training_records(snapshot(), CONFIG | {"ppo_mode": "async"})[0])

    def test_no_cross_attempt_matching(self):
        first, second = snapshot(), snapshot(stamp=STAMP + 600)
        second["scalars"]["env/num_trajectories"][0]["value"] = 20
        for tag in first["scalars"]:
            first["scalars"][tag] += second["scalars"][tag]
        records = monitor.training_records(first, CONFIG)
        self.assertEqual([x["TrajectoriesPerCollectionSecond"] for x in records], [.4, .8])

    def test_partial_flush_waits_for_complete_core_record(self):
        source = snapshot()
        source["scalars"].pop("env/return")
        self.assertEqual(monitor.training_records(source, CONFIG), [])

    def test_nonfinite_diagnostic_is_visible_without_invalid_emf(self):
        source = snapshot()
        source["scalars"]["train/actor/grad_norm"][0]["value"] = float("nan")
        source["scalars"]["env/success_at_end"] = [{"step": 0, "value": 0, "wall_time": STAMP}]
        record = monitor.training_records(source, CONFIG)[0]
        self.assertEqual(record["NonfiniteScalarCount"], 1)
        self.assertNotIn("GradientNorm", record)
        self.assertNotIn("success_at_end", json.dumps(record))
        json.dumps(monitor.emf(record, CONFIG), allow_nan=False)

    def test_original_events_are_deduplicated(self):
        source = snapshot()
        for values in source["scalars"].values():
            values += copy.deepcopy(values)
        self.assertEqual(len(monitor.training_records(source, CONFIG)), 1)

    def test_identity_mismatch_fails(self):
        record = monitor.training_records(snapshot(), CONFIG)[0]
        with self.assertRaises(ValueError):
            monitor.emf(record, CONFIG | {"run_id": "another-run"})

    def test_publish_replay_is_noop_and_retention_bounded(self):
        logs, state = Logs(), {}
        publisher = monitor.Publisher(CONFIG, logs, execute=True, now=lambda: NOW)
        records = monitor.training_records(snapshot(), CONFIG)
        publisher.publish(records, state)
        publisher.publish(records, state)
        self.assertEqual(len([x for x in logs.calls if x[0] == "events"]), 1)
        self.assertIn(("retention", {"logGroupName": CONFIG["log_group"], "retentionInDays": 30}), logs.calls)

    def test_rejected_events_do_not_advance_cursor(self):
        state = {}
        publisher = monitor.Publisher(CONFIG, Logs(rejected=True), execute=True, now=lambda: NOW)
        with self.assertRaises(RuntimeError):
            publisher.publish(monitor.training_records(snapshot(), CONFIG), state)
        self.assertFalse(state.get("published"))

    def test_expired_data_is_not_retimestamped(self):
        record = monitor.training_records(snapshot(stamp=STAMP - 15 * 86400), CONFIG)[0]
        logs = Logs()
        with self.assertRaises(ValueError):
            monitor.Publisher(CONFIG, logs, True, now=lambda: NOW).publish([record], {})
        self.assertFalse(logs.calls)

    def test_checkpoint_requires_every_recorded_file(self):
        files = {"model_state_dict/full_weights.pt": 500,
                 "dcp_checkpoint/.metadata": 20, "dcp_checkpoint/rank0.distcp": 200,
                 "dcp_checkpoint/rank1.distcp": 200}
        candidate = {"step": 1, "files": files}
        missing = dict(files)
        missing.pop("dcp_checkpoint/rank1.distcp")
        self.assertIsNone(monitor.verify_checkpoint(candidate, CONFIG, S3(missing), NOW.isoformat()))
        changed = files | {"model_state_dict/full_weights.pt": 499}
        self.assertIsNone(monitor.verify_checkpoint(candidate, CONFIG, S3(changed), NOW.isoformat()))
        complete = monitor.verify_checkpoint(candidate, CONFIG, S3(files), NOW.isoformat())
        self.assertEqual(complete["ExportVerifiedFiles"], 4)
        self.assertEqual(complete["Verification"], "all_recorded_files_match_s3_sizes")

    def test_dashboard_queries_do_not_mix_runs(self):
        config = CONFIG | {"head_log_streams": ["selected-head-stream"]}
        body = dashboard.build_dashboard(config)
        queries = [x["properties"]["query"] for x in body["widgets"] if x["type"] == "log"]
        self.assertTrue(all("example-run" in q for q in queries[:-1]))
        self.assertIn("@logStream in ['selected-head-stream']", queries[-1])
        self.assertNotIn("FILL(", json.dumps(body))
        self.assertNotIn("success_at_end", json.dumps(body))

    def test_native_log_fallback_requires_run_identity(self):
        body = dashboard.build_dashboard(CONFIG)
        query = [x["properties"]["query"] for x in body["widgets"] if x["type"] == "log"][-1]
        self.assertIn("filter log like /example\\-run/", query)
        self.assertNotIn(" or log like ", query)

    def test_unsafe_query_identifiers_are_rejected(self):
        with self.assertRaises(ValueError):
            dashboard.build_dashboard(CONFIG | {"log_group": "/unsafe'group"})

    def test_replacement_preserves_node_history_and_rejects_config_drift(self):
        config, state = copy.deepcopy(CONFIG), {}
        first = {"runtime_signature": {"image": "same-image"}, "head_pod": "head-first",
                 "nodes": {"node-first": "learner", "worker-one": "rollout"}}
        self.assertTrue(monitor.update_runtime_config(config, first, state))
        replacement = first | {"head_pod": "head-next",
                               "nodes": {"node-next": "learner", "worker-one": "rollout"}}
        self.assertTrue(monitor.update_runtime_config(config, replacement, state))
        self.assertEqual(len(config["node_roles"]), 3)
        self.assertEqual(config["head_pods"], ["head-first", "head-next"])
        query = [x["properties"]["query"] for x in dashboard.build_dashboard(config)["widgets"]
                 if x["type"] == "log"][-1]
        self.assertIn("kubernetes.pod_name in ['head-first','head-next']", query)
        with self.assertRaises(ValueError):
            monitor.update_runtime_config(config, replacement | {"runtime_signature": {"image": "changed"}}, state)

    def test_wrong_aws_account_stops_before_service_clients(self):
        session = Mock()
        session.client.return_value.get_caller_identity.return_value = {"Account": "unexpected"}
        with patch("boto3.Session", return_value=session), self.assertRaises(ValueError):
            monitor.aws_clients(CONFIG, "expected")
        self.assertEqual([x.args[0] for x in session.client.call_args_list], ["sts"])

    def test_dashboard_access_denial_is_not_absence(self):
        from botocore.exceptions import ClientError
        client = Mock()
        client.get_dashboard.side_effect = ClientError({"Error": {"Code": "AccessDenied"}}, "GetDashboard")
        with self.assertRaises(ClientError):
            dashboard.apply_dashboard(CONFIG, dashboard.build_dashboard(CONFIG), client)
        client.put_dashboard.assert_not_called()

    def test_dashboard_refuses_unowned_existing_resource(self):
        client = Mock()
        client.get_dashboard.return_value = {"DashboardBody": '{"widgets":[]}'}
        with self.assertRaises(ValueError):
            dashboard.apply_dashboard(CONFIG, dashboard.build_dashboard(CONFIG), client, replace=True)
        client.put_dashboard.assert_not_called()

    def test_dashboard_write_readback_is_checked(self):
        from botocore.exceptions import ClientError
        client = Mock()
        body = dashboard.build_dashboard(CONFIG)
        client.get_dashboard.side_effect = [
            ClientError({"Error": {"Code": "ResourceNotFound"}}, "GetDashboard"),
            {"DashboardBody": json.dumps(body)},
        ]
        client.put_dashboard.return_value = {}
        dashboard.apply_dashboard(CONFIG, body, client)
        self.assertEqual(client.get_dashboard.call_count, 2)


if __name__ == "__main__":
    unittest.main()
