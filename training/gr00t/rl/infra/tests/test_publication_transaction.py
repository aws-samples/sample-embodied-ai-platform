"""Fresh full/policy publication and byte-count regressions; no AWS calls."""
from collections import defaultdict
from contextlib import contextmanager
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import test_cross_region_transport as transport_fixtures
from test_cross_region_transport import FakeS3
from on_demand.cross_region_store import CHUNK_BYTES, WEIGHTS
from on_demand.store import Conflict, StoreError, canonical
from on_demand.transport import ArtifactTransport, DeadlineExceeded


class CountedBody(io.BytesIO):
    def __init__(self, value, owner):
        super().__init__(value)
        self.owner = owner
        self.key = owner.calls[-1][1]["Key"]

    def read(self, size=-1):
        assert 0 <= size <= CHUNK_BYTES
        value = super().read(size)
        self.owner.downloaded[self.key] += len(value)
        return value


@contextmanager
def local_reads():
    counts = defaultdict(int)
    original = Path.open

    class Stream:
        def __init__(self, stream, path):
            self.stream, self.path = stream, str(path)
        def __enter__(self):
            self.stream.__enter__()
            return self
        def __exit__(self, *args):
            return self.stream.__exit__(*args)
        def __getattr__(self, name):
            return getattr(self.stream, name)
        def read(self, *args):
            value = self.stream.read(*args)
            counts[self.path] += len(value)
            return value

    def opened(path, mode="r", *args, **kwargs):
        stream = original(path, mode, *args, **kwargs)
        if mode == "rb" and "/objects/" in str(path) and "/data/" in str(path):
            return Stream(stream, path)
        return stream

    with patch.object(Path, "open", opened):
        yield counts


class PublicationTransactions(unittest.TestCase):
    def setUp(self):
        self.fixture = transport_fixtures.TransportContracts()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.store = self.fixture.learner
        self.s3 = self.new_s3()
        self.now = 100
        self.transport = self.new_transport()

    def new_s3(self):
        s3 = FakeS3()
        s3.downloaded = defaultdict(int)
        s3.body_factory = CountedBody
        return s3

    def new_transport(self):
        return ArtifactTransport(s3=self.s3, bucket="artifacts", prefix="ppo",
                                 region="us-east-1", clock=lambda: self.now)

    def checkpoint(self, weights=b"current"):
        parent = self.fixture.commit(self.store, "checkpoint", 0)
        batch = self.fixture.commit(self.store, "batch", 0)
        current = self.fixture.commit(self.store, "checkpoint", 1, weights=weights)
        return parent, batch, current

    def publish(self):
        return self.transport.publish_checkpoint(self.store, 1, deadline_epoch=200)

    def receipt_keys(self):
        return [key for bucket, key in self.s3.objects if "/publications/" in key]

    def test_fresh_receipts_identical_and_measured_body_reads_halved(self):
        weights = b"W" * (CHUNK_BYTES + 17)
        parent, batch, current = self.checkpoint(weights)
        with local_reads() as baseline:
            self.store.load("checkpoint", 1)  # Previous regional post-child read.
            self.transport.publish(self.store, "checkpoint", 1, profile="full", deadline_epoch=200)
            expected = self.transport.publish(self.store, "checkpoint", 1, profile="policy", deadline_epoch=200)
        objects = dict(self.s3.objects)
        baseline_get = sum(v for k, v in self.s3.downloaded.items() if "/data/" in k)
        self.s3 = self.new_s3()
        self.transport = self.new_transport()
        with local_reads() as optimized:
            self.store.load("checkpoint", 1, verify=False)
            actual = self.publish()
        self.assertEqual(actual, expected)
        self.assertEqual(self.s3.objects, objects)
        A, P, B = [sum(x["bytes"] for x in item["manifest"]["files"])
                   for item in (current, parent, batch)]
        self.assertEqual(sum(baseline.values()), 4*A + 2*P + 2*B)
        self.assertEqual(sum(optimized.values()), 2*A + P + B)
        self.assertEqual(baseline_get, len(weights))
        self.assertEqual(sum(v for k, v in self.s3.downloaded.items() if "/data/" in k), 0)
        self.assertTrue(self.receipt_keys()[0].endswith("/full.json"))
        self.assertTrue(self.receipt_keys()[1].endswith("/policy.json"))
        print("PUBLICATION_READ_BYTES=" + json.dumps({
            "A": A, "P": P, "B": B, "baseline_local": sum(baseline.values()),
            "optimized_local": sum(optimized.values()), "baseline_policy_GET": baseline_get,
            "optimized_policy_GET": 0, "AWS_calls": 0}))

    def test_corrupt_output_rejected_before_any_S3_operation(self):
        _, _, current = self.checkpoint()
        (current["directory"] / WEIGHTS).write_bytes(b"corrupt")
        with self.assertRaises(StoreError):
            self.publish()
        self.assertEqual(self.s3.calls, [])

    def test_corrupt_parent_rejected_before_any_S3_operation(self):
        parent, _, _ = self.checkpoint()
        (parent["directory"] / WEIGHTS).write_bytes(b"changed")
        with self.assertRaises(StoreError):
            self.publish()
        self.assertEqual(self.s3.calls, [])

    def test_wrong_batch_lineage_rejected_before_any_S3_operation(self):
        parent, _, _ = self.checkpoint()
        self.store._record_path("batch", 0).write_bytes(canonical({"schema": 1, "artifact": parent["id"]}))
        with self.assertRaises(StoreError):
            self.publish()
        self.assertEqual(self.s3.calls, [])

    def test_mutation_during_multipart_has_no_receipt_and_aborts_owned_upload(self):
        _, _, current = self.checkpoint(b"A" * (CHUNK_BYTES * 2 + 17))
        changed = []
        def hook(op, kwargs):
            if op == "part" and not changed:
                changed.append(True)
                with (current["directory"] / WEIGHTS).open("r+b") as stream:
                    stream.seek(CHUNK_BYTES + 2)
                    stream.write(b"X")
        self.s3.hook = hook
        with self.assertRaisesRegex(StoreError, "changed during publication"):
            self.publish()
        self.assertEqual(self.receipt_keys(), [])
        self.assertEqual(self.s3.uploads, {})

    def test_full_only_restart_revalidates_bodies_and_policy_GET(self):
        self.checkpoint()
        self.transport.publish(self.store, "checkpoint", 1, profile="full", deadline_epoch=200)
        self.s3.downloaded.clear()
        self.transport = self.new_transport()
        result = self.publish()
        weight_key = next(k for _, k in self.s3.objects if k.endswith("/" + WEIGHTS))
        self.assertEqual(self.s3.downloaded[weight_key], 2 * len(b"current"))
        self.assertEqual(result["profile"], "policy")

    def test_existing_object_forces_fresh_policy_validation(self):
        _, _, current = self.checkpoint()
        key = self.transport._key(self.store.run_hash, f"objects/{current['id']}/data/{WEIGHTS}")
        self.s3.objects["artifacts", key] = b"current"
        self.publish()
        self.assertEqual(self.s3.downloaded[key], 2 * len(b"current"))

    def test_policy_receipt_race_falls_back_to_fresh_validation(self):
        self.checkpoint()
        inserted = []
        def hook(op, kwargs):
            if op == "put" and kwargs["Key"].endswith("/policy.json") and not inserted:
                inserted.append(True)
                self.s3.objects[kwargs["Bucket"], kwargs["Key"]] = kwargs["Body"]
        self.s3.hook = hook
        self.publish()
        weight_key = next(k for _, k in self.s3.objects if k.endswith("/" + WEIGHTS))
        self.assertEqual(self.s3.downloaded[weight_key], len(b"current"))

    def test_repeat_call_has_no_validation_cache_and_rejects_corrupt_remote_body(self):
        self.checkpoint()
        self.publish()
        key = next(k for _, k in self.s3.objects if k.endswith("/" + WEIGHTS))
        self.s3.objects["artifacts", key] = b"CORRUPT"
        with self.assertRaises(Conflict):
            self.publish()
        self.assertEqual(self.s3.objects["artifacts", key], b"CORRUPT")

    def test_expiry_after_full_receipt_never_advertises_policy(self):
        self.checkpoint()
        def hook(op, kwargs):
            if op == "put" and kwargs["Key"].endswith("/full.json"):
                self.now = 200
        self.s3.hook = hook
        with self.assertRaises(DeadlineExceeded):
            self.publish()
        self.assertEqual(len(self.receipt_keys()), 1)
        self.assertTrue(self.receipt_keys()[0].endswith("/full.json"))

    def test_full_receipt_interruption_retries_without_replacing_objects(self):
        self.checkpoint()
        fired = []
        def hook(op, kwargs):
            if op == "put" and kwargs["Key"].endswith("/full.json") and not fired:
                fired.append(True)
                self.s3.objects[kwargs["Bucket"], kwargs["Key"]] = kwargs["Body"]
                raise OSError("lost full receipt response")
        self.s3.hook = hook
        with self.assertRaises(OSError):
            self.publish()
        before = dict(self.s3.objects)
        self.s3.hook = None
        result = self.new_transport().publish_checkpoint(self.store, 1, deadline_epoch=200)
        self.assertEqual(result["profile"], "policy")
        self.assertTrue(all(self.s3.objects[k] == v for k, v in before.items()))
        self.assertTrue(any(self.s3.downloaded.values()))

    def test_changed_local_commit_fenced_before_policy(self):
        parent, _, _ = self.checkpoint()
        def hook(op, kwargs):
            if op == "put" and kwargs["Key"].endswith("/full.json"):
                self.store._record_path("checkpoint", 1).write_bytes(
                    canonical({"schema": 1, "artifact": parent["id"]}))
        self.s3.hook = hook
        with self.assertRaises(StoreError):
            self.publish()
        self.assertFalse(any(k.endswith("/policy.json") for k in self.receipt_keys()))

    def test_every_fresh_wire_operation_uses_bounded_dispatch_and_meterable_client(self):
        _, _, current = self.checkpoint()
        dispatches = []
        original = self.transport._call
        def call(operation, deadline, **kwargs):
            self.assertEqual(deadline, 200)
            self.assertLess(self.now, deadline)
            dispatches.append((operation, kwargs))
            return original(operation, deadline, **kwargs)
        self.transport._call = call
        self.publish()
        self.assertEqual(len(dispatches), len(self.s3.calls))
        written = sum(len(kw["Body"]) for op, kw in dispatches
                      if op in ("put_object", "upload_part") and "/data/" in kw["Key"])
        self.assertEqual(written, sum(x["bytes"] for x in current["manifest"]["files"]))


if __name__ == "__main__":
    unittest.main()
