"""Offline native-Store integration and S3 interruption tests."""
import base64
import copy
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "docker"))
from on_demand.cross_region_store import CHUNK_BYTES, WEIGHTS, RolloutStore, regional_store
from on_demand.store import Conflict, Store, StoreError, canonical, digest
from on_demand.transport import ArtifactTransport, DeadlineExceeded


class S3Error(Exception):
    def __init__(self, code):
        self.response = {"Error": {"Code": code}}
        super().__init__(code)


class BoundedBody(io.BytesIO):
    def __init__(self, value, owner):
        super().__init__(value)
        self.owner = owner

    def read(self, size=-1):
        if not 0 <= size <= CHUNK_BYTES:
            raise AssertionError(f"Unbounded S3 read: {size}")
        self.owner.read_sizes.append(size)
        return super().read(size)


class SocketClosingBody:
    """Real HTTP/urllib3/botocore EOF behavior over an in-memory socket."""
    def __init__(self, value, owner):
        from http.client import HTTPResponse
        from types import SimpleNamespace
        from urllib3.response import HTTPResponse as UrllibResponse
        from botocore.response import StreamingBody

        self.owner, self.timeouts, self.closed = owner, [], False
        raw = io.BytesIO(b"HTTP/1.1 200 OK\r\nContent-Length: "
                         + str(len(value)).encode() + b"\r\n\r\n" + value)
        raw._sock = SimpleNamespace(settimeout=self.timeouts.append)
        http = HTTPResponse(SimpleNamespace(makefile=lambda _: io.BufferedReader(raw)))
        http.begin()
        self.http = http
        self.body = StreamingBody(UrllibResponse(
            body=http, original_response=http, headers=dict(http.getheaders()),
            preload_content=False, decode_content=False), len(value))

    def set_socket_timeout(self, timeout):
        self.body.set_socket_timeout(timeout)

    def read(self, size=-1):
        if not 0 <= size <= CHUNK_BYTES:
            raise AssertionError(f"Unbounded S3 read: {size}")
        self.owner.read_sizes.append(size)
        return self.body.read(size)

    def close(self):
        self.body.close()
        self.closed = True


class FakeS3:
    def __init__(self):
        self.objects, self.uploads = {}, {}
        self.calls, self.read_sizes, self.bodies = [], [], []
        self.hook = None
        self.body_factory = BoundedBody

    def call(self, op, kwargs):
        self.calls.append((op, kwargs))
        if self.hook:
            self.hook(op, kwargs)

    def get_object(self, **kwargs):
        self.call("get", kwargs)
        key = (kwargs["Bucket"], kwargs["Key"])
        if key not in self.objects:
            raise S3Error("NoSuchKey")
        data = self.objects[key]
        body = self.body_factory(data, self)
        self.bodies.append(body)
        return {"Body": body, "ContentLength": len(data)}

    def put_object(self, **kwargs):
        self.call("put", kwargs)
        key, data = (kwargs["Bucket"], kwargs["Key"]), kwargs["Body"]
        assert kwargs["IfNoneMatch"] == "*"
        assert base64.b64encode(hashlib.sha256(data).digest()).decode() == kwargs["ChecksumSHA256"]
        if key in self.objects:
            raise S3Error("PreconditionFailed")
        self.objects[key] = data
        return {"ETag": "etag"}

    def create_multipart_upload(self, **kwargs):
        self.call("create", kwargs)
        upload_id = str(len(self.calls))
        self.uploads[upload_id] = {}
        return {"UploadId": upload_id}

    def upload_part(self, **kwargs):
        self.call("part", kwargs)
        data = kwargs["Body"]
        assert 0 < len(data) <= CHUNK_BYTES
        checksum = base64.b64encode(hashlib.sha256(data).digest()).decode()
        assert kwargs["ChecksumSHA256"] == checksum
        self.uploads[kwargs["UploadId"]][kwargs["PartNumber"]] = data
        return {"ETag": str(kwargs["PartNumber"]), "ChecksumSHA256": checksum}

    def complete_multipart_upload(self, **kwargs):
        self.call("complete", kwargs)
        key = (kwargs["Bucket"], kwargs["Key"])
        assert kwargs["IfNoneMatch"] == "*"
        if key in self.objects:
            raise S3Error("PreconditionFailed")
        parts = self.uploads.pop(kwargs["UploadId"])
        self.objects[key] = b"".join(parts[n] for n in sorted(parts))
        return {"ETag": "multipart"}

    def abort_multipart_upload(self, **kwargs):
        self.call("abort", kwargs)
        self.uploads.pop(kwargs["UploadId"], None)
        return {}


class TransportContracts(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.spec = {"run_id": "cross-region-test", "run_directory": "/mnt/fsx/run",
                     "max_artifact_bytes": 128 * 1024 * 1024}
        self.learner = Store(self.root / "learner", self.spec)
        self.rollout = RolloutStore(self.root / "rollout", self.spec)
        self.replica = Store(self.root / "replica", self.spec)
        self.s3 = FakeS3()
        self.now = 100
        self.transport = ArtifactTransport(s3=self.s3, bucket="artifacts", prefix="ppo",
                                           region="us-east-1", clock=lambda: self.now)

    def commit(self, store, kind, version, *, weights=b"weights", payload=b"trajectory"):
        attempt = store.new_attempt()
        values = ({WEIGHTS: weights, "actor/optimizer/state.bin": b"optimizer",
                   "rng/rank-0000.pt": b"random", "metrics.json": b'{"loss":1}'}
                  if kind == "checkpoint" else {"rollouts/part-000.pt": payload})
        for name, data in values.items():
            path = attempt / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        return store.commit(kind, version, attempt, required=list(values),
                            metadata={"phase": kind})

    def publish(self, store=None, kind="checkpoint", version=0, profile="full"):
        return self.transport.publish(store or self.learner, kind, version,
                                      profile=profile, deadline_epoch=200)

    def fetch(self, ref, store=None):
        return self.transport.fetch(store or self.replica, ref, deadline_epoch=200)

    def key(self, ref, suffix):
        return ref["bucket"], f"{ref['prefix']}/{ref['run_hash']}/{suffix}"

    def forge(self, ref, mutate):
        """Change metadata with a self-consistent ID, to test validation beyond hashes."""
        receipt = json.loads(self.s3.objects[(ref["bucket"], ref["publication_key"])])
        mutate(receipt["manifest"])
        artifact_id = digest(receipt["manifest"])
        forged = dict(ref, artifact_id=artifact_id)
        receipt["ref"] = forged
        receipt["record"]["artifact"] = artifact_id
        receipt["files"] = receipt["manifest"]["files"]
        self.s3.objects[(forged["bucket"], forged["publication_key"])] = canonical(receipt)
        self.s3.objects[self.key(forged, f"objects/{artifact_id}/manifest.json")] = canonical(receipt["manifest"])
        records = "batches" if ref["kind"] == "batch" else "checkpoints"
        self.s3.objects[self.key(forged, f"{records}/{ref['version']:08d}.json")] = canonical(receipt["record"])
        return forged

    def test_full_roundtrip_retains_native_id_manifest_and_optimizer(self):
        original = self.commit(self.learner, "checkpoint", 0)
        ref = self.publish()
        imported = self.fetch(ref)
        self.assertEqual(imported["id"], original["id"])
        self.assertEqual(imported["manifest"], original["manifest"])
        self.assertEqual((imported["directory"] / "actor/optimizer/state.bin").read_bytes(), b"optimizer")
        self.assertEqual(self.replica.latest_checkpoint()["id"], original["id"])
        self.assertTrue(all(body.closed for body in self.s3.bodies))
        self.assertEqual(self.s3.calls[-1][0], "get")

    def test_policy_isolation_and_two_update_native_lineage(self):
        checkpoint = self.commit(self.learner, "checkpoint", 0)
        original_id = checkpoint["id"]
        for version in range(2):
            policy_ref = self.publish(version=version, profile="policy")
            policy = self.fetch(policy_ref, self.rollout)
            self.assertEqual(policy["id"], checkpoint["id"])
            self.assertTrue(policy["policy_only"])
            self.assertEqual({p.relative_to(policy["directory"]).as_posix()
                              for p in policy["directory"].rglob("*") if p.is_file()}, {WEIGHTS})
            native = Store(self.rollout.root, self.spec)
            self.assertIsNone(native.load("checkpoint", version))
            self.assertIsNone(native.latest_checkpoint())
            batch = self.commit(self.rollout, "batch", version)
            batch_ref = self.publish(self.rollout, "batch", version)
            imported = self.fetch(batch_ref, self.learner)
            self.assertEqual(imported["id"], batch["id"])
            self.assertEqual(imported["manifest"]["parent"], checkpoint["id"])
            checkpoint = self.commit(self.learner, "checkpoint", version + 1,
                                     weights=f"updated-{version}".encode())
            self.assertEqual(checkpoint["manifest"]["batch"], batch["id"])
        self.assertEqual(self.learner.latest_checkpoint()["manifest"]["version"], 2)
        self.assertEqual(self.learner.load("checkpoint", 0)["id"], original_id)
        self.assertFalse(list((self.rollout.root / "checkpoints").iterdir()))

    def test_policy_cannot_restore_or_commit_checkpoint_or_publish_full(self):
        self.commit(self.learner, "checkpoint", 0)
        ref = self.publish(profile="policy")
        with self.assertRaisesRegex(StoreError, "RolloutStore"):
            self.fetch(ref)
        self.fetch(ref, self.rollout)
        with self.assertRaisesRegex(StoreError, "collection-only"):
            self.rollout.latest_checkpoint()
        with self.assertRaisesRegex(StoreError, "collection-only"):
            self.commit(self.rollout, "checkpoint", 0)
        with self.assertRaisesRegex(StoreError, "full checkpoint"):
            self.publish(self.rollout)
        with self.assertRaisesRegex(StoreError, "ordinary learner"):
            self.fetch(self.publish(), self.rollout)

    def test_cache_verifies_even_when_caller_disables_verification(self):
        self.commit(self.learner, "checkpoint", 0)
        cached = self.fetch(self.publish(profile="policy"), self.rollout)
        (cached["directory"] / WEIGHTS).write_bytes(b"WRONG!!")
        with self.assertRaisesRegex(StoreError, "checksum"):
            self.rollout.load("checkpoint", 0, verify=False)
        with self.assertRaises(StoreError):
            self.commit(self.rollout, "batch", 0)

    def test_missing_receipt_and_interrupted_final_publication(self):
        self.commit(self.learner, "checkpoint", 0)
        def fail_receipt(op, kwargs):
            if op == "put" and "/publications/" in kwargs["Key"]:
                raise RuntimeError("interrupted publication")
        self.s3.hook = fail_receipt
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            self.publish()
        self.s3.hook = None
        ref = self.transport._ref(self.learner, "checkpoint", 0, "full",
                                  self.learner.load("checkpoint", 0)["id"])
        with self.assertRaisesRegex(StoreError, "receipt is unavailable"):
            self.fetch(ref)
        self.assertIsNone(self.replica.load("checkpoint", 0))
        self.fetch(self.publish())

    def test_multipart_upload_is_bounded_and_receipt_is_last(self):
        self.commit(self.learner, "checkpoint", 0, weights=b"w" * (2 * CHUNK_BYTES + 1))
        ref = self.publish(profile="policy")
        self.assertEqual([op for op, _ in self.s3.calls].count("part"), 3)
        self.assertEqual(self.s3.calls[-1][1]["Key"], ref["publication_key"])
        self.assertFalse(self.s3.uploads)
        self.fetch(ref, self.rollout)
        self.assertLessEqual(max(self.s3.read_sizes), CHUNK_BYTES)

    def test_interrupted_multipart_aborts_only_owned_upload(self):
        self.commit(self.learner, "checkpoint", 0, weights=b"w" * (CHUNK_BYTES + 1))
        self.s3.uploads["foreign"] = {1: b"other"}
        def fail_part(op, kwargs):
            if op == "part" and kwargs["PartNumber"] == 2:
                raise RuntimeError("interrupted part")
        self.s3.hook = fail_part
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            self.publish(profile="policy")
        self.assertEqual(self.s3.uploads, {"foreign": {1: b"other"}})
        self.assertFalse(any("/publications/" in k[1] for k in self.s3.objects))
        self.s3.hook = None
        self.fetch(self.publish(profile="policy"), self.rollout)

    def test_deadline_during_multipart_aborts_and_never_publishes(self):
        self.commit(self.learner, "checkpoint", 0, weights=b"w" * (CHUNK_BYTES + 1))
        def expire(op, kwargs):
            if op == "part":
                self.now = 201
        self.s3.hook = expire
        with self.assertRaises(DeadlineExceeded):
            self.publish(profile="policy")
        self.assertFalse(self.s3.uploads)
        self.assertFalse(any("/publications/" in k[1] for k in self.s3.objects))
        self.assertEqual([op for op, _ in self.s3.calls].count("part"), 1)

    def test_expiry_after_multipart_creation_still_aborts_owned_id(self):
        self.commit(self.learner, "checkpoint", 0, weights=b"w" * (CHUNK_BYTES + 1))
        def expire(op, kwargs):
            if op == "create":
                self.now = 201
        self.s3.hook = expire
        with self.assertRaises(DeadlineExceeded):
            self.publish(profile="policy")
        self.assertFalse(self.s3.uploads)
        self.assertFalse(any(op == "part" for op, _ in self.s3.calls))

    def test_lost_complete_response_retries_without_replacing_object(self):
        self.commit(self.learner, "checkpoint", 0, weights=b"w" * (CHUNK_BYTES + 1))
        def lose_response(op, kwargs):
            if op == "complete":
                parts = self.s3.uploads.pop(kwargs["UploadId"])
                self.s3.objects[(kwargs["Bucket"], kwargs["Key"])] = b"".join(
                    parts[n] for n in sorted(parts))
                raise RuntimeError("lost complete response")
        self.s3.hook = lose_response
        with self.assertRaisesRegex(RuntimeError, "lost complete"):
            self.publish(profile="policy")
        self.assertFalse(self.s3.uploads)
        self.assertFalse(any("/publications/" in key for _, key in self.s3.objects))
        self.s3.hook = None
        self.fetch(self.publish(profile="policy"), self.rollout)
        self.assertEqual([op for op, _ in self.s3.calls].count("create"), 1)

    def test_atomic_visibility_until_all_downloads_finish(self):
        self.commit(self.learner, "checkpoint", 0)
        ref = self.publish()
        observed = []
        def inspect(op, kwargs):
            if op == "get" and "/data/" in kwargs["Key"]:
                observed.append(self.replica.load("checkpoint", 0))
        self.s3.hook = inspect
        self.fetch(ref)
        self.assertTrue(observed)
        self.assertTrue(all(item is None for item in observed))
        self.assertIsNotNone(self.replica.load("checkpoint", 0))

    def test_expired_deadline_never_starts_io(self):
        self.now = 201
        with self.assertRaises(DeadlineExceeded):
            self.publish()
        self.assertFalse(self.s3.calls)
        for invalid in (None, float("nan"), float("inf"), True):
            with self.subTest(deadline=invalid), self.assertRaises(StoreError):
                self.transport.publish(self.learner, "checkpoint", 0,
                                       profile="full", deadline_epoch=invalid)

    def test_equal_retries_and_conflicting_local_record(self):
        initial = self.commit(self.learner, "checkpoint", 0)
        ref = self.publish()
        self.assertEqual(self.publish(), ref)
        self.assertEqual(self.fetch(ref)["id"], initial["id"])
        self.assertEqual(self.fetch(ref)["id"], initial["id"])
        different = Store(self.root / "different", self.spec)
        self.commit(different, "checkpoint", 0, weights=b"different")
        with self.assertRaises(Conflict):
            self.fetch(ref, different)
        with self.assertRaises(Conflict):
            self.publish(different)

    def test_policy_and_full_share_native_objects_and_record(self):
        self.commit(self.learner, "checkpoint", 0)
        policy = self.publish(profile="policy")
        full = self.publish()
        self.assertEqual(full["artifact_id"], policy["artifact_id"])
        self.assertNotEqual(full["publication_key"], policy["publication_key"])
        self.fetch(full)
        self.fetch(policy, self.rollout)

    def use_socket_bodies(self):
        try:
            import botocore.response
        except ImportError:
            self.skipTest("botocore unavailable for real StreamingBody EOF regression")
        self.s3.body_factory = SocketClosingBody

    def test_metadata_read_survives_socket_closure_at_declared_eof(self):
        self.use_socket_bodies()
        for value in (b"", b'{"schema":1}', b"x" * (CHUNK_BYTES + 3)):
            with self.subTest(length=len(value)):
                self.s3.objects[("artifacts", "metadata")] = value
                self.assertEqual(self.transport._read("metadata", 200), value)
                body = self.s3.bodies[-1]
                self.assertIsNone(body.http.fp)  # HTTPResponse closed at Content-Length.
                self.assertEqual(body.timeouts, [15])
                self.assertTrue(body.closed)

    def test_full_then_policy_reuse_survives_real_streaming_body_eof(self):
        self.use_socket_bodies()
        self.commit(self.learner, "checkpoint", 0, weights=b"w" * (CHUNK_BYTES + 3))
        full = self.publish()
        policy = self.publish(profile="policy")
        self.assertEqual(full["artifact_id"], policy["artifact_id"])
        self.fetch(policy, self.rollout)
        self.fetch(full)
        self.assertEqual(self.publish(profile="policy"), policy)
        self.assertTrue(all(body.closed and body.timeouts == [15] for body in self.s3.bodies))

    def test_corrupt_remote_data_is_never_visible_and_retry_recovers(self):
        self.commit(self.learner, "checkpoint", 0)
        ref = self.publish()
        key = self.key(ref, f"objects/{ref['artifact_id']}/data/{WEIGHTS}")
        original = self.s3.objects[key]
        self.s3.objects[key] = b"WRONG!!"
        with self.assertRaisesRegex(StoreError, "checksum"):
            self.fetch(ref)
        self.assertIsNone(self.replica.load("checkpoint", 0))
        self.assertFalse(list((self.replica.root / "objects").iterdir()))
        with self.assertRaises(Conflict):
            self.publish()
        self.s3.objects[key] = original
        self.fetch(ref)

    def test_partial_download_has_no_native_commit(self):
        self.commit(self.learner, "checkpoint", 0)
        ref = self.publish()
        def interrupt(op, kwargs):
            if op == "get" and "/data/rng/" in kwargs["Key"]:
                raise RuntimeError("connection lost")
        self.s3.hook = interrupt
        with self.assertRaisesRegex(RuntimeError, "connection lost"):
            self.fetch(ref)
        self.assertIsNone(self.replica.load("checkpoint", 0))
        self.assertFalse(list((self.replica.root / "objects").iterdir()))

    def test_deadline_at_download_closes_body_and_removes_staging(self):
        self.commit(self.learner, "checkpoint", 0)
        ref = self.publish()
        def expire(op, kwargs):
            if op == "get" and "/data/" in kwargs["Key"]:
                self.now = 201
        self.s3.hook = expire
        with self.assertRaises(DeadlineExceeded):
            self.fetch(ref)
        self.assertTrue(all(body.closed for body in self.s3.bodies))
        self.assertIsNone(self.replica.load("checkpoint", 0))
        self.assertFalse(list((self.replica.root / "objects").iterdir()))

    def test_wrong_run_endpoint_and_reference_are_rejected_before_io(self):
        self.commit(self.learner, "checkpoint", 0)
        ref = self.publish()
        for key, value in (("run_hash", "0" * 64), ("bucket", "other"), ("region", "us-west-2"),
                           ("prefix", "../bad"), ("publication_key", "wrong"),
                           ("artifact_id", "../escape"), ("schema", True)):
            before = len(self.s3.calls)
            with self.subTest(key=key), self.assertRaises(StoreError):
                self.fetch(dict(ref, **{key: value}))
            self.assertEqual(len(self.s3.calls), before)

    def test_foreign_parent_is_rejected_before_batch_visibility(self):
        self.commit(self.learner, "checkpoint", 0)
        self.commit(self.learner, "batch", 0)
        ref = self.publish(kind="batch")
        self.commit(self.replica, "checkpoint", 0, weights=b"foreign")
        with self.assertRaisesRegex(StoreError, "local parent"):
            self.fetch(ref)
        self.assertIsNone(self.replica.load("batch", 0))

    def test_full_checkpoint_update_requires_matching_local_batch(self):
        self.commit(self.learner, "checkpoint", 0)
        self.fetch(self.publish())
        self.commit(self.learner, "batch", 0)
        self.commit(self.learner, "checkpoint", 1)
        ref = self.publish(version=1)
        with self.assertRaisesRegex(StoreError, "local parent batch"):
            self.fetch(ref)
        self.fetch(self.publish(kind="batch"))
        self.fetch(ref)
        self.assertEqual(self.replica.latest_checkpoint()["manifest"]["version"], 1)

    def test_forged_unsafe_duplicate_and_overlapping_paths(self):
        self.commit(self.learner, "checkpoint", 0)
        ref = self.publish()
        original = copy.deepcopy(self.s3.objects)
        mutations = [
            lambda m: m["files"][0].update(path="../escape"),
            lambda m: m["files"][0].update(path="/absolute"),
            lambda m: m["files"][0].update(path="a\\b"),
            lambda m: m["files"].append(dict(m["files"][0])),
            lambda m: m["files"].append(dict(m["files"][0], path="actor")),
            lambda m: m["files"][0].update(bytes=-1),
            lambda m: m["files"][0].update(bytes=1024**4),
        ]
        for mutation in mutations:
            self.s3.objects = copy.deepcopy(original)
            forged = self.forge(ref, mutation)
            with self.subTest(mutation=mutation), self.assertRaises(StoreError):
                self.fetch(forged)
            self.assertIsNone(self.replica.load("checkpoint", 0))
            self.assertFalse(list((self.replica.root / "objects").iterdir()))

    def test_manifest_receipt_and_record_corruption(self):
        self.commit(self.learner, "checkpoint", 0)
        ref = self.publish()
        keys = [(ref["bucket"], ref["publication_key"]),
                self.key(ref, f"objects/{ref['artifact_id']}/manifest.json"),
                self.key(ref, "checkpoints/00000000.json")]
        for key in keys:
            original = self.s3.objects[key]
            self.s3.objects[key] = b"{}"
            with self.subTest(key=key), self.assertRaises(StoreError):
                self.fetch(ref)
            self.assertIsNone(self.replica.load("checkpoint", 0))
            self.s3.objects[key] = original

    def test_receipt_cannot_misrepresent_transferred_inventory(self):
        self.commit(self.learner, "checkpoint", 0)
        ref = self.publish()
        key = (ref["bucket"], ref["publication_key"])
        original = self.s3.objects[key]
        for mutate in (
            lambda value: value["files"].pop(),
            lambda value: value["record"].update(schema=True),
            lambda value: value["ref"].update(version=False),
        ):
            receipt = json.loads(original)
            mutate(receipt)
            self.s3.objects[key] = canonical(receipt)
            with self.assertRaises(StoreError):
                self.fetch(ref)
        self.assertIsNone(self.replica.load("checkpoint", 0))

    def test_symlink_in_source_and_destination_is_rejected(self):
        artifact = self.commit(self.learner, "checkpoint", 0)
        ref = self.publish()
        path = artifact["directory"] / WEIGHTS
        path.unlink()
        outside = self.root / "outside"
        outside.write_bytes(b"weights")
        path.symlink_to(outside)
        with self.assertRaisesRegex(StoreError, "symlink"):
            self.publish()
        objects = self.replica.root / "objects"
        objects.rmdir()
        target = self.root / "target"
        target.mkdir()
        objects.symlink_to(target, target_is_directory=True)
        with self.assertRaisesRegex(StoreError, "symlink"):
            self.fetch(ref)
        self.assertFalse(list(target.iterdir()))

    def test_extra_native_file_is_not_hidden_by_policy_profile(self):
        artifact = self.commit(self.learner, "checkpoint", 0)
        (artifact["directory"] / "unexpected").write_bytes(b"extra")
        with self.assertRaisesRegex(StoreError, "Unexpected"):
            self.publish(profile="policy")
        self.assertFalse(self.s3.objects)

    def test_equal_orphan_object_recovers_but_conflicting_orphan_does_not(self):
        self.commit(self.learner, "checkpoint", 0)
        ref = self.publish()
        imported = self.fetch(ref)
        record = self.replica._record_path("checkpoint", 0)
        record.unlink()
        self.assertEqual(self.fetch(ref)["id"], imported["id"])
        record.unlink()
        (imported["directory"] / WEIGHTS).write_bytes(b"corrupt")
        with self.assertRaises(StoreError):
            self.fetch(ref)
        self.assertFalse(record.exists())

    def test_regional_factory_uses_explicit_roles_and_same_native_hash(self):
        spec = dict(self.spec, run_directory=str(self.root / "factory"))
        self.assertIs(type(regional_store(spec, role="learner")), Store)
        self.assertIs(type(regional_store(spec, role="rollout")), RolloutStore)
        self.assertEqual(regional_store(spec, role="rollout").run_hash, digest(spec))
        with self.assertRaises(StoreError):
            regional_store(spec, role=None)


class SDKContracts(unittest.TestCase):
    def test_real_sdk_serializes_conditional_multipart_without_network(self):
        try:
            import boto3
            from botocore.config import Config
            from botocore.stub import Stubber
        except ImportError:
            self.skipTest("boto3/botocore unavailable for SDK parameter validation")
        client = boto3.client("s3", region_name="us-east-1", aws_access_key_id="offline",
                              aws_secret_access_key="offline",
                              config=Config(connect_timeout=5, read_timeout=15,
                                            retries={"total_max_attempts": 3, "mode": "standard"}))
        transport = ArtifactTransport(s3=client, bucket="artifacts", prefix="ppo",
                                      region="us-east-1", clock=lambda: 100)
        checksum = base64.b64encode(hashlib.sha256(b"bytes").digest()).decode()
        calls = [
            ("create_multipart_upload", {"UploadId": "owned"},
             {"Key": "key", "ChecksumAlgorithm": "SHA256"}),
            ("upload_part", {"ETag": "etag"},
             {"Key": "key", "UploadId": "owned", "PartNumber": 1,
              "Body": b"bytes", "ChecksumSHA256": checksum}),
            ("complete_multipart_upload", {"ETag": "etag"},
             {"Key": "key", "UploadId": "owned", "IfNoneMatch": "*",
              "MultipartUpload": {"Parts": [{"ETag": "etag", "PartNumber": 1,
                                             "ChecksumSHA256": checksum}]}}),
            ("put_object", {"ETag": "etag"},
             {"Key": "receipt", "Body": b"bytes", "IfNoneMatch": "*",
              "ChecksumSHA256": checksum}),
        ]
        with Stubber(client) as stubber:
            for operation, response, kwargs in calls:
                stubber.add_response(operation, response, {"Bucket": "artifacts", **kwargs})
            for operation, _, kwargs in calls:
                transport._call(operation, 200, **kwargs)
            stubber.assert_no_pending_responses()


if __name__ == "__main__":
    unittest.main()
