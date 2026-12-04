"""Immutable S3 transfer of native artifacts and collection-only policy profiles.

The injected S3 client must have finite socket timeouts (at most 60 seconds)
and at most five total attempts. Prefer Config(connect_timeout=5,
read_timeout=15, retries={"total_max_attempts": 3, "mode": "standard"}).
Deadlines are checked between chunks, requests and SDK retries; an in-flight
request is bounded by those socket timeouts. Regional jobs supply the outer
process deadline. No background transfer can publish after this method exits.
"""
import base64
import hashlib
import json
import math
import os
import shutil
import time
from typing import TypedDict
import uuid

from .cross_region_store import (
    CHUNK_BYTES, JSON_BYTES, RolloutStore, check_lineage, checked_load, profile_files, read_json,
    safe_path, validate_manifest, verify_files,
)
from .store import (
    Conflict, DIGEST, SCHEMA, StoreError, canonical, publish_json, relative_path,
    sync_directory,
)


class ArtifactRef(TypedDict):
    schema: int
    run_hash: str
    kind: str
    version: int
    artifact_id: str
    profile: str
    bucket: str
    region: str
    prefix: str
    publication_key: str


class DeadlineExceeded(StoreError, TimeoutError):
    pass


def _code(exc):
    response = getattr(exc, "response", {})
    return str(response.get("Error", {}).get("Code", ""))


def _missing(exc):
    return _code(exc) in {"404", "NoSuchKey", "NotFound"}


def _conditional(exc):
    return _code(exc) in {"412", "PreconditionFailed", "409", "ConditionalRequestConflict"}


def _sha(data):
    return hashlib.sha256(data).hexdigest()


class ArtifactTransport:
    def __init__(self, *, s3, bucket, prefix, region, clock=None):
        if not isinstance(bucket, str) or not bucket or "/" in bucket:
            raise StoreError("Invalid artifact bucket")
        if not isinstance(region, str) or not region:
            raise StoreError("Missing artifact region")
        if not isinstance(prefix, str) or prefix.startswith("/"):
            raise StoreError("Invalid artifact prefix")
        prefix = prefix.rstrip("/")
        if prefix:
            relative_path(prefix)
        self.s3, self.bucket, self.prefix, self.region = s3, bucket, prefix, region
        self.clock = clock or time.time
        config = getattr(getattr(s3, "meta", None), "config", None)
        if config is not None:
            for timeout in (config.connect_timeout, config.read_timeout):
                if (not isinstance(timeout, (int, float)) or not math.isfinite(timeout)
                        or not 0 < timeout <= 60):
                    raise StoreError("S3 socket timeouts must be finite and at most 60 seconds")
            retries = config.retries or {}
            attempts = retries.get("total_max_attempts", retries.get("max_attempts", 4) + 1)
            if not 1 <= attempts <= 5:
                raise StoreError("S3 transfers allow at most five total SDK attempts")
            if retries.get("mode") == "adaptive":
                raise StoreError("Adaptive S3 retry waiting is not supported")

    def _check(self, deadline):
        if (not isinstance(deadline, (float, int)) or isinstance(deadline, bool)
                or not math.isfinite(deadline)):
            raise StoreError("A finite absolute transfer deadline is required")
        if self.clock() >= deadline:
            raise DeadlineExceeded("Artifact transfer deadline expired")

    def _call(self, operation, deadline, **kwargs):
        self._check(deadline)
        events = getattr(getattr(self.s3, "meta", None), "events", None)
        identifier = "artifact-deadline-" + uuid.uuid4().hex
        if events is not None:
            events.register_first("before-send.s3", lambda **_: self._check(deadline),
                                  unique_id=identifier)
        try:
            response = getattr(self.s3, operation)(Bucket=self.bucket, **kwargs)
            # The caller checks the deadline after taking ownership of response
            # bodies / upload IDs, so an expiry never loses cleanup information.
            return response
        finally:
            if events is not None:
                events.unregister("before-send.s3", unique_id=identifier)

    def _key(self, run_hash, suffix):
        return "/".join(part for part in (self.prefix, run_hash, suffix) if part)

    def _ref(self, store, kind, version, profile, artifact_id):
        store._record_path(kind, version)
        if profile not in ("full", "policy") or (profile == "policy" and kind != "checkpoint"):
            raise StoreError("Invalid artifact transfer profile")
        return ArtifactRef(
            schema=SCHEMA, run_hash=store.run_hash, kind=kind, version=version,
            artifact_id=artifact_id, profile=profile, bucket=self.bucket, region=self.region,
            prefix=self.prefix,
            publication_key=self._key(store.run_hash,
                                      f"publications/{kind}/{version:08d}/{profile}.json"),
        )

    def _validate_ref(self, store, ref):
        if (not isinstance(ref, dict) or not isinstance(ref.get("artifact_id"), str)
                or not DIGEST.fullmatch(ref["artifact_id"])):
            raise StoreError("Invalid artifact reference")
        expected = self._ref(store, ref.get("kind"), ref.get("version"),
                             ref.get("profile"), ref["artifact_id"])
        if type(ref.get("schema")) is not int or ref != expected:
            raise StoreError("Artifact reference does not match run or transport endpoint")

    def _read(self, key, deadline, *, limit=JSON_BYTES, missing_ok=False):
        try:
            response = self._call("get_object", deadline, Key=key)
        except Exception as exc:
            if missing_ok and _missing(exc):
                return None
            raise
        body = response["Body"]
        try:
            self._check(deadline)
            # HTTPResponse may release its socket as soon as Content-Length
            # bytes arrive, before the final read() returns EOF.
            if hasattr(body, "set_socket_timeout"):
                body.set_socket_timeout(min(15, deadline - self.clock()))
            if response.get("ContentLength", 0) > limit:
                raise StoreError("Oversized artifact metadata")
            chunks, total = [], 0
            while True:
                self._check(deadline)
                chunk = body.read(min(CHUNK_BYTES, limit - total + 1))
                if not chunk:
                    break
                chunks.append(chunk)
                total += len(chunk)
                if total > limit:
                    raise StoreError("Oversized artifact metadata")
            self._check(deadline)
            data = b"".join(chunks)
            if "ContentLength" in response and len(data) != response["ContentLength"]:
                raise StoreError("Incomplete artifact metadata")
            return data
        finally:
            body.close()

    def _ensure_bytes(self, key, data, deadline):
        created = True
        try:
            self._call("put_object", deadline, Key=key, Body=data, IfNoneMatch="*",
                       ChecksumSHA256=base64.b64encode(hashlib.sha256(data).digest()).decode())
        except Exception as exc:
            if not _conditional(exc):
                raise
            existing = self._read(key, deadline, limit=len(data), missing_ok=True)
            if existing != data:
                raise Conflict("Conflicting immutable S3 record") from exc
            created = False
        self._check(deadline)
        return created

    def _download(self, key, entry, stream, deadline, *, missing_ok=False):
        try:
            response = self._call("get_object", deadline, Key=key)
        except Exception as exc:
            if missing_ok and _missing(exc):
                return False
            raise
        body = response["Body"]
        try:
            self._check(deadline)
            # Set once while the response still owns its socket. The regional
            # alarm and per-chunk checks enforce the absolute transfer deadline.
            if hasattr(body, "set_socket_timeout"):
                body.set_socket_timeout(min(15, deadline - self.clock()))
            if response.get("ContentLength", entry["bytes"]) != entry["bytes"]:
                raise StoreError("Transferred artifact size mismatch")
            checksum, size = hashlib.sha256(), 0
            while True:
                self._check(deadline)
                chunk = body.read(min(CHUNK_BYTES, entry["bytes"] - size + 1))
                if not chunk:
                    break
                size += len(chunk)
                if size > entry["bytes"]:
                    raise StoreError("Transferred artifact exceeds declared size")
                checksum.update(chunk)
                if stream is not None:
                    stream.write(chunk)
            self._check(deadline)
            if size != entry["bytes"] or checksum.hexdigest() != entry["sha256"]:
                raise StoreError("Transferred artifact checksum or size mismatch")
            return True
        finally:
            body.close()

    def _upload(self, key, path, entry, deadline):
        # Existing content-addressed objects are reusable only after exact verification.
        try:
            if self._download(key, entry, None, deadline, missing_ok=True):
                return False
        except StoreError as exc:
            if isinstance(exc, DeadlineExceeded):
                raise
            raise Conflict("Conflicting immutable S3 artifact") from exc
        with path.open("rb") as stream:
            if entry["bytes"] <= CHUNK_BYTES:
                self._check(deadline)
                data = stream.read(CHUNK_BYTES + 1)
                if len(data) != entry["bytes"] or _sha(data) != entry["sha256"]:
                    raise StoreError("Source artifact changed during publication")
                return self._ensure_bytes(key, data, deadline)
            if entry["bytes"] > CHUNK_BYTES * 10000:
                raise StoreError("Artifact file exceeds the bounded multipart limit")
            upload_id = self._call("create_multipart_upload", deadline, Key=key,
                                   ChecksumAlgorithm="SHA256")["UploadId"]
            completed = False
            created = False
            try:
                parts, checksum, size = [], hashlib.sha256(), 0
                while True:
                    self._check(deadline)
                    data = stream.read(CHUNK_BYTES)
                    if not data:
                        break
                    size += len(data)
                    if size > entry["bytes"]:
                        raise StoreError("Source artifact changed during publication")
                    checksum.update(data)
                    part_checksum = base64.b64encode(hashlib.sha256(data).digest()).decode()
                    number = len(parts) + 1
                    response = self._call(
                        "upload_part", deadline, Key=key, UploadId=upload_id,
                        PartNumber=number, Body=data, ChecksumSHA256=part_checksum,
                    )
                    parts.append({"PartNumber": number, "ETag": response["ETag"],
                                  "ChecksumSHA256": part_checksum})
                if size != entry["bytes"] or checksum.hexdigest() != entry["sha256"]:
                    raise StoreError("Source artifact changed during publication")
                try:
                    self._call("complete_multipart_upload", deadline, Key=key,
                               UploadId=upload_id, MultipartUpload={"Parts": parts},
                               IfNoneMatch="*")
                    completed = True
                    self._check(deadline)
                    created = True
                except Exception as exc:
                    if not _conditional(exc):
                        raise
                    if not self._download(key, entry, None, deadline, missing_ok=True):
                        raise Conflict("Conflicting multipart completion; retry publication") from exc
            finally:
                if not completed:
                    # Cleanup is limited to the exact upload this invocation created.
                    # It may run after transfer expiry, with the client's finite timeouts.
                    try:
                        self.s3.abort_multipart_upload(Bucket=self.bucket, Key=key,
                                                       UploadId=upload_id)
                    except Exception as exc:
                        if _code(exc) != "NoSuchUpload":
                            raise StoreError(f"Failed to abort owned multipart upload {upload_id}") from exc
            return created

    def publish(self, store, kind, version, *, profile, deadline_epoch):
        return self._publish(store, kind, version, profile=profile,
                             deadline_epoch=deadline_epoch)[0]

    def _publish(self, store, kind, version, *, profile, deadline_epoch):
        """Return invocation-local evidence; never cache validation on the transport."""
        self._check(deadline_epoch)
        safe_path(store.root, "objects")
        artifact = checked_load(store, kind, version, lambda: self._check(deadline_epoch))
        if artifact is None:
            raise StoreError("Cannot publish an uncommitted artifact")
        if artifact.get("policy_only") and profile != "policy":
            raise StoreError("A policy cache cannot publish a full checkpoint")
        ref = self._ref(store, kind, version, profile, artifact["id"])
        manifest = artifact["manifest"]
        validate_manifest(manifest, run_hash=store.run_hash, kind=kind, version=version,
                          artifact_id=artifact["id"], max_bytes=store.max_bytes)
        check_lineage(store, manifest, lambda: self._check(deadline_epoch))
        files = profile_files(manifest, profile)
        # checked_load verifies the entire native object, including optimizer/RNG
        # files omitted from the policy transfer.
        record = {"schema": SCHEMA, "artifact": artifact["id"]}
        receipt = {"schema": SCHEMA, "ref": ref, "manifest": manifest,
                   "record": record, "files": files}
        receipt_bytes = canonical(receipt)
        if len(receipt_bytes) > JSON_BYTES:
            raise StoreError("Oversized artifact receipt")
        existing = self._read(ref["publication_key"], deadline_epoch, missing_ok=True)
        if existing is not None and existing != receipt_bytes:
            raise Conflict("This version/profile already has a different publication")
        fresh = existing is None
        base = f"objects/{artifact['id']}"
        for entry in files:
            path = safe_path(artifact["directory"], entry["path"])
            created = self._upload(self._key(store.run_hash, f"{base}/data/{entry['path']}"),
                                   path, entry, deadline_epoch)
            fresh = fresh and created
        created = self._ensure_bytes(self._key(store.run_hash, f"{base}/manifest.json"),
                                     canonical(manifest), deadline_epoch)
        fresh = fresh and created
        records = "batches" if kind == "batch" else "checkpoints"
        created = self._ensure_bytes(self._key(store.run_hash, f"{records}/{version:08d}.json"),
                                     canonical(record), deadline_epoch)
        fresh = fresh and created
        created = self._ensure_bytes(ref["publication_key"], receipt_bytes, deadline_epoch)
        return ref, receipt, fresh and created

    def publish_checkpoint(self, store, version, *, deadline_epoch):
        """Publish full state before policy, sharing only this fresh publication.

        The full pass verifies output, parent and batch and checks every uploaded
        byte. Policy references those same immutable remote bytes; it does not
        assert that local file bodies remain unchanged after publication.
        Existing/partial publications take the ordinary revalidation path.
        """
        _, full, fresh = self._publish(store, "checkpoint", version, profile="full",
                                       deadline_epoch=deadline_epoch)
        if not fresh:
            return self.publish(store, "checkpoint", version, profile="policy",
                                deadline_epoch=deadline_epoch)
        manifest = full["manifest"]
        ref = self._ref(store, "checkpoint", version, "policy", full["record"]["artifact"])
        receipt = {**full, "ref": ref, "files": profile_files(manifest, "policy")}
        data = canonical(receipt)
        if len(data) > JSON_BYTES:
            raise StoreError("Oversized artifact receipt")
        existing = self._read(ref["publication_key"], deadline_epoch, missing_ok=True)
        if existing is not None:
            # Even a matching pre-existing policy is not fresh transaction evidence.
            return self.publish(store, "checkpoint", version, profile="policy",
                                deadline_epoch=deadline_epoch)
        current = store.load("checkpoint", version, verify=False)
        if current is None or current["id"] != ref["artifact_id"] or current["manifest"] != manifest:
            raise Conflict("Local checkpoint identity changed during publication")
        if version:
            parent = store.load("checkpoint", version - 1, verify=False)
            batch = store.load("batch", version - 1, verify=False)
            if (parent is None or batch is None or parent["id"] != manifest["parent"]
                    or batch["id"] != manifest["batch"]
                    or batch["manifest"]["parent"] != parent["id"]):
                raise Conflict("Local checkpoint lineage changed during publication")
        self._check(deadline_epoch)
        if not self._ensure_bytes(ref["publication_key"], data, deadline_epoch):
            # A receipt may have appeared between GET and the conditional PUT.
            return self.publish(store, "checkpoint", version, profile="policy",
                                deadline_epoch=deadline_epoch)
        return ref

    def fetch(self, store, ref, *, deadline_epoch):
        self._check(deadline_epoch)
        safe_path(store.root, "objects")
        self._validate_ref(store, ref)
        policy = ref["profile"] == "policy"
        if policy and not isinstance(store, RolloutStore):
            raise StoreError("Policy profiles require a collection-only RolloutStore")
        if not policy and ref["kind"] == "checkpoint" and isinstance(store, RolloutStore):
            raise StoreError("Full checkpoints require an ordinary learner Store")
        data = self._read(ref["publication_key"], deadline_epoch, missing_ok=True)
        if data is None:
            raise StoreError("Artifact publication receipt is unavailable")
        try:
            receipt = json.loads(data)
        except (ValueError, UnicodeError) as exc:
            raise StoreError("Invalid artifact receipt") from exc
        if (not isinstance(receipt, dict)
                or set(receipt) != {"schema", "ref", "manifest", "record", "files"}
                or type(receipt["schema"]) is not int or receipt["schema"] != SCHEMA
                or canonical(receipt["ref"]) != canonical(ref)):
            raise StoreError("Publication receipt does not match reference")
        manifest = receipt["manifest"]
        validate_manifest(manifest, run_hash=store.run_hash, kind=ref["kind"],
                          version=ref["version"], artifact_id=ref["artifact_id"],
                          max_bytes=store.max_bytes)
        files = profile_files(manifest, ref["profile"])
        record = {"schema": SCHEMA, "artifact": ref["artifact_id"]}
        if (canonical(receipt["files"]) != canonical(files)
                or canonical(receipt["record"]) != canonical(record)):
            raise StoreError("Publication receipt inventory or record mismatch")
        base = f"objects/{ref['artifact_id']}"
        records = "batches" if ref["kind"] == "batch" else "checkpoints"
        for suffix, expected in (
            (f"{base}/manifest.json", manifest),
            (f"{records}/{ref['version']:08d}.json", record),
        ):
            if self._read(self._key(store.run_hash, suffix), deadline_epoch) != canonical(expected):
                raise StoreError("Published native manifest or commit record mismatch")
        check_lineage(store, manifest, lambda: self._check(deadline_epoch))
        existing = checked_load(store, ref["kind"], ref["version"],
                                lambda: self._check(deadline_epoch))
        if existing is not None:
            if existing["id"] != ref["artifact_id"]:
                raise Conflict("Local version already contains a different artifact")
            self._check(deadline_epoch)
            return existing
        namespace = "policy-cache/" if policy else ""
        objects = safe_path(store.root, namespace + "objects")
        stage = safe_path(objects, ".transfer-" + uuid.uuid4().hex)
        stage.mkdir()
        try:
            (stage / "data").mkdir()
            for entry in files:
                destination = safe_path(stage / "data", entry["path"])
                destination.parent.mkdir(parents=True, exist_ok=True)
                with destination.open("xb") as stream:
                    self._download(self._key(store.run_hash, f"{base}/data/{entry['path']}"),
                                   entry, stream, deadline_epoch)
                    stream.flush()
                    os.fsync(stream.fileno())
            publish_json(stage / "manifest.json", manifest)
            verify_files(stage / "data", files, lambda: self._check(deadline_epoch))
            for directory in sorted((p for p in stage.rglob("*") if p.is_dir()), reverse=True):
                sync_directory(directory)
            sync_directory(stage)
            self._check(deadline_epoch)
            obj = safe_path(objects, ref["artifact_id"])
            if obj.exists():
                if read_json(safe_path(obj, "manifest.json")) != manifest:
                    raise Conflict("Local artifact object collision")
                verify_files(safe_path(obj, "data"), files, lambda: self._check(deadline_epoch))
            else:
                try:
                    os.rename(stage, obj)
                except OSError:
                    # Another importer may have installed the same immutable object.
                    if not obj.exists() or read_json(safe_path(obj, "manifest.json")) != manifest:
                        raise Conflict("Local artifact object collision") from None
                    verify_files(safe_path(obj, "data"), files,
                                 lambda: self._check(deadline_epoch))
            sync_directory(objects)
            self._check(deadline_epoch)
            record_path = (store.policy_record_path(ref["version"]) if policy
                           else store._record_path(ref["kind"], ref["version"]))
            safe_path(store.root, record_path.relative_to(store.root).as_posix())
            publish_json(record_path, record)
        finally:
            if stage.exists():
                shutil.rmtree(stage)
        # Preserve ordinary Store verification for full imports.
        loaded = store.load(ref["kind"], ref["version"])
        self._check(deadline_epoch)
        return loaded
