"""Immutable artifacts and commit lineage on a shared POSIX filesystem.

The filesystem must survive compute release (for example, retained FSx).
S3 export is a separate requirement before deleting that filesystem.
"""
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import tempfile
import uuid


SCHEMA = 1
SAFE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}\Z")
DIGEST = re.compile(r"[0-9a-f]{64}\Z")


class StoreError(RuntimeError):
    pass


class Conflict(StoreError):
    pass


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def file_digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def relative_path(value):
    p = PurePosixPath(value)
    if not value or p.is_absolute() or any(x in ("", ".", "..") for x in value.split("/")):
        raise StoreError(f"Unsafe relative artifact path: {value!r}")
    if "\\" in value or "\x00" in value:
        raise StoreError("Invalid artifact path")
    return p


def regular_path(root, name):
    """Reject symlinks in every component, including intermediate directories."""
    parts = relative_path(name).parts
    path = Path(root)
    if path.is_symlink():
        raise StoreError("Artifact root must not be a symlink")
    for part in parts:
        path = path / part
        if path.is_symlink():
            raise StoreError(f"Artifact contains a symlink: {name}")
    return path


def sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def publish_json(path, value):
    """Create an immutable JSON file; equal repeat writes are idempotent."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = canonical(value)
    fd, tmp = tempfile.mkstemp(prefix=".publish-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(tmp, path)
        except FileExistsError:
            if path.is_symlink() or path.read_bytes() != data:
                raise Conflict(f"An incompatible record already exists: {path.name}") from None
        sync_directory(path.parent)
    finally:
        os.unlink(tmp)


class Store:
    def __init__(self, root, run_spec):
        self.root = Path(root)
        self.spec = dict(run_spec)
        if not SAFE_ID.fullmatch(self.spec.get("run_id", "")):
            raise StoreError("run_id must be a safe identifier")
        self.run_hash = digest(self.spec)
        self.max_bytes = self.spec.get("max_artifact_bytes", 1024**4)
        if type(self.max_bytes) is not int or self.max_bytes < 1:
            raise StoreError("max_artifact_bytes must be a positive integer")
        if self.root.is_symlink():
            raise StoreError("Run directory must not be a symlink")
        self.root.mkdir(parents=True, exist_ok=True)
        publish_json(self.root / "run.json", {"schema": SCHEMA, "spec": self.spec})
        for name in ("attempts", "objects", "batches", "checkpoints"):
            p = regular_path(self.root, name)
            p.mkdir(exist_ok=True)

    @contextmanager
    def lock(self):
        """One controller per run; process exit releases the advisory lock."""
        path = regular_path(self.root, "controller.lock")
        fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise Conflict("Another controller owns this run") from None
            yield
        finally:
            os.close(fd)

    def new_attempt(self):
        path = self.root / "attempts" / uuid.uuid4().hex
        path.mkdir()
        return path

    def _record_path(self, kind, version):
        if (kind not in ("batch", "checkpoint") or type(version) is not int
                or not 0 <= version < 100_000_000):
            raise StoreError("Invalid artifact kind or version")
        directory = "batches" if kind == "batch" else "checkpoints"
        return regular_path(self.root, f"{directory}/{version:08d}.json")

    def _inventory(self, directory):
        files, total = [], 0
        for path in sorted(Path(directory).rglob("*")):
            relative = path.relative_to(directory).as_posix()
            path = regular_path(directory, relative)
            if path.is_dir():
                continue
            if not path.is_file():
                raise StoreError(f"Not a regular file: {relative}")
            size = path.stat().st_size
            total += size
            if total > self.max_bytes:
                raise StoreError("Artifact exceeds the configured byte limit")
            with path.open("rb") as stream:
                os.fsync(stream.fileno())
            files.append({"path": relative, "bytes": size, "sha256": file_digest(path)})
        if not files:
            raise StoreError("Empty artifact")
        for path in sorted(Path(directory).rglob("*"), reverse=True):
            if path.is_dir():
                sync_directory(path)
        sync_directory(directory)
        return files

    def load(self, kind, version, *, verify=True):
        record_path = self._record_path(kind, version)
        if not record_path.exists():
            return None
        record = json.loads(record_path.read_text())
        artifact_id = record.get("artifact", "")
        if not DIGEST.fullmatch(artifact_id):
            raise StoreError("Invalid artifact digest")
        obj = regular_path(self.root, f"objects/{artifact_id}")
        manifest_path = regular_path(obj, "manifest.json")
        manifest = json.loads(manifest_path.read_text())
        if digest(manifest) != artifact_id:
            raise StoreError("Manifest checksum mismatch")
        if (manifest.get("schema") != SCHEMA or manifest.get("kind") != kind
                or manifest.get("version") != version or manifest.get("run_hash") != self.run_hash):
            raise StoreError("Artifact identity mismatch")
        if set(record) != {"schema", "artifact"} or record["schema"] != SCHEMA:
            raise StoreError("Invalid commit record")
        if verify:
            observed = []
            for entry in manifest["files"]:
                path = regular_path(obj / "data", entry["path"])
                if not path.is_file() or path.stat().st_size != entry["bytes"]:
                    raise StoreError(f"Missing or incomplete artifact file: {entry['path']}")
                if file_digest(path) != entry["sha256"]:
                    raise StoreError(f"Artifact checksum mismatch: {entry['path']}")
                observed.append(entry["path"])
            if len(observed) != len(set(observed)):
                raise StoreError("Duplicate manifest path")
            actual = {p.relative_to(obj / "data").as_posix()
                      for p in (obj / "data").rglob("*") if p.is_file() or p.is_symlink()}
            if actual != set(observed):
                raise StoreError("Unexpected artifact file")
        return {"id": artifact_id, "manifest": manifest, "directory": obj / "data"}

    def latest_checkpoint(self, *, verify=True):
        versions = sorted(int(p.stem) for p in (self.root / "checkpoints").glob("*.json")
                          if re.fullmatch(r"\d{8}", p.stem))
        if not versions:
            return None
        if versions != list(range(versions[-1] + 1)):
            raise StoreError("Checkpoint lineage has a gap")
        parent = None
        for version in versions:
            item = self.load("checkpoint", version, verify=False)
            if item["manifest"]["parent"] != parent:
                raise StoreError("Broken checkpoint lineage")
            if version:
                batch = self.load("batch", version - 1, verify=False)
                if (batch is None or item["manifest"]["batch"] != batch["id"]
                        or batch["manifest"]["parent"] != parent):
                    raise StoreError("Checkpoint does not consume the expected batch")
            parent = item["id"]
        return self.load("checkpoint", versions[-1], verify=verify)

    def commit(self, kind, version, attempt, *, required, metadata=None):
        """Commit complete output. Recomputing an uncommitted attempt is safe.

        A retry after a successful commit returns that committed artifact, rather
        than publishing another model update or replacing its data.
        """
        attempt = Path(attempt)
        if (attempt.parent.resolve() != (self.root / "attempts").resolve()
                or not re.fullmatch(r"[0-9a-f]{32}", attempt.name) or attempt.is_symlink()):
            raise StoreError("Attempt is not owned by this run")
        record_path = self._record_path(kind, version)
        parent = batch_id = None
        if kind == "batch":
            prior = self.load("checkpoint", version)
            if prior is None:
                raise StoreError("A batch requires its committed collection policy")
            parent = prior["id"]
        elif version:
            prior = self.load("checkpoint", version - 1)
            batch = self.load("batch", version - 1)
            if prior is None or batch is None or batch["manifest"]["parent"] != prior["id"]:
                raise StoreError("A learner update requires the matching parent and batch")
            parent, batch_id = prior["id"], batch["id"]
        existing = self.load(kind, version)
        if existing is not None:
            if (existing["manifest"]["parent"] != parent
                    or existing["manifest"]["batch"] != batch_id):
                raise Conflict("Committed artifact has different lineage")
            return existing
        for name in required:
            if not regular_path(attempt, name).is_file():
                raise StoreError(f"Required output is missing: {name}")
        manifest = {"schema": SCHEMA, "kind": kind, "version": version,
                    "run_hash": self.run_hash, "parent": parent, "batch": batch_id,
                    "files": self._inventory(attempt), "metadata": metadata or {}}
        artifact_id = digest(manifest)
        obj = regular_path(self.root, f"objects/{artifact_id}")
        tmp = self.root / "objects" / (".stage-" + uuid.uuid4().hex)
        tmp.mkdir()
        try:
            os.rename(attempt, tmp / "data")
            publish_json(tmp / "manifest.json", manifest)
            sync_directory(tmp)
            try:
                os.rename(tmp, obj)
            except OSError:
                if not obj.exists():
                    raise
                if (obj / "manifest.json").read_bytes() != canonical(manifest):
                    raise Conflict("Artifact object collision") from None
                shutil.rmtree(tmp)
            sync_directory(obj.parent)
            publish_json(record_path, {"schema": SCHEMA, "artifact": artifact_id})
        finally:
            if tmp.exists():
                shutil.rmtree(tmp)
        return self.load(kind, version)
