"""Collection-only policy caches, separate from native training checkpoints."""
import hashlib
import json
from pathlib import Path
import stat

from .store import DIGEST, SCHEMA, Store, StoreError, digest, regular_path, relative_path


WEIGHTS = "actor/model_state_dict/full_weights.pt"
CHUNK_BYTES = 8 * 1024 * 1024
JSON_BYTES = 16 * 1024 * 1024


def safe_path(root, name):
    """Check the root's ancestors as well as all artifact path components."""
    root = Path(root).absolute()
    for path in (root, *root.parents):
        if path.is_symlink():
            raise StoreError("Artifact path contains a symlink")
    return regular_path(root, name)


def read_json(path):
    if not stat.S_ISREG(path.stat().st_mode) or path.stat().st_size > JSON_BYTES:
        raise StoreError("Invalid or oversized artifact JSON")
    try:
        return json.loads(path.read_bytes())
    except (ValueError, UnicodeError) as exc:
        raise StoreError("Invalid artifact JSON") from exc


def validate_manifest(manifest, *, run_hash, kind, version, artifact_id, max_bytes):
    if (not isinstance(manifest, dict) or digest(manifest) != artifact_id
            or type(manifest.get("schema")) is not int or manifest["schema"] != SCHEMA
            or manifest.get("run_hash") != run_hash or manifest.get("kind") != kind
            or type(manifest.get("version")) is not int or manifest["version"] != version
            or not isinstance(manifest.get("metadata"), dict)):
        raise StoreError("Manifest checksum or identity mismatch")
    if set(manifest) != {"schema", "run_hash", "kind", "version", "parent", "batch",
                         "files", "metadata"}:
        raise StoreError("Invalid manifest fields")
    parent, batch = manifest["parent"], manifest["batch"]
    is_digest = lambda value: isinstance(value, str) and DIGEST.fullmatch(value)
    if kind == "batch":
        valid = is_digest(parent) and batch is None
    elif version == 0:
        valid = parent is None and batch is None
    else:
        valid = is_digest(parent) and is_digest(batch)
    if not valid:
        raise StoreError("Invalid artifact lineage")
    files = manifest["files"]
    if not isinstance(files, list) or not files:
        raise StoreError("Empty or invalid artifact inventory")
    names, total = set(), 0
    for entry in files:
        if not isinstance(entry, dict) or set(entry) != {"path", "bytes", "sha256"}:
            raise StoreError("Invalid inventory entry")
        name = entry["path"]
        if not isinstance(name, str):
            raise StoreError("Invalid artifact path")
        relative_path(name)
        if name in names:
            raise StoreError("Duplicate manifest path")
        names.add(name)
        if (type(entry["bytes"]) is not int or entry["bytes"] < 0
                or not is_digest(entry["sha256"])):
            raise StoreError("Invalid inventory size or checksum")
        total += entry["bytes"]
    if total > max_bytes:
        raise StoreError("Artifact exceeds the configured byte limit")
    for name in names:
        if any(parent.as_posix() in names for parent in Path(name).parents):
            raise StoreError("Overlapping artifact paths")
    return files


def profile_files(manifest, profile):
    if profile == "full":
        return manifest["files"]
    if profile != "policy" or manifest["kind"] != "checkpoint":
        raise StoreError("Policy profile requires a checkpoint")
    files = [entry for entry in manifest["files"] if entry["path"] == WEIGHTS]
    if len(files) != 1:
        raise StoreError("Checkpoint has no collection policy weights")
    return files


def verify_files(directory, files, check=lambda: None):
    """Verify an exact inventory with bounded reads and optional deadline checks."""
    expected = set()
    for entry in files:
        check()
        path = safe_path(directory, entry["path"])
        if not path.exists() or not stat.S_ISREG(path.stat().st_mode):
            raise StoreError(f"Missing or nonregular artifact file: {entry['path']}")
        if path.stat().st_size != entry["bytes"]:
            raise StoreError(f"Artifact size mismatch: {entry['path']}")
        checksum = hashlib.sha256()
        with path.open("rb") as stream:
            while True:
                check()
                chunk = stream.read(CHUNK_BYTES)
                if not chunk:
                    break
                checksum.update(chunk)
        if checksum.hexdigest() != entry["sha256"]:
            raise StoreError(f"Artifact checksum mismatch: {entry['path']}")
        expected.add(entry["path"])
    actual = set()
    for path in Path(directory).rglob("*"):
        check()
        name = path.relative_to(directory).as_posix()
        path = safe_path(directory, name)
        if path.is_dir():
            continue
        if not stat.S_ISREG(path.stat().st_mode):
            raise StoreError("Nonregular artifact file")
        actual.add(name)
    if actual != expected:
        raise StoreError("Unexpected artifact file")


def checked_load(store, kind, version, check=lambda: None):
    """Verify transfer dependencies without an uninterruptible full-file read."""
    check()
    if isinstance(store, RolloutStore) and kind == "checkpoint":
        return store._load_policy(version, check)
    item = store.load(kind, version, verify=False)
    if item is not None:
        validate_manifest(item["manifest"], run_hash=store.run_hash, kind=kind,
                          version=version, artifact_id=item["id"], max_bytes=store.max_bytes)
        verify_files(item["directory"], item["manifest"]["files"], check)
    check()
    return item


def check_lineage(store, manifest, check=lambda: None):
    kind, version = manifest["kind"], manifest["version"]
    if kind == "checkpoint" and version == 0:
        return
    parent_version = version if kind == "batch" else version - 1
    parent = checked_load(store, "checkpoint", parent_version, check)
    if parent is None or parent["id"] != manifest["parent"]:
        raise StoreError("Artifact does not match the local parent checkpoint")
    if kind == "checkpoint":
        batch = checked_load(store, "batch", version - 1, check)
        if (batch is None or batch["id"] != manifest["batch"]
                or batch["manifest"]["parent"] != parent["id"]):
            raise StoreError("Artifact does not consume the local parent batch")


class RolloutStore(Store):
    """Only collection may use this store; native learner records stay absent."""

    def __init__(self, root, run_spec):
        safe_path(root, "policy-cache")
        super().__init__(root, run_spec)
        for name in ("policy-cache/objects", "policy-cache/checkpoints"):
            safe_path(self.root, name).mkdir(parents=True, exist_ok=True)

    def policy_record_path(self, version):
        self._record_path("checkpoint", version)  # native version validation
        return safe_path(self.root, f"policy-cache/checkpoints/{version:08d}.json")

    def load(self, kind, version, *, verify=True):
        if kind != "checkpoint":
            return super().load(kind, version, verify=verify)
        return self._load_policy(version)

    def _load_policy(self, version, check=lambda: None):
        check()
        record_path = self.policy_record_path(version)
        if not record_path.exists():
            return None
        record = read_json(record_path)
        if (not isinstance(record, dict) or set(record) != {"schema", "artifact"}
                or type(record["schema"]) is not int or record["schema"] != SCHEMA
                or not isinstance(record["artifact"], str)
                or not DIGEST.fullmatch(record["artifact"])):
            raise StoreError("Invalid policy commit record")
        artifact_id = record["artifact"]
        obj = safe_path(self.root, f"policy-cache/objects/{artifact_id}")
        manifest = read_json(safe_path(obj, "manifest.json"))
        validate_manifest(manifest, run_hash=self.run_hash, kind="checkpoint", version=version,
                          artifact_id=artifact_id, max_bytes=self.max_bytes)
        directory = safe_path(obj, "data")
        # Even verify=False cannot make an unchecked policy available to collection.
        verify_files(directory, profile_files(manifest, "policy"), check)
        return {"id": artifact_id, "manifest": manifest, "directory": directory,
                "policy_only": True}

    def commit(self, kind, version, attempt, *, required, metadata=None):
        if kind != "batch":
            raise StoreError("RolloutStore is collection-only; checkpoint commits are forbidden")
        return super().commit(kind, version, attempt, required=required, metadata=metadata)

    def latest_checkpoint(self, *, verify=True):
        raise StoreError("RolloutStore is collection-only; learner restoration is forbidden")


def regional_store(spec, *, role):
    if role == "learner":
        return Store(spec["run_directory"], spec)
    if role == "rollout":
        return RolloutStore(spec["run_directory"], spec)
    raise StoreError("Expected an explicit learner or rollout role")
