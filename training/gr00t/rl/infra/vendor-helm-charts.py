#!/usr/bin/env python3
"""Convert a pinned upstream Helm archive to CDK's root-layout ZIP format.

Download the archive separately, then pass its local path with --archive.
This command verifies its published checksum and performs no network requests.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import tarfile
import zipfile

CHARTS = {
    "kuberay-operator": {
        "version": "1.2.2",
        "source_url": (
            "https://github.com/ray-project/kuberay-helm/releases/download/"
            "kuberay-operator-1.2.2/kuberay-operator-1.2.2.tgz"
        ),
        "source_sha256": "c416e188261e4b948f327ffd20896f0d464f630993193af4993ba70a27d94d7c",
    },
    "nvidia-device-plugin": {
        "version": "0.20.0",
        "source_url": (
            "https://nvidia.github.io/k8s-device-plugin/stable/"
            "nvidia-device-plugin-0.20.0.tgz"
        ),
        "source_sha256": "9e5642bcdd3805c6e931f9d3ca542677d1f714d68c14c1364892011e67d9a606",
    },
}


def build_chart(name, source, destination):
    pin = CHARTS[name]
    raw = Path(source).read_bytes()
    if hashlib.sha256(raw).hexdigest() != pin["source_sha256"]:
        raise ValueError(f"{name} archive does not match the published checksum")
    contents = {}
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as archive:
        for member in archive:
            path = PurePosixPath(member.name)
            if path.is_absolute() or ".." in path.parts or path.parts[0] != name:
                raise ValueError(f"Unexpected chart path: {member.name}")
            if member.isdir():
                continue
            relative = str(PurePosixPath(*path.parts[1:]))
            if not member.isfile() or relative == "." or relative in contents:
                raise ValueError(f"Unexpected chart member: {member.name}")
            contents[relative] = archive.extractfile(member).read()
    if "Chart.yaml" not in contents:
        raise ValueError("Chart.yaml is missing")
    # These exact, checksum-pinned upstream charts use plain top-level fields.
    metadata = {}
    for line in contents["Chart.yaml"].decode("utf-8").splitlines():
        if line.startswith(("name:", "version:")):
            key, value = line.split(":", 1)
            if key in metadata:
                raise ValueError(f"Duplicate Chart.yaml field: {key}")
            metadata[key] = value.strip().strip("'\"")
    if metadata != {"name": name, "version": pin["version"]}:
        raise ValueError("Chart.yaml does not match the pinned chart identity")
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for path, data in sorted(contents.items()):
            member = zipfile.ZipInfo(path, date_time=(1980, 1, 1, 0, 0, 0))
            member.create_system = 3
            member.external_attr = 0o100644 << 16
            archive.writestr(
                member, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9,
            )
    packaged = buffer.getvalue()
    output = Path(destination)
    output.mkdir(parents=True, exist_ok=True)
    target = output / f"{name}-{pin['version']}.zip"
    target.write_bytes(packaged)
    provenance = {
        "name": name, **pin,
        "archive_sha256": hashlib.sha256(packaged).hexdigest(),
        "format": "zip; upstream chart directory removed; file contents unchanged",
        "members": {
            path: hashlib.sha256(data).hexdigest()
            for path, data in sorted(contents.items())
        },
    }
    target.with_suffix(".json").write_text(json.dumps(provenance, indent=2) + "\n")
    return target, provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chart", choices=sorted(CHARTS))
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "assets")
    args = parser.parse_args()
    target, provenance = build_chart(args.chart, args.archive, args.output)
    print(target.name, provenance["archive_sha256"])


if __name__ == "__main__":
    main()
