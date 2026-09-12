#!/usr/bin/env python3
"""Build the versioned CRD companion chart from an immutable upstream commit."""
import argparse
import gzip
import hashlib
import io
import json
import re
import tarfile
import urllib.request
from pathlib import Path


def fetch(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "kuberay-crd-vendor"}), timeout=60) as response:
        return response.read()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"\d+\.\d+\.\d+", args.version):
        parser.error("version must be an explicit semantic version")
    ref = json.loads(fetch(f"https://api.github.com/repos/ray-project/kuberay/git/ref/tags/v{args.version}"))["object"]
    if ref["type"] == "tag":
        ref = json.loads(fetch(ref["url"]))["object"]
    if ref["type"] != "commit":
        raise ValueError("Upstream tag did not resolve to a commit")
    commit = ref["sha"]
    base = f"https://raw.githubusercontent.com/ray-project/kuberay/{commit}/"
    contents = {
        "Chart.yaml": f"apiVersion: v2\nname: kuberay-crds\nversion: {args.version}\ntype: application\ndescription: Version-matched upstream KubeRay CRDs\n".encode(),
        "LICENSE": fetch(base + "LICENSE"),
    }
    sources = []
    for name in ("ray.io_rayclusters.yaml", "ray.io_rayjobs.yaml", "ray.io_rayservices.yaml"):
        url = base + "helm-chart/kuberay-operator/crds/" + name
        data = fetch(url)
        contents["definitions/" + name] = data
        contents["templates/" + name] = ('{{ .Files.Get "definitions/' + name + '" }}\n').encode()
        sources.append({"file": name, "url": url, "sha256": hashlib.sha256(data).hexdigest()})
    tar_buffer = io.BytesIO()
    with tarfile.open(fileobj=tar_buffer, mode="w") as archive:
        for name, data in sorted(contents.items()):
            member = tarfile.TarInfo("kuberay-crds/" + name)
            member.size = len(data)
            member.mode = 0o644
            archive.addfile(member, io.BytesIO(data))
    compressed = gzip.compress(tar_buffer.getvalue(), mtime=0)
    destination = Path(__file__).resolve().parent / "assets" / f"kuberay-crds-{args.version}.tgz"
    destination.parent.mkdir(exist_ok=True)
    destination.write_bytes(compressed)
    destination.with_suffix(".json").write_text(json.dumps({
        "version": args.version, "upstream_commit": commit, "license": "Apache-2.0",
        "archive_sha256": hashlib.sha256(compressed).hexdigest(), "sources": sources,
    }, indent=2) + "\n")
    print(destination.name, len(compressed), "bytes;", commit)


if __name__ == "__main__":
    main()
