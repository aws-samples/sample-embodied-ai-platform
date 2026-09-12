#!/usr/bin/env python3
"""Build the versioned CRD companion chart from an immutable upstream commit."""
import argparse
import hashlib
import io
import json
import re
import zipfile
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
    # CDK's chartAsset provider extracts a ZIP and passes its root to Helm.
    # Chart.yaml must be at that root, not inside an extra chart directory.
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, data in sorted(contents.items()):
            member = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            member.external_attr = 0o100644 << 16
            archive.writestr(member, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    compressed = buffer.getvalue()
    destination = Path(__file__).resolve().parent / "assets" / f"kuberay-crds-{args.version}.zip"
    destination.parent.mkdir(exist_ok=True)
    destination.write_bytes(compressed)
    destination.with_suffix(".json").write_text(json.dumps({
        "version": args.version, "upstream_commit": commit, "license": "Apache-2.0",
        "archive_sha256": hashlib.sha256(compressed).hexdigest(), "sources": sources,
    }, indent=2) + "\n")
    print(destination.name, len(compressed), "bytes;", commit)


if __name__ == "__main__":
    main()
