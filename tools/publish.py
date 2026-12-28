"""Attach both verified packages before publishing the Release Please draft."""

import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import urllib.request


def require(ok, message):
    if not ok:
        raise SystemExit(message)


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect(directory, tag):
    sums = directory / "SHA256SUMS"
    files = []
    lines = []
    for platform in ("linux-x86_64", "macos-universal"):
        path = directory / f"phenoradar-{tag}-{platform}.tar.gz"
        require(path.is_file() and path.stat().st_size, f"Missing {path}")
        line = f"{checksum(path)}  {path.name}\n"
        require(Path(f"{path}.sha256").read_text() == line, f"Checksum mismatch for {path}")
        files.append(path)
        lines.append(line)
    sums.write_text("".join(lines))
    return files + [sums]


def request(url, body=None, content_type="application/json", method="GET"):
    headers = {"Authorization": "Bearer " + os.environ["GH_TOKEN"],
               "Accept": "application/vnd.github+json", "Content-Type": content_type}
    req = urllib.request.Request(url, data=body, method=method, headers=headers)
    with urllib.request.urlopen(req, timeout=120) as response:
        return json.load(response)


def publish(repo, release_id, tag, revision, directory):
    require(re.fullmatch(r"v\d+\.\d+\.\d+", tag) and release_id.isdecimal(),
            "Expected a release tag and draft ID")
    require(re.fullmatch(r"[0-9a-f]{40}", revision), "Expected a commit SHA")
    files = collect(directory, tag)
    endpoint = f"repos/{repo}/releases/{release_id}"
    api = f"https://api.github.com/{endpoint}"

    def assets():
        release = request(api)
        require(release["draft"] and release["tag_name"] == tag and
                release["target_commitish"] == revision, "Unexpected release or commit")
        return {a["name"]: a.get("digest") for a in release["assets"]}

    # A retry can resume a partial upload. Never overwrite a different asset.
    existing = assets()
    expected = {p.name: "sha256:" + checksum(p) for p in files}
    require(existing.items() <= expected.items(), "Unexpected assets on draft")
    for path in files:
        if path.name not in existing:
            url = f"https://uploads.github.com/{endpoint}/assets?name={path.name}"
            asset = request(url, path.read_bytes(), "application/octet-stream", "POST")
            require(asset.get("digest") == expected[path.name], f"Upload mismatch for {path}")
    require(assets() == expected, "Missing or changed assets on draft")
    result = request(api, b'{"draft":false}', method="PATCH")
    require(not result["draft"], "The release is still a draft")
    print(result["html_url"])


if __name__ == "__main__":
    revision = os.environ["REVISION"]
    require(subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip() == revision,
            "Checkout does not match the release commit")
    publish(os.environ["GITHUB_REPOSITORY"], os.environ["RELEASE_ID"],
            os.environ["TAG"], revision, Path("dist"))
