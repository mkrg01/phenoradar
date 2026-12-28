#!/usr/bin/env python3
"""Build and check a release archive or an unpublished commit preview."""

import argparse
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[1]
TARGET = Path(os.environ.get("CARGO_TARGET_DIR", "target"))
DIST = Path("dist")
LINUX = "linux-x86_64"
MAC = "macos-universal"


def output(*args):
    return subprocess.check_output(args, text=True).strip()


def require(ok, message):
    if not ok:
        raise SystemExit(message)


def notices(packages):
    yield "PhenoRadar dependency inventory, including build and target-specific crates.\n"
    for package in sorted(packages, key=lambda p: p["id"]):
        if not package["source"]:
            continue
        root = Path(package["manifest_path"]).parent
        yield f"\n{package['name']} {package['version']}    {package['license'] or ''}\n"
        if package["repository"]:
            yield package["repository"] + "\n"
        for path in sorted(root.rglob("*")):
            if (path.name.upper().startswith(("LICENSE", "LICENCE", "COPYING", "NOTICE", "COPYRIGHT"))
                    or str(path.relative_to(root)) == package["license_file"]):
                if path.is_file() and not path.is_symlink():
                    yield f"{path.relative_to(root)}\n{path.read_text(errors='replace')}\n"
    # Some workspace releases omit the repository's license files from crates.
    for filename in output("git", "ls-files", "tools/notices/*.txt").splitlines():
        path = Path(filename)
        yield f"\n{path.name}\n{path.read_text()}\n"


def build(system, label):
    env = dict(os.environ, PHENORADAR_BUILD_REVISION=label)
    if system == LINUX:
        env["RUSTFLAGS"] = "-C target-feature=+crt-static"
        folder = TARGET / "x86_64-unknown-linux-gnu/release"
        names = ["phenoradar", "phenoradar-avx2"]
    else:
        folder = TARGET / "universal/release"
        names = ["phenoradar"]
    subprocess.run([f"tools/build-{system}.sh"], env=env, check=True)
    binaries = [folder / name for name in names]
    for binary in binaries:
        if system == LINUX:
            require("NEEDED" not in output("readelf", "-d", binary),
                    f"Unexpected shared library dependency in {binary}")
        else:
            for line in output("otool", "-arch", "all", "-L", binary).splitlines():
                if line.startswith("\t"):
                    require(line.strip().startswith(("/usr/lib/", "/System/Library/")),
                            f"Non-system library in macOS binary {line}")
    return binaries


def archive(system, label, revision, packages, binaries):
    # Include only tracked examples and documentation. Never copy local caches or runs.
    name = f"phenoradar-{label}-{system}"
    DIST.mkdir(exist_ok=True)
    path = DIST / f"{name}.tar.gz"
    timestamp = int(output("git", "show", "-s", "--format=%ct", revision))
    files = output("git", "ls-tree", "-r", "--name-only", revision, "--",
                   "LICENSE", "README.md", "docs", "examples").splitlines()
    with path.open("wb") as raw, gzip.GzipFile(
        filename="", mode="wb", fileobj=raw, mtime=timestamp, compresslevel=6
    ) as gz, tarfile.open(mode="w:", fileobj=gz) as tar:
        def add(filename, data, executable=False):
            member = tarfile.TarInfo(f"{name}/{filename}")
            member.mode = 0o755 if executable else 0o644
            member.mtime = timestamp
            member.size = len(data)
            tar.addfile(member, io.BytesIO(data))

        for binary in binaries:
            add(binary.name, binary.read_bytes(), True)
        for filename in files:
            data = subprocess.check_output(["git", "show", f"{revision}:{filename}"])
            if filename.startswith("docs/") and filename.endswith(".md"):
                source = f"https://github.com/mkrg01/phenoradar/blob/{revision}/src/"
                data = data.replace(b"](../src/", f"]({source}".encode())
                data = data.replace(b"./target/release/phenoradar ", b"./phenoradar ")
            add(filename, data)
        add("REVISION", (revision + "\n").encode())
        add("THIRD_PARTY_NOTICES.txt", "".join(notices(packages)).encode())
    return path


def main():
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", help="release tag, e.g. v0.11.0 (default: commit preview)")
    args = parser.parse_args()
    revision = output("git", "rev-parse", "HEAD")
    require(not output("git", "status", "--porcelain", "--untracked-files=no"),
            "Build distributions from an unmodified checkout")
    system = {("Linux", "x86_64"): LINUX, ("Darwin", "arm64"): MAC,
              ("Darwin", "x86_64"): MAC}.get((platform.system(), platform.machine()))
    require(system, "Use Linux x86-64 or macOS to build a distribution")
    # Cargo checks the workspace version against Cargo.lock with --locked.
    targets = (["x86_64-unknown-linux-gnu"] if system == LINUX
               else ["aarch64-apple-darwin", "x86_64-apple-darwin"])
    filters = [arg for target in targets for arg in ("--filter-platform", target)]
    packages = json.loads(output("cargo", "metadata", "--format-version", "1",
                                 "--locked", *filters))["packages"]
    project, = [p for p in packages if p["name"] == "phenoradar" and not p["source"]]
    if args.tag is not None:
        version = json.loads(Path(".release-please-manifest.json").read_text())["."]
        require(re.fullmatch(r"v\d+\.\d+\.\d+", args.tag) and
                args.tag == "v" + project["version"] == "v" + version,
                "Release tag, Cargo package and Release Please manifest must agree")
    label = args.tag or revision[:12]
    binaries = build(system, label)
    path = archive(system, label, revision, packages, binaries)
    with tempfile.TemporaryDirectory(prefix="phenoradar test ") as tmp:
        subprocess.run(["tar", "-xzf", path, "-C", tmp], check=True)
        folder = Path(tmp) / path.name[:-len(".tar.gz")]
        require((folder / "REVISION").read_text().strip() == revision, "Wrong revision")
        subprocess.run(["sh", ROOT / "tools/test-package.sh", label], cwd=folder, check=True)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    Path(f"{path}.sha256").write_text(f"{digest}  {path.name}\n")
    print(f"Verified {path} ({digest})")


if __name__ == "__main__":
    main()
