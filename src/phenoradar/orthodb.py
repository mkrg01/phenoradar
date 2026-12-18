"""Fetch and cache orthogroup tables from exact OrthoDB releases."""

from __future__ import annotations

import gzip
import os
import re
import shutil
import zlib
from collections.abc import Callable
from http.client import HTTPException
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

from phenoradar.cache_identity import cache_lock

ORTHODB_RELEASE_PATTERN = r"v([1-9][0-9]*)\.(0|[1-9][0-9]*)"
_CHUNK_SIZE = 1024 * 1024


class OrthoDBDownloadError(ValueError):
    """The requested orthogroup table could not be cached."""


def _cached(path: Path) -> bool:
    try:
        return path.is_file() and path.stat().st_size > 0
    except FileNotFoundError:
        return False


def _download(
    url: str, destination: Path, validate_header: Callable[[list[bytes]], bool],
) -> None:
    temporary: Path | None = None
    try:
        with NamedTemporaryFile(
            dir=destination.parent, prefix=f".{destination.name}.", suffix=".part", delete=False,
        ) as handle:
            temporary = Path(handle.name)
            with urlopen(url, timeout=60) as response:
                shutil.copyfileobj(response, handle, _CHUNK_SIZE)
        with gzip.open(temporary, "rb") as archive:
            fields = archive.readline(_CHUNK_SIZE).rstrip(b"\r\n").split(b"\t")
            if not validate_header(fields):
                raise ValueError("expected an OrthoDB orthogroup table")
            # Reading to EOF also verifies the gzip checksum and catches incomplete downloads.
            while archive.read(_CHUNK_SIZE):
                pass
        temporary.replace(destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _orthodb_table_path(release: str, table: str) -> Path:
    match = re.fullmatch(ORTHODB_RELEASE_PATTERN, release)
    if match is None:
        raise OrthoDBDownloadError("Use an exact OrthoDB release such as v12.2.")
    major, minor = match.groups()
    filename = f"odb{major}v{minor}_{table}.tab.gz"
    cache_home = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return cache_home.expanduser().resolve() / "phenoradar" / "orthodb" / filename


def orthodb_annotations_path(release: str) -> Path:
    """Return the cache location for a pinned release's orthogroup names."""
    return _orthodb_table_path(release, "OGs")


def _fetch_table(
    release: str,
    destination: Path,
    description: str,
    validate_header: Callable[[list[bytes]], bool],
    progress: Callable[[str], None] | None,
) -> Path:
    archive = release.replace(".", "-")
    # v12.1 predates the odb_data_dump subdirectory on the release archive.
    directory = "download" if release == "v12.1" else "download/odb_data_dump"
    url = f"https://data.orthodb.org/{archive}/{directory}/{destination.name}"
    try:
        if _cached(destination):
            return destination
        destination.parent.mkdir(parents=True, exist_ok=True)
        with cache_lock(destination.with_suffix(".gz.lock")):
            if not _cached(destination):
                if progress is not None:
                    progress(f"Download OrthoDB {release} {description}.")
                _download(url, destination, validate_header)
    except (OSError, EOFError, HTTPException, ValueError, zlib.error) as exc:
        raise OrthoDBDownloadError(
            f"Could not cache OrthoDB {release} {description} from {url} "
            f"at {destination}: {exc}."
        ) from exc
    return destination


def fetch_orthodb_annotations(
    release: str, *, progress: Callable[[str], None] | None = None,
) -> Path:
    """Return the local gzip table, downloading once per release on a cache miss."""
    destination = orthodb_annotations_path(release)
    try:
        return _fetch_table(
            release, destination, "orthogroup annotations",
            lambda fields: len(fields) >= 3 and bool(fields[0]) and fields[1].isdigit(),
            progress,
        )
    except OrthoDBDownloadError as exc:
        raise OrthoDBDownloadError(
            f"{exc} Set dataset.orthogroup_annotation_path to a local table from the same release "
            "if the download is unavailable."
        ) from exc


def fetch_orthodb_og_xrefs(
    release: str, *, progress: Callable[[str], None] | None = None,
) -> Path:
    """Cache the release's exact OG-to-GO, COG and InterPro cross-references."""
    return _fetch_table(
        release, _orthodb_table_path(release, "OG_xrefs"), "orthogroup cross-references",
        lambda fields: len(fields) == 4 and b"at" in fields[0] and fields[3].isdigit(),
        progress,
    )
