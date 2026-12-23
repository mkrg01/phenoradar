from __future__ import annotations

import gzip
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path

import pytest

from phenoradar import orthodb
from phenoradar.config import ConfigError, load_and_resolve_config, load_predict_config
from phenoradar.orthogroup_annotation import load_orthogroup_annotations

_TABLE = gzip.compress(b"1064at3193\t3193\tExample annotation\n")


def test_release_is_downloaded_once_and_reused_across_configs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    calls: list[str] = []

    def download(url: str, *, timeout: int) -> BytesIO:
        calls.append(url)
        return BytesIO(_TABLE)

    monkeypatch.setattr(orthodb, "urlopen", download)
    path = tmp_path / "config.yml"
    path.write_text("dataset:\n  orthodb_release: v12.1\n", encoding="utf-8")
    fit = load_and_resolve_config([path])
    predict = load_predict_config([path], require_tpm=False)
    assert calls == []
    with ThreadPoolExecutor(max_workers=2) as executor:
        requested_by_fit = executor.submit(fit.dataset.resolve_annotation_path)
        requested_by_predict = executor.submit(predict.dataset.resolve_annotation_path)
        annotation_path = requested_by_fit.result()
        assert requested_by_predict.result() == annotation_path
    assert annotation_path == tmp_path / "cache/phenoradar/orthodb/odb12v1_OGs.tab.gz"
    assert calls == ["https://data.orthodb.org/v12-1/download/odb12v1_OGs.tab.gz"]
    annotations = load_orthogroup_annotations(annotation_path, feature_names=["1064at3193"])
    assert annotations is not None
    assert annotations["orthogroup_annotation"].to_list() == ["Example annotation"]
    assert "orthogroup_annotation_path" not in fit.dataset.model_dump()


def test_truncated_download_is_retried(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    payloads = iter([_TABLE[:-4], _TABLE])
    urls: list[str] = []

    def download(url: str, *, timeout: int) -> BytesIO:
        urls.append(url)
        return BytesIO(next(payloads))

    monkeypatch.setattr(orthodb, "urlopen", download)
    with pytest.raises(orthodb.OrthoDBDownloadError, match="v12.2"):
        orthodb.fetch_orthodb_annotations("v12.2")
    assert not list(tmp_path.rglob("*.gz"))
    assert not list(tmp_path.rglob("*.part"))
    path = orthodb.fetch_orthodb_annotations("v12.2")
    assert path.read_bytes() == _TABLE
    assert urls == ["https://data.orthodb.org/v12-2/download/odb_data_dump/odb12v2_OGs.tab.gz"] * 2


def test_local_annotation_override_is_removed_and_release_must_be_exact(tmp_path: Path) -> None:
    path = tmp_path / "config.yml"
    path.write_text(
        "dataset:\n  orthodb_release: v12.2\n  orthogroup_annotation_path: names.tsv\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="orthogroup_annotation_path"):
        load_and_resolve_config([path])
    with pytest.raises(ConfigError, match="orthogroup_annotation_path"):
        load_predict_config([path], require_tpm=False)
    path.write_text("dataset:\n  orthodb_release: v12.2\n  orthogroup_annotation_path: null\n")
    with pytest.raises(ConfigError, match="orthogroup_annotation_path"):
        load_and_resolve_config([path])
    path.write_text("dataset:\n  orthodb_release: v12\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="orthodb_release"):
        load_and_resolve_config([path])
