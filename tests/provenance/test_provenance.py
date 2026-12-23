from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import polars as pl
import pytest

import phenoradar.provenance as provenance_mod
from phenoradar.provenance import (
    ProvenanceError,
    bundle_payload_sha256,
    collect_input_files,
    dataset_fingerprint,
    experiment_fingerprint,
    git_snapshot,
    input_hashes_by_role,
    phenoradar_build_snapshot,
    runtime_environment_snapshot,
    split_fingerprint,
)


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_bundle_payload_sha256_is_deterministic_and_ignores_manifest(tmp_path: Path) -> None:
    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()
    _write(bundle_dir / "b.txt", "bbb\n")
    _write(bundle_dir / "a.txt", "aaa\n")
    _write(bundle_dir / "bundle_manifest.json", '{"ignored":"yes"}\n')

    digest_first = bundle_payload_sha256(bundle_dir)
    _write(bundle_dir / "bundle_manifest.json", '{"ignored":"changed"}\n')
    digest_second = bundle_payload_sha256(bundle_dir)
    assert digest_first == digest_second

    _write(bundle_dir / "a.txt", "aaa-modified\n")
    digest_third = bundle_payload_sha256(bundle_dir)
    assert digest_third != digest_first


def test_collect_input_files_deduplicates_and_sorts_paths(tmp_path: Path) -> None:
    file_b = _write(tmp_path / "b.txt", "b\n")
    file_a = _write(tmp_path / "a.txt", "a\n")

    payload = collect_input_files([file_b, file_a, file_b])

    assert len(payload) == 2
    assert payload[0]["path"] == str(file_a.resolve())
    assert payload[1]["path"] == str(file_b.resolve())


def test_bundle_payload_sha256_requires_existing_directory(tmp_path: Path) -> None:
    missing = tmp_path / "missing_bundle"

    with pytest.raises(ProvenanceError, match="Model bundle directory not found"):
        bundle_payload_sha256(missing)


def test_collect_input_files_raises_when_path_is_missing(tmp_path: Path) -> None:
    missing = tmp_path / "missing.txt"

    with pytest.raises(ProvenanceError, match="Input file not found for provenance"):
        collect_input_files([missing])


def test_dataset_fingerprint_is_path_independent_and_content_sensitive(tmp_path: Path) -> None:
    first_dir = tmp_path / "first"
    second_dir = tmp_path / "second"
    first_metadata = _write(first_dir / "metadata.tsv", "species\ttrait\nsp1\t1\n")
    first_tpm = _write(first_dir / "tpm.tsv", "species\tfeature\ttpm\nsp1\tog1\t2\n")
    second_metadata = _write(second_dir / "renamed-metadata.tsv", first_metadata.read_text())
    second_tpm = _write(second_dir / "renamed-tpm.tsv", first_tpm.read_text())

    first_files = collect_input_files([first_metadata, first_tpm])
    second_files = collect_input_files([second_metadata, second_tpm])
    first = dataset_fingerprint(
        input_hashes_by_role(
            first_files,
            {"metadata": first_metadata, "tpm": first_tpm},
        )
    )
    second = dataset_fingerprint(
        input_hashes_by_role(
            second_files,
            {"metadata": second_metadata, "tpm": second_tpm},
        )
    )

    assert first == second

    _write(second_tpm, "species\tfeature\ttpm\nsp1\tog1\t3\n")
    changed_files = collect_input_files([second_metadata, second_tpm])
    changed = dataset_fingerprint(
        input_hashes_by_role(
            changed_files,
            {"metadata": second_metadata, "tpm": second_tpm},
        )
    )
    assert changed != first


def test_split_fingerprint_is_row_order_independent_and_assignment_sensitive() -> None:
    manifest = pl.DataFrame(
        {
            "species": ["sp1", "sp2"],
            "pool": ["train", "validation"],
            "fold_id": ["1", "1"],
            "group_id": ["g1", "g2"],
            "contrast_group_id": ["c1", "c2"],
            "label": [1, 0],
        }
    )

    original = split_fingerprint(manifest)
    reversed_rows = split_fingerprint(manifest.reverse())
    changed_fold = split_fingerprint(
        manifest.with_columns(
            pl.when(pl.col("species") == "sp2")
            .then(pl.lit("2"))
            .otherwise(pl.col("fold_id"))
            .alias("fold_id")
        )
    )

    assert reversed_rows == original
    assert changed_fold != original


def test_experiment_fingerprint_changes_with_evaluation_contract() -> None:
    dataset_sha256 = "a" * 64
    split_sha256 = "b" * 64

    first = experiment_fingerprint(
        dataset_sha256=dataset_sha256,
        split_sha256=split_sha256,
        evaluation_contract={"trait_state_col": "C4", "group_col": "group"},
    )
    second = experiment_fingerprint(
        dataset_sha256=dataset_sha256,
        split_sha256=split_sha256,
        evaluation_contract={"trait_state_col": "C3", "group_col": "group"},
    )

    assert first != second


def test_run_git_returns_none_on_file_not_found(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def _raise_file_not_found(*_args: object, **_kwargs: object) -> object:
        raise FileNotFoundError

    monkeypatch.setattr(provenance_mod.subprocess, "run", _raise_file_not_found)

    assert provenance_mod._run_git(["git", "status"], cwd=tmp_path) is None


def test_run_git_returns_none_on_non_zero_exit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        provenance_mod.subprocess,
        "run",
        lambda *_args, **_kwargs: SimpleNamespace(returncode=1, stdout=""),
    )

    assert provenance_mod._run_git(["git", "status"], cwd=tmp_path) is None


def test_run_git_returns_stripped_stdout_on_success(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        provenance_mod.subprocess,
        "run",
        lambda *_args, **_kwargs: SimpleNamespace(returncode=0, stdout="abc123\n"),
    )

    assert provenance_mod._run_git(["git", "rev-parse", "HEAD"], cwd=tmp_path) == "abc123"


def test_bundle_payload_sha256_ignores_subdirectories(tmp_path: Path) -> None:
    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()
    _write(bundle_dir / "a.txt", "aaa\n")
    subdir = bundle_dir / "nested"
    subdir.mkdir()
    _write(subdir / "inner.txt", "bbb\n")

    digest_first = bundle_payload_sha256(bundle_dir)
    _write(subdir / "inner.txt", "changed\n")
    digest_second = bundle_payload_sha256(bundle_dir)

    assert digest_first == digest_second


def test_git_snapshot_uses_unknown_when_git_unavailable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(provenance_mod, "_run_git", lambda *_args, **_kwargs: None)

    snapshot = git_snapshot(tmp_path)

    assert snapshot["git_commit"] == "unknown"
    assert snapshot["git_dirty"] is False


def test_phenoradar_build_snapshot_uses_validated_source_checkout(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    project_root = tmp_path / "phenoradar-source"
    package_file = _write(project_root / "src/phenoradar/provenance.py", "# package\n")
    _write(
        project_root / "pyproject.toml",
        '[project]\nname = "phenoradar"\nversion = "9.9.9"\n',
    )

    def _fake_run_git(args: list[str], cwd: Path) -> str | None:
        assert cwd == project_root
        if args[-1] == "--show-toplevel":
            return str(project_root)
        if args[-1] == "HEAD" and args[:2] == ["git", "rev-parse"]:
            return "abc123"
        if args[:3] == ["git", "status", "--porcelain"]:
            return " M src/phenoradar/provenance.py"
        if args[:3] == ["git", "diff", "HEAD"]:
            return "patch"
        raise AssertionError(args)

    monkeypatch.setattr(provenance_mod, "_run_git", _fake_run_git)

    snapshot = phenoradar_build_snapshot(package_file)

    assert snapshot["provenance_schema_version"] == 1
    assert snapshot["phenoradar_version"] == provenance_mod.__version__
    assert snapshot["phenoradar_install_type"] == "source_checkout"
    assert snapshot["git_source"] == "phenoradar_source"
    assert snapshot["git_commit"] == "abc123"
    assert snapshot["git_dirty"] is True


def test_phenoradar_build_snapshot_does_not_use_unrelated_enclosing_repository(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    project_root = tmp_path / "unrelated-project"
    package_file = _write(
        project_root / ".venv/lib/python/site-packages/phenoradar/provenance.py",
        "# installed package\n",
    )
    _write(
        project_root / "pyproject.toml",
        '[project]\nname = "phenoradar"\nversion = "9.9.9"\n',
    )

    def _unexpected_git(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("Git must not be queried for an installed distribution")

    monkeypatch.setattr(provenance_mod, "_run_git", _unexpected_git)

    snapshot = phenoradar_build_snapshot(package_file)

    assert snapshot["phenoradar_install_type"] == "installed_distribution"
    assert snapshot["git_source"] == "unavailable"
    assert snapshot["git_commit"] == "unknown"
    assert snapshot["git_dirty"] is None
    assert snapshot["git_worktree_patch_sha256"] is None


def test_runtime_environment_snapshot_includes_phenoradar_version() -> None:
    snapshot = runtime_environment_snapshot()

    assert snapshot["library_versions"]["phenoradar"] == provenance_mod.__version__
