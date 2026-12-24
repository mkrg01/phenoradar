"""Amino-acid enrichment uses the saved model inputs, including retained zeros."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import polars as pl
import pytest
import yaml
from test_amino_acid import fixture_config
from test_go_enrichment import _ONTOLOGY
from typer.testing import CliRunner

from phenoradar.amino_acid_enrichment import amino_acid_scopes, write_amino_acid_enrichments
from phenoradar.amino_acid_run import run_amino_acid
from phenoradar.cli import app
from phenoradar.config import load_and_resolve_config
from phenoradar.config.io import write_resolved_config
from phenoradar.provenance import sha256_file


def _compact(tables: Path, *, final: bool = False) -> None:
    tables.mkdir(parents=True)
    folds = ["final_refit"] if final else ["1"] * 64 + ["2"]
    ids = [i * 1000000 for i in range(len(folds))]
    models = pl.DataFrame({
        "model_id": ids, "fold_id": folds, "retention_index": range(len(folds)),
        "scope": [f if final else "outer_fold_" + f for f in folds],
    })
    models.reverse().write_parquet(tables / "report_models.parquet")
    (tables / "report_orthogroups.tsv").write_text(
        "orthogroup_id\torthogroup\n2\tC\n0\tA\n1\tB\n"
    )
    # A has two retained features. B has no coefficient. C is specific to fold 2.
    mask = pl.DataFrame({
        "modality": ["amino_acid"] * 4, "orthogroup_id": [0, 0, 1, 2],
        "retained_word_0": pl.Series([1, 1, 1, 1] if final else [1, 2**63, 2**64 - 1, 0],
                                     dtype=pl.UInt64),
    })
    if not final:
        mask = mask.with_columns(pl.Series("retained_word_1", [0, 0, 1, 1], dtype=pl.UInt64))
    mask.write_parquet(tables / "feature_dictionary.parquet")
    pl.DataFrame({
        "model_id": [0, 0, 0] if final else [0, ids[63], ids[64]],
        "modality": ["amino_acid"] * 3, "orthogroup_id": [0, 0, 2],
        "coefficient": [1., -1., -.4],
    }).write_parquet(tables / "model_nonzero_coefficients.parquet")


def _annotations(folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XDG_CACHE_HOME", str(folder))
    cache = folder / "phenoradar"
    (cache / "go").mkdir(parents=True)
    (cache / "orthodb").mkdir()
    (cache / "go/go-basic.2026-12-14.obo").write_text(_ONTOLOGY)
    with gzip.open(cache / "orthodb/odb12v2_OG_xrefs.tab.gz", "wt") as f:
        f.write("A\tbiological_process\tGO:0000010\t1\nB\tbiological_process\tGO:0000012\t1\n")
    (folder / "og_kos.tsv").write_text(
        "orthogroup\tko\taccepted\nA\tK00001\t1\nB\tK00002\t1\nC\tK00003\t1\n"
    )
    for kind in ("module", "pathway"):
        (folder / f"ko_{kind}s.tsv").write_text(f"ko\t{kind}\nK00001\tT1\nK00002\tT2\n")
    (folder / "og_mapman.tsv").write_text(
        "orthogroup\tbin_id\tassignment_status\nA\t1.1\tassigned\nB\t1.2\tassigned\n"
        "C\t\tunassigned\n"
    )
    (folder / "bins.tsv").write_text("bin_id\tname\n1.1\tFirst\n1.2\tSecond\n")
    (folder / "provenance.json").write_text(json.dumps({
        "schema_version": 2, "annotation_scope": "orthogroup", "orthodb_release": "v12",
        "method": "Mercator", "mercator_version": "v9.0",
        "results": [{"path": name, "sha256": sha256_file(folder / name)}
                    for name in ["bins.tsv", "og_mapman.tsv"]],
    }))


def test_aa_scope_signs_retention_words_and_validation(tmp_path: Path) -> None:
    tables = tmp_path / "cv/tables"
    _compact(tables)
    scopes = amino_acid_scopes(tmp_path, full_run=False)
    assert scopes.final_refit is None
    first, second = scopes.cv["1"], scopes.cv["2"]
    assert first.background == {"A", "B"}
    for sign in ("positive", "negative", "all"):
        assert first.selected(sign) == {"A"}
    assert second.background == {"B", "C"}
    assert second.selected("negative") == {"C"} and not second.selected("positive")
    path = tables / "model_nonzero_coefficients.parquet"
    values = pl.read_parquet(path)
    values.clear().write_parquet(path)
    assert not amino_acid_scopes(tmp_path, full_run=False).cv["1"].selected("all")
    values.with_columns(pl.lit(0).alias("model_id")).write_parquet(path)
    with pytest.raises(ValueError, match="did not retain OG C"):
        amino_acid_scopes(tmp_path, full_run=False)


def test_aa_posthoc_reports_without_alignments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _annotations(tmp_path, monkeypatch)
    run = tmp_path / "run"
    for stage in ("cv", "model"):
        _compact(run / stage / "tables", final=stage == "model")
    path = run / "resolved_config.yml"
    path.write_text(yaml.safe_dump({
        "feature_mode": "amino_acid", "runtime": {"execution_stage": "full_run"},
        "dataset": {"orthodb_release": "v12.2", "amino_acid": {"alignment_dir": "unused"}},
        "preprocess": {"amino_acid": {"aggregation": "aa_frequency"}},
        "report": {"figures": {"formats": ["svg"]}},
    }))
    for name in ("go", "kegg", "mapman"):
        args = [f"{name}-enrichment", str(run)]
        if name != "go":
            args.extend(["--annotation-dir", str(tmp_path)])
        result = CliRunner().invoke(app, args)
        assert result.exit_code == 0, result.output + repr(result.exception)
        report = run / f"{name}_enrichment"
        info = json.loads((report / "metadata.json").read_text())
        assert info["feature_mode"] == "amino_acid" and info["coefficient_groups"] == ["all"]
        assert info["cv_fold_count"] == 2 and info["final_refit"]
        for folder in (["module", "pathway"] if name == "kegg" else [""]):
            rel = report.relative_to(run) / folder
            counts = pl.read_csv(run / rel / "coverage.tsv", separator="\t")
            assert counts["n_background_total"].to_list() == [2, 2, 3]
            assert counts["n_selected_total"].to_list() == [1, 1, 2]
            assert (run / rel / "cv/summary_all.tsv").exists()
            assert (run / "model/figures" / rel / "all.svg").exists()
            assert (run / "cv/figures" / rel / "fold_2/all.svg").exists()
            rows = pl.read_csv(run / rel / "final_refit/all.tsv", separator="\t")
            # GO includes both the direct term and its part_of parent, once each.
            assert rows["selected_ogs"].drop_nulls().to_list() == (
                ["A", "A"] if name == "go" else ["A"]
            )
    config = load_and_resolve_config([path])
    config.report.go_enrichment.enabled = True
    config.report.kegg_enrichment.enabled = True
    config.report.kegg_enrichment.annotation_dir = str(tmp_path)
    config.report.mapman_enrichment.enabled = True
    config.report.mapman_enrichment.annotation_dir = str(tmp_path)
    assert not write_amino_acid_enrichments(run, config, None)


@pytest.mark.parametrize("full", [False, True])
def test_aa_run_optional_reports_leave_predictions_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, full: bool,
) -> None:
    monkeypatch.chdir(tmp_path)
    config = load_and_resolve_config([fixture_config(tmp_path, "aa_frequency", full=full)])
    baseline = run_amino_acid(config, tmp_path / "baseline")
    assert not (baseline / "kegg_enrichment").exists()
    _annotations(tmp_path, monkeypatch)
    (tmp_path / "og_kos.tsv").write_text("orthogroup\tko\taccepted\nOG1\tK00001\t1\n")
    for settings in (config.report.kegg_enrichment, config.report.mapman_enrichment):
        settings.enabled = True
        settings.annotation_dir = str(tmp_path)
    config.report.kegg_enrichment.coefficient_groups = ["positive", "negative", "all"]
    config.report.mapman_enrichment.annotation_dir = str(tmp_path / "missing")
    path = tmp_path / "settings.yml"
    write_resolved_config(config, path)
    run = run_amino_acid(load_and_resolve_config([path]), tmp_path / "enabled")
    info = json.loads((run / "run_metadata.json").read_text())
    assert any("MapMan enrichment failed" in warning for warning in info["warnings"])
    assert not any("KEGG enrichment failed" in warning for warning in info["warnings"])
    assert (run / "kegg_enrichment/module/final_refit").exists() == full
    for sign in ("positive", "negative", "all"):
        assert (run / f"kegg_enrichment/pathway/cv/summary_{sign}.tsv").exists()
    artifacts = ["cv/tables/prediction_cv.tsv", "cv/tables/metrics_cv.tsv"]
    if full:
        artifacts += ["inference/tables/prediction_inference.tsv",
                      "external_test/tables/prediction_external_test.tsv"]
    for file in artifacts:
        assert (baseline / file).read_bytes() == (run / file).read_bytes()
