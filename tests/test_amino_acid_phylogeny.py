"""Compare sequence probabilities with observed-trait ASR only after prediction."""

from __future__ import annotations

import json
import os
from pathlib import Path

import polars as pl
import pytest
import yaml
from test_amino_acid import fixture_config
from typer.testing import CliRunner

from phenoradar.amino_acid import AlignmentError
from phenoradar.amino_acid_evidence import write_amino_acid_evidence
from phenoradar.amino_acid_run import predict_amino_acid, run_amino_acid
from phenoradar.cli import app
from phenoradar.config import PredictConfig, load_and_resolve_config
from phenoradar.figures import _candidate_phylo_group
from phenoradar.phylogenetic_imputation import interpret_unknown_predictions


def _table(path: Path) -> pl.DataFrame:
    return pl.read_csv(path, separator="\t", null_values="NA")


@pytest.mark.parametrize(("row", "group"), [
    ({}, "all"),
    ({"phylo_prob": None}, "phylo_unclassified"),
    ({"phylo_prob": 0.499}, "phylo_0"),
    ({"phylo_prob": 0.5}, "phylo_1"),
])
def test_phylogenetic_candidate_groups(row: dict[str, float | None], group: str) -> None:
    assert _candidate_phylo_group(row) == (group, row.get("phylo_prob"))


def test_aa_prediction_without_usable_references(tmp_path: Path) -> None:
    metadata = tmp_path / "target.tsv"
    metadata.write_text("species\ttrait\tskip\nheld\t\t0\nexcluded\t1\t1\n")
    config = PredictConfig()
    config.dataset.metadata.path = str(metadata)
    config.dataset.metadata.exclude_col = "skip"
    config.dataset.tree_path = str(tmp_path / "unused.nwk")
    predictions = pl.DataFrame({
        "species": ["held"], "prob": [0.91], "pred_label_fixed_threshold": [1],
    })
    result = interpret_unknown_predictions(
        config, predictions=predictions, run_dir=tmp_path, trait_name="trait",
        model_source="amino_acid",
    )
    assert result.comparison["phylo_status"].to_list() == ["missing_reference"]
    assert result.comparison["phylo_prob"].to_list() == [None]
    assert result.comparison["prob"].to_list() == [0.91]
    assert _table(tmp_path / "inference/tables/phylogenetic_positive_candidates.tsv").is_empty()


def test_aa_phylogenetic_comparison_and_portable_predict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    executable = os.getenv("PHENORADAR_TEST_NWKIT")
    if not executable:
        pytest.skip("Set PHENORADAR_TEST_NWKIT to run ASR integration")
    pytest.importorskip("ete4")
    monkeypatch.setenv("PATH", str(Path(executable).parent) + os.pathsep + os.environ["PATH"])
    monkeypatch.chdir(tmp_path)
    config_path = fixture_config(tmp_path, "tpm_weighted_frequency")
    config = load_and_resolve_config([config_path])
    tree = tmp_path / "tree.nwk"
    tree.write_text("((s0:1,s2:1,s4:1,s6:1,unknown:1):1,(s1:1,s3:1,s5:1,s7:1,external:1):1);")
    config.dataset.tree_path = str(tree)
    config.report.figures.formats = ["svg"]
    # The unknown sample resembles the positive group but has negative sister tips.
    fasta = tmp_path / "alignments/OG1.faa"
    fasta.write_text(fasta.read_text().replace("unknown_gene\n-XAA", "unknown_gene\n-XVV")
                     .replace("unknown_other\n-XVV", "unknown_other\n-XAA"))
    config.report.phylogenetic_imputation.enabled = False
    baseline = run_amino_acid(config, tmp_path / "baseline")
    assert not (baseline / "inference/phylogenetic_imputation").exists()
    bundle = baseline / "model_bundle"
    traits = bundle / "observed_traits.parquet"
    known = ["external", *[f"s{i}" for i in range(8)]]
    assert pl.read_parquet(traits)["species"].to_list() == known
    config.report.phylogenetic_imputation.enabled = True
    run = run_amino_acid(config, tmp_path / "enabled")
    for artifact in ("cv/tables/prediction_cv.tsv", "cv/tables/metrics_cv.tsv",
                     "external_test/tables/prediction_external_test.tsv",
                     "inference/tables/prediction_inference.tsv",
                     "inference/tables/prediction_inference_by_fold.tsv"):
        assert _table(run / artifact).equals(_table(baseline / artifact))
    for stage in ("cv", "external_test"):
        assert not list((run / stage).rglob("phylogenetic_*"))
    tables = run / "inference/tables"
    phylo = _table(tables / "phylogenetic_comparison.tsv")
    assert phylo["species"].to_list() == ["unknown"]
    row = phylo.row(0, named=True)
    assert row["phylo_status"] == "imputed" and row["phylo_prob"] < .5 < row["prob"]
    assert row["prob_difference"] == pytest.approx(row["prob"] - row["phylo_prob"])
    assert _table(tables / "phylogenetic_positive_candidates.tsv").equals(phylo)
    candidates = _table(tables / "candidate_evidence_candidates.tsv")
    assert candidates["phylo_prob"][0] == pytest.approx(row["phylo_prob"])
    figures = run / "inference/figures"
    manifest = _table(figures / "candidate_evidence/candidate_manifest.tsv")
    assert manifest["phylo_group"].to_list() == ["phylo_0"]
    assert (figures / "candidate_evidence" / manifest["figure_path"][0]).is_file()
    for stem in ("model_vs_phylogenetic_probability", "phylogenetic_positive_candidates"):
        text = (figures / f"{stem}.svg").read_text()
        assert "Probability from amino acids" in text and "gene expression" not in text
    assert "Amino acids" in (figures / "phylogenetic_imputation_tree.svg").read_text()
    assert "Outer-fold models" in (figures / "phylogenetic_candidate_stability.svg").read_text()
    info = json.loads((run / "inference/phylogenetic_imputation/metadata.json").read_text())
    assert info["prediction_source"] == "amino_acid" and info["n_reference_traits"] == 9

    # Redrawing needs no metadata. Prediction can use a target-only metadata table.
    Path(config.dataset.metadata.path).unlink()
    write_amino_acid_evidence(run, tmp_path / "redraw", config)
    redrawn_dir = tmp_path / "redraw/inference/figures/candidate_evidence"
    redrawn = _table(redrawn_dir / "candidate_manifest.tsv")
    assert redrawn["figure_path"].to_list() == manifest["figure_path"].to_list()
    subset = tmp_path / "subset.tsv"
    subset.write_text("species\nunknown\n")
    predict_config = tmp_path / "predict.yml"
    predict_config.write_text(yaml.safe_dump({
        "dataset": {"metadata": {"path": str(subset)}, "tree_path": str(tree)},
        "report": {"phylogenetic_imputation": {"enabled": True, "branch_length_mode": "unit"},
                   "figures": {"formats": ["svg"], "trait_state_labels": {0: "C₃", 1: "C₄"}}},
    }))
    result = CliRunner().invoke(app, ["predict", "-c", str(predict_config),
                                     "--model-bundle", str(bundle)])
    assert result.exit_code == 0, result.output + repr(result.exception)
    out = next((tmp_path / "runs").glob("*_predict_*")) / "inference"
    restored = _table(out / "tables/phylogenetic_comparison.tsv")
    assert restored["phylo_prob"][0] == pytest.approx(row["phylo_prob"])
    assert restored["prob"][0] == pytest.approx(row["prob"])
    assert "C₄ probability from amino acids" in (
        out / "figures/model_vs_phylogenetic_probability.svg").read_text()
    assert not (out / "figures/phylogenetic_candidate_stability.svg").exists()
    metadata = json.loads((out / "phylogenetic_imputation/metadata.json").read_text())
    assert metadata["settings"]["branch_length_mode"] == "unit"
    assert (out / "tables/prediction_inference.tsv").is_file()
    assert not (out.parent / "predict").exists()
    traits.write_bytes(traits.read_bytes() + b"tampered")
    with pytest.raises(AlignmentError, match="observed_traits.parquet"):
        predict_amino_acid(bundle, tmp_path / "bad", metadata_path=subset)
