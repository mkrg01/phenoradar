from __future__ import annotations

import gzip
import json
import re
import shutil
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import yaml
from typer.testing import CliRunner

from phenoradar.bundle import (
    BundleError,
    export_model_bundle,
    load_model_bundle,
    predict_with_bundle,
)
from phenoradar.candidate_evidence import build_candidate_evidence_artifacts
from phenoradar.cli import app
from phenoradar.config import AppConfig, write_resolved_config
from phenoradar.cv import run_final_refit, run_outer_cv
from phenoradar.split import build_split_artifacts


@pytest.fixture(scope="module")
def trained_bundle(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path, Path]:
    root = tmp_path_factory.mktemp("predict-bundle")
    metadata = root / "metadata.tsv"
    metadata.write_text(
        "species\tC4\tcontrast_pair_id\nsp1\t0\tg1\nsp2\t1\tg1\nsp3\t0\tg2\nsp4\t1\tg2\nnovel\t\t\n"
    )
    tpm = root / "tpm.tsv"
    tpm.write_text(
        "species\torthogroup\ttpm\n"
        "sp1\tOG1\t1\nsp2\tOG1\t10\nsp3\tOG1\t2\nsp4\tOG1\t20\n"
        "novel\tOG1\t5\nnovel\tOG1\t1\n"
    )
    config = AppConfig.model_validate(
        {
            "dataset": {
                "metadata": {"path": str(metadata)},
                "orthogroup_tpm": {"path": str(tpm)},
            },
        }
    )
    split = build_split_artifacts(config)
    cv = run_outer_cv(config, split.split_manifest)
    refit = run_final_refit(config, split.split_manifest)
    resolved = root / "resolved_config.yml"
    write_resolved_config(config, resolved)
    evidence = build_candidate_evidence_artifacts(
        config=config, split_manifest=split.split_manifest, final_refit=refit,
        cross_fold_predictions=None, top_features=30, include_model_reference=True,
    )
    exported = export_model_bundle(
        run_dir=root,
        resolved_config_path=resolved,
        config=config,
        final_refit_artifacts=refit,
        thresholds=cv.thresholds,
        reference_expression=evidence.reference_expression,
    )
    return exported.bundle_dir, tpm, metadata


@pytest.mark.parametrize("use_config", [False, True])
@pytest.mark.parametrize("compressed", [False, True])
def test_predict_all_tpm_species_without_metadata_or_training(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    trained_bundle: tuple[Path, Path, Path],
    use_config: bool,
    compressed: bool,
) -> None:
    bundle_dir, tpm, metadata = trained_bundle
    expected, _ = predict_with_bundle(
        AppConfig.model_validate({
            "dataset": {
                "metadata": {"path": str(metadata)},
                "orthogroup_tpm": {"path": str(tpm)},
            },
        }),
        load_model_bundle(bundle_dir),
    )
    if compressed:
        compressed_tpm = tmp_path / "tpm.tsv.gz"
        with gzip.open(compressed_tpm, "wb") as handle:
            handle.write(tpm.read_bytes())
        tpm = compressed_tpm
    monkeypatch.chdir(tmp_path)

    def no_training(*_args: object, **_kwargs: object) -> None:
        pytest.fail("Prediction must not train")

    for name in ["run_outer_cv", "run_final_refit", "build_split_artifacts"]:
        monkeypatch.setattr(f"phenoradar.cli.{name}", no_training)
    args = ["predict", "--model-bundle", str(bundle_dir), "--n-jobs", "2"]
    if use_config:
        config = tmp_path / "predict.yml"
        config.write_text(yaml.safe_dump({
            "dataset": {"orthogroup_tpm": {"path": str(tpm)}},
            "report": {"figures": {"formats": ["svg"]}},
        }))
        args += ["-c", str(config)]
    else:
        args += ["--tpm-path", str(tpm)]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    run = next((tmp_path / "runs").glob("*_predict_*"))
    figure = run / "inference/figures/predict_probability_distribution"
    if use_config:
        assert figure.with_suffix(".svg").exists()
        assert not figure.with_suffix(".pdf").exists()
    else:
        assert figure.with_suffix(".pdf").read_bytes().startswith(b"%PDF-")
        assert not figure.with_suffix(".svg").exists()
    actual = pl.read_csv(run / "inference/tables/prediction_inference.tsv", separator="\t")
    assert actual["species"].to_list() == expected["species"].to_list()
    np.testing.assert_allclose(actual["prob"], expected["prob"], atol=1e-8)
    resolved = yaml.safe_load((run / "resolved_config.yml").read_text())
    assert resolved["dataset"]["orthogroup_tpm"]["path"] == str(tpm)
    assert resolved["dataset"]["metadata"]["path"] is None
    assert resolved["runtime"] == {"n_jobs": 2}
    assert "model" not in resolved and "split" not in resolved
    assert "preprocess" not in resolved
    provenance = json.loads((run / "run_metadata.json").read_text())
    assert provenance["timing"]["artifact_path"] == "runtime/tables/timing.tsv"
    timing = pl.read_csv(run / "runtime/tables/timing.tsv", separator="\t", null_values="NA")
    stages = set(timing.filter(pl.col("scope") == "predict")["stage"])
    assert {"prediction", "evidence_preparation", "figure_generation", "total"} <= stages
    assert (timing["duration_sec"] >= 0).all()
    assert not any("metadata.tsv" in str(item) for item in provenance["input_files"])
    assert not any("group summary" in message for message in provenance["warnings"])


def test_predict_generates_species_evidence_from_portable_bundle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, trained_bundle: tuple[Path, Path, Path],
) -> None:
    bundle_dir = tmp_path / "portable_bundle"
    shutil.copytree(trained_bundle[0], bundle_dir)
    monkeypatch.chdir(tmp_path)
    tpm = tmp_path / "new.tsv"
    tpm.write_text("species\torthogroup\ttpm\nnew_species\tOG1\t100\n")
    result = CliRunner().invoke(app, [
        "predict", "--model-bundle", str(bundle_dir), "--tpm-path", str(tpm),
    ])
    assert result.exit_code == 0, result.output
    run = next((tmp_path / "runs").glob("*_predict_*"))
    figures = run / "inference/figures/candidate_evidence"
    assert len(list(figures.glob("*/*.pdf"))) == 1
    manifest = pl.read_csv(figures / "candidate_manifest.tsv", separator="\t")
    assert manifest["species"].to_list() == ["new_species"]
    assert manifest["n_bundle_models"].to_list() == [1]
    reference = pl.read_csv(
        run / "inference/tables/candidate_reference_expression.tsv", separator="\t"
    )
    assert reference["species"].n_unique() == 4
    assert "novel" not in reference["species"].to_list()
    assert reference["model_input"].is_not_null().all()
    assert (run / "inference/tables/candidate_model_probabilities.tsv").exists()


def test_full_run_writes_external_and_inference_model_input_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from phenoradar import figures

    monkeypatch.chdir(tmp_path)
    Path("metadata.tsv").write_text(
        "species\tC4\tcontrast_pair_id\n"
        "sp1\t0\tg1\nsp2\t1\tg1\nsp3\t0\tg2\nsp4\t1\tg2\n"
        "external_fp\t0\t\nunknown\t\t\n"
    )
    Path("tpm.tsv").write_text(
        "species\torthogroup\ttpm\nsp1\tOG1\t1\nsp2\tOG1\t10\n"
        "sp3\tOG1\t2\nsp4\tOG1\t20\nexternal_fp\tOG1\t80\nunknown\tOG1\t100\n"
    )
    config = {
        "dataset": {"metadata": {"path": "metadata.tsv"}, "orthogroup_tpm": {"path": "tpm.tsv"}},
        "split": {"group_col": "contrast_pair_id"},
        "preprocess": {"expression": {
            "feature_scaling": {"method": "standard", "clip_to_training_range": True},
            "expression_transform": {"method": "log1p", "pseudocount": 10.0},
        }},
        "report": {"phylogenetic_imputation": {"enabled": False}},
        "runtime": {"execution_stage": "full_run", "n_jobs": 1},
    }
    Path("run.yml").write_text(yaml.safe_dump(config))
    saved_axes = {}
    save = figures._save_pdf_figure

    def record(fig, path, *, title):
        if path.parent.parent.name == "candidate_evidence":
            saved_axes[path.name] = [ax.get_xlabel() for ax in fig.axes]
        save(fig, path, title=title)

    monkeypatch.setattr(figures, "_save_pdf_figure", record)
    result = CliRunner().invoke(app, ["run", "-c", "run.yml", "--quiet"])
    assert result.exit_code == 0, result.output + repr(result.exception)
    run = next(Path("runs").glob("*_run_*"))
    for stage, name in [("external_test", "external_fp"), ("inference", "unknown")]:
        pdfs = list((run / stage / "figures/candidate_evidence").glob(f"*/{name}.pdf"))
        assert len(pdfs) == 1 and pdfs[0].read_bytes().startswith(b"%PDF")
        assert saved_axes[pdfs[0].name][-1] == "Model input (z-score)"
        tables = run / stage / "tables"
        features = pl.read_csv(tables / "candidate_feature_evidence.tsv", separator="\t")
        reference = pl.read_csv(tables / "candidate_reference_expression.tsv", separator="\t")
        assert set(reference["species"]) == {"sp1", "sp2", "sp3", "sp4"}
        assert features.item(0, "target_model_input") == pytest.approx(
            reference.filter(pl.col("species") == "sp4").item(0, "model_input")
        )
    external_tables = run / "external_test/tables"
    external = pl.read_csv(external_tables / "candidate_evidence_candidates.tsv", separator="\t")
    assert external["true_label"].to_list() == [0]
    members = pl.read_csv(external_tables / "candidate_model_probabilities.tsv", separator="\t")
    assert members["prob"].to_list() == pytest.approx(external["prob"].to_list())


def test_bundle_verifies_optional_interpretation_snapshot(
    tmp_path: Path, trained_bundle: tuple[Path, Path, Path],
) -> None:
    bundle_dir = tmp_path / "bundle"
    shutil.copytree(trained_bundle[0], bundle_dir)
    assert load_model_bundle(bundle_dir).reference_expression is not None
    with (bundle_dir / "reference_expression.parquet").open("ab") as handle:
        handle.write(b"corrupted")
    with pytest.raises(BundleError, match="integrity check failed"):
        load_model_bundle(bundle_dir)


def test_predict_cli_overrides_config_and_selects_metadata_species(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    trained_bundle: tuple[Path, Path, Path],
) -> None:
    bundle_dir, tpm, _ = trained_bundle
    monkeypatch.chdir(tmp_path)
    metadata = tmp_path / "subset.tsv"
    metadata.write_text("species\nnovel\n")
    config = tmp_path / "predict.yml"
    config.write_text(
        yaml.safe_dump(
            {
                "dataset": {
                    "orthogroup_tpm": {"path": "missing.tsv"},
                    "metadata": {"path": "missing-metadata.tsv"},
                },
                "runtime": {"n_jobs": 0},
                "model": {"name": "random_forest"},
                "preprocess": {
                    "expression": {"missing_expression": {"method": "neutral"}},
                },
            }
        )
    )
    result = CliRunner().invoke(
        app,
        [
            "predict",
            "--model-bundle",
            str(bundle_dir),
            "-c",
            str(config),
            "--tpm-path",
            str(tpm),
            "--metadata-path",
            str(metadata),
            "--n-jobs",
            "2",
        ],
    )
    assert result.exit_code == 0, result.output
    run = next((tmp_path / "runs").glob("*_predict_*"))
    prediction = pl.read_csv(run / "inference/tables/prediction_inference.tsv", separator="\t")
    assert prediction["species"].to_list() == ["novel"]
    resolved = yaml.safe_load((run / "resolved_config.yml").read_text())
    assert resolved["dataset"]["orthogroup_tpm"]["path"] == str(tpm)
    assert resolved["dataset"]["metadata"]["path"] == str(metadata)
    assert resolved["runtime"]["n_jobs"] == 2


def test_predict_accepts_custom_columns_with_explicit_null_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    trained_bundle: tuple[Path, Path, Path],
) -> None:
    monkeypatch.chdir(tmp_path)
    tpm = tmp_path / "custom.tsv"
    tpm.write_text("taxon\tog\texpression\nnovel\tOG1\t6\n")
    config = tmp_path / "predict.yml"
    config.write_text(
        yaml.safe_dump(
            {
                "dataset": {
                    "orthogroup_tpm": {
                        "path": str(tpm),
                        "species_col": "taxon",
                        "orthogroup_col": "og",
                        "value_col": "expression",
                    },
                    "metadata": {"path": None, "species_col": "taxon"},
                },
            }
        )
    )
    result = CliRunner().invoke(
        app,
        [
            "predict",
            "--model-bundle",
            str(trained_bundle[0]),
            "-c",
            str(config),
        ],
    )
    assert result.exit_code == 0, result.output
    run = next((tmp_path / "runs").glob("*_predict_*"))
    prediction = pl.read_csv(run / "inference/tables/prediction_inference.tsv", separator="\t")
    assert prediction["species"].to_list() == ["novel"]


@pytest.mark.parametrize(
    "contents, error",
    [
        ("species\torthogroup\ttpm\n", "zero valid species"),
        ("species\torthogroup\ttpm\n\tOG1\t2\n", "empty species names"),
        ("sample\torthogroup\ttpm\nsp1\tOG1\t2\n", "missing species column"),
        ("species\torthogroup\ttpm\nsp1\tOG1\t-1\n", "negative"),
    ],
)
def test_predict_rejects_invalid_tpm_without_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    trained_bundle: tuple[Path, Path, Path],
    contents: str,
    error: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    tpm = tmp_path / "invalid.tsv"
    tpm.write_text(contents)
    result = CliRunner().invoke(
        app,
        [
            "predict",
            "--model-bundle",
            str(trained_bundle[0]),
            "--tpm-path",
            str(tpm),
        ],
    )
    assert result.exit_code != 0
    assert error in result.output
    assert not (tmp_path / "runs").exists()


@pytest.mark.parametrize(
    "config_text, error",
    [
        (None, "Provide --tpm-path"),
        ("{}\n", "Provide --tpm-path"),
        (
            "dataset:\n  orthogroup_tpm:\n    paths: file.tsv\n",
            "Unknown dataset.orthogroup_tpm field",
        ),
        ("runtime:\n  n_jobs: 0\n", "greater than 0"),
    ],
)
def test_predict_requires_explicit_tpm_and_valid_predict_settings(
    tmp_path: Path,
    trained_bundle: tuple[Path, Path, Path],
    config_text: str | None,
    error: str,
) -> None:
    args = ["predict", "--model-bundle", str(trained_bundle[0])]
    if config_text is not None:
        config = tmp_path / "config.yml"
        config.write_text(config_text)
        args += ["-c", str(config)]
    result = CliRunner().invoke(app, args)
    assert result.exit_code != 0
    # Rich can insert ANSI color codes around option names in CI.
    assert error in re.sub(r"\x1b\[[0-9;]*m", "", result.output)


@pytest.mark.parametrize("with_metadata", [False, True])
def test_predict_tree_accepts_missing_metadata_and_species_only_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    trained_bundle: tuple[Path, Path, Path],
    with_metadata: bool,
) -> None:
    bundle_dir, tpm, _ = trained_bundle
    monkeypatch.chdir(tmp_path)
    tree = tmp_path / "tree.nwk"
    tree.write_text("((sp1:1,sp2:1):1,(sp3:1,sp4:1):1,novel:1);")
    target_tpm = tmp_path / "predict-tpm.tsv"
    pl.read_csv(tpm, separator="\t").rename({"species": "expression_species"}).write_csv(
        target_tpm, separator="\t",
    )
    dataset = {
        "orthogroup_tpm": {"path": str(target_tpm), "species_col": "expression_species"},
        "tree_path": str(tree),
    }
    if with_metadata:
        metadata = tmp_path / "metadata.tsv"
        metadata.write_text("metadata_species\nnovel\n")
        dataset["metadata"] = {"path": str(metadata), "species_col": "metadata_species"}
    config = tmp_path / "predict.yml"
    config.write_text(yaml.safe_dump({"dataset": dataset}))
    result = CliRunner().invoke(
        app,
        [
            "predict",
            "--model-bundle",
            str(bundle_dir),
            "-c",
            str(config),
        ],
    )
    assert result.exit_code == 0, result.output
    run = next((tmp_path / "runs").glob("*_predict_*"))
    annotations = pl.read_csv(
        run / "inference/tables/tree_prediction_predict_annotation.tsv",
        separator="\t",
    )
    assert annotations.height == (1 if with_metadata else 5)
