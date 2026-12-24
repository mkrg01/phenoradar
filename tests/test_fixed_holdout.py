"""One fixed group partition shared by expression and sequence training."""
from pathlib import Path

import polars as pl
import pytest
import yaml
from pydantic import ValidationError
from test_amino_acid import fixture_config

from phenoradar.cli import _run_single
from phenoradar.config import AppConfig, load_config_conditions
from phenoradar.cv import CVError, run_outer_cv
from phenoradar.site_reference import _run_inputs
from phenoradar.split import SplitError, build_split_artifacts


def _config(tmp_path: Path, mode: str, jobs: int = 1) -> Path:
    path = fixture_config(tmp_path, "tpm_weighted_frequency")
    raw = yaml.safe_load(path.read_text())
    raw["split"] = {
        "outer_cv_strategy": "fixed_holdout",
        "training_group_ids": ["g0", "g1"],
        "validation_group_ids": ["g2", "g3"],
    }
    raw["runtime"]["n_jobs"] = jobs
    raw["feature_mode"] = mode
    if mode == "expression":
        raw["dataset"].pop("amino_acid")
        raw["preprocess"] = {}
        tpm = tmp_path / "tpm.tsv"
        tpm.write_text("species\torthogroup\ttpm\n" + "".join(
            f"s{i}\tOG1\t{1 + 10 * (i % 2)}\ns{i}\tOG2\t{20 - 10 * (i % 2)}\n"
            for i in range(8)
        ))
        raw["dataset"]["orthogroup_tpm"] = {"path": str(tpm)}
    path.write_text(yaml.safe_dump(raw))
    return path


@pytest.mark.parametrize("mode,jobs", [("expression", 1), ("amino_acid", 1), ("amino_acid", 3)])
def test_fixed_holdout_full_run(tmp_path, monkeypatch, mode, jobs):
    monkeypatch.chdir(tmp_path)
    path = _config(tmp_path, mode, jobs)
    run = _run_single([path], run_dir_override=tmp_path / "out", quiet=True)
    cv = run / "cv/tables"
    pred = pl.read_csv(cv / "prediction_cv.tsv", separator="\t")
    assert set(pred["sample_id"]) == {"s4", "s5", "s6", "s7"}
    assert pred.height == 4 and pred["prob"].is_finite().all()
    assert set(pred["group_id"]) == {"g2", "g3"}
    metrics = pl.read_csv(cv / "metrics_by_validation_group.tsv", separator="\t")
    assert set(metrics["group_id"]) == {"g2", "g3"}
    assert set(metrics["n_pos"]) == set(metrics["n_neg"]) == {1}
    assert len(metrics.filter(pl.col("metric") == "log_loss")) == 2
    for directory in (cv, run / "model/tables"):
        audit = directory / "training_group_subsets.tsv"
        if directory == cv and mode == "expression":
            continue
        groups = pl.read_csv(audit, separator="\t")
        assert set(groups["group_id"]) == {"g0", "g1"}
    traits = pl.read_parquet(run / "model_bundle/observed_traits.parquet")
    assert set(traits["species"]) == {"s0", "s1", "s2", "s3"}
    if mode == "amino_acid":
        assert set(_run_inputs(run)[2]) == set(traits["species"])
    if jobs == 1:
        # Changing all held-out labels must not affect fitted models or predictions.
        meta = tmp_path / "metadata.tsv"
        pl.read_csv(meta, separator="\t").with_columns(
            pl.when(pl.col("contrast_pair_id").is_in(["g2", "g3"]))
            .then(1 - pl.col("C4")).otherwise(pl.col("C4")).alias("C4")
        ).write_csv(meta, separator="\t")
        other = _run_single([path], run_dir_override=tmp_path / "flipped", quiet=True)
        changed = pl.read_csv(other / "cv/tables/prediction_cv.tsv", separator="\t")
        assert pred["true_label"].equals(1 - changed["true_label"])
        assert pred["prob"].equals(changed["prob"])
        selection = "model/tables/model_selection_selected.tsv"
        assert (run / selection).read_bytes() == (other / selection).read_bytes()
        if mode == "expression":
            coefficients = "model/tables/final_refit_coefficients.tsv"
            assert (run / coefficients).read_bytes() == (other / coefficients).read_bytes()
        else:
            coefficients = "model/tables/model_nonzero_coefficients.parquet"
            assert pl.read_parquet(run / coefficients).equals(pl.read_parquet(other / coefficients))


@pytest.mark.parametrize("overrides", [
    {"training_group_ids": []}, {"validation_group_ids": None},
    {"training_group_ids": [1, " 1 "]}, {"validation_group_ids": [" "]},
    {"training_group_ids": [True]}, {"training_group_ids": [1.0]},
    {"validation_group_ids": [2, "1"]}, {"outer_cv_n_splits": 2},
    {"outer_cv_strategy": "logo"},
])
def test_bad_fixed_holdout_config(overrides):
    with pytest.raises(ValidationError):
        AppConfig.model_validate({"split": {
            "outer_cv_strategy": "fixed_holdout",
            "training_group_ids": [1], "validation_group_ids": [2], **overrides,
        }})


def test_fixed_holdout_is_outer_only_and_respects_exact_ids(tmp_path):
    path = _config(tmp_path, "expression")
    raw = yaml.safe_load(path.read_text())
    raw["split"].update(training_group_ids=[1, " 02 "], validation_group_ids=[3, "4"])
    raw["dataset"]["metadata"]["split_group_col"] = "block"
    raw["dataset"]["metadata"]["exclude_col"] = "remove"
    meta = tmp_path / "metadata.tsv"
    df = pl.read_csv(meta, separator="\t").with_columns(
        pl.Series("block", ["1", "1", "02", "02", "3", "3", "4", "4", None, None]),
        pl.Series("remove", [0, 0, 0, 0, 0, 1, 0, 1, 0, 0]),
    )
    df.write_csv(meta, separator="\t")
    raw["sampling"]["strategy"] = "group_balanced"
    raw["sampling"]["max_samples_per_trait_state_per_group"] = 1
    path.write_text(yaml.safe_dump(raw))
    conditions = load_config_conditions([path]).conditions
    assert len(conditions) == 1
    config = conditions[0].config
    split = build_split_artifacts(config)
    assert split.fold_count == 1 and split.pool_counts["excluded"] == 4
    assert set(split.fold_validation_groups["group_id"]) == {"3", "4"}
    assert split.fold_diagnostics["validation_label_profile"][0] == "negative_only"
    assert set(split.split_manifest.filter(pl.col("pool") == "train")["group_id"]) == {"1", "02"}
    config.split.require_both_trait_states_per_group = True
    with pytest.raises(SplitError, match="without both labels"):
        build_split_artifacts(config)
    config.split.require_both_trait_states_per_group = False
    config.split.validation_group_ids = ["3", "99"]
    with pytest.raises(SplitError, match="99"):
        build_split_artifacts(config)
    raw["sampling"]["training_group_count"] = 1
    with pytest.raises(ValidationError, match="training_group_count"):
        AppConfig.model_validate(raw)
    raw["sampling"]["training_group_count"] = None
    raw["model_selection"]["inner_cv_strategy"] = "fixed_holdout"
    with pytest.raises(ValidationError, match="inner_cv_strategy"):
        AppConfig.model_validate(raw)


@pytest.mark.parametrize("mode", ["expression", "amino_acid"])
def test_holdout_balanced_subset_single_class_validation(tmp_path, monkeypatch, mode):
    monkeypatch.chdir(tmp_path)
    path = _config(tmp_path, mode)
    raw = yaml.safe_load(path.read_text())
    raw["runtime"]["execution_stage"] = "cv_only"
    raw["split"]["validation_group_ids"] = ["g2"]
    raw["sampling"] = {"strategy": "group_balanced", "training_subset_col": "rep"}
    raw["model_selection"] = {"search_space": {"lambda": [0.01], "alpha": [1]}}
    raw["dataset"]["metadata"]["exclude_col"] = "remove"
    path.write_text(yaml.safe_dump(raw))
    meta = tmp_path / "metadata.tsv"
    df = pl.read_csv(meta, separator="\t").with_columns(
        pl.when(pl.col("species").is_in(["s0", "s1", "s2", "s3"]))
        .then(pl.lit("yes")).otherwise(None).alias("rep"),
        (pl.col("species") == "s5").alias("remove"),
    )
    df.write_csv(meta, separator="\t")
    run = _run_single([path], run_dir_override=tmp_path / "out", quiet=True)
    metrics = pl.read_csv(run / "cv/tables/metrics_by_validation_group.tsv",
                          separator="\t", null_values="NA")
    assert set(metrics["group_id"]) == {"g2"}
    assert metrics.filter(pl.col("metric") == "roc_auc")["metric_value"][0] is None
    assert metrics.filter(pl.col("metric") == "log_loss")["metric_value"].is_finite().all()
    pred = pl.read_csv(run / "cv/tables/prediction_cv.tsv", separator="\t")
    assert pred["sample_id"].to_list() == ["s4"]
    assert not (run / "model_bundle").exists()
    if mode == "expression":
        df.with_columns(pl.when(pl.col("contrast_pair_id") == "g0").then(pl.lit("yes"))
                        .otherwise(None).alias("rep")).write_csv(meta, separator="\t")
        config = AppConfig.model_validate(raw)
        with pytest.raises(CVError, match="without training candidates: g1"):
            run_outer_cv(config, build_split_artifacts(config).split_manifest)
