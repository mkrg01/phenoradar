"""Training-only shortcuts must preserve the original fold outputs."""

from dataclasses import fields
from pathlib import Path
from unittest.mock import patch

import numpy as np
import polars as pl
import pytest
import yaml
from polars.testing import assert_frame_equal

import phenoradar.cv as cv
from phenoradar.config import AppConfig
from phenoradar.example_data import write_example_data
from phenoradar.split import build_split_artifacts


@pytest.mark.parametrize("jobs,balanced", [(1, False), (4, False), (4, True)])
def test_identical_training_rows_share_fits_but_not_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, jobs: int, balanced: bool,
) -> None:
    monkeypatch.chdir(tmp_path)
    write_example_data(tmp_path)
    settings = yaml.safe_load((tmp_path / "config.yml").read_text())
    settings["runtime"] = {"n_jobs": jobs, "execution_stage": "full_run"}
    settings["sampling"] = {"training_group_count": 3}
    if balanced:
        settings["sampling"].update(
            strategy="group_balanced", max_samples_per_trait_state_per_group=1,
        )
    settings["model_selection"] = {
        "inner_cv_strategy": "group_kfold", "inner_cv_n_splits": 3,
        "selected_candidate_count": 2, "search_space": {"lambda": [0.01, 0.1]},
    }
    config = AppConfig.model_validate(settings)
    config.preprocess.expression.expression_transform.pseudocount = "auto"
    manifest = build_split_artifacts(config).split_manifest
    with (
        patch.object(cv, "_outer_training_cache", return_value=None),
        patch.object(cv, "InnerPathCache", return_value=None),
    ):
        expected = cv.run_outer_cv(config, manifest)
    with (
        patch.object(cv, "_prepare_source_selection", wraps=cv._prepare_source_selection) as select,
        patch.object(cv, "_train_outer_sample_set", wraps=cv._train_outer_sample_set) as fit,
    ):
        actual = cv.run_outer_cv(config, manifest)
    # Three held-out groups leave the preferred training subset unchanged.
    assert select.call_count == fit.call_count == 4
    assert actual.timing.filter(pl.col("stage") == "training_reuse").height == 2
    # Four distinct outer sets give twelve inner paths but just six training pairs.
    assert actual.timing.filter(pl.col("stage") == "inner_training_reuse").height == 6
    assert actual.model_selection_trials.height == 6 * 3 * 2
    assert actual.timing.filter(pl.col("stage") == "validation_preprocessing").height == 6
    assert actual.oof_predictions["species"].n_unique() == 48
    for field in fields(expected):
        name = field.name
        if name in {"timing", "external_predictors"}:
            continue
        a, b = getattr(expected, name), getattr(actual, name)
        if isinstance(a, pl.DataFrame):
            assert_frame_equal(a, b, check_exact=True)
        elif name == "warnings":
            assert sorted(a) == sorted(b)
        else:
            assert a == b, name


def test_fold_reuse_requires_matching_training_manifest_and_grid() -> None:
    config = AppConfig.model_validate({"runtime": {"n_jobs": 1}})
    assert cv._outer_training_cache(config) is None
    config.sampling.training_group_count = 2
    cache = cv._outer_training_cache(config)
    assert cache is not None
    labels, groups = np.array([0, 1]), np.array(["a", "b"])
    contrasts = np.array(["x", None], dtype=object)
    original = cache.entry(["A", "B"], labels, groups, contrasts)
    assert cache.entry(["A", "B"], labels, groups, contrasts.copy()) is original
    assert cache.entry(["B", "A"], labels, groups, contrasts) is not original
    assert cache.entry(["A", "B"], 1 - labels, groups, contrasts) is not original
    assert cache.entry(["A", "B"], labels, groups[::-1], contrasts) is not original
    assert cache.entry(["A", "B"], labels, groups, None) is not original
    config.model_selection.search_strategy = "random"
    assert cv._outer_training_cache(config) is None


@pytest.mark.parametrize("q", [1., 54., 98.])
def test_outer_and_final_log_screen_matches_complete_transform(q: float) -> None:
    config = AppConfig.model_validate({
        "runtime": {"n_jobs": 1},
        "preprocess": {"expression": {
            "expression_transform": {"method": "log1p", "pseudocount": q},
            "sparse_feature_filter": {
                "enabled": True, "weighting": "split_group_equal",
                "scope": "any_trait", "min_nonzero_fraction": 0.8,
            },
            "ranked_feature_filter": {"method": "none"},
        }},
    })
    groups = np.repeat(np.arange(5), [4, 6, 2, 8, 4])
    labels = np.arange(len(groups)) % 2
    raw = np.zeros((len(groups), 80))
    raw[:, 0] = np.arange(len(groups))
    raw[groups != 2, 1] = 2.
    bound = q * np.expm1(cv._NONZERO_TOLERANCE)
    raw[:, 2:5] = [np.nextafter(bound, 0), bound, np.nextafter(bound, np.inf)]
    raw.flags.writeable = False
    valid = np.random.default_rng(43).random((8, 80))
    names = [str(i) for i in range(80)]
    cols = cv._training_log_columns(config, raw, labels, groups)
    np.testing.assert_array_equal(cols, np.arange(5))
    x, y, features, counts, _ = cv._preprocess_fold_with_counts(
        config, raw, valid, names, y_train=labels, split_groups_train=groups,
    )
    train, selected, scaler, actual = cv._preprocess_train_only_with_counts(
        config, raw, names, y_train=labels, split_groups_train=groups,
    )
    assert selected == features
    assert actual == counts and actual.n_features_before == 80
    np.testing.assert_array_equal(x, train)
    np.testing.assert_array_equal(
        y, cv._transform_target_for_selected_features(config, valid, names, selected, scaler),
    )
    invalid = raw.copy()
    invalid[0, -1] = -1.
    with pytest.raises(cv.CVError, match="non-negative"):
        cv._preprocess_train_only_with_counts(
            config, invalid, names, y_train=labels, split_groups_train=groups,
        )


def test_validation_preserves_matrix_wide_log_fallback_and_validation() -> None:
    config = AppConfig.model_validate({"runtime": {"n_jobs": 1}})
    transform = config.preprocess.expression.expression_transform
    transform.pseudocount = 1e-306
    valid = np.array([[1e-5, 1e6], [120., 1e5]])
    columns = np.array([0])
    expected = cv._apply_expression_transform_for_config(config, valid)[:, columns]
    np.testing.assert_array_equal(cv._transform_outer_validation(config, valid, columns), expected)
    transform.pseudocount = 1.
    valid[0, 1] = -1.
    with pytest.raises(cv.CVError, match="non-negative"):
        cv._transform_outer_validation(config, valid, columns)


def test_refit_mask_uses_full_training_pool_without_filtering_inner_folds() -> None:
    config = AppConfig.model_validate({
        "runtime": {"n_jobs": 1},
        "model_selection": {"inner_cv_strategy": "group_kfold", "inner_cv_n_splits": 3},
        "preprocess": {"expression": {
            "expression_transform": {"method": "log1p", "pseudocount": "auto"},
            "sparse_feature_filter": {
                "enabled": True, "weighting": "split_group_equal",
                "scope": "any_trait", "min_nonzero_fraction": 0.8,
            },
            "ranked_feature_filter": {"method": "none"},
        }},
    })
    groups = np.repeat(np.arange(6), 4)
    labels = np.arange(len(groups)) % 2
    splits = cv._inner_cv_splits(config, labels, groups)
    train = splits[0][0]
    raw = np.zeros((len(groups), 50))
    raw[:, 0] = 1
    # Feature 1 passes the first inner fold but fails on the whole training set.
    raw[train, 1] = 1
    # Feature 2 is positive, but fails after log1p at the fitted tolerance.
    raw[:, 2] = 1e-19
    mask = np.ones(raw.shape[1], dtype=bool)
    inner = cv._inner_positive_screen(config, raw, labels, groups, splits, training_mask=mask)
    assert inner is not None and inner[0, 1] and not mask[1]
    np.testing.assert_array_equal(np.flatnonzero(mask), [0, 2])
    fitted = cv._config_with_fitted_pseudocount(config, 60.)
    with patch.object(cv, "_sparse_feature_indices", wraps=cv._sparse_feature_indices) as filter_:
        _, features, _, counts = cv._preprocess_train_only_with_counts(
            fitted, raw, [str(i) for i in range(50)], y_train=labels,
            split_groups_train=groups, training_mask=mask,
        )
    assert filter_.call_count == 1
    assert filter_.call_args.args[1].shape[1] == 2
    assert features == ["0"] and counts.n_features_before == 50
