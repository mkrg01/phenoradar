"""Regression checks for group-wise log1p screening and raw observation reuse."""

from dataclasses import fields
from pathlib import Path
from unittest.mock import patch

import numpy as np
from polars.testing import assert_frame_equal

import phenoradar.cv as cv
from phenoradar.config import AppConfig
from phenoradar.og_expression_figures import read_og_expression


def test_automatic_log_screen_matches_full_transform() -> None:
    config = AppConfig.model_validate({
        "runtime": {"n_jobs": 1},
        "model_selection": {"inner_cv_strategy": "group_kfold", "inner_cv_n_splits": 4},
        "preprocess": {"expression": {
            "expression_transform": {"method": "log1p", "pseudocount": "auto"},
            "sparse_feature_filter": {
                "enabled": True, "weighting": "split_group_equal",
                "scope": "any_trait", "min_nonzero_fraction": 0.8,
            },
            "ranked_feature_filter": {"method": "none"},
        }},
    })
    groups = np.repeat(np.arange(6), [4, 8, 10, 6, 4, 10])
    labels = np.arange(groups.size) % 2
    labels[groups == 1] = 0
    counts = np.arange(10_000, 10_000 + groups.size)
    splits = cv._inner_cv_splits(config, labels, groups)
    raw = np.zeros((groups.size, 50))
    raw[:, 0] = np.arange(1, groups.size + 1)
    raw[groups != 2, 1] = 1
    # These positive values straddle the transformed nonzero tolerance.
    for i, (train, _, _) in enumerate(splits):
        q = cv._fit_expression_pseudocount(counts[train])
        value = q * np.expm1(cv._NONZERO_TOLERANCE)
        raw[:, 2 + 3*i:5 + 3*i] = [np.nextafter(value, 0), value, np.nextafter(value, np.inf)]
    raw.flags.writeable = False
    masks = cv._inner_positive_screen(config, raw, labels, groups, splits)
    assert masks is not None and np.all(masks.sum(axis=1) < raw.shape[1] / 2)
    held_out = splits[0][1]
    changed = raw.copy()
    changed[held_out] = 1e5
    changed_labels = labels.copy()
    changed_labels[held_out] = 1 - changed_labels[held_out]
    other = cv._inner_positive_screen(config, changed, changed_labels, groups, splits)
    assert other is not None
    np.testing.assert_array_equal(masks[0], other[0])

    def prepare() -> list[cv.InnerCvPreprocessedFold]:
        return cv._build_inner_cv_preprocessed_folds(
            config=config, x_source_raw=raw, y_source=labels, groups_source=groups,
            contrast_groups_source=groups, og_counts_source=counts,
            feature_names=[f"f{i}" for i in range(raw.shape[1])],
        )

    with patch.object(cv, "_inner_positive_screen", return_value=None):
        original = prepare()
    for a, b in zip(original, prepare(), strict=True):
        for field in fields(a):
            np.testing.assert_array_equal(getattr(a, field.name), getattr(b, field.name))


def test_borrow_only_identity_sample() -> None:
    x = np.arange(24.0).reshape(4, 6)
    assert cv._sampled_matrix(x, np.arange(4)) is x
    for rows in (np.array([1, 2]), np.array([1, 3, 2, 0]), np.array([1, 1, 2, 0])):
        np.testing.assert_array_equal(cv._sampled_matrix(x, rows), x[rows, :])


def test_cached_og_diagnostics_preserve_absent_and_zero(tmp_path: Path) -> None:
    source = tmp_path / "expression.tsv"
    source.write_text(
        "species\torthogroup\ttpm\na\tf\t1.5\na\tf\t0.5\nb\tg\t0\nc\tg\t1\n"
    )
    config = AppConfig.model_validate({
        "runtime": {"n_jobs": 1}, "dataset": {"orthogroup_tpm": {"path": str(source)}},
    })
    species, features = ["a", "b"], ["f", "g"]
    expected = read_og_expression(config, species, features)
    with cv.RunExpressionCache(cache_directory=tmp_path / "cache") as cache:
        builder = cache.get_builder(config)
        builder.cache_species(species)
    assert builder.cached_observations(["c"], features) is None
    with patch.object(cv.ExpressionMatrixBuilder, "_normalized_rows_for_species",
                      side_effect=AssertionError("unexpected TSV rescan")):
        actual = read_og_expression(config, species, features, expression_builder=builder)
    assert_frame_equal(expected.sort("species"), actual.sort("species"), check_exact=True)
    assert actual.sort("species").rows() == [("a", "f", 2.0), ("b", "g", 0.0)]
