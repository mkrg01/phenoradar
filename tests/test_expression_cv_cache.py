"""Checks for training gathers, inner paths and misclassification evidence."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import patch

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

import phenoradar.cv as cv
import phenoradar.expression_cv_cache as cache
from phenoradar.config import AppConfig
from phenoradar.glmnet import GlmnetLogisticRegression


@pytest.mark.parametrize("clip", [True, False])
@pytest.mark.parametrize("order", ["C", "F"])
def test_private_scaling_reuses_storage_and_keeps_unscaled_bounds(
    clip: bool, order: str,
) -> None:
    config = AppConfig.model_validate({"runtime": {"n_jobs": 1}})
    config.preprocess.expression.feature_scaling.clip_to_training_range = clip
    raw = np.array([[2., 4.], [9., 4.], [7., 4.]], order=order)
    target = np.array([[12., 3.], [0., 5.]])
    work = raw.copy(order="K")
    expected = cv.StandardScaler().fit(raw)
    result, valid, scaler = cv.fit_feature_scaling(
        config, work, target, consume_training_matrix=True,
    )
    assert np.shares_memory(work, result) and result.strides == raw.strides
    np.testing.assert_array_equal(result, expected.transform(raw))
    bounds = raw.min(axis=0), raw.max(axis=0)
    np.testing.assert_array_equal(
        valid, expected.transform(np.clip(target, *bounds) if clip else target)
    )
    np.testing.assert_array_equal(target, [[12., 3.], [0., 5.]])
    if clip:
        assert isinstance(scaler, cv.TrainingRangeScaler)
        np.testing.assert_array_equal(scaler.minimum, bounds[0])
        np.testing.assert_array_equal(scaler.maximum, bounds[1])


@pytest.mark.parametrize("case", ["default", "readonly", "overlap", "neutral"])
def test_scaling_preserves_shared_or_protected_inputs(case: str) -> None:
    config = AppConfig.model_validate({"runtime": {"n_jobs": 1}})
    train = np.array([[5., 8.], [1., 2.], [4., 3.]])
    if case == "readonly":
        train.flags.writeable = False
    if case == "neutral":
        config.preprocess.expression.missing_expression.method = "neutral"
        train[0, 0] = np.nan
    original = train.copy()
    target = train[:1] if case == "overlap" else np.empty((0, 2))
    result, valid, _ = cv.fit_feature_scaling(
        config, train, target, consume_training_matrix=case != "default",
    )
    assert not np.shares_memory(train, result)
    np.testing.assert_array_equal(train, original)
    np.testing.assert_array_equal(valid, result[:len(target)])
    if case == "neutral":
        assert result[0, 0] == 0.


def test_training_gather_keeps_order_and_only_uses_local_prevalence() -> None:
    config = AppConfig.model_validate({
        "runtime": {"n_jobs": 1},
        "model_selection": {"inner_cv_strategy": "group_kfold", "inner_cv_n_splits": 3},
        "preprocess": {"expression": {
            "expression_transform": {"method": "log1p", "pseudocount": "auto"},
            "sparse_feature_filter": {
                "enabled": True, "scope": "any_trait",
                "weighting": "split_group_equal", "min_nonzero_fraction": 0.8,
            },
            "ranked_feature_filter": {"method": "none"},
        }},
    })
    groups = np.repeat(np.arange(6), 4)
    y = np.arange(len(groups)) % 2
    splits = cv._inner_cv_splits(config, y, groups)
    rows = np.random.default_rng(29).permutation(30)[:24]
    matrix = np.full((30, 64), 1e5)
    matrix[rows] = 0
    matrix[rows, 27] = np.arange(1., 25.)
    matrix[rows[splits[0][0]], 3] = 1.
    matrix[rows, 7] = 1e-20
    matrix.flags.writeable = False
    positive = cache.positive_mask(matrix)
    assert positive is not None and not positive.flags.writeable
    view = cache.ExpressionRows(matrix, rows, positive, cache.InnerPathCache())
    names = [f"og{i}" for i in range(64)]
    counts = np.arange(100, 124)

    def prepare(x: np.ndarray | cache.ExpressionRows, mask: np.ndarray):
        return cv._build_inner_cv_preprocessed_folds(
            config=config, x_source_raw=x, y_source=y, groups_source=groups,
            contrast_groups_source=None, feature_names=names, og_counts_source=counts,
            training_mask=mask,
        )

    old_mask, new_mask = np.ones((2, 64), dtype=bool)
    expected = prepare(matrix[rows], old_mask)
    with patch.object(view, "full", side_effect=AssertionError("unexpected full slice")):
        actual = prepare(view, new_mask)
        np.testing.assert_array_equal(old_mask, new_mask)
        # The first inner fold keeps OG3 even though the full training set drops it.
        assert not new_mask[3] and actual[0].x_train.shape[1] == 2
        for a, b in zip(expected, actual, strict=True):
            assert b.training_key is not None
            np.testing.assert_array_equal(a.x_train, b.x_train)
            np.testing.assert_array_equal(a.x_valid, b.x_valid)
        repeat = np.array([3, 1, 3, 0])
        sub = cv._sampled_matrix(view, repeat)
        cols = np.array([27, 3, 27, 50])
        np.testing.assert_array_equal(cv._training_values(sub, cols), matrix[rows[repeat]][:, cols])


def test_budget_and_invalid_values_fall_back(monkeypatch: pytest.MonkeyPatch) -> None:
    raw = np.array([[1., 0.], [0., 1.]])
    for value in (-1., np.nan, np.inf):
        assert cache.positive_mask(np.array([[value]])) is None
    monkeypatch.setattr(cache, "_MAX_POSITIVE_BYTES", 1)
    monkeypatch.setattr(cache, "_MAX_PATH_BYTES", 1)
    assert cache.positive_mask(raw) is None
    paths = cache.InnerPathCache()
    view = cache.ExpressionRows(raw, np.array([1, 0]), None, paths)
    np.testing.assert_array_equal(cv._training_values(view), raw[::-1])
    for _ in range(2):
        _, reused = paths.get_or_fit((1,), 10, 1, lambda: [GlmnetLogisticRegression()])
        assert not reused


def test_inner_path_requires_identical_order_values_weights_and_features() -> None:
    rows, labels = np.arange(4), np.array([0, 0, 1, 1])
    weights, names = np.ones(4), ["first", "last"]
    x = np.arange(8., dtype=float).reshape(4, 2)
    key = cache.training_key(rows, names, x, labels, weights, 1.)
    assert key == cache.training_key(rows.copy(), names, x.copy(), labels, weights, 1.)
    for changed in (
        (rows[::-1], names, x, labels, weights, 1.),
        (rows, names[::-1], x, labels, weights, 1.),
        (rows, names, np.nextafter(x, np.inf), labels, weights, 1.),
        (rows, names, x, labels[::-1], weights, 1.),
        (rows, names, x, labels, None, 1.),
        (rows, names, x, labels, weights, 2.),
    ):
        assert key != cache.training_key(*changed)


@pytest.mark.parametrize("size", [1, 31, 32, 33, 65])
@pytest.mark.parametrize("order", ["C", "F"])
def test_row_batches_preserve_feature_order_and_layout(size: int, order: str) -> None:
    matrix = np.arange(70 * 13., dtype=float).reshape(70, 13).copy(order=order)
    matrix[0, 0] = np.nan
    matrix.flags.writeable = False
    rows = np.arange(size)[::-1] % 37
    cols = np.arange(matrix.shape[1])
    for columns in (cols, cols[::-1], cols[::2], cols % 5):
        expected = matrix.T[np.ix_(columns, rows)].T
        actual = cv._feature_values(matrix, columns, rows, after_selection=True)
        assert actual.strides == expected.strides
        assert actual.tobytes() == expected.tobytes()
        assert not np.shares_memory(actual, matrix)


@pytest.mark.parametrize("limit,balanced", [(10, False), (10, True), (None, False)])
def test_inner_plan_only_hashes_possible_repeats(
    monkeypatch: pytest.MonkeyPatch, limit: int | None, balanced: bool,
) -> None:
    config = AppConfig.model_validate({
        "runtime": {"n_jobs": 1},
        "sampling": {
            "training_group_count": limit,
            "strategy": "group_balanced" if balanced else "all_samples",
        },
        "model_selection": {"inner_cv_strategy": "group_kfold", "inner_cv_n_splits": 5},
        "preprocess": {"expression": {
            "expression_transform": {"method": "log1p", "pseudocount": 1.},
            "sparse_feature_filter": {"enabled": False},
            "ranked_feature_filter": {"method": "none"},
        }},
    })
    species = [f"s{i:02d}" for i in range(22)]
    groups = np.array([f"g{i // 2:02d}" for i in range(22)])
    labels = np.arange(22) % 2
    matrix = np.arange(44., dtype=float).reshape(22, 2)
    raw = cv.OuterCvMatrixCache(
        matrix, matrix[:0], ["x", "y"], {s: i for i, s in enumerate(species)}, {},
    )
    frames = []
    for fold, excluded in (("a", 10), ("b", 9), ("c", 10)):
        frames.append(pl.DataFrame({
            "species": species, "label": labels, "group_id": groups,
            "pool": "train", "fold_id": fold,
        }).filter(pl.col("group_id") != f"g{excluded:02d}"))
    manifest = pl.concat(frames).reverse()
    ids = ["a", "b", "c"] if limit is not None else ["a", "b"]
    plan = cv._repeated_inner_rows(config, manifest, raw, ids)
    # When subsampling, folds a and c share one fit. Only one inner split excludes
    # the group that differs between a and b.
    assert plan is not None and len(plan) == 1
    paths = cache.InnerPathCache(plan)
    rows = np.arange(20)
    view = cache.ExpressionRows(matrix, rows, None, paths)
    with patch.object(cv, "training_key", wraps=cv.training_key) as key:
        folds = cv._build_inner_cv_preprocessed_folds(
            config=config, x_source_raw=view, y_source=labels[rows],
            groups_source=groups[rows], contrast_groups_source=None, feature_names=["x", "y"],
        )
        assert key.call_count == 1
        assert sum(f.training_key is not None for f in folds) == 1
        assert not paths.may_repeat(key.call_args.args[0][::-1])
    config.sampling.training_group_count = 5
    assert cv._repeated_inner_rows(config, manifest, raw, ids) is None
    config.sampling.training_group_count = 10
    monkeypatch.setattr(cv, "_MAX_INNER_PLAN_BYTES", 1)
    assert cv._repeated_inner_rows(config, manifest, raw, ids) is None
    assert cache.InnerPathCache().may_repeat(rows)
    assert not cache.InnerPathCache(frozenset()).may_repeat(rows)


def test_concurrent_path_failure_reaches_all_waiters() -> None:
    started, release = Event(), Event()
    paths = cache.InnerPathCache()

    def fail() -> list[GlmnetLogisticRegression]:
        started.set()
        assert release.wait(10)
        raise ValueError("fit failed")

    with ThreadPoolExecutor(2) as pool:
        owner = pool.submit(paths.get_or_fit, (1,), 2, 1, fail)
        assert started.wait(10)
        other = pool.submit(paths.get_or_fit, (1,), 2, 1, lambda: [])
        release.set()
        for task in (owner, other):
            with pytest.raises(ValueError, match="fit failed"):
                task.result(timeout=10)


def test_evidence_uses_only_error_rows_and_model_columns_and_preserves_ties() -> None:
    config = AppConfig.model_validate({
        "runtime": {"n_jobs": 1},
        "preprocess": {"expression": {
            "expression_transform": {"method": "log1p", "pseudocount": 1.},
            "feature_scaling": {"method": "none"},
        }},
    })
    model = GlmnetLogisticRegression()
    model.coef_ = np.array([1., -1., 0.])
    model.intercept_ = 0.
    raw = np.arange(24., dtype=float).reshape(4, 6)
    rows = np.array([3, 0, 2])
    view = cache.ExpressionRows(raw, rows, cache.positive_mask(raw), cache.InnerPathCache())
    valid = np.ones((5, 6))
    valid[4, [0, 3]] = 4.
    with (
        patch.object(cv, "_apply_expression_transform_for_config",
                     wraps=cv._apply_expression_transform_for_config) as transform,
        patch.object(view, "full", side_effect=AssertionError("unexpected full slice")),
    ):
        species, features, refs, warnings = cv._build_cv_species_evidence(
            config=config, fold_id="f",
            model_entries=[cv.FinalModelEntry(["z", "a", "x"], None, model)],
            feature_names=["z", "k", "b", "a", "x", "c"],
            train_species=["t1", "t2", "t3"], valid_species=list("ABCDE"),
            valid_group_ids=["other"] * 5, y_train=np.array([1, 0, 1]),
            y_valid=np.array([0, 1, 1, 0, 1]), x_train_raw=view, x_valid_raw=valid,
            reference_indices=np.array([0, 2]), mean_prob=np.array([.1, .1, .9, .1, .1]),
            uncertainty_std=None, fixed_threshold=.5, top_features=1,
        )
    assert not warnings and species.height == 2
    assert [call.args[1].shape for call in transform.call_args_list] == [(2, 3), (2, 1)]
    assert features["feature"].to_list() == ["a", "a"]
    assert_frame_equal(
        refs.select("target_species", "species", "tpm", "model_input"),
        pl.DataFrame({
            "target_species": ["B", "B", "E", "E"],
            "species": ["t1", "t3", "t1", "t3"],
            "tpm": [21., 15.] * 2,
            "model_input": np.log1p([21., 15.] * 2),
        }), check_exact=True,
    )


def test_cached_paths_separate_solver_settings_and_rescore_each_holdout() -> None:
    config = AppConfig.model_validate({
        "runtime": {"n_jobs": 4}, "model_selection": {"selection_metric": "log_loss"},
    })
    y = np.tile([0, 1], 12)
    x = np.column_stack((y, np.arange(y.size) % 3)).astype(float)
    key = cache.training_key(np.arange(len(y)), ["a", "b"], x, y, None, 1.)
    folds = [
        cv.InnerCvPreprocessedFold(
            inner_fold_id=str(i), x_train=x, y_train=y, x_valid=x[:6],
            y_valid=np.abs(y[:6] - i), sample_weight=None, training_key=key,
        )
        for i in [0, 1]
    ]
    candidates = [
        cv.Candidate(i, {"alpha": alpha, "lambda": strength})
        for i, (alpha, strength) in enumerate([(0.2, 0.1), (0.2, 0.01), (0.9, 0.1)])
    ]

    def score(paths: cache.InnerPathCache | None):
        return cv._score_glmnet_paths(
            config=config, training_scope_id="outer_fold_1", source_sample_set_id=0,
            candidates=candidates, preprocessed_folds=folds, progress_callback=None,
            timing_recorder=None, inner_cache=paths,
        )

    expected = score(None)
    with patch.object(cv, "fit_glmnet_path", wraps=cv.fit_glmnet_path) as fit:
        result = score(cache.InnerPathCache())
    assert fit.call_count == 2 and result == expected
    for _, rows in result:
        assert rows[0]["metric_value"] != rows[1]["metric_value"]
