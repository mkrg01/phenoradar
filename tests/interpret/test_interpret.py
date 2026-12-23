from __future__ import annotations

import numpy as np
import pytest

import phenoradar.interpret as interpret_mod
from phenoradar.glmnet import GlmnetLogisticRegression
from phenoradar.interpret import (
    InterpretationError,
    ModelFeatureEntry,
    build_interpretation_tables,
)


def _fit_linear_model() -> GlmnetLogisticRegression:
    x = np.array(
        [
            [0.0, 0.0],
            [1.0, 1.0],
            [1.0, 0.0],
            [0.0, 1.0],
        ],
        dtype=float,
    )
    y = np.array([0, 1, 1, 0], dtype=int)
    model = GlmnetLogisticRegression(lambda_=0.01, alpha=0.5)
    model.fit(x, y)
    return model


def test_build_interpretation_tables_requires_non_empty_entries() -> None:
    with pytest.raises(InterpretationError, match="No fitted models"):
        build_interpretation_tables([])


def test_build_interpretation_tables_for_linear_model_outputs_coefficients() -> None:
    model = _fit_linear_model()
    entries = [ModelFeatureEntry(feature_names=["OG2", "OG1"], model=model)]

    artifacts = build_interpretation_tables(entries)

    assert artifacts.feature_importance.height == 2
    assert set(artifacts.feature_importance.select("method").to_series().to_list()) == {
        "coef_abs_l1_norm"
    }
    assert set(artifacts.coefficients.select("method").to_series().to_list()) == {"coef_signed"}
    assert set(artifacts.coefficients.select("reason").to_series().to_list()) == {"NA"}


def test_build_interpretation_tables_summarizes_fold_level_means() -> None:
    fold0_model_a = GlmnetLogisticRegression()
    fold0_model_a.coef_ = np.array([1.0, 0.0], dtype=float)
    fold0_model_b = GlmnetLogisticRegression()
    fold0_model_b.coef_ = np.array([1.0, 0.0], dtype=float)
    fold1_model = GlmnetLogisticRegression()
    fold1_model.coef_ = np.array([0.0, 1.0], dtype=float)

    artifacts = build_interpretation_tables(
        [
            ModelFeatureEntry(feature_names=["OG1", "OG2"], model=fold0_model_a, fold_id="0"),
            ModelFeatureEntry(feature_names=["OG1", "OG2"], model=fold0_model_b, fold_id="0"),
            ModelFeatureEntry(feature_names=["OG1", "OG2"], model=fold1_model, fold_id="1"),
        ]
    )

    importance = {
        row["feature"]: row
        for row in artifacts.feature_importance.sort("feature").iter_rows(named=True)
    }
    assert importance["OG1"]["importance_mean"] == pytest.approx(0.5)
    assert importance["OG2"]["importance_mean"] == pytest.approx(0.5)
    assert importance["OG1"]["n_models"] == 3
    assert importance["OG1"]["n_folds"] == 2
    assert artifacts.feature_importance_by_fold.select("fold_id").unique().height == 2


def test_build_interpretation_tables_warns_when_raw_importance_sum_is_zero() -> None:
    model = _fit_linear_model()
    model.coef_ = np.zeros_like(model.coef_)
    artifacts = build_interpretation_tables(
        [ModelFeatureEntry(feature_names=["OG1", "OG2"], model=model)]
    )

    assert any("zero total raw importance" in warning for warning in artifacts.warnings)


def test_build_interpretation_tables_rejects_importance_width_mismatch() -> None:
    model = _fit_linear_model()
    model.coef_ = np.array([0.1, 0.2, 0.3], dtype=float)

    with pytest.raises(InterpretationError, match="Coefficient vector width"):
        build_interpretation_tables([ModelFeatureEntry(feature_names=["OG1", "OG2"], model=model)])


def test_build_interpretation_tables_rejects_entries_with_no_features() -> None:
    model = _fit_linear_model()

    with pytest.raises(InterpretationError, match="No features were available"):
        build_interpretation_tables([ModelFeatureEntry(feature_names=[], model=model)])


def test_linear_coefficients_returns_none_for_invalid_logistic_coef_shape() -> None:
    model = _fit_linear_model()
    model.coef_ = np.array([[0.1, 0.2]], dtype=float)

    assert interpret_mod._linear_coefficients(model) is None
