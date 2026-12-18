"""Model interpretation table builders."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import polars as pl
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier

from phenoradar.glmnet import GlmnetLogisticRegression

_METHOD_COEF_ABS_L1 = "coef_abs_l1_norm"
_METHOD_IMPORTANCES_L1 = "feature_importances_l1_norm"
LINEAR_SCORE_SCHEMA = {
    "linear_score_kind": pl.String,
    "linear_score_intercept": pl.Float64,
    "linear_score_feature_sum": pl.Float64,
}


class InterpretationError(ValueError):
    """Raised when interpretation table construction fails."""


@dataclass(frozen=True)
class ModelFeatureEntry:
    """One fitted model with its fold-local selected feature schema."""

    feature_names: list[str]
    model: GlmnetLogisticRegression | CalibratedClassifierCV | RandomForestClassifier
    fold_id: str = "NA"


@dataclass(frozen=True)
class InterpretationArtifacts:
    """Interpretation tables generated from fitted fold models."""

    feature_importance: pl.DataFrame
    coefficients: pl.DataFrame
    feature_importance_by_fold: pl.DataFrame
    coefficients_by_fold: pl.DataFrame
    warnings: list[str]


def _linear_coefficients(
    model: GlmnetLogisticRegression | CalibratedClassifierCV | RandomForestClassifier,
) -> np.ndarray | None:
    if isinstance(model, GlmnetLogisticRegression):
        coef = np.asarray(model.coef_, dtype=float)
        if coef.ndim != 1:
            return None
        return coef

    if isinstance(model, CalibratedClassifierCV):
        calibrated = getattr(model, "calibrated_classifiers_", None)
        if not isinstance(calibrated, list) or not calibrated:
            return None
        coef_list: list[np.ndarray] = []
        for calibrated_model in calibrated:
            estimator = getattr(calibrated_model, "estimator", None)
            if estimator is None or not hasattr(estimator, "coef_"):
                return None
            coef = np.asarray(estimator.coef_, dtype=float)
            if coef.ndim != 2 or coef.shape[0] < 1:
                return None
            coef_list.append(np.asarray(coef[0], dtype=float))
        return np.asarray(np.mean(np.vstack(coef_list), axis=0), dtype=float)

    return None


def _mean_linear_intercept(
    models: Sequence[GlmnetLogisticRegression | CalibratedClassifierCV | RandomForestClassifier],
) -> float | None:
    """Average intercepts in the same order as the linear coefficients."""
    intercepts: list[float] = []
    for model in models:
        if isinstance(model, GlmnetLogisticRegression):
            estimators = [model]
        elif isinstance(model, CalibratedClassifierCV):
            estimators = [
                member.estimator for member in getattr(model, "calibrated_classifiers_", ())
            ]
        else:
            return None
        values = [np.asarray(getattr(estimator, "intercept_", None), dtype=float)
                  for estimator in estimators]
        if not values or any(value.size != 1 or not np.isfinite(value).all() for value in values):
            return None
        intercepts.append(float(np.mean([value.item() for value in values])))
    return float(np.mean(intercepts)) if intercepts else None


def _raw_importance(
    model: GlmnetLogisticRegression | CalibratedClassifierCV | RandomForestClassifier,
) -> np.ndarray:
    linear_coef = _linear_coefficients(model)
    if linear_coef is not None:
        return np.asarray(np.abs(linear_coef), dtype=float)
    if isinstance(model, RandomForestClassifier):
        return np.asarray(model.feature_importances_, dtype=float)
    raise InterpretationError("Unsupported fitted model for importance extraction")


def _importance_method(
    model: GlmnetLogisticRegression | CalibratedClassifierCV | RandomForestClassifier,
) -> str:
    if isinstance(model, RandomForestClassifier):
        return _METHOD_IMPORTANCES_L1
    return _METHOD_COEF_ABS_L1


def build_interpretation_tables(entries: list[ModelFeatureEntry]) -> InterpretationArtifacts:
    """Build feature importance and coefficients tables."""
    if not entries:
        raise InterpretationError("No fitted models were provided for interpretation")

    all_features = sorted(
        {
            feature
            for entry in entries
            for feature in entry.feature_names
        }
    )
    if not all_features:
        raise InterpretationError("No features were available for interpretation")

    feature_index = {feature: idx for idx, feature in enumerate(all_features)}
    n_models = len(entries)
    importance_matrix = np.zeros((n_models, len(all_features)), dtype=float)
    coefficient_matrix = np.zeros((n_models, len(all_features)), dtype=float)
    coefficient_supported = True
    warnings: list[str] = []
    methods: set[str] = set()

    for model_idx, entry in enumerate(entries):
        raw_importance = _raw_importance(entry.model)
        if raw_importance.shape[0] != len(entry.feature_names):
            raise InterpretationError("Importance vector width does not match feature schema")
        methods.add(_importance_method(entry.model))

        norm_denominator = float(np.sum(raw_importance))
        if np.isclose(norm_denominator, 0.0):
            normalized_importance = np.zeros_like(raw_importance, dtype=float)
            warnings.append(
                f"Model index {model_idx} produced zero total raw importance; "
                "emitted zero normalized importances"
            )
        else:
            normalized_importance = np.asarray(raw_importance / norm_denominator, dtype=float)

        for feature_name, importance_value in zip(
            entry.feature_names,
            normalized_importance.tolist(),
            strict=True,
        ):
            importance_matrix[model_idx, feature_index[feature_name]] = float(importance_value)

        linear_coefficients = _linear_coefficients(entry.model)
        if linear_coefficients is None:
            coefficient_supported = False
            continue
        if linear_coefficients.shape[0] != len(entry.feature_names):
            raise InterpretationError("Coefficient vector width does not match feature schema")
        for feature_name, coefficient_value in zip(
            entry.feature_names,
            linear_coefficients.tolist(),
            strict=True,
        ):
            coefficient_matrix[model_idx, feature_index[feature_name]] = float(coefficient_value)

    if len(methods) != 1:
        raise InterpretationError(
            "Mixed model families are not supported in one interpretation set"
        )
    importance_method = next(iter(methods))

    fold_ids = [str(entry.fold_id) for entry in entries]
    unique_fold_ids = sorted(
        set(fold_ids),
        key=lambda value: (0, int(value)) if value.isdigit() else (1, value),
    )
    fold_importance_rows: list[dict[str, float | int | str]] = []
    fold_coefficient_rows: list[dict[str, float | int | str | None]] = []
    fold_importance_matrix = np.zeros((len(unique_fold_ids), len(all_features)), dtype=float)
    fold_coefficient_matrix = np.zeros((len(unique_fold_ids), len(all_features)), dtype=float)
    for fold_idx, fold_id in enumerate(unique_fold_ids):
        model_mask = np.array([entry_fold_id == fold_id for entry_fold_id in fold_ids], dtype=bool)
        fold_importance = np.mean(importance_matrix[model_mask, :], axis=0)
        fold_importance_matrix[fold_idx, :] = fold_importance
        fold_model_count = int(np.count_nonzero(model_mask))
        for feature_name, importance_value in zip(
            all_features,
            fold_importance.tolist(),
            strict=True,
        ):
            fold_importance_rows.append(
                {
                    "fold_id": fold_id,
                    "feature": feature_name,
                    "importance_mean": float(importance_value),
                    "n_models": fold_model_count,
                    "method": importance_method,
                }
            )

        if coefficient_supported:
            fold_coefficient = np.mean(coefficient_matrix[model_mask, :], axis=0)
            fold_coefficient_matrix[fold_idx, :] = fold_coefficient
            for feature_name, coefficient_value in zip(
                all_features,
                fold_coefficient.tolist(),
                strict=True,
            ):
                fold_coefficient_rows.append(
                    {
                        "fold_id": fold_id,
                        "feature": feature_name,
                        "coef_mean": float(coefficient_value),
                        "n_models": fold_model_count,
                        "method": "coef_signed",
                        "reason": "NA",
                    }
                )
        else:
            for feature_name in all_features:
                fold_coefficient_rows.append(
                    {
                        "fold_id": fold_id,
                        "feature": feature_name,
                        "coef_mean": None,
                        "n_models": fold_model_count,
                        "method": "NA",
                        "reason": "unsupported_model_non_linear",
                    }
                )

    importance_mean = np.mean(fold_importance_matrix, axis=0)
    importance_std = np.std(fold_importance_matrix, axis=0)
    feature_importance_by_fold = pl.DataFrame(fold_importance_rows).sort(["fold_id", "feature"])
    feature_importance = pl.DataFrame(
        {
            "feature": all_features,
            "importance_mean": importance_mean.astype(float, copy=False).tolist(),
            "importance_std": importance_std.astype(float, copy=False).tolist(),
            "n_models": [n_models] * len(all_features),
            "n_folds": [len(unique_fold_ids)] * len(all_features),
            "method": [importance_method] * len(all_features),
        }
    ).sort("feature")

    coefficients_df: pl.DataFrame
    coefficients_by_fold = pl.DataFrame(fold_coefficient_rows).sort(["fold_id", "feature"])
    if coefficient_supported:
        coefficients_df = pl.DataFrame(
            {
                "feature": all_features,
                "coef_mean": np.mean(fold_coefficient_matrix, axis=0)
                .astype(float, copy=False)
                .tolist(),
                "coef_std": np.std(fold_coefficient_matrix, axis=0)
                .astype(float, copy=False)
                .tolist(),
                "n_models": [n_models] * len(all_features),
                "n_folds": [len(unique_fold_ids)] * len(all_features),
                "method": ["coef_signed"] * len(all_features),
                "reason": ["NA"] * len(all_features),
            }
        ).sort("feature")
    else:
        coefficients_df = pl.DataFrame(
            {
                "feature": all_features,
                "coef_mean": [None] * len(all_features),
                "coef_std": [None] * len(all_features),
                "n_models": [n_models] * len(all_features),
                "n_folds": [len(unique_fold_ids)] * len(all_features),
                "method": ["NA"] * len(all_features),
                "reason": ["unsupported_model_non_linear"] * len(all_features),
            }
        ).sort("feature")

    return InterpretationArtifacts(
        feature_importance=feature_importance,
        coefficients=coefficients_df,
        feature_importance_by_fold=feature_importance_by_fold,
        coefficients_by_fold=coefficients_by_fold,
        warnings=warnings,
    )
