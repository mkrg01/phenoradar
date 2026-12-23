"""Model interpretation table builders."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import polars as pl

from phenoradar.glmnet import GlmnetLogisticRegression

_METHOD_COEF_ABS_L1 = "coef_abs_l1_norm"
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
    model: GlmnetLogisticRegression
    fold_id: str = "NA"


@dataclass(frozen=True)
class InterpretationArtifacts:
    """Interpretation tables generated from fitted fold models."""

    feature_importance: pl.DataFrame
    coefficients: pl.DataFrame
    feature_importance_by_fold: pl.DataFrame
    coefficients_by_fold: pl.DataFrame
    warnings: list[str]


def _linear_coefficients(model: GlmnetLogisticRegression) -> np.ndarray | None:
    coef = np.asarray(model.coef_, dtype=float)
    return coef if coef.ndim == 1 else None


def _mean_linear_intercept(models: Sequence[GlmnetLogisticRegression]) -> float | None:
    """Average the intercepts of the fitted models."""
    values = [np.asarray(getattr(model, "intercept_", None), dtype=float) for model in models]
    if not values or any(value.size != 1 or not np.isfinite(value).all() for value in values):
        return None
    return float(np.mean([value.item() for value in values]))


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
    warnings: list[str] = []

    for model_idx, entry in enumerate(entries):
        coefficients = _linear_coefficients(entry.model)
        if coefficients is None or coefficients.shape[0] != len(entry.feature_names):
            raise InterpretationError("Coefficient vector width does not match feature schema")
        raw_importance = np.abs(coefficients)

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

        for feature_name, coefficient_value in zip(
            entry.feature_names,
            coefficients.tolist(),
            strict=True,
        ):
            coefficient_matrix[model_idx, feature_index[feature_name]] = float(coefficient_value)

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
                    "method": _METHOD_COEF_ABS_L1,
                }
            )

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
            "method": [_METHOD_COEF_ABS_L1] * len(all_features),
        }
    ).sort("feature")

    coefficients_by_fold = pl.DataFrame(fold_coefficient_rows).sort(["fold_id", "feature"])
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

    return InterpretationArtifacts(
        feature_importance=feature_importance,
        coefficients=coefficients_df,
        feature_importance_by_fold=feature_importance_by_fold,
        coefficients_by_fold=coefficients_by_fold,
        warnings=warnings,
    )
