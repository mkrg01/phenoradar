"""Local evidence for external test errors and predicted-positive inference species."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import polars as pl

from phenoradar.abstention import prediction_label_expr
from phenoradar.config import AppConfig
from phenoradar.cv import (
    _CONTEXTUAL_EXPRESSION_TRANSFORMS,
    CVError,
    ExpressionMatrixBuilder,
    FinalModelEntry,
    FinalRefitArtifacts,
    FittedEstimator,
    OuterPredictionContext,
    _apply_expression_transform_for_config,
    _compact_prediction_entry,
    _config_with_fitted_pseudocount,
    _evidence_input_row,
    _evidence_model_inputs,
    apply_expression_transform,
    predict_external_cv_members,
)
from phenoradar.glmnet import GlmnetLogisticRegression
from phenoradar.interpret import LINEAR_SCORE_SCHEMA, _linear_coefficients, _mean_linear_intercept
from phenoradar.local_evidence import iter_top_contributions
from phenoradar.missing_expression import mark_expression_observations


class CandidateEvidenceError(ValueError):
    """Raised when candidate-evidence artifacts cannot be constructed."""


@dataclass(frozen=True)
class CandidateEvidenceArtifacts:
    """Tables required to render local evidence for the selected species."""

    candidates: pl.DataFrame
    features: pl.DataFrame
    reference_expression: pl.DataFrame
    cross_fold_predictions: pl.DataFrame
    warnings: list[str]


_CANDIDATE_SCHEMA = {
    "species": pl.String,
    "prob": pl.Float64,
    "family": pl.String,
    "n_models": pl.Int64,
    **LINEAR_SCORE_SCHEMA,
}
_FEATURE_SCHEMA = {
    "species": pl.String,
    "feature": pl.String,
    "local_rank": pl.Int64,
    "contribution_mean": pl.Float64,
    "contribution_mean_abs": pl.Float64,
    "contribution_min": pl.Float64,
    "contribution_max": pl.Float64,
    "candidate_tpm": pl.Float64,
    "candidate_log2_tpm_plus1": pl.Float64,
    "n_models": pl.Int64,
}
_REFERENCE_SCHEMA = {
    "species": pl.String,
    "label": pl.Int64,
    "feature": pl.String,
    "tpm": pl.Float64,
    "log2_tpm_plus1": pl.Float64,
}
_CROSS_FOLD_SCHEMA = {
    "fold_id": pl.String,
    "species": pl.String,
    "prob": pl.Float64,
}
_NONZERO_TOLERANCE = 1e-12


def _empty_artifacts(
    *, warnings: list[str], reference_expression: pl.DataFrame | None = None
) -> CandidateEvidenceArtifacts:
    return CandidateEvidenceArtifacts(
        candidates=pl.DataFrame(schema=_CANDIDATE_SCHEMA),
        features=pl.DataFrame(schema=_FEATURE_SCHEMA),
        reference_expression=(
            pl.DataFrame(schema=_REFERENCE_SCHEMA)
            if reference_expression is None else reference_expression
        ),
        cross_fold_predictions=pl.DataFrame(schema=_CROSS_FOLD_SCHEMA),
        warnings=warnings,
    )


def _require_columns(frame: pl.DataFrame, required: set[str], context: str) -> None:
    missing = sorted(required - set(frame.columns))
    if missing:
        raise CandidateEvidenceError(
            f"{context} is missing required column(s): {', '.join(missing)}"
        )


def _with_linear_score_summary(
    candidates: pl.DataFrame,
    feature_sums: list[tuple[str, float]],
    models: list[FittedEstimator],
) -> pl.DataFrame:
    scores = pl.DataFrame(
        feature_sums, schema={"species": pl.String, "linear_score_feature_sum": pl.Float64},
        orient="row",
    )
    score_kind = "log_odds" if isinstance(models[0], GlmnetLogisticRegression) else "decision_score"
    return candidates.join(scores, how="left", on="species", maintain_order="left").with_columns(
        pl.lit(len(models), dtype=pl.Int64).alias("n_models"),
        pl.lit(score_kind).alias("linear_score_kind"),
        pl.lit(_mean_linear_intercept(models), dtype=pl.Float64).alias("linear_score_intercept"),
    )


def _positive_candidates(pred_inference: pl.DataFrame) -> pl.DataFrame:
    if pred_inference.is_empty():
        return pl.DataFrame(schema={
            "species": pl.String, "prob": pl.Float64, "pred_label_fixed_threshold": pl.Int64,
        })
    _require_columns(
        pred_inference,
        {"species", "prob", "pred_label_fixed_threshold"},
        "prediction_inference.tsv",
    )
    return (
        pred_inference.select(
            pl.col("species").cast(pl.String, strict=False).str.strip_chars().alias("species"),
            pl.col("prob").cast(pl.Float64, strict=False).alias("prob"),
            prediction_label_expr(pred_inference)
            .cast(pl.Int64, strict=False)
            .alias("pred_label_fixed_threshold"),
        )
        .filter(
            pl.col("species").is_not_null()
            & (pl.col("species") != "")
            & pl.col("prob").is_not_null()
            & pl.col("prob").is_finite()
            & (pl.col("pred_label_fixed_threshold") == 1)
        )
        .unique("species")
        .sort(["prob", "species"], descending=[True, False])
    )


def _external_error_targets(predictions: pl.DataFrame) -> pl.DataFrame:
    """Use fixed-threshold errors, matching the CV species evidence policy."""
    if predictions.is_empty():
        return predictions
    _require_columns(
        predictions, {"species", "prob", "true_label", "pred_label_fixed_threshold"},
        "prediction_external_test.tsv",
    )
    decision_status = (
        pl.col("decision_status") if "decision_status" in predictions.columns
        else pl.lit("accepted").alias("decision_status")
    )
    return (
        predictions.select(
            "species", "prob", "true_label", decision_status,
            pl.col("pred_label_fixed_threshold").alias("pred_label"),
        )
        .filter(
            pl.col("true_label").is_in([0, 1])
            & pl.col("pred_label").is_in([0, 1])
            & (pl.col("true_label") != pl.col("pred_label"))
            & pl.col("prob").is_finite()
        )
        .with_columns(
            pl.when(pl.col("true_label") == 1).then(pl.lit("FN")).otherwise(pl.lit("FP"))
            .alias("confusion_group"),
            (
                -pl.when(pl.col("true_label") == 1).then(pl.col("prob"))
                .otherwise(1 - pl.col("prob")).clip(1e-15, 1.0).log()
            ).alias("log_loss"),
        )
        .sort(["confusion_group", "log_loss", "species"], descending=[False, True, False])
    )


def _known_species(split_manifest: pl.DataFrame) -> pl.DataFrame:
    _require_columns(split_manifest, {"species", "pool", "label"}, "split_manifest.tsv")
    known = (
        split_manifest.filter(pl.col("pool").is_in(["train", "validation"]))
        .select(
            pl.col("species").cast(pl.String, strict=False).str.strip_chars().alias("species"),
            pl.col("label").cast(pl.Int64, strict=False).alias("label"),
        )
        .drop_nulls(["species", "label"])
        .unique()
        .sort("species")
    )
    inconsistent = known.group_by("species").agg(pl.col("label").n_unique().alias("n_labels"))
    if inconsistent.filter(pl.col("n_labels") != 1).height > 0:
        raise CandidateEvidenceError(
            "split_manifest.tsv assigns inconsistent labels to a reference species"
        )
    return known.unique("species").sort("species")


def _candidate_family_metadata(
    config: AppConfig,
    candidates: pl.DataFrame,
) -> tuple[pl.DataFrame, list[str]]:
    warnings: list[str] = []
    try:
        metadata = pl.read_csv(Path(config.dataset.metadata.path), separator="\t")
    except FileNotFoundError as exc:
        raise CandidateEvidenceError(
            f"Metadata file not found for candidate evidence: {config.dataset.metadata.path}"
        ) from exc
    except Exception as exc:
        raise CandidateEvidenceError(
            f"Failed to read metadata TSV for candidate evidence: {config.dataset.metadata.path}"
        ) from exc

    sample_id_col = config.dataset.metadata.sample_id_col
    _require_columns(metadata, {sample_id_col}, "metadata TSV")
    if "family" not in metadata.columns:
        warnings.append(
            "Candidate evidence metadata has no family column; "
            "family labels were emitted as unassigned"
        )
        family_expr = pl.lit(None, dtype=pl.String).alias("family")
    else:
        family_expr = pl.col("family").cast(pl.String, strict=False).str.strip_chars()

    family = (
        metadata.select(
            pl.col(sample_id_col).cast(pl.String, strict=False).str.strip_chars().alias("species"),
            family_expr,
        )
        .unique("species")
    )
    return (
        candidates.drop("pred_label_fixed_threshold", strict=False)
        .join(family, on="species", how="left")
        .with_columns(
            pl.when(pl.col("family").is_null() | (pl.col("family") == ""))
            .then(pl.lit("unassigned"))
            .otherwise(pl.col("family"))
            .alias("family"),
        )
        .sort(["prob", "species"], descending=[True, False]),
        warnings,
    )


def _normalized_cross_fold_predictions(
    cross_fold_predictions: pl.DataFrame | None,
    *,
    candidate_species: list[str],
) -> pl.DataFrame:
    if cross_fold_predictions is None or cross_fold_predictions.height == 0:
        return pl.DataFrame(schema=_CROSS_FOLD_SCHEMA)
    _require_columns(
        cross_fold_predictions,
        {"fold_id", "species", "prob"},
        "prediction_inference_by_fold.tsv",
    )
    return (
        cross_fold_predictions.select(
            pl.col("fold_id").cast(pl.String, strict=False).alias("fold_id"),
            pl.col("species").cast(pl.String, strict=False).str.strip_chars().alias("species"),
            pl.col("prob").cast(pl.Float64, strict=False).alias("prob"),
        )
        .filter(
            pl.col("species").is_in(candidate_species)
            & pl.col("prob").is_not_null()
            & pl.col("prob").is_finite()
        )
        .sort(["species", "fold_id"])
    )


def _reference_expression(
    config: AppConfig,
    matrix_builder: ExpressionMatrixBuilder,
    known: pl.DataFrame,
    features: list[str],
    transform_features: list[str],
) -> pl.DataFrame:
    if not features or known.height == 0:
        return pl.DataFrame(schema=_REFERENCE_SCHEMA)
    species = [str(value) for value in known["species"].to_list()]
    try:
        raw, _ = matrix_builder.build_matrix(species, feature_order=features)
    except CVError as exc:
        raise CandidateEvidenceError(str(exc)) from exc
    table = pl.DataFrame({
        "species": np.repeat(species, len(features)),
        "label": np.repeat(known["label"].to_numpy(), len(features)),
        "feature": np.tile(features, len(species)),
        "tpm": raw.reshape(-1),
        "log2_tpm_plus1": np.log2(raw.reshape(-1) + 1.0),
    }, schema=_REFERENCE_SCHEMA).sort(["feature", "label", "species"])
    if config.preprocess.expression.missing_expression.method == "neutral":
        table = mark_expression_observations(
            table, zero_as_missing=config.preprocess.expression.missing_expression.zero_as_missing
        )
    transform_method = config.preprocess.expression.expression_transform.method
    if transform_method in _CONTEXTUAL_EXPRESSION_TRANSFORMS:
        try:
            complete, _ = matrix_builder.build_matrix(species, feature_order=transform_features)
            transformed = _apply_expression_transform_for_config(config, complete)
        except CVError as exc:
            raise CandidateEvidenceError(str(exc)) from exc
        index = {name: i for i, name in enumerate(transform_features)}
        values = pl.DataFrame({
            "species": np.repeat(species, len(features)),
            "feature": np.tile(features, len(species)),
            "transformed_expression": transformed[:, [index[name] for name in features]].ravel(),
        })
        table = table.join(values, on=["species", "feature"], maintain_order="left")
    return table


def _candidate_model_inputs(
    features: pl.DataFrame,
    species: list[str],
    transformed: np.ndarray,
    transform_features: list[str],
    entries: list[FinalModelEntry],
    scaling_method: str,
    row_indices: np.ndarray | None = None,
) -> pl.DataFrame:
    plotted = features["feature"].unique(maintain_order=True).to_list()
    columns = {feature: column for column, feature in enumerate(transform_features)}
    rows = {name: row for row, name in enumerate(species)}
    if row_indices is None:
        row_indices = np.arange(len(species))
    plotted_columns = np.array([columns[name] for name in plotted], dtype=int)
    inputs = _evidence_model_inputs(
        entries, plotted, transformed[np.ix_(row_indices, plotted_columns)], scaling_method,
    )
    values, member_values = zip(*[
        _evidence_input_row(inputs[feature], rows[name])
        for name, feature in features.select("species", "feature").iter_rows()
    ], strict=True)
    return features.with_columns(
        pl.Series("target_model_input", values, dtype=pl.Float64),
        pl.Series("target_model_inputs_by_member", member_values, dtype=pl.String),
    )


def _reference_model_inputs(
    reference: pl.DataFrame,
    features: list[str],
    entries: list[FinalModelEntry],
    *,
    expression_transform: str,
    scaling_method: str,
    pseudocount: float = 1.0,
    zero_as_missing: bool = False,
) -> pl.DataFrame:
    """Apply the same fitted states as the target, for only the plotted reference features."""
    subset = reference.filter(pl.col("feature").is_in(features))
    if subset.is_empty():
        return reference
    if "transformed_expression" in reference.columns:
        value_col = "transformed_expression"
    elif expression_transform in {"none", "log1p"}:
        value_col = "tpm"
    else:
        # Older bundles may only contain a projection of the raw rank-transform input.
        return reference
    plotted = subset["feature"].unique(maintain_order=True).to_list()
    species = subset["species"].unique(maintain_order=True).to_list()
    rows = {name: row for row, name in enumerate(species)}
    columns = {name: column for column, name in enumerate(plotted)}
    coordinates = subset.select("species", "feature").rows()
    transformed = np.full((len(rows), len(columns)), np.nan)
    transformed[
        [rows[name] for name, _ in coordinates], [columns[name] for _, name in coordinates],
    ] = subset.get_column(value_col).cast(pl.Float64).to_numpy()
    if value_col == "tpm":
        transformed = apply_expression_transform(
            transformed, expression_transform, zero_as_missing=zero_as_missing,
            pseudocount=pseudocount,
        )
    inputs = _evidence_model_inputs(entries, plotted, transformed, scaling_method)
    values, member_values = zip(*[
        _evidence_input_row(inputs[feature], rows[species])
        for species, feature in subset.select("species", "feature").iter_rows()
    ], strict=True)
    return reference.drop("model_input", "model_inputs_by_member", strict=False).join(
        subset.select("species", "feature").with_columns(
            pl.Series("model_input", values, dtype=pl.Float64),
            pl.Series("model_inputs_by_member", member_values, dtype=pl.String),
        ),
        on=["species", "feature"], how="left", maintain_order="left",
    )


def build_candidate_evidence_artifacts(
    *,
    config: AppConfig,
    split_manifest: pl.DataFrame,
    final_refit: FinalRefitArtifacts,
    cross_fold_predictions: pl.DataFrame | None,
    top_features: int,
    include_model_reference: bool = False,
    expression_builder: ExpressionMatrixBuilder | None = None,
    stage: Literal["inference", "external_test"] = "inference",
    external_predictors: OuterPredictionContext | None = None,
) -> CandidateEvidenceArtifacts:
    """Build candidate-local contributions and known-trait expression references."""
    if top_features < 1:
        raise CandidateEvidenceError("candidate evidence top_features must be >= 1")

    warnings: list[str] = []
    predictions = (
        final_refit.pred_inference if stage == "inference" else final_refit.pred_external_test
    )
    external = stage == "external_test"
    targets = (
        _external_error_targets(predictions) if external else _positive_candidates(predictions)
    )
    empty_warning = (
        "Skipped external test species evidence: no false positives or false negatives"
        if external else "Skipped candidate evidence figures: no inference species predicted as 1"
    )
    if targets.is_empty() and not include_model_reference:
        return _empty_artifacts(warnings=[] if predictions.is_empty() else [empty_warning])

    entries = final_refit.model_entries
    if not entries:
        warnings.append("Skipped candidate evidence figures: final refit has no fitted models")
        return _empty_artifacts(warnings=warnings)
    coefficients: list[np.ndarray] = []
    for entry in entries:
        coef = _linear_coefficients(entry.model)
        if coef is None:
            warnings.append(
                "Skipped candidate evidence figures: local contribution is unavailable "
                "for the final model family"
            )
            return _empty_artifacts(warnings=warnings)
        if coef.shape[0] != len(entry.feature_names):
            raise CandidateEvidenceError(
                "Final model coefficient width does not match its feature schema"
            )
        coefficients.append(np.asarray(coef, dtype=float))

    active_features = sorted({
        feature for entry, coef in zip(entries, coefficients, strict=True)
        for feature, value in zip(entry.feature_names, coef, strict=True) if value != 0.0
    })
    transform_method = config.preprocess.expression.expression_transform.method
    if targets.is_empty():
        transform_features = (
            final_refit.transform_feature_names
            if transform_method in _CONTEXTUAL_EXPRESSION_TRANSFORMS else active_features
        )
        try:
            reference = _reference_expression(
                config, expression_builder or ExpressionMatrixBuilder(config),
                _known_species(split_manifest),
                active_features,
                transform_features,
            )
        except CVError as exc:
            raise CandidateEvidenceError(str(exc)) from exc
        return _empty_artifacts(
            warnings=[empty_warning],
            reference_expression=reference,
        )

    candidate_species = [str(value) for value in targets.get_column("species").to_list()]
    known = _known_species(split_manifest)
    known_species = [str(value) for value in known.get_column("species").to_list()]
    transform_features = [str(value) for value in final_refit.transform_feature_names]
    if not transform_features:
        raise CandidateEvidenceError("Final refit transform feature schema is empty")
    transform_index = {feature: idx for idx, feature in enumerate(transform_features)}
    if len(transform_index) != len(transform_features):
        raise CandidateEvidenceError("Final refit transform feature schema contains duplicates")

    model_features = sorted({feature for entry in entries for feature in entry.feature_names})
    missing_model_features = sorted(set(model_features) - set(transform_features))
    if missing_model_features:
        raise CandidateEvidenceError(
            "Final model features are absent from the transform schema: "
            + ", ".join(missing_model_features[:10])
        )

    if transform_method in {"none", "log1p"}:
        compact_entries = [
            _compact_prediction_entry(config, entry.feature_names, entry.scaler, entry.model)
            for entry in entries
        ]
        coefficients = [
            coef if original.feature_names == compact.feature_names
            else coef[np.isin(original.feature_names, compact.feature_names)]
            for coef, original, compact in zip(coefficients, entries, compact_entries, strict=True)
        ]
        entries = compact_entries
        transform_features = sorted({
            feature for entry in entries for feature in entry.feature_names
        })
        transform_index = {feature: idx for idx, feature in enumerate(transform_features)}

    try:
        matrix_builder = expression_builder or ExpressionMatrixBuilder(config)
        matrix_builder.cache_species([*known_species, *candidate_species])
        candidate_raw, _ = matrix_builder.build_matrix(
            candidate_species,
            feature_order=transform_features,
        )
        refit_config = config
        if config.preprocess.expression.expression_transform.pseudocount == "auto":
            refit_config = _config_with_fitted_pseudocount(config, final_refit.fitted_pseudocount)
        candidate_transformed = _apply_expression_transform_for_config(refit_config, candidate_raw)
    except CVError as exc:
        raise CandidateEvidenceError(str(exc)) from exc

    feature_rows: list[dict[str, Any]] = []
    feature_sums: list[tuple[str, float]] = []
    selected_features: set[str] = set()
    for candidate_idx, contributions, feature_sum in iter_top_contributions(
        candidate_transformed,
        transform_features,
        rows=np.arange(len(candidate_species)),
        model_features=[entry.feature_names for entry in entries],
        scalers=[entry.scaler for entry in entries],
        coefficients=coefficients,
        scaling_method=config.preprocess.expression.feature_scaling.method,
        top_features=top_features,
    ):
        species = candidate_species[candidate_idx]
        feature_sums.append((species, feature_sum))
        if not contributions:
            if not external:
                warnings.append(
                    f"Skipped candidate evidence figure for {species}: "
                    "all final-model local contributions are zero"
                )
            continue
        for local_rank, contribution in enumerate(contributions, start=1):
            feature = contribution.feature
            raw_value = float(candidate_raw[candidate_idx, transform_index[feature]])
            selected_features.add(feature)
            feature_rows.append(
                {
                    "species": species,
                    "feature": feature,
                    "local_rank": local_rank,
                    "contribution_mean": contribution.mean,
                    "contribution_mean_abs": contribution.mean_abs,
                    "contribution_min": contribution.minimum,
                    "contribution_max": contribution.maximum,
                    "candidate_tpm": raw_value,
                    "candidate_log2_tpm_plus1": float(np.log2(raw_value + 1.0)),
                    "n_models": len(entries),
                }
            )

    if not feature_rows and not external:
        warnings.append("Skipped candidate evidence figures: no non-zero local features")
        return _empty_artifacts(warnings=warnings)
    features = pl.DataFrame(feature_rows, schema=_FEATURE_SCHEMA).sort(["species", "local_rank"])
    scaling_method = config.preprocess.expression.feature_scaling.method
    if not features.is_empty():
        features = _candidate_model_inputs(
            features, candidate_species, candidate_transformed, transform_features, entries,
            scaling_method,
        )
    retained_candidate_species = (
        candidate_species if external else features.get_column("species").unique().to_list()
    )
    candidates, metadata_warnings = _candidate_family_metadata(
        config,
        targets.filter(pl.col("species").is_in(retained_candidate_species)),
    )
    candidates = _with_linear_score_summary(
        candidates, feature_sums, [entry.model for entry in entries],
    )
    warnings.extend(metadata_warnings)

    reference_features = active_features if include_model_reference else sorted(selected_features)
    reference_expression = _reference_expression(
        refit_config, matrix_builder, known, reference_features, transform_features,
    )
    reference_expression = _reference_model_inputs(
        reference_expression, sorted(selected_features), entries,
        expression_transform=transform_method,
        scaling_method=scaling_method,
        pseudocount=float(refit_config.preprocess.expression.expression_transform.pseudocount),
        zero_as_missing=config.preprocess.expression.missing_expression.zero_as_missing,
    )
    if external:
        features = features.rename({
            "candidate_tpm": "target_tpm",
            "candidate_log2_tpm_plus1": "target_log2_tpm_plus1",
        })
        normalized_cross_fold = (
            predict_external_cv_members(
                config, external_predictors, matrix_builder, candidate_species,
            )
            if external_predictors is not None else pl.DataFrame(schema=_CROSS_FOLD_SCHEMA)
        )
    else:
        normalized_cross_fold = _normalized_cross_fold_predictions(
            cross_fold_predictions,
            candidate_species=[str(value) for value in retained_candidate_species],
        )
    if normalized_cross_fold.height == 0:
        warnings.append(
            "Candidate evidence figures have no outer-CV model predictions; "
            "the prediction-stability panel will show final refit only"
        )

    return CandidateEvidenceArtifacts(
        candidates=candidates,
        features=features,
        reference_expression=reference_expression,
        cross_fold_predictions=normalized_cross_fold,
        warnings=warnings,
    )
