"""Dataset splitting utilities for run-time CV planning."""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import polars as pl
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut, StratifiedGroupKFold

from phenoradar import RANDOM_SEED
from phenoradar.config import AppConfig
from phenoradar.fold_identity import validation_fold_ids

_POOL_TRAINING_VALIDATION = "training_validation"
_POOL_EXTERNAL_TEST = "external_test"
_POOL_DISCOVERY_INFERENCE = "discovery_inference"
_POOL_EXCLUDED = "excluded"
_TRUE_FLAG_VALUES = {"1", "true", "yes"}
_FALSE_FLAG_VALUES = {"0", "false", "no", ""}


class SplitError(ValueError):
    """Raised when split construction or preflight checks fail."""


@dataclass(frozen=True)
class SplitArtifacts:
    """Generated split metadata artifacts for one run."""

    split_manifest: pl.DataFrame
    fold_validation_groups: pl.DataFrame
    fold_diagnostics: pl.DataFrame
    pool_counts: dict[str, int]
    fold_count: int
    expression_rows_excluded: int


def _load_tsv(path: Path, *, group_col: str | None = None) -> pl.DataFrame:
    try:
        overrides = {group_col: pl.String} if group_col else None
        return pl.read_csv(path, separator="\t", schema_overrides=overrides)
    except FileNotFoundError as exc:
        raise SplitError(f"Input file not found: {path}") from exc


def _require_columns(frame: pl.DataFrame, required: list[str], context: str) -> None:
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        missing_str = ", ".join(missing)
        raise SplitError(f"Missing required columns in {context}: {missing_str}")


def _normalized_string_expr(column: str, alias: str) -> pl.Expr:
    return pl.col(column).cast(pl.String, strict=False).str.strip_chars().alias(alias)


def _hold_out_single_label_groups(metadata: pl.DataFrame) -> pl.DataFrame:
    """Reserve single-label CV groups without changing explicit exclusions or unknowns."""
    candidate = (
        pl.col("__label").is_not_null()
        & ~pl.col("__external_test")
        & ~pl.col("__exclude")
    )
    single_label_groups = (
        metadata.filter(candidate)
        .group_by("__group")
        .agg(pl.col("__label").n_unique().alias("__n_labels"))
        .filter(pl.col("__n_labels") < 2)
        .get_column("__group")
        .to_list()
    )
    if not single_label_groups:
        return metadata
    return metadata.with_columns(
        (
            pl.col("__external_test")
            | (candidate & pl.col("__group").is_in(single_label_groups).fill_null(False))
        ).alias("__external_test")
    )


def _fixed_holdout_pool(config: AppConfig, rows: pl.DataFrame) -> pl.DataFrame:
    """Keep just the requested labeled samples. Never reroute missing IDs to external test."""
    ids = [*(config.split.training_group_ids or []), *(config.split.validation_group_ids or [])]
    eligible = (
        ~pl.col("__exclude") & pl.col("__label").is_not_null()
        & pl.col("__group").is_in(ids).fill_null(False)
    )
    selected = rows.filter(eligible)
    missing = sorted(set(ids) - set(selected["__group"]))
    if missing:
        raise SplitError("fixed_holdout IDs without labeled samples: " + ", ".join(missing))
    if config.split.require_both_trait_states_per_group:
        counts = selected.group_by("__group").agg(pl.col("__label").n_unique())
        invalid = sorted(counts.filter(pl.col("__label") < 2)["__group"].to_list())
        if invalid:
            raise SplitError("fixed_holdout IDs without both labels: " + ", ".join(invalid))
    return rows.with_columns(
        pl.when(eligible).then(pl.lit(_POOL_TRAINING_VALIDATION))
        .otherwise(pl.lit(_POOL_EXCLUDED)).alias("__pool")
    )


def _normalize_metadata(config: AppConfig) -> pl.DataFrame:
    fixed = config.split.outer_cv_strategy == "fixed_holdout"
    try:
        metadata = _load_tsv(
            Path(config.dataset.metadata.path),
            group_col=config.dataset.metadata.split_group_col if fixed else None,
        )
    except ValueError as exc:
        raise SplitError(str(exc)) from exc
    sample_id_col = config.dataset.metadata.sample_id_col
    trait_state_col = config.dataset.metadata.trait_state_col
    split_group_col = config.dataset.metadata.split_group_col
    contrast_group_col = config.dataset.metadata.contrast_group_col
    exclude_col = config.dataset.metadata.exclude_col

    required = [sample_id_col, trait_state_col, split_group_col]
    if contrast_group_col is not None:
        required.append(contrast_group_col)
    if exclude_col is not None:
        required.append(exclude_col)
    _require_columns(metadata, required, "metadata")

    columns = [
        _normalized_string_expr(sample_id_col, "__species"),
        _normalized_string_expr(trait_state_col, "__trait_raw"),
        _normalized_string_expr(split_group_col, "__group_raw"),
    ]
    if contrast_group_col is None:
        columns.append(pl.lit(None, dtype=pl.String).alias("__contrast_group_raw"))
    else:
        columns.append(_normalized_string_expr(contrast_group_col, "__contrast_group_raw"))
    if exclude_col is None:
        columns.append(pl.lit("no", dtype=pl.String).alias("__exclude_raw"))
    else:
        columns.append(_normalized_string_expr(exclude_col, "__exclude_raw"))

    metadata = metadata.with_columns(columns)

    invalid_species = metadata.filter(
        pl.col("__species").is_null() | (pl.col("__species") == "")
    ).height
    if invalid_species > 0:
        raise SplitError(f"Metadata contains {invalid_species} rows with empty species identifiers")

    duplicated_species = (
        metadata.group_by("__species")
        .len()
        .filter(pl.col("len") > 1)
        .select("__species")
        .to_series()
        .to_list()
    )
    if duplicated_species:
        duplicates = ", ".join(str(v) for v in sorted(duplicated_species)[:10])
        raise SplitError(f"Metadata species identifiers must be unique; duplicates: {duplicates}")

    invalid_trait_values = (
        metadata.filter(
            pl.col("__trait_raw").is_not_null()
            & (pl.col("__trait_raw") != "")
            & ~pl.col("__trait_raw").is_in(["0", "1"])
        )
        .select("__trait_raw")
        .unique()
        .sort("__trait_raw")
        .to_series()
        .to_list()
    )
    if invalid_trait_values:
        invalid = ", ".join(str(v) for v in invalid_trait_values)
        raise SplitError(
            "Trait column must contain only 0/1 or null/empty values; "
            f"offending values: {invalid}"
        )

    normalized = metadata.with_columns(
        pl.col("__exclude_raw").str.to_lowercase().alias("__exclude_norm"),
    )
    invalid_exclude_values = (
        normalized.filter(
            pl.col("__exclude_norm").is_not_null()
            & ~pl.col("__exclude_norm").is_in(sorted(_TRUE_FLAG_VALUES | _FALSE_FLAG_VALUES))
        )
        .select("__exclude_raw")
        .unique()
        .sort("__exclude_raw")
        .to_series()
        .to_list()
    )
    if invalid_exclude_values:
        invalid = ", ".join(str(v) for v in invalid_exclude_values)
        exclude_name = "dataset.metadata.exclude_col" if exclude_col is None else exclude_col
        raise SplitError(
            f"Exclude column {exclude_name} must contain yes/no, true/false, 1/0, "
            f"or null/empty values; offending values: {invalid}"
        )

    normalized = normalized.with_columns(
        pl.when(pl.col("__trait_raw").is_null() | (pl.col("__trait_raw") == ""))
        .then(None)
        .otherwise(pl.col("__trait_raw").cast(pl.Int8))
        .alias("__label"),
        pl.when(pl.col("__group_raw").is_null() | (pl.col("__group_raw") == ""))
        .then(None)
        .otherwise(pl.col("__group_raw"))
        .alias("__group"),
        pl.when(
            pl.col("__contrast_group_raw").is_null() | (pl.col("__contrast_group_raw") == "")
        )
        .then(None)
        .otherwise(pl.col("__contrast_group_raw"))
        .alias("__contrast_group"),
        pl.col("__exclude_norm")
        .is_in(sorted(_TRUE_FLAG_VALUES))
        .fill_null(False)
        .alias("__exclude"),
    )

    if fixed:
        return _fixed_holdout_pool(config, normalized)

    # A missing contrast pair denotes an unpaired species. Other missing split
    # groups remain input errors, even when a contrast column is available.
    normalized = normalized.with_columns(
        (
            pl.lit(contrast_group_col is not None and split_group_col == contrast_group_col)
            & pl.col("__label").is_not_null()
            & pl.col("__group").is_null()
            & ~pl.col("__exclude")
        ).alias("__external_test")
    )

    missing_training_groups = (
        normalized.filter(
            pl.col("__label").is_not_null()
            & ~pl.col("__external_test")
            & ~pl.col("__exclude")
            & pl.col("__group").is_null()
        )
        .select("__species")
        .to_series()
        .to_list()
    )
    if missing_training_groups:
        species_str = ", ".join(str(v) for v in sorted(missing_training_groups)[:10])
        raise SplitError(
            "Labeled species must have a non-empty split group for non-contrast splits; "
            f"offending species: {species_str}"
        )

    if config.split.require_both_trait_states_per_group:
        normalized = _hold_out_single_label_groups(normalized)

    return normalized.with_columns(
        pl.when(pl.col("__exclude"))
        .then(pl.lit(_POOL_EXCLUDED))
        .when(pl.col("__label").is_null())
        .then(pl.lit(_POOL_DISCOVERY_INFERENCE))
        .when(pl.col("__external_test"))
        .then(pl.lit(_POOL_EXTERNAL_TEST))
        .otherwise(pl.lit(_POOL_TRAINING_VALIDATION))
        .alias("__pool")
    )


def _expression_species_and_excluded_rows(
    config: AppConfig, metadata_species: list[str]
) -> tuple[set[str], int]:
    expression_path = Path(config.dataset.orthogroup_tpm.path)
    sample_id_col = config.dataset.orthogroup_tpm.sample_id_col
    try:
        scan = pl.scan_csv(expression_path, separator="\t")
    except FileNotFoundError as exc:
        raise SplitError(f"Input file not found: {expression_path}") from exc

    columns = scan.collect_schema().names()
    if sample_id_col not in columns:
        raise SplitError(f"Missing required column in expression data: {sample_id_col}")

    species_expr = (
        pl.col(sample_id_col).cast(pl.String, strict=False).str.strip_chars().alias("__species")
    )
    # Reduce to one row per species before collecting. Mixing row-wise masks
    # with unique().implode() otherwise retains the full expression species
    # column, even when collect(engine="streaming") is requested.
    species_scan = (
        scan.select(species_expr)
        .group_by("__species")
        .agg(pl.len().alias("__row_count"))
    )
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="the `streaming` parameter was deprecated",
            category=DeprecationWarning,
        )
        # Keep compatibility with the supported Polars >=1.9 keyword spelling.
        collect = cast(Callable[..., pl.DataFrame], species_scan.collect)
        species_counts = collect(streaming=True)
    valid_species = pl.col("__species").is_not_null() & (pl.col("__species") != "")
    species_summary = species_counts.select(
        pl.col("__species")
        .filter(valid_species)
        .unique()
        .implode()
        .alias("__expression_species"),
        pl.col("__row_count")
        .filter(~pl.col("__species").is_in(metadata_species))
        .sum()
        .alias("__excluded_rows"),
    )
    expression_species = species_summary.item(0, "__expression_species")
    excluded_rows = species_summary.item(0, "__excluded_rows")
    if not isinstance(expression_species, pl.Series) or not isinstance(excluded_rows, int):
        raise SplitError("Failed to compute expression rows excluded from metadata")
    return set(str(v) for v in expression_species.to_list()), excluded_rows


def _validate_expression_coverage(metadata: pl.DataFrame, expression_species: set[str]) -> None:
    required_species = metadata.select("__species").to_series().to_list()
    missing = sorted(set(str(v) for v in required_species) - expression_species)
    if missing:
        missing_preview = ", ".join(missing[:10])
        raise SplitError(
            "Every species in metadata pools must exist in expression data; "
            f"missing species include: {missing_preview}"
        )


def _preflight_training_pool(config: AppConfig, training_df: pl.DataFrame) -> None:
    if training_df.height == 0:
        if config.split.require_both_trait_states_per_group:
            raise SplitError(
                "No species available in training and validation pool after applying "
                "split.require_both_trait_states_per_group=true; no non-excluded "
                "split group contains both labels"
            )
        raise SplitError("No species available in training and validation pool")

    if (
        config.split.require_both_trait_states_per_group
        and training_df.get_column("__group").n_unique() < 2
    ):
        raise SplitError(
            "CV requires at least two split groups containing both labels after applying "
            "split.require_both_trait_states_per_group=true and exclusions"
        )

    if training_df.select(pl.col("__label").n_unique()).item() < 2:
        raise SplitError("Training and validation pool must contain both labels before CV")

    if config.sampling.strategy == "group_balanced":
        if config.split.outer_cv_strategy == "fixed_holdout":
            training_df = training_df.filter(
                pl.col("__group").is_in(config.split.training_group_ids or [])
            )
        invalid_groups = (
            training_df.group_by("__group")
            .agg(pl.col("__label").n_unique().alias("n_labels"))
            .filter(pl.col("n_labels") < 2)
            .select("__group")
            .to_series()
            .to_list()
        )
        if invalid_groups:
            groups_str = ", ".join(str(v) for v in sorted(invalid_groups))
            raise SplitError(
                "group_balanced sampling requires both labels in each split group before CV; "
                f"offending groups: {groups_str}"
            )


def _validate_fold_labels(
    training_df: pl.DataFrame, folds: list[tuple[list[int], list[int]]],
    fold_ids: list[str] | None = None,
) -> None:
    labels = training_df.select("__label").to_series().to_list()
    for fold_id, (train_idx, _valid_idx) in enumerate(folds, start=1):
        train_labels = {int(labels[idx]) for idx in train_idx}
        if len(train_labels) < 2:
            label = str(fold_id) if fold_ids is None else fold_ids[fold_id - 1]
            raise SplitError(f"Fold {label} training split contains fewer than two labels")


def _build_fold_indices(
    config: AppConfig, training_df: pl.DataFrame
) -> list[tuple[list[int], list[int]]]:
    groups = training_df.select("__group").to_series().to_list()
    labels = training_df.select("__label").to_series().to_list()
    indices = list(range(training_df.height))

    split_iter: Any
    strategy = config.split.outer_cv_strategy
    if strategy == "fixed_holdout":
        train = set(config.split.training_group_ids or [])
        valid = set(config.split.validation_group_ids or [])
        return [([i for i, g in enumerate(groups) if g in train],
                 [i for i, g in enumerate(groups) if g in valid])]
    if strategy == "logo":
        split_iter = LeaveOneGroupOut().split(indices, labels, groups)
    elif strategy == "group_kfold":
        n_splits = config.split.outer_cv_n_splits
        if n_splits is None:
            raise SplitError("split.outer_cv_n_splits must be set for group_kfold")
        split_iter = GroupKFold(n_splits=n_splits).split(indices, labels, groups)
    else:
        n_splits = config.split.outer_cv_n_splits
        if n_splits is None:
            raise SplitError(
                "split.outer_cv_n_splits must be set for stratified_group_kfold"
            )
        split_iter = StratifiedGroupKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=RANDOM_SEED,
        ).split(indices, labels, groups)

    folds: list[tuple[list[int], list[int]]] = []
    try:
        for train_idx, valid_idx in split_iter:
            folds.append((list(train_idx), list(valid_idx)))
    except ValueError as exc:
        raise SplitError(str(exc)) from exc

    if not folds:
        raise SplitError("Outer CV produced zero folds")
    return folds


def _append_training_rows(
    rows: list[dict[str, Any]],
    training_df: pl.DataFrame,
    fold_id: str,
    fold_index: int,
    row_indices: list[int],
    pool: str,
) -> None:
    species = training_df.select("__species").to_series().to_list()
    groups = training_df.select("__group").to_series().to_list()
    contrast_groups = training_df.select("__contrast_group").to_series().to_list()
    labels = training_df.select("__label").to_series().to_list()

    for idx in row_indices:
        rows.append(
            {
                "species": str(species[idx]),
                "pool": pool,
                "fold_id": fold_id,
                "fold_index": fold_index,
                "group_id": str(groups[idx]),
                "contrast_group_id": None
                if contrast_groups[idx] is None
                else str(contrast_groups[idx]),
                "label": int(labels[idx]),
            }
        )


def _append_pool_rows(rows: list[dict[str, Any]], pool_df: pl.DataFrame, pool_name: str) -> None:
    species = pool_df.select("__species").to_series().to_list()
    labels = pool_df.select("__label").to_series().to_list()
    contrast_groups = pool_df.select("__contrast_group").to_series().to_list()
    for idx in range(pool_df.height):
        label_value = labels[idx]
        rows.append(
            {
                "species": str(species[idx]),
                "pool": pool_name,
                "fold_id": "NA",
                "fold_index": None,
                "group_id": None,
                "contrast_group_id": None
                if contrast_groups[idx] is None
                else str(contrast_groups[idx]),
                "label": None if label_value is None else int(label_value),
            }
        )


def _build_split_manifest(
    training_df: pl.DataFrame,
    external_df: pl.DataFrame,
    inference_df: pl.DataFrame,
    folds: list[tuple[list[int], list[int]]],
    fold_ids: list[str] | None = None,
) -> pl.DataFrame:
    rows: list[dict[str, Any]] = []
    for fold_index, (train_idx, valid_idx) in enumerate(folds, start=1):
        fold_id = str(fold_index) if fold_ids is None else fold_ids[fold_index - 1]
        _append_training_rows(
            rows, training_df, fold_id=fold_id, fold_index=fold_index,
            row_indices=train_idx, pool="train"
        )
        _append_training_rows(
            rows,
            training_df,
            fold_id=fold_id,
            fold_index=fold_index,
            row_indices=valid_idx,
            pool="validation",
        )

    _append_pool_rows(rows, external_df, pool_name="external_test")
    _append_pool_rows(rows, inference_df, pool_name="discovery_inference")

    if not rows:
        raise SplitError("Split manifest is empty")

    manifest = pl.DataFrame(
        rows,
        schema={
            "species": pl.String,
            "pool": pl.String,
            "fold_id": pl.String,
            "fold_index": pl.Int64,
            "group_id": pl.String,
            "contrast_group_id": pl.String,
            "label": pl.Int8,
        },
    )
    return manifest.sort(by=["pool", "fold_id", "group_id", "species"], nulls_last=False)


def _build_fold_validation_groups(
    training_df: pl.DataFrame,
    folds: list[tuple[list[int], list[int]]],
    fold_ids: list[str] | None = None,
) -> pl.DataFrame:
    groups = training_df.select("__group").to_series().to_list()
    labels = training_df.select("__label").to_series().to_list()

    rows: list[dict[str, Any]] = []
    for fold_index, (_train_idx, valid_idx) in enumerate(folds, start=1):
        fold_id = str(fold_index) if fold_ids is None else fold_ids[fold_index - 1]
        for idx in valid_idx:
            rows.append(
                {
                    "fold_id": str(fold_id),
                    "group_id": str(groups[idx]),
                    "label": int(labels[idx]),
                }
            )

    if not rows:
        raise SplitError("Fold validation-group manifest is empty")

    manifest = pl.DataFrame(rows).group_by(["fold_id", "group_id"]).agg(
        pl.len().alias("n_validation_species"),
        pl.col("label").sum().alias("n_validation_pos"),
    )
    return (
        manifest.with_columns(
            (
                pl.col("n_validation_species") - pl.col("n_validation_pos")
            ).alias("n_validation_neg"),
            pl.col("fold_id").cast(pl.Int64).alias("__fold_order"),
        )
        .with_columns(
            pl.when(
                (pl.col("n_validation_pos") > 0) & (pl.col("n_validation_neg") > 0)
            )
            .then(pl.lit("both"))
            .when(pl.col("n_validation_pos") > 0)
            .then(pl.lit("positive_only"))
            .otherwise(pl.lit("negative_only"))
            .alias("validation_label_profile")
        )
        .select(
            "fold_id",
            "group_id",
            "n_validation_species",
            "n_validation_pos",
            "n_validation_neg",
            "validation_label_profile",
            "__fold_order",
        )
        .sort(["__fold_order", "group_id"])
        .drop("__fold_order")
    )


def _label_profile(n_pos: int, n_neg: int) -> str:
    if n_pos > 0 and n_neg > 0:
        return "both"
    if n_pos > 0:
        return "positive_only"
    return "negative_only"


def _build_fold_diagnostics(
    training_df: pl.DataFrame,
    folds: list[tuple[list[int], list[int]]],
    fold_ids: list[str] | None = None,
) -> pl.DataFrame:
    groups = [str(value) for value in training_df.select("__group").to_series().to_list()]
    labels = [int(value) for value in training_df.select("__label").to_series().to_list()]

    rows: list[dict[str, Any]] = []
    for fold_index, (train_idx, valid_idx) in enumerate(folds, start=1):
        fold_id = str(fold_index) if fold_ids is None else fold_ids[fold_index - 1]
        train_pos = sum(labels[idx] == 1 for idx in train_idx)
        valid_pos = sum(labels[idx] == 1 for idx in valid_idx)
        train_neg = len(train_idx) - train_pos
        valid_neg = len(valid_idx) - valid_pos
        rows.append(
            {
                "fold_id": str(fold_id),
                "n_train_groups": len({groups[idx] for idx in train_idx}),
                "n_validation_groups": len({groups[idx] for idx in valid_idx}),
                "n_train_species": len(train_idx),
                "n_train_pos": train_pos,
                "n_train_neg": train_neg,
                "n_validation_species": len(valid_idx),
                "n_validation_pos": valid_pos,
                "n_validation_neg": valid_neg,
                "train_label_profile": _label_profile(train_pos, train_neg),
                "validation_label_profile": _label_profile(valid_pos, valid_neg),
                "two_class_validation_metrics_defined": valid_pos > 0 and valid_neg > 0,
            }
        )

    if not rows:
        raise SplitError("Fold diagnostics are empty")
    return pl.DataFrame(rows).sort(pl.col("fold_id").cast(pl.Int64))


def refit_pool(config: AppConfig, manifest: pl.DataFrame) -> pl.DataFrame:
    """Fixed validation groups are never available to the final model."""
    if config.split.outer_cv_strategy == "fixed_holdout":
        return manifest.filter(pl.col("pool") == "train")
    return manifest.filter(pl.col("pool").is_in(["train", "validation"]))


def build_split_artifacts(config: AppConfig) -> SplitArtifacts:
    """Build split manifest and related counts from input config."""
    metadata = _normalize_metadata(config)
    coverage_metadata = metadata.filter(pl.col("__pool") != _POOL_EXCLUDED)
    metadata_species = coverage_metadata.select("__species").to_series().to_list()
    excluded_rows = 0
    if config.feature_mode == "expression":
        expression_species, excluded_rows = _expression_species_and_excluded_rows(
            config, metadata_species
        )
        _validate_expression_coverage(coverage_metadata, expression_species)

    training_df = metadata.filter(pl.col("__pool") == _POOL_TRAINING_VALIDATION)
    external_df = metadata.filter(pl.col("__pool") == _POOL_EXTERNAL_TEST)
    inference_df = metadata.filter(pl.col("__pool") == _POOL_DISCOVERY_INFERENCE)
    excluded_df = metadata.filter(pl.col("__pool") == _POOL_EXCLUDED)

    _preflight_training_pool(config, training_df)
    folds = _build_fold_indices(config, training_df)
    fold_ids = validation_fold_ids(training_df["__group"].to_list(), [v for _, v in folds])
    _validate_fold_labels(training_df, folds, fold_ids)
    manifest = _build_split_manifest(training_df, external_df, inference_df, folds, fold_ids)
    fold_validation_groups = _build_fold_validation_groups(training_df, folds, fold_ids)
    fold_diagnostics = _build_fold_diagnostics(training_df, folds, fold_ids)

    pool_counts = {
        _POOL_TRAINING_VALIDATION: training_df.height,
        _POOL_EXTERNAL_TEST: external_df.height,
        _POOL_DISCOVERY_INFERENCE: inference_df.height,
        _POOL_EXCLUDED: excluded_df.height,
    }

    return SplitArtifacts(
        split_manifest=manifest,
        fold_validation_groups=fold_validation_groups,
        fold_diagnostics=fold_diagnostics,
        pool_counts=pool_counts,
        fold_count=len(folds),
        expression_rows_excluded=excluded_rows,
    )
