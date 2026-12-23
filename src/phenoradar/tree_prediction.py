"""Phylogenetic tree prediction annotations and optional figures."""

from __future__ import annotations

import html
import importlib
import math
import re
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import nullcontext
from functools import wraps
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter
from typing import Any
from xml.etree import ElementTree as ET

import matplotlib
import matplotlib.colors
import polars as pl
from matplotlib.ticker import MaxNLocator

from phenoradar.abstention import prediction_label_expr
from phenoradar.colors import (
    binary_trait_colors,
    configured_colormap,
    figure_colors,
    trait_probability_colormap,
    use_figure_colors,
)
from phenoradar.config.schema import (
    DEFAULT_TOP_FEATURES,
    FigureColorsConfig,
    FigureFormat,
    TreeAxis,
)
from phenoradar.contrast_metadata import canonical_metadata
from phenoradar.cv_display import tree_context_tracks
from phenoradar.figure_population import (
    population_figure_path,
    prediction_figure_populations,
    remove_legacy_figure,
    write_population_message,
)
from phenoradar.figure_runtime import (
    FigureWorkers,
    figure_formats,
    figure_group_labels,
    figure_trait_labels,
    figure_tree_axis,
    probability_heading,
    split_group_label,
    trait_heading,
    trait_label,
    use_figure_formats,
    use_group_labels,
    use_trait_labels,
    use_tree_axis,
)
from phenoradar.metrics import (
    FIXED_PROBABILITY_THRESHOLD_NAME,
    FIXED_PROBABILITY_THRESHOLD_VALUE,
)
from phenoradar.timing import TimingRecorder


class TreePredictionError(ValueError):
    """Raised when tree prediction artifacts cannot be generated."""


_TEXT_COLOR = "#000000"
_SVG_NS = "http://www.w3.org/2000/svg"
_SVG_BACKGROUND_ID = "phenoradar-svg-background"
_SVG_BACKGROUND_FILL = "#ffffff"
_EXPRESSION_SOURCE_LINE_COL = "__phenoradar_tree_source_line"
_INVALID_TPM_REASON_LABELS = (
    (1, "missing"),
    (2, "non-numeric"),
    (4, "non-finite"),
    (8, "negative"),
    (16, "non-finite-after-sum"),
)
type _TreeSvgJob = tuple[str, Callable[..., list[str]], dict[str, Any]]


def _tree_population_inputs(kwargs: dict[str, Any]) -> Iterator[tuple[str, dict[str, Any]]]:
    for suffix, frames in prediction_figure_populations({"annotation": kwargs["annotation"]}):
        yield suffix, {
            **kwargs,
            "annotation": frames["annotation"],
            "out_path": population_figure_path(kwargs["out_path"], suffix),
        }


def _tree_population_figures(func: Callable[..., list[str]]) -> Callable[..., list[str]]:
    @wraps(func)
    def render(*, population_suffix: str | None = None, **kwargs: Any) -> list[str]:
        warnings = []
        kwargs.setdefault("tracks", tree_context_tracks(kwargs["annotation"]))
        if "value_col" in kwargs and kwargs.get("tip_groups") is None:
            kwargs["tip_groups"] = _tip_group_ids(kwargs["annotation"])
        populations = (
            _tree_population_inputs(kwargs)
            if population_suffix is None
            else [(population_suffix, kwargs)]
        )
        for suffix, inputs in populations:
            minimum = 1 if "value_col" in inputs else 2
            if suffix and inputs["annotation"]["species"].n_unique() < minimum:
                write_population_message(
                    inputs["out_path"], "No accepted species; heatmap unavailable."
                    if minimum == 1 else "Fewer than two accepted species; tree unavailable."
                )
            else:
                warnings.extend(func(**inputs))
        return warnings

    return render


def _stage_figures_dir(run_dir: Path, stage: str) -> Path:
    figures_dir = run_dir / stage / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    return figures_dir


def _stage_tables_dir(run_dir: Path, stage: str) -> Path:
    tables_dir = run_dir / stage / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    return tables_dir


def _execute_tree_svg_job(
    name: str,
    func: Callable[..., list[str]],
    kwargs: dict[str, Any],
    formats: tuple[FigureFormat, ...],
    labels: dict[int, str] | None = None,
    group_labels: tuple[str, str] = ("Group", "Group"),
    tree_axis: TreeAxis = "default",
    colors: FigureColorsConfig | None = None,
) -> tuple[str, list[str], float, float]:
    started = perf_counter()
    with (
        use_figure_formats(formats), use_trait_labels(labels), use_group_labels(group_labels),
        use_tree_axis(tree_axis), use_figure_colors(colors),
    ):
        warnings = func(**kwargs)
    return name, warnings, started, perf_counter()


def _run_tree_svg_jobs(
    jobs: list[_TreeSvgJob],
    *,
    parallel_workers: int,
    timing_recorder: TimingRecorder | None = None,
    workers: FigureWorkers | None = None,
) -> list[list[str]]:
    if not jobs:
        return []
    formats = figure_formats.get()
    labels = figure_trait_labels.get()
    group_labels = figure_group_labels.get()
    tree_axis = figure_tree_axis.get()
    colors = figure_colors()
    worker_count = max(1, min(int(parallel_workers), len(jobs)))
    if worker_count == 1:
        results = []
        for name, func, kwargs in jobs:
            _, warnings, started, ended = _execute_tree_svg_job(
                name, func, kwargs, formats, labels, group_labels, tree_axis, colors,
            )
            if timing_recorder is not None:
                timing_recorder.record_interval(started, ended, scope="tree_figure_job", stage=name)
            results.append(warnings)
        return results

    warnings_by_index: dict[int, list[str]] = {}
    with (
        nullcontext(workers.executor())
        if workers is not None
        else ProcessPoolExecutor(max_workers=worker_count, mp_context=get_context("spawn"))
    ) as executor:
        future_to_index = {
            executor.submit(
                _execute_tree_svg_job, name, func, kwargs, formats, labels, group_labels, tree_axis,
                colors,
            ): index
            for index, (name, func, kwargs) in enumerate(jobs)
        }
        for future in as_completed(future_to_index):
            index = future_to_index[future]
            _job_name, job_warnings, started, ended = future.result()
            if timing_recorder is not None:
                timing_recorder.record_interval(
                    started, ended, scope="tree_figure_job", stage=_job_name
                )
            warnings_by_index[index] = job_warnings
    return [warnings_by_index.get(index, []) for index in range(len(jobs))]


def write_expression_tree_heatmaps(
    *, run_dir: Path, stage: str, tree_path: Path | None, predictions: pl.DataFrame,
    feature_importance: pl.DataFrame, coefficients: pl.DataFrame, tpm_path: Path,
    species_col: str, feature_col: str, value_col: str,
    trait_name: str = "trait",
    top_feature_expression: pl.DataFrame | None = None,
    feature_limit: int = DEFAULT_TOP_FEATURES,
    orthogroup_annotations: pl.DataFrame | None = None,
    preserve_missing: bool = False, zero_as_missing: bool = False,
    parallel_workers: int = 1, timing_recorder: TimingRecorder | None = None,
    workers: FigureWorkers | None = None, tip_groups: dict[str, str] | None = None,
) -> list[str]:
    """Display only this prediction stage's species using training-selected features."""
    if tree_path is None or predictions.is_empty() or feature_importance.is_empty():
        return []
    annotation = build_tree_feature_heatmap_annotation(
        metadata=predictions.select("species", "true_label", "group_id"),
        group_col="group_id", oof_predictions=predictions,
        tpm_path=tpm_path, species_col=species_col, feature_col=feature_col, value_col=value_col,
        feature_importance=feature_importance, coefficients=coefficients,
        top_feature_expression=top_feature_expression, feature_limit=feature_limit,
        orthogroup_annotations=orthogroup_annotations, require_groups=False,
        preserve_missing=preserve_missing, zero_as_missing=zero_as_missing,
    )
    if annotation.is_empty():
        return []
    annotation.write_csv(_stage_tables_dir(run_dir, stage) / "tree_feature_heatmap_annotation.tsv",
                         separator="\t")
    jobs = [(f"{stage}_tree_feature_heatmap_{suffix}", _write_tree_feature_heatmap_svg, {
        "tree_path": tree_path, "annotation": annotation, "value_col": column,
        "out_path": _stage_figures_dir(run_dir, stage) / f"tree_feature_heatmap_{suffix}.svg",
        "title": "", "cmap_name": cmap, "annotate_features": True,
        "trait_name": trait_name, "tip_groups": tip_groups,
    }) for suffix, column, cmap in [("log2_tpm", "log2_tpm_plus1", "viridis"),
                                    ("zscore", "z_score_log2_tpm", "coolwarm")]]
    results = _run_tree_svg_jobs(jobs, parallel_workers=parallel_workers,
                                timing_recorder=timing_recorder, workers=workers)
    return [warning for result in results for warning in result]


def write_run_tree_prediction_artifacts(
    *,
    run_dir: Path,
    tree_path: Path | None,
    metadata_path: Path,
    tpm_path: Path,
    species_col: str,
    feature_col: str,
    value_col: str,
    trait_col: str,
    group_col: str,
    oof_predictions: pl.DataFrame,
    thresholds: pl.DataFrame,
    feature_importance: pl.DataFrame,
    coefficients: pl.DataFrame,
    pred_external_test: pl.DataFrame | None,
    tpm_species_col: str | None = None,
    include_feature_heatmaps: bool = True,
    top_feature_expression: pl.DataFrame | None = None,
    feature_limit: int = DEFAULT_TOP_FEATURES,
    orthogroup_annotations: pl.DataFrame | None = None,
    parallel_workers: int = 1,
    timing_recorder: TimingRecorder | None = None,
    workers: FigureWorkers | None = None,
    preserve_missing: bool = False,
    zero_as_missing: bool = False,
    final_feature_importance: pl.DataFrame | None = None,
    final_coefficients: pl.DataFrame | None = None,
    pred_inference: pl.DataFrame | None = None,
) -> list[str]:
    """Write run-level tree annotation TSVs and optional Toytree figures."""
    if tree_path is None:
        remove_retired_prediction_trees(run_dir)
        return []
    _require_tree(tree_path)
    metadata = _load_metadata(
        metadata_path,
        species_col=species_col,
        trait_col=trait_col,
        group_col=group_col,
    )
    tip_groups = _tip_group_ids(metadata, group_col)
    ordered_steps: list[tuple[str, int]] = []
    warning_steps: list[list[str]] = []
    svg_jobs: list[_TreeSvgJob] = []

    def add_warning(message: str) -> None:
        warning_steps.append([message])
        ordered_steps.append(("warning", len(warning_steps) - 1))

    def add_svg_job(
        name: str,
        func: Callable[..., list[str]],
        kwargs: dict[str, Any],
    ) -> None:
        svg_jobs.append((name, func, kwargs))
        ordered_steps.append(("job", len(svg_jobs) - 1))

    contrast_annotation = build_contrast_pair_tree_annotation(
        metadata=metadata,
        group_col=group_col,
    )
    if contrast_annotation.height > 0:
        cv_figures_dir = _stage_figures_dir(run_dir, "cv")
        cv_tables_dir = _stage_tables_dir(run_dir, "cv")
        contrast_annotation.write_csv(
            cv_tables_dir / "tree_contrast_pairs_annotation.tsv",
            separator="\t",
            float_precision=8,
            null_value="NA",
        )

    if include_feature_heatmaps:
        feature_annotation = build_tree_feature_heatmap_annotation(
            metadata=metadata,
            tpm_path=tpm_path,
            species_col=tpm_species_col or species_col,
            feature_col=feature_col,
            value_col=value_col,
            group_col=group_col,
            oof_predictions=oof_predictions,
            feature_importance=feature_importance,
            coefficients=coefficients,
            feature_limit=feature_limit,
            orthogroup_annotations=orthogroup_annotations,
            top_feature_expression=top_feature_expression,
            preserve_missing=preserve_missing,
            zero_as_missing=zero_as_missing,
        )
        if feature_annotation.height > 0:
            cv_figures_dir = _stage_figures_dir(run_dir, "cv")
            cv_tables_dir = _stage_tables_dir(run_dir, "cv")
            feature_annotation.write_csv(
                cv_tables_dir / "tree_feature_heatmap_annotation.tsv",
                separator="\t",
                float_precision=8,
                null_value="NA",
            )
            add_svg_job(
                "tree_feature_heatmap_zscore",
                _write_tree_feature_heatmap_svg,
                {
                    "tree_path": tree_path,
                    "annotation": feature_annotation,
                    "value_col": "z_score_log2_tpm",
                    "out_path": cv_figures_dir / "tree_feature_heatmap_zscore.svg",
                    "title": "",
                    "cmap_name": "coolwarm",
                    "annotate_features": orthogroup_annotations is not None,
                    "trait_name": trait_col,
                    "tip_groups": tip_groups,
                },
            )
            add_svg_job(
                "tree_feature_heatmap_log2_tpm",
                _write_tree_feature_heatmap_svg,
                {
                    "tree_path": tree_path,
                    "annotation": feature_annotation,
                    "value_col": "log2_tpm_plus1",
                    "out_path": cv_figures_dir / "tree_feature_heatmap_log2_tpm.svg",
                    "title": "",
                    "cmap_name": "viridis",
                    "annotate_features": orthogroup_annotations is not None,
                    "trait_name": trait_col,
                    "tip_groups": tip_groups,
                },
            )
        else:
            add_warning("Skipped tree feature heatmaps because no top features were available.")

    cv_annotation = build_cv_tree_prediction_annotation(
        metadata=metadata,
        oof_predictions=oof_predictions,
        thresholds=thresholds,
        group_col=group_col,
    )
    if cv_annotation.height > 0:
        cv_figures_dir = _stage_figures_dir(run_dir, "cv")
        cv_tables_dir = _stage_tables_dir(run_dir, "cv")
        cv_annotation.write_csv(
            cv_tables_dir / "tree_prediction_cv_annotation.tsv",
            separator="\t",
            float_precision=8,
            null_value="NA",
        )

    if pred_external_test is not None and pred_external_test.height > 0:
        external_test_tables_dir = _stage_tables_dir(run_dir, "external_test")
        external_annotation = build_external_tree_prediction_annotation(
            metadata=metadata,
            pred_external_test=pred_external_test,
            group_col=group_col,
        )
        external_annotation.write_csv(
            external_test_tables_dir / "tree_prediction_external_annotation.tsv",
            separator="\t",
            float_precision=8,
            null_value="NA",
        )
    target_warnings = []
    if (include_feature_heatmaps and final_feature_importance is not None
            and final_coefficients is not None):
        from phenoradar.cv_display import with_prediction_context

        for stage, predictions in [("external_test", pred_external_test),
                                   ("inference", pred_inference)]:
            if predictions is not None:
                context = with_prediction_context(
                    predictions, metadata_path=metadata_path, species_col=species_col,
                    trait_col=trait_col, group_col=group_col,
                )
                target_warnings.extend(write_expression_tree_heatmaps(
                    run_dir=run_dir, stage=stage, tree_path=tree_path, predictions=context,
                    tpm_path=tpm_path, species_col=tpm_species_col or species_col,
                    feature_col=feature_col,
                    value_col=value_col, feature_importance=final_feature_importance,
                    trait_name=trait_col,
                    coefficients=final_coefficients, feature_limit=feature_limit,
                    orthogroup_annotations=orthogroup_annotations,
                    preserve_missing=preserve_missing,
                    zero_as_missing=zero_as_missing, parallel_workers=parallel_workers,
                    timing_recorder=timing_recorder, workers=workers, tip_groups=tip_groups,
                ))
    svg_warnings = _run_tree_svg_jobs(
        svg_jobs,
        parallel_workers=parallel_workers,
        timing_recorder=timing_recorder,
        workers=workers,
    )
    remove_retired_prediction_trees(run_dir)
    warnings: list[str] = []
    for step_type, index in ordered_steps:
        if step_type == "warning":
            warnings.extend(warning_steps[index])
        else:
            warnings.extend(svg_warnings[index])
    return warnings + target_warnings


def remove_retired_prediction_trees(run_dir: Path) -> None:
    """Retire redundant generated trees, including earlier selective variants."""
    for stage in ["cv", "external_test", "inference", "predict"]:
        directory = run_dir / stage / "figures"
        for stem in ["tree_group", "tree_prediction_cv", "tree_prediction_external",
                     "tree_prediction_inference", "tree_prediction_predict"]:
            for extension in ["svg", "pdf"]:
                for path in [directory / f"{stem}.{extension}",
                             directory / f"{stem}_accepted_only.{extension}",
                             directory / "accepted_only" / f"{stem}.{extension}"]:
                    path.unlink(missing_ok=True)


def write_predict_tree_prediction_artifacts(
    *,
    run_dir: Path,
    tree_path: Path | None,
    metadata_path: Path | None,
    species_col: str,
    trait_col: str,
    group_col: str,
    pred_predict: pl.DataFrame,
    tpm_path: Path | None = None,
    tpm_species_col: str | None = None,
    feature_importance: pl.DataFrame | None = None,
    coefficients: pl.DataFrame | None = None,
    feature_col: str = "orthogroup", value_col: str = "tpm",
    feature_limit: int = DEFAULT_TOP_FEATURES,
    orthogroup_annotations: pl.DataFrame | None = None,
    preserve_missing: bool = False, zero_as_missing: bool = False,
) -> list[str]:
    """Write predict-level tree annotation TSV and optional Toytree figures."""
    if tree_path is None:
        remove_retired_prediction_trees(run_dir)
        return []
    _require_tree(tree_path)
    if metadata_path is None:
        metadata = pred_predict.select("species").with_columns(
            pl.lit(None, dtype=pl.Int8).alias("true_label"),
            pl.lit(None, dtype=pl.String).alias(group_col),
        )
    else:
        metadata = _load_metadata(
            metadata_path,
            species_col=species_col,
            trait_col=trait_col,
            group_col=group_col,
            require_trait=False,
        )
    annotation = build_predict_tree_prediction_annotation(
        metadata=metadata,
        pred_predict=pred_predict,
        group_col=group_col,
    )
    annotation.write_csv(
        _stage_tables_dir(run_dir, "inference") / "tree_prediction_predict_annotation.tsv",
        separator="\t",
        float_precision=8,
        null_value="NA",
    )
    remove_retired_prediction_trees(run_dir)
    if tpm_path is None or feature_importance is None or coefficients is None:
        return []
    return write_expression_tree_heatmaps(
        run_dir=run_dir, stage="inference", tree_path=tree_path, predictions=annotation,
        tpm_path=tpm_path, species_col=tpm_species_col or species_col,
        feature_col=feature_col, value_col=value_col,
        feature_importance=feature_importance, coefficients=coefficients,
        trait_name=trait_col,
        feature_limit=feature_limit,
        orthogroup_annotations=orthogroup_annotations, preserve_missing=preserve_missing,
        zero_as_missing=zero_as_missing, tip_groups=_tip_group_ids(metadata, group_col),
    )


def build_contrast_pair_tree_annotation(
    *,
    metadata: pl.DataFrame,
    group_col: str,
) -> pl.DataFrame:
    """Build ggtree-friendly metadata annotation for grouped species."""
    _require_columns(metadata, {"species", "true_label", group_col}, "metadata TSV")
    group_lookup = _metadata_group_lookup(metadata, group_col=group_col)
    return (
        group_lookup.join(metadata.select(["species", "true_label"]), on="species", how="left")
        .filter(pl.col("group_id").is_not_null() & (pl.col("group_id") != ""))
        .with_columns(
            pl.col("species").alias("label"),
            pl.col("true_label").cast(pl.Int8, strict=False).alias("true_label"),
        )
        .select(["label", "species", "true_label", "group_id"])
        .sort(["group_id", "species"])
    )


def build_tree_feature_heatmap_annotation(
    *,
    metadata: pl.DataFrame,
    tpm_path: Path,
    species_col: str,
    feature_col: str,
    value_col: str,
    group_col: str,
    feature_importance: pl.DataFrame,
    coefficients: pl.DataFrame,
    oof_predictions: pl.DataFrame | None = None,
    feature_limit: int = DEFAULT_TOP_FEATURES,
    orthogroup_annotations: pl.DataFrame | None = None,
    top_feature_expression: pl.DataFrame | None = None,
    preserve_missing: bool = False,
    zero_as_missing: bool = False,
    require_groups: bool = True,
) -> pl.DataFrame:
    """Build long-form feature heatmap values for grouped species and top features."""
    _require_columns(metadata, {"species", "true_label", group_col}, "metadata TSV")
    _require_columns(feature_importance, {"feature", "importance_mean"}, "feature_importance.tsv")
    if feature_limit < 1:
        raise TreePredictionError("feature heatmap limit must be >= 1")

    species_meta = (
        _metadata_group_lookup(metadata, group_col=group_col)
        .join(metadata.select(["species", "true_label"]), on="species", how="left")
        .select(
            [
                "species",
                "true_label",
                "group_id",
            ]
        )
        .unique("species")
        .sort(["group_id", "species"])
    )
    if require_groups:
        species_meta = species_meta.filter(
            pl.col("group_id").is_not_null() & (pl.col("group_id") != ""))
    if oof_predictions is not None:
        species_meta = species_meta.join(oof_predictions.select("species").unique(),
                                         on="species", how="semi")
    if species_meta.height == 0:
        return _empty_feature_heatmap_annotation()
    if oof_predictions is None:
        species_meta = species_meta.with_columns(pl.lit(None, dtype=pl.Float64).alias("prob"))
    else:
        _require_columns(oof_predictions, {"species", "prob"}, "prediction_cv.tsv")
        prediction_probs = (
            oof_predictions.with_columns(
                pl.col("species").cast(pl.String, strict=False).str.strip_chars().alias("species"),
                pl.col("prob").cast(pl.Float64, strict=False).alias("prob"),
            )
            .drop_nulls(["species"])
            .group_by("species")
            .agg(
                pl.col("prob").mean().alias("prob"),
                *(
                    [pl.col("decision_status").first()]
                    if "decision_status" in oof_predictions.columns
                    else []
                ),
                *([pl.col("fold_id").cast(pl.String).first()]
                  if "fold_id" in oof_predictions.columns else []),
            )
        )
        species_meta = species_meta.join(prediction_probs, on="species", how="left")

    top_features = (
        feature_importance.drop_nulls(["feature", "importance_mean"])
        .with_columns(
            pl.col("feature").cast(pl.String, strict=False).str.strip_chars().alias("feature"),
            pl.col("importance_mean").cast(pl.Float64, strict=False).alias("importance_mean"),
        )
        .filter(pl.col("feature").is_not_null() & (pl.col("feature") != ""))
        .sort(["importance_mean", "feature"], descending=[True, False])
        .head(feature_limit)
        .with_row_index("feature_rank", offset=1)
        .select(["feature_rank", "feature", "importance_mean"])
    )
    if top_features.height == 0:
        return _empty_feature_heatmap_annotation()
    top_features = _join_orthogroup_annotations(
        top_features,
        orthogroup_annotations=orthogroup_annotations,
    )

    coef_lookup = _coefficient_lookup(coefficients)
    grid = species_meta.join(top_features, how="cross")
    requested_species = list(species_meta.select("species").to_series().to_list())
    requested_features = list(top_features.select("feature").to_series().to_list())
    expression = _cached_expression_for_heatmap(
        top_feature_expression,
        species=requested_species,
        features=requested_features,
        preserve_missing=preserve_missing,
    )
    if expression is None:
        expression = _load_expression_for_heatmap(
            tpm_path=tpm_path,
            species=requested_species,
            features=requested_features,
            species_col=species_col,
            feature_col=feature_col,
            value_col=value_col,
        )
    annotated = (
        grid.join(expression, on=["species", "feature"], how="left")
        .with_columns(
            pl.col("tpm").fill_nan(None) if preserve_missing else pl.col("tpm").fill_null(0.0)
        )
        .join(coef_lookup, on="feature", how="left")
        .with_columns(
            (
                pl.col("tpm").is_null()
                | ~pl.col("tpm").is_finite()
                | (pl.lit(zero_as_missing) & (pl.col("tpm") == 0))
            ).alias("is_missing")
        )
        .with_columns(
            pl.when(pl.col("is_missing"))
            .then(None)
            .otherwise((pl.col("tpm") + 1.0).log(base=2.0))
            .alias("log2_tpm_plus1")
        )
    )
    stats = annotated.group_by("feature").agg(
        pl.col("log2_tpm_plus1").mean().alias("__feature_mean"),
        pl.col("log2_tpm_plus1").std(ddof=0).alias("__feature_std"),
    )
    return (
        annotated.join(stats, on="feature", how="left")
        .with_columns(
            pl.when(pl.col("is_missing"))
            .then(None)
            .when(pl.col("__feature_std").is_null() | (pl.col("__feature_std") <= 0.0))
            .then(0.0)
            .otherwise(
                (pl.col("log2_tpm_plus1") - pl.col("__feature_mean")) / pl.col("__feature_std")
            )
            .alias("z_score_log2_tpm"),
            pl.col("species").alias("label"),
        )
        .select(
            [
                "label",
                "species",
                "true_label",
                "prob",
                "group_id",
                "feature_rank",
                "feature",
                "orthogroup_annotation_taxid",
                "orthogroup_annotation",
                "importance_mean",
                "coef_mean",
                "tpm",
                "log2_tpm_plus1",
                "z_score_log2_tpm",
                *(["is_missing"] if preserve_missing else []),
                *(["decision_status"] if "decision_status" in annotated.columns else []),
                *(["fold_id"] if "fold_id" in annotated.columns else []),
            ]
        )
        .sort(["feature_rank", "group_id", "species"])
    )


def build_cv_tree_prediction_annotation(
    *,
    metadata: pl.DataFrame,
    oof_predictions: pl.DataFrame,
    thresholds: pl.DataFrame,
    group_col: str,
) -> pl.DataFrame:
    """Build ggtree-friendly CV annotation for grouped validation species."""
    _require_columns(oof_predictions, {"fold_id", "species", "label", "prob"}, "prediction_cv.tsv")
    threshold = _fixed_probability_threshold(thresholds)
    predictions = oof_predictions.with_columns(
        pl.col("species").cast(pl.String, strict=False).str.strip_chars().alias("species"),
        pl.col("fold_id").cast(pl.String, strict=False).alias("fold_id"),
        pl.col("label").cast(pl.Int8, strict=False).alias("true_label"),
        pl.col("prob").cast(pl.Float64, strict=False).alias("prob"),
    )
    if "uncertainty_std" not in predictions.columns:
        predictions = predictions.with_columns(
            pl.lit(None, dtype=pl.Float64).alias("uncertainty_std")
        )
    joined = predictions.drop("group_id", strict=False).join(
        _metadata_group_lookup(metadata, group_col=group_col), on="species", how="left"
    )
    return (
        joined.filter(pl.col("group_id").is_not_null() & (pl.col("group_id") != ""))
        .with_columns(
            pl.col("species").alias("label"),
            (
                prediction_label_expr(oof_predictions)
                if "pred_label_selective" in oof_predictions.columns
                else (pl.col("prob") >= threshold)
            )
            .cast(pl.Int8)
            .alias("pred_label"),
        )
        .select(
            [
                "label",
                "species",
                "true_label",
                "prob",
                "pred_label",
                "uncertainty_std",
                "group_id",
                "fold_id",
                *[
                    name
                    for name in ("decision_status", "information_coverage")
                    if name in predictions.columns
                ],
            ]
        )
        .sort(["group_id", "fold_id", "species"])
    )


def build_external_tree_prediction_annotation(
    *,
    metadata: pl.DataFrame,
    pred_external_test: pl.DataFrame,
    group_col: str,
) -> pl.DataFrame:
    """Build ggtree-friendly external-test annotation."""
    _require_columns(
        pred_external_test,
        {"species", "true_label", "prob", "pred_label_fixed_threshold"},
        "prediction_external_test.tsv",
    )
    predictions = pred_external_test.with_columns(
        pl.col("species").cast(pl.String, strict=False).str.strip_chars().alias("species"),
        pl.col("true_label").cast(pl.Int8, strict=False).alias("true_label"),
        pl.col("prob").cast(pl.Float64, strict=False).alias("prob"),
        prediction_label_expr(pred_external_test).cast(pl.Int8, strict=False).alias("pred_label"),
    )
    if "uncertainty_std" not in predictions.columns:
        predictions = predictions.with_columns(
            pl.lit(None, dtype=pl.Float64).alias("uncertainty_std")
        )
    return (
        predictions.join(
            _metadata_group_lookup(metadata, group_col=group_col), on="species", how="left"
        )
        .with_columns(
            pl.col("species").alias("label"),
        )
        .select(
            [
                "label",
                "species",
                "true_label",
                "prob",
                "pred_label",
                "uncertainty_std",
                "group_id",
                *[
                    name
                    for name in ("decision_status", "information_coverage")
                    if name in predictions.columns
                ],
            ]
        )
        .sort("species")
    )


def build_predict_tree_prediction_annotation(
    *,
    metadata: pl.DataFrame,
    pred_predict: pl.DataFrame,
    group_col: str,
) -> pl.DataFrame:
    """Build ggtree-friendly prediction annotation."""
    _require_columns(
        pred_predict,
        {
            "species",
            "true_label",
            "prob",
            "pred_label_fixed_threshold",
        },
        "prediction_inference.tsv",
    )
    predictions = pred_predict.with_columns(
        pl.col("species").cast(pl.String, strict=False).str.strip_chars().alias("species"),
        pl.col("true_label").cast(pl.Int8, strict=False).alias("true_label"),
        pl.col("prob").cast(pl.Float64, strict=False).alias("prob"),
        prediction_label_expr(pred_predict)
        .cast(pl.Int8, strict=False)
        .alias("pred_label_fixed_threshold"),
    )
    if "uncertainty_std" not in predictions.columns:
        predictions = predictions.with_columns(
            pl.lit(None, dtype=pl.Float64).alias("uncertainty_std")
        )
    return (
        predictions.join(
            _metadata_group_lookup(metadata, group_col=group_col), on="species", how="left"
        )
        .with_columns(
            pl.col("species").alias("label"),
        )
        .select(
            [
                "label",
                "species",
                "true_label",
                "prob",
                "pred_label_fixed_threshold",
                "uncertainty_std",
                "group_id",
                *[
                    name
                    for name in ("decision_status", "information_coverage")
                    if name in predictions.columns
                ],
            ]
        )
        .sort("species")
    )


def _load_metadata(
    path: Path,
    *,
    species_col: str,
    trait_col: str,
    group_col: str,
    require_trait: bool = True,
) -> pl.DataFrame:
    try:
        metadata = canonical_metadata(pl.read_csv(path, separator="\t"))
    except FileNotFoundError as exc:
        raise TreePredictionError(f"Metadata file not found: {path}") from exc
    except Exception as exc:
        raise TreePredictionError(f"Failed to read metadata TSV: {path}: {exc}") from exc

    required = {species_col}
    if require_trait:
        required.update({trait_col, group_col})
    _require_columns(metadata, required, "metadata TSV")
    if group_col not in metadata.columns:
        metadata = metadata.with_columns(pl.lit(None, dtype=pl.String).alias(group_col))
    normalized = metadata.with_columns(
        pl.col(species_col).cast(pl.String, strict=False).str.strip_chars().alias("species"),
        pl.col(group_col).cast(pl.String, strict=False).str.strip_chars().alias(group_col),
    )
    if trait_col in normalized.columns:
        normalized = normalized.with_columns(
            pl.col(trait_col).cast(pl.Int8, strict=False).alias("true_label")
        )
    return normalized


def _metadata_group_lookup(metadata: pl.DataFrame, *, group_col: str) -> pl.DataFrame:
    return (
        metadata.select(
            [
                pl.col("species"),
                pl.col(group_col)
                .cast(pl.String, strict=False)
                .str.strip_chars()
                .alias("group_id"),
            ]
        )
        .unique("species")
        .sort("species")
    )


def _cached_expression_for_heatmap(
    expression: pl.DataFrame | None,
    *,
    species: list[str],
    features: list[str],
    preserve_missing: bool = False,
) -> pl.DataFrame | None:
    if expression is None:
        return None
    required = {"species", "feature", "tpm"}
    if not required.issubset(expression.columns):
        raise TreePredictionError("Cached feature expression table schema is invalid")
    requested_species = set(species)
    requested_features = set(features)
    normalized = (
        expression.select(
            pl.col("species").cast(pl.String, strict=False).str.strip_chars().alias("species"),
            pl.col("feature").cast(pl.String, strict=False).str.strip_chars().alias("feature"),
            pl.col("tpm").cast(pl.Float64, strict=False).alias("tpm"),
        )
        .filter(
            pl.col("species").is_in(species)
            & pl.col("feature").is_in(features)
        )
    )
    cached_species = set(normalized.get_column("species").drop_nulls().to_list())
    cached_features = set(normalized.get_column("feature").drop_nulls().to_list())
    if not requested_species.issubset(cached_species) or not requested_features.issubset(
        cached_features
    ):
        return None
    invalid = pl.col("tpm").is_infinite() | (pl.col("tpm") < 0.0)
    if not preserve_missing:
        invalid = invalid | pl.col("tpm").is_null() | pl.col("tpm").is_nan()
    if normalized.filter(invalid).height:
        raise TreePredictionError(
            "Cached feature expression table contains invalid TPM values"
        )
    total = pl.col("tpm").sum()
    if preserve_missing:
        total = pl.when(pl.col("tpm").is_null().all()).then(None).otherwise(total)
    return normalized.group_by(["species", "feature"]).agg(total.alias("tpm"))


def _load_expression_for_heatmap(
    *,
    tpm_path: Path,
    species: list[str],
    features: list[str],
    species_col: str,
    feature_col: str,
    value_col: str,
) -> pl.DataFrame:
    try:
        schema_scan = pl.scan_csv(tpm_path, separator="\t")
        schema_columns = set(schema_scan.collect_schema().names())
    except FileNotFoundError as exc:
        raise TreePredictionError(f"Expression file not found: {tpm_path}") from exc
    except (OSError, pl.exceptions.PolarsError) as exc:
        raise TreePredictionError(f"Failed to read expression TSV: {tpm_path}") from exc
    required = {species_col, feature_col, value_col}
    missing = sorted(required - schema_columns)
    if missing:
        raise TreePredictionError(
            f"Missing required columns in expression TSV: {', '.join(missing)}"
        )
    if _EXPRESSION_SOURCE_LINE_COL in schema_columns:
        raise TreePredictionError(
            "Expression TSV uses a reserved internal column name: "
            f"{_EXPRESSION_SOURCE_LINE_COL}"
        )

    try:
        expression = pl.scan_csv(
            tpm_path,
            separator="\t",
            schema_overrides={value_col: pl.String},
            row_index_name=_EXPRESSION_SOURCE_LINE_COL,
            row_index_offset=2,
        )
    except (OSError, pl.exceptions.PolarsError) as exc:
        raise TreePredictionError(f"Failed to read expression TSV: {tpm_path}") from exc

    species_value = pl.col(species_col).cast(pl.String, strict=False).str.strip_chars()
    feature_value = pl.col(feature_col).cast(pl.String, strict=False).str.strip_chars()
    raw_value = pl.col(value_col).cast(pl.String, strict=False).str.strip_chars()
    parsed_value = raw_value.cast(pl.Float64, strict=False)
    invalid_reason_mask = (
        pl.when(raw_value.is_null() | (raw_value == ""))
        .then(pl.lit(1, dtype=pl.UInt8))
        .when(parsed_value.is_null())
        .then(pl.lit(2, dtype=pl.UInt8))
        .when(~parsed_value.is_finite())
        .then(pl.lit(4, dtype=pl.UInt8))
        .when(parsed_value < 0.0)
        .then(pl.lit(8, dtype=pl.UInt8))
        .otherwise(pl.lit(0, dtype=pl.UInt8))
    )
    normalized = (
        expression.select(
            species_value.alias("species"),
            feature_value.alias("feature"),
            parsed_value.alias("__parsed_value"),
            invalid_reason_mask.alias("__invalid_reason_mask"),
            pl.col(_EXPRESSION_SOURCE_LINE_COL).alias("__source_line"),
        )
        .filter(pl.col("species").is_in(species) & pl.col("feature").is_in(features))
        .with_columns(
            pl.when(pl.col("__invalid_reason_mask") == 0)
            .then(pl.col("__parsed_value"))
            .otherwise(pl.lit(float("nan")))
            .alias("tpm")
        )
    )
    invalid = pl.col("__invalid_reason_mask") != 0
    data_scan = (
        normalized
        .group_by(["species", "feature"])
        .agg(
            pl.col("tpm").sum(),
            invalid.sum().alias("__invalid_count"),
            pl.col("__source_line").min().alias("__group_first_line"),
            pl.col("__source_line").filter(invalid).min().alias("__invalid_line"),
            pl.col("__invalid_reason_mask").max().alias("__invalid_reason_mask"),
        )
    )
    aggregate_overflow = (pl.col("__invalid_count") == 0) & ~pl.col("tpm").is_finite()
    data_scan = (
        data_scan.with_columns(
            pl.when(aggregate_overflow)
            .then(pl.lit(1, dtype=pl.UInt32))
            .otherwise(pl.col("__invalid_count"))
            .alias("__invalid_count"),
            pl.when(aggregate_overflow)
            .then(pl.col("__group_first_line"))
            .otherwise(pl.col("__invalid_line"))
            .alias("__invalid_line"),
            pl.when(aggregate_overflow)
            .then(pl.lit(16, dtype=pl.UInt8))
            .otherwise(pl.col("__invalid_reason_mask"))
            .alias("__invalid_reason_mask"),
        ).drop("__group_first_line")
    )
    try:
        data = data_scan.collect()
    except (OSError, pl.exceptions.PolarsError) as exc:
        raise TreePredictionError(f"Failed to read expression TSV: {tpm_path}: {exc}") from exc

    invalid_rows = (
        data.filter(pl.col("__invalid_count") > 0).sort("__invalid_line").head(10)
    )
    if invalid_rows.height > 0:
        total = int(data.select(pl.col("__invalid_count").sum()).item())
        examples: list[str] = []
        for row in invalid_rows.iter_rows(named=True):
            reason_mask = int(row["__invalid_reason_mask"])
            reasons = ",".join(
                label for flag, label in _INVALID_TPM_REASON_LABELS if reason_mask & flag
            )
            examples.append(
                f"first_invalid_line={row['__invalid_line']}: species={row['species']!r}, "
                f"feature={row['feature']!r}, example_reasons_in_coordinate=({reasons})"
            )
        raise TreePredictionError(
            "Invalid expression TSV: consumed TPM values must be non-negative finite numbers; "
            f"invalid_rows={total}; examples: {'; '.join(examples)}"
        )
    return data.select(["species", "feature", "tpm"])


def _coefficient_lookup(coefficients: pl.DataFrame) -> pl.DataFrame:
    if not {"feature", "coef_mean"}.issubset(coefficients.columns):
        return pl.DataFrame(
            {"feature": [], "coef_mean": []},
            schema={"feature": pl.String, "coef_mean": pl.Float64},
        )
    data = coefficients.with_columns(
        pl.col("feature").cast(pl.String, strict=False).str.strip_chars().alias("feature"),
        pl.col("coef_mean").cast(pl.Float64, strict=False).alias("coef_mean"),
    )
    if "method" in data.columns:
        data = data.filter(pl.col("method") == "coef_signed")
    return data.select(["feature", "coef_mean"]).unique("feature")


def _empty_feature_heatmap_annotation() -> pl.DataFrame:
    return pl.DataFrame(
        schema={
            "label": pl.String,
            "species": pl.String,
            "true_label": pl.Int8,
            "prob": pl.Float64,
            "group_id": pl.String,
            "feature_rank": pl.UInt32,
            "feature": pl.String,
            "orthogroup_annotation_taxid": pl.String,
            "orthogroup_annotation": pl.String,
            "importance_mean": pl.Float64,
            "coef_mean": pl.Float64,
            "tpm": pl.Float64,
            "log2_tpm_plus1": pl.Float64,
            "z_score_log2_tpm": pl.Float64,
        }
    )


def _join_orthogroup_annotations(
    top_features: pl.DataFrame,
    *,
    orthogroup_annotations: pl.DataFrame | None,
) -> pl.DataFrame:
    if orthogroup_annotations is None:
        return top_features.with_columns(
            [
                pl.lit(None, dtype=pl.String).alias("orthogroup_annotation_taxid"),
                pl.lit(None, dtype=pl.String).alias("orthogroup_annotation"),
            ]
        )
    required = {"feature", "orthogroup_annotation_taxid", "orthogroup_annotation"}
    if not required.issubset(orthogroup_annotations.columns):
        raise TreePredictionError("orthogroup annotation table schema is invalid")
    annotations = (
        orthogroup_annotations.select(
            [
                pl.col("feature").cast(pl.String, strict=False).str.strip_chars().alias("feature"),
                pl.col("orthogroup_annotation_taxid")
                .cast(pl.String, strict=False)
                .str.strip_chars()
                .alias("orthogroup_annotation_taxid"),
                pl.col("orthogroup_annotation")
                .cast(pl.String, strict=False)
                .str.strip_chars()
                .alias("orthogroup_annotation"),
            ]
        )
        .filter(pl.col("feature").is_not_null() & (pl.col("feature") != ""))
        .unique("feature")
    )
    return top_features.join(annotations, on="feature", how="left")


def _require_tree(tree_path: Path) -> None:
    if not tree_path.exists():
        raise TreePredictionError(f"Input tree not found: {tree_path}")
    if not tree_path.is_file():
        raise TreePredictionError(f"Input tree is not a file: {tree_path}")


def _require_columns(frame: pl.DataFrame, required: set[str], context: str) -> None:
    missing = sorted(required - set(frame.columns))
    if missing:
        raise TreePredictionError(f"Missing required columns in {context}: {', '.join(missing)}")


def _fixed_probability_threshold(thresholds: pl.DataFrame) -> float:
    _require_columns(thresholds, {"threshold_name", "threshold_value"}, "thresholds.tsv")
    row = thresholds.filter(
        pl.col("threshold_name") == FIXED_PROBABILITY_THRESHOLD_NAME
    )
    if row.height == 0:
        raise TreePredictionError(
            f"thresholds.tsv must contain {FIXED_PROBABILITY_THRESHOLD_NAME}"
        )
    raw = row.select("threshold_value").to_series().to_list()[0]
    if raw is None:
        raise TreePredictionError("Selected threshold_value is null")
    return float(raw)


@_tree_population_figures
def _write_tree_prediction_svg(
    *,
    tree_path: Path,
    annotation: pl.DataFrame,
    out_path: Path,
    title: str,
    tracks: list[str],
) -> list[str]:
    if annotation.height == 0:
        return [f"Skipped {out_path.name}: annotation table is empty."]
    try:
        toytree = importlib.import_module("toytree")
    except ImportError:
        return [
            f"Skipped {out_path.name}: Toytree is unavailable. Reinstall phenoradar or "
            "install toytree manually to enable tree figures."
        ]

    try:
        tree = toytree.tree(str(tree_path))
    except Exception as exc:
        raise TreePredictionError(f"Failed to read tree with Toytree: {tree_path}") from exc

    tip_labels = [str(v) for v in tree.get_tip_labels()]
    tip_set = set(tip_labels)
    requested_species = [
        str(v)
        for v in annotation.select("species").to_series().to_list()
        if v is not None and str(v) in tip_set
    ]
    requested_species = _unique_preserve_order(requested_species)
    missing_count = annotation.height - len(requested_species)
    warnings: list[str] = []
    if missing_count > 0:
        warnings.append(
            f"{out_path.name}: skipped {missing_count} annotation row(s) absent from the tree."
        )
    if len(requested_species) < 2:
        warnings.append(
            f"Skipped {out_path.name}: fewer than two annotated species are in the tree."
        )
        return warnings

    if len(requested_species) < len(tip_labels):
        try:
            tree = tree.mod.prune(*requested_species)
        except Exception as exc:
            raise TreePredictionError(f"Failed to prune tree for {out_path.name}") from exc
    requested_set = set(requested_species)
    _draw_toytree_heatmap(
        tree=tree,
        tip_labels=[tip for tip in tip_labels if tip in requested_set],
        annotation=annotation,
        out_path=out_path,
        title=title,
        tracks=tracks,
        toytree_module=toytree,
    )
    return warnings


def _tip_group_ids(frame: pl.DataFrame, group_col: str = "group_id") -> dict[str, str]:
    if not {"species", group_col}.issubset(frame.columns):
        return {}
    return {
        str(species): group_id
        for species, group in frame.select("species", group_col).unique().iter_rows()
        if species is not None and group is not None
        and (group_id := str(group).strip()) not in {"", "NA"}
    }


def _group_ordered_tips(tree: Any, tip_groups: dict[str, str]) -> list[str]:
    """Rotate sibling subtrees for group order, preserving all clades."""
    if not tip_groups:
        return [str(tip) for tip in tree.get_tip_labels()]
    ranks: dict[Any, tuple[int, int, str]] = {}
    ordered_children: dict[Any, list[Any]] = {}
    for node in tree.treenode.traverse("postorder"):
        if not node.children:
            group = tip_groups.get(str(node.name))
            if group is not None:
                ranks[node] = (0, int(group), "") if group.isdecimal() else (1, 0, group)
            continue
        grouped = sorted(
            (child for child in node.children if child in ranks),
            key=ranks.__getitem__,
            reverse=True,  # Toytree positions tips from bottom to top.
        )
        if grouped:
            ranks[node] = ranks[grouped[0]]
        ordered = iter(grouped)
        ordered_children[node] = [
            next(ordered) if child in ranks else child for child in node.children
        ]
    tips = []
    stack = [tree.treenode]
    while stack:
        node = stack.pop()
        if node.children:
            stack.extend(reversed(ordered_children[node]))
        else:
            tips.append(str(node.name))
    return tips


@_tree_population_figures
def _write_tree_feature_heatmap_svg(
    *,
    tree_path: Path,
    annotation: pl.DataFrame,
    value_col: str,
    out_path: Path,
    title: str,
    cmap_name: str,
    annotate_features: bool = False,
    tracks: list[str] | None = None,
    trait_name: str = "trait",
    tip_groups: dict[str, str] | None = None,
) -> list[str]:
    if annotation.height == 0:
        return [f"Skipped {out_path.name}: annotation table is empty."]
    try:
        toytree = importlib.import_module("toytree")
    except ImportError:
        return [
            f"Skipped {out_path.name}: Toytree is unavailable. Reinstall phenoradar or "
            "install toytree manually to enable tree figures."
        ]

    try:
        tree = toytree.tree(str(tree_path))
    except Exception as exc:
        raise TreePredictionError(f"Failed to read tree with Toytree: {tree_path}") from exc

    tip_labels = _group_ordered_tips(tree, tip_groups or {})
    tip_set = set(tip_labels)
    requested_species = [
        str(v)
        for v in annotation.select("species").unique().to_series().to_list()
        if v is not None and str(v) in tip_set
    ]
    requested_species = _unique_preserve_order(requested_species)
    total_species = annotation.select("species").unique().height
    missing_count = total_species - len(requested_species)
    warnings: list[str] = []
    if missing_count > 0:
        warnings.append(
            f"{out_path.name}: skipped {missing_count} species absent from the tree."
        )
    if len(requested_species) < 1:
        warnings.append(
            f"Skipped {out_path.name}: no annotated species are in the tree."
        )
        return warnings

    if len(requested_species) < len(tip_labels):
        try:
            tree = tree.mod.prune(*requested_species)
        except Exception as exc:
            raise TreePredictionError(f"Failed to prune tree for {out_path.name}") from exc
    requested_set = set(requested_species)
    _draw_toytree_feature_heatmap(
        tree=tree,
        tip_labels=[tip for tip in tip_labels if tip in requested_set],
        annotation=annotation,
        value_col=value_col,
        out_path=out_path,
        title=title,
        cmap_name=cmap_name,
        annotate_features=annotate_features,
        tracks=tree_context_tracks(annotation) if tracks is None else tracks,
        trait_name=trait_name,
        toytree_module=toytree,
    )
    return warnings


def _dated_tree_axis(root_to_tip: Sequence[float]) -> tuple[float, list[float]]:
    """Return the root age and age ticks for an ultrametric tree in Ma."""
    age = max(root_to_tip)
    if not math.isclose(min(root_to_tip), age, rel_tol=1e-6, abs_tol=1e-8):
        raise TreePredictionError("Age (Ma) requires an ultrametric tree with lengths in Ma.")
    locator = MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10])
    ticks = [float(value) for value in locator.tick_values(0, age) if 0 <= value <= age]
    return age, ticks


def _tree_table_canvas(
    tree: Any, tip_labels: list[str], *, table_width: int, header_height: int,
    tree_width: int = 224,
) -> tuple[Any, Any, Any, int, Any]:
    """Use separate, aligned tree and table axes with dimensions in pixels.

    The header above the tree accommodates heatmap legends.
    """
    toyplot = importlib.import_module("toyplot")
    tree_right = 12 + tree_width
    table_left = tree_right + 12
    width = table_left + table_width + 12
    bottom = header_height + 18 * tree.ntips
    show_age = figure_tree_axis.get() == "age" and tree.ntips > 1
    height = bottom + (44 if show_age else 24)
    canvas = toyplot.Canvas(width=width, height=height, style={"background-color": "white"})
    tree_axes = canvas.cartesian(bounds=(12, tree_right, header_height, bottom), padding=0)
    if tree.ntips > 1:
        # Pruning can move a surviving child when its parent edge is contracted.
        fixed_order = tip_labels if tip_labels != tree.get_tip_labels() else None
        edge_style = (
            {} if figure_colors().tree_branch == FigureColorsConfig().tree_branch
            else {"stroke": figure_colors().tree_branch}
        )
        tree.draw(axes=tree_axes, layout="r", tip_labels=False, node_sizes=0, scale_bar=False,
                  fixed_order=fixed_order, edge_style=edge_style)
    tree_axes.show = show_age
    if show_age:
        root_height = tree.treenode.height
        age, ticks = _dated_tree_axis([
            root_height - tree[i].height for i in range(tree.ntips)
        ])
        # Toytree's right-facing layout uses negative node heights and present = 0.
        tree_axes.x.domain.min = -(age or 0.1)
        tree_axes.x.domain.max = 0
        tree_axes.y.show = False
        tree_axes.x.show = True
        tree_axes.x.ticks.show = True
        locator = importlib.import_module("toyplot.locator")
        tree_axes.x.ticks.locator = locator.Explicit(
            [-tick for tick in reversed(ticks)], [f"{tick:g}" for tick in reversed(ticks)],
        )
        tree_axes.x.label.text = "Age (Ma)"
    tree_axes.y.domain.min = -0.5
    tree_axes.y.domain.max = tree.ntips - 0.5
    axes = canvas.cartesian(
        bounds=(table_left, table_left + table_width, header_height, bottom),
        padding=0, xmin=0, xmax=table_width, ymin=-0.5, ymax=tree.ntips - 0.5,
        show=False,
    )
    headers = canvas.cartesian(
        bounds=(table_left, table_left + table_width, 12, header_height - 8),
        padding=0, xmin=0, xmax=table_width, ymin=0, ymax=1, show=False,
    )
    return canvas, axes, headers, width, tree_axes


def _draw_toytree_heatmap(
    *,
    tree: Any,
    tip_labels: list[str],
    annotation: pl.DataFrame,
    out_path: Path,
    title: str,
    tracks: list[str],
    toytree_module: Any,
) -> None:
    by_species = {str(row["species"]): row for row in annotation.iter_rows(named=True)}
    cell_text_by_track: dict[str, list[str]] = {}
    for track in tracks:
        values: list[str] = []
        for species in tip_labels:
            row = by_species.get(species)
            value = _track_display_value(track, row)
            values.append(_format_cell_value(track, value))
        cell_text_by_track[track] = values
    track_widths = [
        _text_column_width_px(cell_text_by_track[track] if track == "prob" else
                              [_track_label(track), *cell_text_by_track[track]])
        for track in tracks
    ]
    annotation_width = sum(track_widths)
    species_label_width = _text_column_width_px(tip_labels, min_width=120, padding=28)
    header_height = max(64, 16 + 6 * max(len(_track_label(track)) for track in tracks))
    canvas, axes, headers, _width, _tree_axes = _tree_table_canvas(
        tree, tip_labels, table_width=annotation_width + species_label_width + 40,
        header_height=header_height,
    )

    column_start_px = 18
    column_cursor_px = column_start_px
    for track_index, track in enumerate(tracks):
        track_width = track_widths[track_index]
        x = column_cursor_px + track_width / 2.0
        titles: list[str] = []
        values = cell_text_by_track[track]
        for species in tip_labels:
            row = by_species.get(species)
            value = _track_display_value(track, row)
            titles.append(f"{species} {_track_label(track)}={_format_value(value)}")
        axes.text(
            [x] * len(tip_labels),
            list(range(len(tip_labels))),
            values,
            color=_TEXT_COLOR,
            title=titles,
            style={"font-size": "9px", "text-anchor": "middle"},
        )
        headers.text(
            x,
            0,
            _toyplot_trait_text(_track_label(track)),
            angle=90,
            color=_TEXT_COLOR,
            style={"font-size": "9px", "text-anchor": "start"},
        )
        column_cursor_px += track_width
    species_x = column_cursor_px + 16
    axes.text(
        [species_x] * len(tip_labels),
        list(range(len(tip_labels))),
        tip_labels,
        color=_TEXT_COLOR,
        title=tip_labels,
        style={"font-size": "9px", "text-anchor": "start"},
    )
    _save_toytree_figure(canvas=canvas, out_path=out_path, toytree_module=toytree_module)


def _feature_heatmap_label(
    feature: object, annotation: object, *, annotation_limit: int | None = None,
) -> str:
    from phenoradar.figures import _feature_address

    feature_text = _feature_address(str(feature))[1]
    if not _has_text(annotation):
        return feature_text
    description = " ".join(str(annotation).split())
    if annotation_limit is not None:
        import textwrap

        description = textwrap.shorten(description, width=annotation_limit, placeholder="…")
    return f"{feature_text}: {description}"


def _feature_heatmap_title(feature: object, annotation: object) -> str:
    from phenoradar.figures import _feature_address

    feature_text = _feature_address(str(feature))[1]
    if not _has_text(annotation):
        return feature_text
    return f"{feature_text}: {' '.join(str(annotation).split())}"


def _feature_label_depth_px(labels: list[str]) -> int:
    text = importlib.import_module("toyplot.text")
    left, right, _, _ = text.extents(
        labels, angle=0,
        style={"font-family": "Helvetica", "font-size": "9px", "text-anchor": "start"},
    )
    return math.ceil(float(max(right - left))) + 10


def _feature_header_label(label: str) -> str:
    """Fit a long rotated annotation into two lines without breaking words."""
    words = label.split()
    if len(label) <= 45 or len(words) < 2:
        return html.escape(label)
    split = min(range(1, len(words)), key=lambda i: abs(
        len(" ".join(words[:i])) - len(" ".join(words[i:])),
    ))
    return "<br/>".join(html.escape(" ".join(part)) for part in (words[:split], words[split:]))


def _draw_toytree_feature_heatmap(
    *,
    tree: Any,
    tip_labels: list[str],
    annotation: pl.DataFrame,
    value_col: str,
    out_path: Path,
    title: str,
    cmap_name: str,
    annotate_features: bool,
    toytree_module: Any,
    tracks: list[str],
    trait_name: str,
) -> None:
    feature_rows = (
        annotation.select(["feature_rank", "feature", "orthogroup_annotation"])
        .unique("feature")
        .sort("feature_rank")
        .iter_rows(named=True)
    )
    feature_records = list(feature_rows)
    features = [str(row["feature"]) for row in feature_records]
    if annotate_features:
        feature_labels = [
            _feature_heatmap_label(row["feature"], row.get("orthogroup_annotation"))
            for row in feature_records
        ]
        feature_titles = [
            _feature_heatmap_title(row["feature"], row.get("orthogroup_annotation"))
            for row in feature_records
        ]
    else:
        feature_labels = features
        feature_titles = features
    if value_col == "residue":
        # Only descriptions may be shortened: the OG and original MSA site are essential.
        feature_labels = [_feature_heatmap_label(
            row["feature"], row.get("orthogroup_annotation") if annotate_features else None,
            annotation_limit=80,
        ) for row in feature_records]
    feature_labels = [_feature_header_label(label) for label in feature_labels]
    feature_step = 26.0
    context = annotation.unique("species")
    context_rows = {str(row["species"]): row for row in context.iter_rows(named=True)}
    context_columns = ["true_label", "prob", *tracks]
    context_xs = []
    context_widths = []
    cursor = 0.0
    for track in context_columns:
        values = [_format_cell_value(track, context_rows.get(s, {}).get(track)) for s in tip_labels]
        heading = trait_heading(trait_name) if track == "true_label" else _track_label(track)
        # The probability heading is vertical; only its cells determine column width.
        width_labels = values if track == "prob" else [heading, *values]
        cell_width = _text_column_width_px(width_labels, min_width=34, padding=12)
        context_widths.append(cell_width)
        context_xs.append(cursor + cell_width / 2)
        cursor += cell_width
    feature_start_x = cursor + 18.0
    feature_xs = [
        feature_start_x + feature_index * feature_step
        for feature_index in range(len(feature_labels))
    ]
    heatmap_end_x = feature_xs[-1] + feature_step / 2.0
    species_x = heatmap_end_x + 12
    context_headings = [trait_heading(trait_name) if track == "true_label" else _track_label(track)
                        for track in context_columns]
    feature_label_depth_px = _feature_label_depth_px(
        [*feature_labels, *(_toyplot_trait_text(heading) for heading in context_headings)],
    )
    text = importlib.import_module("toyplot.text")
    left, right, _, _ = text.extents(
        tip_labels, angle=0,
        style={"font-family": "Helvetica", "font-size": "9px", "text-anchor": "start"},
    )
    species_width = max(80, math.ceil(float(max(right - left))) + 16)
    trait_legend = [
        _toyplot_trait_text(trait_label(value, f"{trait_name}: {value}")) for value in [0, 1]
    ]
    left, right, _, _ = text.extents(trait_legend, angle=0, style={"font-size": "9px"})
    trait_widths = [float(w) + 26 for w in right - left]
    tree_width = max(224, math.ceil(max(trait_widths)) + 8)
    trait_rows = 1 if sum(trait_widths) + 8 <= tree_width else 2
    legend_left, legend_right = 12, 12 + tree_width
    probability_y = 10 + 18 * trait_rows + 24
    feature_legend_y = probability_y + 55
    residue_left, residue_right, residue_top = legend_left, legend_right, feature_legend_y - 10
    if value_col == "residue":
        from phenoradar.residue_colors import ZAPPO_GROUPS

        residue_groups = [*ZAPPO_GROUPS, ("- .", "Gap", "#ffffff"),
                          ("Other", "Unknown residue", "#dddddd"), ("?", "Unavailable", "#dddddd")]
        residue_height = 16 + 15 * len(residue_groups)
        lefts, rights, _, _ = text.extents(
            [f"{letters}: {label}" for letters, label, _ in residue_groups],
            angle=0, style={"font-size": "9px"},
        )
        if species_width >= math.ceil(float(max(rights - lefts))) + 30:
            residue_left = 24 + tree_width + int(species_x)
            residue_right = residue_left + species_width
            residue_top = 10
        boundary_y = probability_y + 40
        if residue_left == legend_left:
            boundary_y = residue_top + residue_height + 8
        legend_height = max(residue_top + residue_height, boundary_y + 16 * len(tracks)) + 12
    else:
        residue_groups = []
        boundary_y = feature_legend_y + 40
        legend_height = boundary_y + 16 * len(tracks) + 12
    canvas, axes, headers, _width, tree_axes = _tree_table_canvas(
        tree, tip_labels, table_width=int(species_x) + species_width,
        header_height=max(64, feature_label_depth_px + 16, legend_height),
        tree_width=tree_width,
    )

    from phenoradar.residue_colors import residue_color

    value_lookup: dict[tuple[str, str], object] = {}
    residue_details: dict[tuple[str, str], str] = {}
    for row in annotation.iter_rows(named=True):
        species = str(row["species"])
        key = (species, str(row["feature"]))
        value_lookup[key] = row.get(value_col)
        if value_col == "residue":
            residue_details[key] = (
                f"; sequence={row.get('representative_sequence_id')}; "
                f"TPM={row.get('representative_tpm')}; "
                f"selection={row.get('representative_selection')}; "
                f"status={row.get('residue_status')}"
            )
    residues = value_col == "residue"
    heatmap_cmap = cmap_name if residues else configured_colormap(cmap_name)
    probability_cmap = trait_probability_colormap()
    finite_values = [] if residues else _finite_values(annotation, value_col)
    vmin, vmax = (0.0, 1.0) if residues else _heatmap_domain(value_col, finite_values)
    for x, cell_width, track in zip(context_xs, context_widths, context_columns, strict=True):
        heading = trait_heading(trait_name) if track == "true_label" else _track_label(track)
        raw_values = [context_rows.get(s, {}).get(track) for s in tip_labels]
        cell_colors = ([_trait_color(v) for v in raw_values] if track == "true_label" else
                  [_continuous_color(v, vmin=0, vmax=1, cmap_name=probability_cmap)
                   for v in raw_values] if track == "prob" else [])
        cell_titles = [f"{s} {heading}={_format_value(v)}"
                       for s, v in zip(tip_labels, raw_values, strict=True)]
        if cell_colors:
            axes.rectangle(
                [x - cell_width / 2 + 2] * len(tip_labels),
                [x + cell_width / 2 - 2] * len(tip_labels),
                [i - .44 for i in range(len(tip_labels))],
                [i + .44 for i in range(len(tip_labels))],
                color=cell_colors, title=cell_titles, style={"stroke": "none"},
            )
        texts = [(_format_heatmap_prob_value(v) if track == "prob" else
                  _format_cell_value(track, v)) for v in raw_values]
        axes.text(
            [x] * len(tip_labels), list(range(len(tip_labels))),
            texts,
            color=[_cell_text_color(c) for c in cell_colors] if cell_colors else _TEXT_COLOR,
            title=cell_titles, style={"font-size": "9px", "text-anchor": "middle"},
        )
        headers.text(x, 0, _toyplot_trait_text(heading), angle=90, color=_TEXT_COLOR,
                     style={"font-size": "9px", "text-anchor": "start"})
    boundaries = _draw_context_boundaries(
        axes, tip_labels, context_rows, tracks, end_x=species_x + species_width - 12,
        tree_axes=tree_axes,
    )
    for x, feature, feature_label, feature_title in zip(
        feature_xs,
        features,
        feature_labels,
        feature_titles,
        strict=True,
    ):
        colors: list[str] = []
        titles: list[str] = []
        for species in tip_labels:
            value = value_lookup.get((species, feature))
            colors.append(residue_color(value) if residues else
                          _continuous_color(value, vmin=vmin, vmax=vmax, cmap_name=heatmap_cmap))
            titles.append(f"{species} {feature_title} {value_col}={_format_value(value)}"
                          + residue_details.get((species, feature), ""))
        axes.scatterplot(
            [x] * len(tip_labels),
            list(range(len(tip_labels))),
            marker="s",
            size=15 if residues else 9,
            color=colors,
            title=titles,
        )
        if residues:
            symbols = [value_lookup.get((species, feature)) for species in tip_labels]
            axes.text(
                [x] * len(tip_labels), list(range(len(tip_labels))),
                ["?" if value is None else str(value) for value in symbols],
                color=["#ffffff" if value in {"K", "R", "H", "D", "E"} else _TEXT_COLOR
                       for value in symbols],
                title=titles,
                style={"font-size": "10px", "text-anchor": "middle"},
            )
        headers.text(
            x,
            0,
            feature_label,
            angle=90,
            color=_TEXT_COLOR,
            style={"font-size": "9px", "text-anchor": "start"},
        )
    axes.text(
        [species_x] * len(tip_labels),
        list(range(len(tip_labels))),
        tip_labels,
        color=_TEXT_COLOR,
        title=tip_labels,
        style={"font-size": "9px", "text-anchor": "start"},
    )
    if residues:
        _draw_residue_legend(
            canvas=canvas, left=residue_left, right=residue_right, top=residue_top,
            groups=residue_groups,
        )
    else:
        _draw_heatmap_legend(
            canvas=canvas, left=legend_left, right=legend_right, value_col=value_col,
            vmin=vmin, vmax=vmax, cmap_name=heatmap_cmap,
            y=feature_legend_y,
        )
    _draw_context_legend(canvas=canvas, left=legend_left, right=legend_right,
                         labels=trait_legend, trait_widths=trait_widths,
                         trait_rows=trait_rows, probability_y=probability_y)
    _draw_boundary_legend(canvas, boundaries, left=legend_left, right=legend_right, y=boundary_y)
    _save_toytree_figure(canvas=canvas, out_path=out_path, toytree_module=toytree_module)


def _save_toytree_figure(*, canvas: Any, out_path: Path, toytree_module: Any) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    for extension in figure_formats.get():
        path = out_path.with_suffix(f".{extension}")
        toytree_module.save(canvas, str(path))
        if extension == "svg":
            _ensure_svg_white_background(path)
        remove_legacy_figure(path)


def _ensure_svg_white_background(svg_path: Path) -> None:
    ET.register_namespace("", _SVG_NS)
    try:
        tree = ET.parse(svg_path)
    except ET.ParseError as exc:
        raise TreePredictionError(f"Failed to parse SVG output: {svg_path}") from exc
    except OSError as exc:
        raise TreePredictionError(f"Failed to read SVG output: {svg_path}") from exc

    root = tree.getroot()
    if _xml_local_name(root.tag) != "svg":
        raise TreePredictionError(f"SVG output root is not <svg>: {svg_path}")

    namespace = _xml_namespace(root.tag)
    rect_tag = f"{{{namespace}}}rect" if namespace else "rect"
    for child in list(root):
        if child.get("id") == _SVG_BACKGROUND_ID:
            root.remove(child)
    root.insert(
        0,
        ET.Element(
            rect_tag,
            {
                "id": _SVG_BACKGROUND_ID,
                "x": "0",
                "y": "0",
                "width": "100%",
                "height": "100%",
                "fill": _SVG_BACKGROUND_FILL,
            },
        ),
    )
    try:
        tree.write(svg_path, encoding="utf-8", xml_declaration=True)
    except OSError as exc:
        raise TreePredictionError(f"Failed to write SVG output: {svg_path}") from exc


def _xml_namespace(tag: str) -> str:
    if tag.startswith("{"):
        return tag[1:].partition("}")[0]
    return ""


def _xml_local_name(tag: str) -> str:
    if tag.startswith("{"):
        return tag.partition("}")[2]
    return tag


def _trait_color(value: object) -> str:
    try:
        numeric = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return figure_colors().unclassified
    return (binary_trait_colors()[int(numeric)] if numeric in {0, 1}
            else figure_colors().unclassified)


def _cell_text_color(color: str) -> str:
    channels = matplotlib.colors.to_rgb(color)
    linear = [v / 12.92 if v <= .04045 else ((v + .055) / 1.055) ** 2.4 for v in channels]
    luminance = sum(v * weight for v, weight in zip(linear, [.2126, .7152, .0722], strict=True))
    return "#000000" if luminance > .179 else "#ffffff"


def _draw_context_legend(
    *, canvas: Any, left: int, right: int, labels: list[str], trait_widths: list[float],
    trait_rows: int, probability_y: int,
) -> None:
    legend = canvas.cartesian(bounds=(left, right, 10, 10 + 18 * trait_rows),
                              show=False, padding=0, xmin=0, xmax=right - left,
                              ymin=0, ymax=trait_rows)
    for value, label in enumerate(labels):
        x = 4 + sum(trait_widths[:value]) if trait_rows == 1 else 4
        y = trait_rows - .5 if trait_rows == 1 else trait_rows - value - .5
        legend.rectangle(x, x + 14, y - .27, y + .27, color=binary_trait_colors()[value],
                         style={"stroke": "none"})
        legend.text(x + 19, y, label, color=_TEXT_COLOR,
                    style={"font-size": "9px", "text-anchor": "start"})
    locator = importlib.import_module("toyplot.locator")
    _draw_scale_label(
        canvas, left, right, probability_y, _toyplot_trait_text(probability_heading()),
    )
    canvas.color_scale(
        _toyplot_linear_colormap(cmap_name=trait_probability_colormap(), vmin=0, vmax=1),
        x1=left + 4, x2=right - 15, y1=probability_y, y2=probability_y, width=10,
        min=0, max=1,
        ticklocator=locator.Explicit([0, .5, 1], ["0", "0.5", "1"]),
    )


def _boundary_styles() -> dict[str, dict[str, str | float]]:
    palette = figure_colors()
    return {
        "group_id": {"stroke": palette.block_boundary, "stroke-width": 1.4,
                     "stroke-dasharray": "4,3"},
        "fold_id": {"stroke": palette.fold_boundary, "stroke-width": 0.8,
                    "stroke-dasharray": "5,3"},
    }


def _draw_context_boundaries(
    axes: Any, species: list[str], rows: dict[str, dict[str, Any]], tracks: list[str],
    *, end_x: float, tree_axes: Any | None = None,
) -> list[str]:
    used: set[str] = set()
    for i in range(1, len(species)):
        changed = [track for track in tracks
                   if _has_text(rows.get(species[i - 1], {}).get(track))
                   and _has_text(rows.get(species[i], {}).get(track))
                   and rows[species[i - 1]].get(track) != rows[species[i]].get(track)]
        if changed:
            track = "group_id" if "group_id" in changed else changed[0]
            axes.plot([0, end_x], [i - .5, i - .5], style=_boundary_styles()[track])
            if tree_axes is not None:
                tree_axes.hlines([i - .5], style=_boundary_styles()[track])
            used.add(track)
    return [track for track in tracks if track in used]


def _draw_boundary_legend(
    canvas: Any, tracks: list[str], *, left: int, right: int, y: int,
) -> None:
    if not tracks:
        return
    legend = canvas.cartesian(bounds=(left, right, y, y + 16 * len(tracks)),
                              show=False, padding=0, xmin=0, xmax=right - left,
                              ymin=0, ymax=len(tracks))
    for i, track in enumerate(tracks):
        row = len(tracks) - .5 - i
        legend.plot([4, 22], [row, row], style=_boundary_styles()[track])
        legend.text(28, row, f"{_track_label(track).capitalize()} boundary",
                    color=_TEXT_COLOR, style={"font-size": "9px", "text-anchor": "start"})


def _draw_heatmap_legend(
    *,
    canvas: Any,
    left: int,
    right: int,
    value_col: str,
    vmin: float,
    vmax: float,
    cmap_name: str | matplotlib.colors.Colormap,
    y: int,
) -> None:
    toyplot_locator = importlib.import_module("toyplot.locator")
    tick_locations = [vmin] if vmin == vmax else [vmin, vmax]
    tick_labels = [_format_legend_value(value) for value in tick_locations]
    _draw_scale_label(canvas, left, right, y, _heatmap_legend_label(value_col))
    canvas.color_scale(
        _toyplot_linear_colormap(cmap_name=cmap_name, vmin=vmin, vmax=vmax),
        x1=left + 4, y1=y, x2=right - 55, y2=y,
        width=10, min=vmin, max=vmax,
        ticklocator=toyplot_locator.Explicit(tick_locations, tick_labels),
    )
    missing_axes = canvas.cartesian(
        bounds=(right - 45, right, y - 9, y + 9), show=False, padding=0,
        xmin=0, xmax=45, ymin=0, ymax=1,
    )
    missing_axes.rectangle(3, 15, .2, .8, color=figure_colors().unclassified,
                           title="Missing value",
                           style={"stroke": figure_colors().unclassified_edge,
                                  "stroke-width": 0.65})
    missing_axes.text(20, .5, "NA", color=_TEXT_COLOR,
                      style={"font-size": "9px", "text-anchor": "start"})


def _draw_scale_label(canvas: Any, left: int, right: int, y: int, label: str) -> None:
    heading = canvas.cartesian(bounds=(left, right, y - 21, y - 7), show=False, padding=0,
                               xmin=0, xmax=right - left, ymin=0, ymax=1)
    heading.text(4, .5, label, color=_TEXT_COLOR,
                 style={"font-size": "9px", "text-anchor": "start"})


def _draw_residue_legend(*, canvas: Any, left: int, right: int, top: int,
                         groups: list[tuple[str, str, str]]) -> None:
    height = 16 + 15 * len(groups)
    legend = canvas.cartesian(bounds=(left, right, top, top + height),
                              show=False, padding=0, xmin=0, xmax=right - left, ymin=0, ymax=height)
    legend.text(4, height - 6, "Residues (Zappo)", color=_TEXT_COLOR,
                style={"font-size": "10px", "font-weight": "bold", "text-anchor": "start"})
    for i, (letters, label, color) in enumerate(groups):
        y = height - 20 - 15 * i
        legend.rectangle(4, 16, y - 5, y + 5, color=color,
                         style={"stroke": "#999999", "stroke-width": "0.5"})
        legend.text(22, y, f"{letters}: {label}", color=_TEXT_COLOR,
                    style={"font-size": "9px", "text-anchor": "start"})


def _oof_confusion_group(true_label: object, probability: object) -> str | None:
    try:
        label_value = float(true_label)  # type: ignore[arg-type]
        probability_value = float(probability)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    if label_value not in {0.0, 1.0} or not math.isfinite(probability_value):
        return None
    predicted_label = int(probability_value >= FIXED_PROBABILITY_THRESHOLD_VALUE)
    return {
        (1, 1): "TP",
        (1, 0): "FN",
        (0, 0): "TN",
        (0, 1): "FP",
    }[(int(label_value), predicted_label)]


def _heatmap_legend_label(value_col: str) -> str:
    return {
        "log2_tpm_plus1": "log<sub>2</sub>(TPM + 1)",
        "z_score_log2_tpm": "within-feature z-score",
    }.get(value_col, value_col)


def _toyplot_linear_colormap(
    *, cmap_name: str | matplotlib.colors.Colormap, vmin: float, vmax: float,
) -> Any:
    toyplot_color = importlib.import_module("toyplot.color")
    cmap = configured_colormap(cmap_name) if isinstance(cmap_name, str) else cmap_name
    colors = [matplotlib.colors.to_hex(cmap(index / 255.0)) for index in range(256)]
    palette = toyplot_color.Palette(colors)
    return toyplot_color.LinearMap(
        palette=palette,
        domain_min=vmin,
        domain_max=vmax,
    )


def _continuous_color(
    value: object, *, vmin: float, vmax: float,
    cmap_name: str | matplotlib.colors.Colormap,
) -> str:
    try:
        numeric = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return figure_colors().unclassified
    if not math.isfinite(numeric):
        return figure_colors().unclassified
    ratio = 0.0 if vmax <= vmin else min(max((numeric - vmin) / (vmax - vmin), 0.0), 1.0)
    cmap = configured_colormap(cmap_name) if isinstance(cmap_name, str) else cmap_name
    return matplotlib.colors.to_hex(cmap(ratio))


def _heatmap_domain(value_col: str, values: list[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 1.0
    if value_col == "z_score_log2_tpm":
        max_abs = max(abs(value) for value in values) or 1.0
        return -max_abs, max_abs
    low, high = min(values), max(values)
    return (low, high) if low < high else (0.0, max(1.0, high))


def _finite_values(annotation: pl.DataFrame, column: str) -> list[float]:
    if column not in annotation.columns:
        return []
    values: list[float] = []
    for value in annotation.select(column).to_series().to_list():
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            continue
        if numeric == numeric:
            values.append(numeric)
    return values


def _format_legend_value(value: float) -> str:
    if abs(value) < 100:
        return f"{value:.2f}"
    return f"{value:.3g}"


def _format_heatmap_prob_value(value: object) -> str:
    if value is None:
        return "NA"
    try:
        numeric = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return "NA"
    if numeric != numeric:
        return "NA"
    return f"{numeric:.2f}"


def _int_or_none(value: object) -> int | None:
    if not isinstance(value, int | float | str):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _format_value(value: object) -> str:
    if value is None:
        return "NA"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _track_display_value(track: str, row: dict[str, Any] | None) -> object:
    if row is None:
        return None
    if track.startswith("pred_label") and row.get("decision_status") == "abstained":
        return "abstained"
    return row.get(track)


def _has_text(value: object) -> bool:
    return value is not None and str(value).strip() != ""


def _toyplot_trait_text(value: str) -> str:
    # Toyplot's PDF backend uses Helvetica, which lacks Unicode subscript digits.
    return re.sub(
        r"[₀₁₂₃₄₅₆₇₈₉]+",
        lambda match: "<sub>" + match[0].translate(
            str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")
        ) + "</sub>",
        html.escape(value),
    )


def _format_cell_value(track: str, value: object) -> str:
    if value is None:
        return "NA"
    if track == "true_label" or track.startswith("pred_label"):
        if value == "abstained":
            return "abstained"
        label_value = _int_or_none(value)
        return "NA" if label_value is None else _toyplot_trait_text(trait_label(label_value))
    if track in {"prob", "uncertainty_std"}:
        try:
            numeric = float(value)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return "NA"
        if numeric != numeric:
            return "NA"
        return f"{numeric:.3f}"
    return str(value)


def _text_column_width_px(
    values: Iterable[str], *, min_width: int = 42, padding: int = 18
) -> int:
    max_chars = max(
        (len(html.unescape(value.replace("<sub>", "").replace("</sub>", ""))) for value in values),
        default=0,
    )
    return max(min_width, padding + 7 * max_chars)


def _track_label(track: str) -> str:
    return {
        "true_label": "trait",
        "prob": probability_heading(),
        "pred_label": "pred",
        "pred_label_fixed_threshold": "pred",
        "uncertainty_std": "uncert",
        "group_id": split_group_label(short=True),
        "fold_id": "fold",
    }.get(track, track)


def _unique_preserve_order(values: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    unique: list[str] = []
    for value in values:
        if value not in seen:
            seen.add(value)
            unique.append(value)
    return unique
