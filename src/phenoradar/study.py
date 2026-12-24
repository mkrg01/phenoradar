"""Multi-condition study manifests, paired comparisons, and figures."""

from __future__ import annotations

import json
import textwrap
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import polars as pl

from phenoradar.colors import figure_colors
from phenoradar.config import ConfigConditionSet
from phenoradar.figure_runtime import figure_formats, split_group_label
from phenoradar.metrics import metric_higher_is_better
from phenoradar.provenance import ProvenanceError, dataset_fingerprint
from phenoradar.table_io import write_tsv

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D


class StudyError(ValueError):
    """Raised when a multi-condition study cannot be resumed or summarized."""


_METRIC_ORDER = (
    "roc_auc",
    "average_precision",
    "balanced_accuracy",
    "mcc",
    "brier",
    "log_loss",
)
_METRIC_LABELS = {
    "roc_auc": "ROC AUC",
    "average_precision": "Average Precision",
    "balanced_accuracy": "Balanced Accuracy",
    "mcc": "MCC",
    "brier": "Brier Score",
    "log_loss": "Log Loss",
}
_COMPLETED_RUN_STATUSES = {"cv_completed", "full_run_completed"}
_RANKED_METHOD_PATH = "preprocess.expression.ranked_feature_filter.method"
_RANKED_MAX_FEATURES_PATH = "preprocess.expression.ranked_feature_filter.max_features"
_TRAINING_GROUP_COUNT_PATH = "sampling.training_group_count"
_SUBSAMPLE_REPEAT_INDEX_PATH = "sampling.subsample_repeat_index"


@dataclass(frozen=True)
class StudyReportArtifacts:
    """Tabular artifacts generated across completed study conditions."""

    condition_metrics: pl.DataFrame
    pairwise_comparisons: pl.DataFrame
    training_group_sensitivity: pl.DataFrame | None
    figure_paths: tuple[Path, ...]


def _condition_dir_name(index: int, condition_id: str, attempt: int) -> str:
    base = f"condition_{index:03d}_{condition_id}"
    return base if attempt == 1 else f"{base}_attempt_{attempt}"


def new_condition_manifest(
    condition_set: ConfigConditionSet,
    *,
    study_dir: Path,
) -> list[dict[str, Any]]:
    """Create ordered pending manifest rows for a new study."""
    rows: list[dict[str, Any]] = []
    for condition in condition_set.conditions:
        attempt = 1
        run_dir = study_dir / "conditions" / _condition_dir_name(
            condition.index,
            condition.condition_id,
            attempt,
        )
        rows.append(
            {
                "condition_index": condition.index,
                "condition_id": condition.condition_id,
                "condition_label": condition.label,
                "varying_parameters_json": json.dumps(
                    dict(condition.values),
                    ensure_ascii=False,
                    sort_keys=False,
                    separators=(",", ":"),
                ),
                "status": "pending",
                "attempt": attempt,
                "run_dir": str(run_dir),
                "resolved_config_path": str(run_dir / "resolved_config.yml"),
                "started_at": None,
                "ended_at": None,
                "error": None,
            }
        )
    return rows


def write_condition_manifest(study_dir: Path, rows: Sequence[dict[str, Any]]) -> Path:
    """Atomically write the ordered condition manifest."""
    output_path = study_dir / "condition_manifest.tsv"
    temporary_path = study_dir / ".condition_manifest.tsv.tmp"
    frame = pl.DataFrame(
        list(rows),
        schema={
            "condition_index": pl.Int64,
            "condition_id": pl.String,
            "condition_label": pl.String,
            "varying_parameters_json": pl.String,
            "status": pl.String,
            "attempt": pl.Int64,
            "run_dir": pl.String,
            "resolved_config_path": pl.String,
            "started_at": pl.String,
            "ended_at": pl.String,
            "error": pl.String,
        },
        orient="row",
    ).sort("condition_index")
    frame.write_csv(temporary_path, separator="\t", null_value="NA")
    temporary_path.replace(output_path)
    return output_path


def write_config_differences(
    study_dir: Path,
    condition_set: ConfigConditionSet,
) -> Path:
    """Write one ordered, wide table containing only condition-varying fields."""
    output_path = study_dir / "config_differences.tsv"
    rows: list[dict[str, Any]] = []
    for condition in condition_set.conditions:
        values = dict(condition.values)
        row: dict[str, Any] = {
            "condition_index": condition.index,
            "condition_id": condition.condition_id,
            "condition_label": condition.label,
        }
        for dimension in condition_set.dimensions:
            value = values[dimension.dotted_path]
            row[dimension.dotted_path] = (
                value
                if value is None or isinstance(value, str | int | float | bool)
                else json.dumps(
                    value,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                )
            )
        rows.append(row)
    pl.DataFrame(rows).sort("condition_index").write_csv(
        output_path,
        separator="\t",
        null_value="NA",
    )
    return output_path


def load_condition_manifest(study_dir: Path) -> list[dict[str, Any]]:
    """Load a previously written condition manifest."""
    path = study_dir / "condition_manifest.tsv"
    if not path.exists():
        raise StudyError(f"Study condition manifest was not found: {path}")
    return pl.read_csv(path, separator="\t", null_values="NA").sort(
        "condition_index"
    ).to_dicts()


def validate_resume_manifest(
    rows: Sequence[dict[str, Any]],
    condition_set: ConfigConditionSet,
) -> None:
    """Require the resumed config to generate the same ordered conditions."""
    observed = [str(row["condition_id"]) for row in rows]
    expected = [condition.condition_id for condition in condition_set.conditions]
    if observed != expected:
        raise StudyError(
            "The current config does not generate the same ordered conditions as the study"
        )


def condition_run_is_complete(row: dict[str, Any]) -> bool:
    """Check the material artifacts required to safely skip a condition."""
    run_dir = Path(str(row["run_dir"]))
    metadata_path = run_dir / "run_metadata.json"
    required_paths = (
        run_dir / "resolved_config.yml",
        run_dir / "split" / "tables" / "split_manifest.tsv",
        run_dir / "cv" / "tables" / "metrics_cv.tsv",
        run_dir / "cv" / "tables" / "prediction_cv.tsv",
    )
    if not metadata_path.exists() or not all(path.exists() for path in required_paths):
        return False
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return metadata.get("status") in _COMPLETED_RUN_STATUSES


def prepare_condition_attempt(row: dict[str, Any], *, study_dir: Path) -> Path:
    """Return a non-overwriting output directory for the next attempt."""
    if str(row["status"]) == "pending" and not Path(str(row["run_dir"])).exists():
        return Path(str(row["run_dir"]))
    attempt = int(row["attempt"]) + 1
    run_dir = study_dir / "conditions" / _condition_dir_name(
        int(row["condition_index"]),
        str(row["condition_id"]),
        attempt,
    )
    while run_dir.exists():
        attempt += 1
        run_dir = study_dir / "conditions" / _condition_dir_name(
            int(row["condition_index"]),
            str(row["condition_id"]),
            attempt,
        )
    row["attempt"] = attempt
    row["run_dir"] = str(run_dir)
    row["resolved_config_path"] = str(run_dir / "resolved_config.yml")
    return run_dir


def _condition_metric_rows(row: dict[str, Any]) -> list[dict[str, Any]]:
    run_dir = Path(str(row["run_dir"]))
    metrics_path = run_dir / "cv" / "tables" / "metrics_cv.tsv"
    if not metrics_path.exists():
        raise StudyError(f"Condition metrics were not found: {metrics_path}")

    metrics = pl.read_csv(metrics_path, separator="\t", null_values="NA")
    scores = {
        (m["aggregate_scope"], m["metric"]): m
        for m in metrics.filter(pl.col("aggregate_scope").is_in(["pooled", "macro"]))
        .iter_rows(named=True)
    }
    if len(scores) != 2 * len(_METRIC_ORDER) or any(
        (aggregation, metric) not in scores
        for aggregation in ("pooled", "macro")
        for metric in _METRIC_ORDER
    ):
        raise StudyError(f"Expected pooled and macro evaluation rows in {metrics_path}")
    output: list[dict[str, Any]] = []
    for aggregation in ("pooled", "macro"):
        for metric in _METRIC_ORDER:
            score = scores[aggregation, metric]
            value = score["metric_value"]
            output.append({
                "condition_index": int(row["condition_index"]),
                "condition_id": str(row["condition_id"]),
                "condition_label": str(row["condition_label"]),
                "aggregation": aggregation,
                "metric": metric,
                "point_estimate": (
                    float(value) if value is not None and np.isfinite(value) else None
                ),
                "n_valid_folds": score.get("n_valid_folds"),
            })
    return output


def _pairwise_rows(
    manifest_rows: Sequence[dict[str, Any]],
    condition_metrics: pl.DataFrame,
) -> list[dict[str, Any]]:
    points = {
        (str(row["condition_id"]), str(row["metric"])): row["point_estimate"]
        for row in condition_metrics.iter_rows(named=True)
    }
    output: list[dict[str, Any]] = []
    for row_a, row_b in combinations(manifest_rows, 2):
        condition_a = str(row_a["condition_id"])
        condition_b = str(row_b["condition_id"])
        for metric in _METRIC_ORDER:
            point_a = points.get((condition_a, metric))
            point_b = points.get((condition_b, metric))
            raw_delta = None
            improvement = None
            if point_a is not None and point_b is not None:
                raw_delta = float(point_a) - float(point_b)
                improvement = raw_delta if metric_higher_is_better(metric) else -raw_delta

            output.append(
                {
                    "condition_a_index": int(row_a["condition_index"]),
                    "condition_a_id": condition_a,
                    "condition_a_label": str(row_a["condition_label"]),
                    "condition_b_index": int(row_b["condition_index"]),
                    "condition_b_id": condition_b,
                    "condition_b_label": str(row_b["condition_label"]),
                    "metric": metric,
                    "raw_delta_a_minus_b": raw_delta,
                    "improvement_a_over_b": improvement,
                }
            )
    return output


def _save_figure_formats(fig: Any, base_path: Path) -> tuple[Path, ...]:
    paths: list[Path] = []
    for extension in figure_formats.get():
        path = base_path.with_suffix(f".{extension}")
        metadata = {"Date": None} if extension == "svg" else (
            {"CreationDate": None, "ModDate": None}
        )
        fig.savefig(path, dpi=300, bbox_inches="tight", metadata=metadata)
        paths.append(path)
    plt.close(fig)
    return tuple(paths)


def _condition_figure_label(raw_label: str) -> str:
    assignments = raw_label.split("; ")
    parsed: list[tuple[str, str]] = []
    for assignment in assignments:
        path, separator, raw_value = assignment.partition("=")
        if not separator:
            return textwrap.fill(raw_label, width=48)
        try:
            value = json.loads(raw_value)
        except json.JSONDecodeError:
            display_value = raw_value
        else:
            display_value = (
                value
                if isinstance(value, str)
                else json.dumps(value, ensure_ascii=False, separators=(",", ":"))
            )
        # Retain the setting's context, including for single-parameter studies
        # and settings with the same final name (for example, "method").
        name = path.removeprefix("preprocess.").replace("_", " ").replace(".", " / ")
        name = name[:1].upper() + name[1:]
        parsed.append((name, str(display_value)))
    return "\n".join(
        textwrap.fill(f"{name}: {value}", width=48, subsequent_indent="  ")
        for name, value in parsed
    )


def _condition_axis_labels(raw_labels: Sequence[str]) -> tuple[str, list[str]]:
    """Put the single varying setting on the axis and its values on the ticks."""
    fallback = ("Condition settings", [_condition_figure_label(label) for label in raw_labels])
    settings: list[dict[str, str]] = []
    for label in raw_labels:
        values: dict[str, str] = {}
        for assignment in label.split("; "):
            path, separator, raw_value = assignment.partition("=")
            if not separator or not path or path in values:
                return fallback
            try:
                value = json.loads(raw_value)
            except json.JSONDecodeError:
                values[path] = raw_value
            else:
                if isinstance(value, float) and value.is_integer():
                    value = int(value)
                values[path] = (
                    value if isinstance(value, str)
                    else json.dumps(value, ensure_ascii=False, separators=(",", ":"))
                )
        settings.append(values)
    if not settings or any(row.keys() != settings[0].keys() for row in settings[1:]):
        return fallback

    repeat_path = _SUBSAMPLE_REPEAT_INDEX_PATH
    primary_paths = [path for path in settings[0] if path != repeat_path]
    varying_paths = [
        path for path in primary_paths
        if len({row[path] for row in settings}) > 1
    ]
    if _RANKED_METHOD_PATH in varying_paths and _RANKED_MAX_FEATURES_PATH in varying_paths:
        active_counts = {
            row[_RANKED_MAX_FEATURES_PATH] for row in settings
            if row[_RANKED_METHOD_PATH] != "none"
        }
        if len(active_counts) <= 1:
            # Disabling the filter normalizes a fixed max_features to null.
            varying_paths.remove(_RANKED_MAX_FEATURES_PATH)
    repeats_vary = (
        repeat_path in settings[0] and len({row[repeat_path] for row in settings}) > 1
    )
    if len(varying_paths) == 1:
        axis_path = varying_paths[0]
    elif not varying_paths and repeats_vary:
        axis_path = repeat_path
    elif not varying_paths and len(primary_paths) == 1:
        axis_path = primary_paths[0]
    else:
        # Retain full labels when multiple condition settings vary.
        return fallback

    parts = axis_path.split(".")
    contextual_names = {
        "method", "enabled", "name", "scope", "strategy", "weighting", "threshold", "model",
    }
    axis_label = ".".join(parts[-2:]) if parts[-1] in contextual_names else parts[-1]
    labels = [row[axis_path] for row in settings]
    if repeats_vary and axis_path != repeat_path:
        labels = [
            f"{label}\n(repeat {row[repeat_path]})"
            for label, row in zip(labels, settings, strict=True)
        ]
    return axis_label, labels


def _condition_metric_figure(
    condition_metrics: pl.DataFrame,
    *,
    output_dir: Path,
) -> tuple[Path, ...]:
    condition_rows = condition_metrics.select(
        "condition_index", "condition_id", "condition_label"
    ).unique(maintain_order=True).sort("condition_index")
    axis_label, labels = _condition_axis_labels(
        [str(value) for value in condition_rows.get_column("condition_label")]
    )
    # Allocate space for every wrapped line; the same rows align across metrics.
    row_heights = np.asarray([0.18 + 0.16 * len(label.splitlines()) for label in labels])
    y = np.cumsum(row_heights) - row_heights / 2
    figure_height = max(6.5, 2.2 + 2 * float(row_heights.sum()))
    fig, axes = plt.subplots(2, 3, figsize=(13.5, figure_height), sharey=True, squeeze=False)
    has_points = False
    for axis, metric in zip(axes.flat, _METRIC_ORDER, strict=True):
        metric_rows = condition_metrics.filter(pl.col("metric") == metric).sort(
            "condition_index"
        )
        points = np.asarray(metric_rows.get_column("point_estimate").to_list(), dtype=float)
        for position, point in enumerate(points):
            if np.isfinite(point):
                has_points = True
                axis.scatter(point, y[position], color=figure_colors().base, s=18)
        axis.set_yticks(y, labels=labels)
        axis.set_ylim(float(row_heights.sum()), 0)
        axis.set_xlabel(_METRIC_LABELS[metric])
        if axis in axes[:, 0]:
            axis.set_ylabel(axis_label, labelpad=12)
        axis.tick_params(axis="y", labelsize=9, length=0, pad=8)
        axis.grid(axis="x", alpha=0.3)
        axis.spines[["top", "right", "left"]].set_visible(False)
    legend_handles: list[Line2D] = []
    if has_points:
        legend_handles.append(
            Line2D(
                [],
                [],
                color=figure_colors().base,
                marker="o",
                linestyle="none",
                markersize=4,
                label="OOF point estimate",
            )
        )
    if legend_handles:
        fig.legend(
            handles=legend_handles,
            loc="upper center",
            ncol=len(legend_handles),
            frameon=False,
        )
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    else:
        fig.tight_layout()
    return _save_figure_formats(fig, output_dir / "condition_metrics")


def _ranked_sensitivity_metadata(
    manifest_rows: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    metadata: list[dict[str, Any]] = []
    for row in manifest_rows:
        raw_values = row.get("varying_parameters_json")
        if not isinstance(raw_values, str):
            return []
        try:
            values = json.loads(raw_values)
        except json.JSONDecodeError:
            return []
        if not isinstance(values, dict):
            return []
        if set(values) != {_RANKED_METHOD_PATH, _RANKED_MAX_FEATURES_PATH}:
            return []
        method = values.get(_RANKED_METHOD_PATH)
        max_features = values.get(_RANKED_MAX_FEATURES_PATH)
        if not isinstance(method, str) or not isinstance(max_features, int):
            return []
        metadata.append(
            {
                "condition_id": str(row["condition_id"]),
                "method": method,
                "max_features": max_features,
            }
        )
    methods = list(dict.fromkeys(str(row["method"]) for row in metadata))
    feature_counts = {int(row["max_features"]) for row in metadata}
    if len(methods) != 2 or len(feature_counts) < 2:
        return []
    expected = {(method, count) for method in methods for count in feature_counts}
    observed = {
        (str(row["method"]), int(row["max_features"])) for row in metadata
    }
    return metadata if observed == expected else []


def _ranked_feature_sensitivity_figures(
    condition_metrics: pl.DataFrame,
    pairwise: pl.DataFrame,
    manifest_rows: Sequence[dict[str, Any]],
    *,
    output_dir: Path,
) -> tuple[Path, ...]:
    metadata_rows = _ranked_sensitivity_metadata(manifest_rows)
    if not metadata_rows:
        return ()
    metadata = pl.DataFrame(metadata_rows)
    methods = metadata.get_column("method").unique(maintain_order=True).to_list()
    feature_counts = sorted(metadata.get_column("max_features").unique().to_list())
    joined = condition_metrics.join(metadata, on="condition_id", how="inner")
    colors = plt.get_cmap("tab10")(np.linspace(0.05, 0.55, len(methods)))

    fig, axes = plt.subplots(2, 3, figsize=(10.5, 7.2), squeeze=False)
    for axis, metric in zip(axes.flat, _METRIC_ORDER, strict=True):
        for color, method in zip(colors, methods, strict=True):
            rows = joined.filter(
                (pl.col("metric") == metric) & (pl.col("method") == method)
            ).sort("max_features")
            x = np.asarray(rows.get_column("max_features").to_list(), dtype=float)
            points = np.asarray(rows.get_column("point_estimate").to_list(), dtype=float)
            axis.plot(x, points, marker="o", markersize=4, linewidth=1.2, color=color)
        axis.set_title(_METRIC_LABELS[metric])
        axis.set_xscale("log")
        axis.set_xticks(feature_counts, labels=[str(value) for value in feature_counts])
        axis.set_xlabel("Maximum selected features")
        axis.grid(alpha=0.25)
    handles = [
        Line2D([], [], color=color, marker="o", linewidth=1.2, label=str(method))
        for color, method in zip(colors, methods, strict=True)
    ]
    fig.legend(handles=handles, loc="upper center", ncol=len(methods), frameon=False)
    fig.suptitle("Ranked-feature sensitivity")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    paths = list(
        _save_figure_formats(fig, output_dir / "ranked_feature_sensitivity")
    )

    method_a, method_b = (str(method) for method in methods)
    condition_ids = {
        (str(row["method"]), int(row["max_features"])): str(row["condition_id"])
        for row in metadata_rows
    }
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 7.2), squeeze=False)
    for axis, metric in zip(axes.flat, _METRIC_ORDER, strict=True):
        x_values: list[int] = []
        improvements: list[float] = []
        for max_features in feature_counts:
            condition_a = condition_ids[(method_a, int(max_features))]
            condition_b = condition_ids[(method_b, int(max_features))]
            matches = pairwise.filter(
                (pl.col("metric") == metric)
                & (
                    (
                        (pl.col("condition_a_id") == condition_a)
                        & (pl.col("condition_b_id") == condition_b)
                    )
                    | (
                        (pl.col("condition_a_id") == condition_b)
                        & (pl.col("condition_b_id") == condition_a)
                    )
                )
            )
            if matches.height != 1:
                continue
            row = matches.row(0, named=True)
            value = row["improvement_a_over_b"]
            if value is None:
                continue
            stored_a = str(row["condition_a_id"])
            orientation = -1.0 if stored_a == condition_a else 1.0
            x_values.append(int(max_features))
            improvements.append(orientation * float(value))
        x = np.asarray(x_values, dtype=float)
        points = np.asarray(improvements, dtype=float)
        axis.plot(
            x, points, color=figure_colors().base, marker="o", markersize=4, linewidth=1.2,
        )
        axis.axhline(0.0, color="black", linewidth=0.8, linestyle="--")
        axis.set_title(_METRIC_LABELS[metric])
        axis.set_xscale("log")
        axis.set_xticks(feature_counts, labels=[str(value) for value in feature_counts])
        axis.set_xlabel("Maximum selected features")
        axis.set_ylabel("Improvement")
        axis.grid(alpha=0.25)
    fig.suptitle(f"{method_b} improvement over {method_a}")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    paths.extend(
        _save_figure_formats(
            fig,
            output_dir / "ranked_feature_method_difference",
        )
    )
    return tuple(paths)


def _training_group_sensitivity_metadata(
    manifest_rows: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Load named sampling conditions and effective fold-local training counts."""
    allowed_paths = {
        _TRAINING_GROUP_COUNT_PATH,
        _SUBSAMPLE_REPEAT_INDEX_PATH,
        "study.condition",
    }
    metadata: list[dict[str, Any]] = []
    for row in manifest_rows:
        raw_values = row.get("varying_parameters_json")
        if not isinstance(raw_values, str):
            return []
        try:
            values = json.loads(raw_values)
        except json.JSONDecodeError:
            return []
        if (
            not isinstance(values, dict)
            or not values
            or not set(values).issubset(allowed_paths)
        ):
            return []
        configured_repeat_index = values.get(_SUBSAMPLE_REPEAT_INDEX_PATH)
        if configured_repeat_index is not None and not isinstance(configured_repeat_index, int):
            return []

        audit_path = (
            Path(str(row["run_dir"]))
            / "model"
            / "tables"
            / "training_group_subsets.tsv"
        )
        if not audit_path.exists():
            audit_path = Path(str(row["run_dir"])) / "cv" / "tables" / "training_group_subsets.tsv"
        if not audit_path.exists():
            return []
        audit = pl.read_csv(
            audit_path, separator="\t", null_values="NA",
            schema_overrides={"fold_id": pl.String, "training_group_count_requested": pl.Int64},
        ).filter(pl.col("scope").str.starts_with("outer_fold"))
        if audit.is_empty():
            return []
        audit_repeat_indices = (
            audit.get_column("subsample_repeat_index").unique().to_list()
        )
        if len(audit_repeat_indices) != 1:
            return []
        repeat_index = int(audit_repeat_indices[0])
        requested_counts = audit["training_group_count_requested"].unique().to_list()
        if len(requested_counts) != 1:
            return []
        requested = requested_counts[0]
        if (
            configured_repeat_index is not None
            and repeat_index != configured_repeat_index
        ):
            return []
        if values.get(_TRAINING_GROUP_COUNT_PATH, requested) != requested:
            return []
        fold_ids = pl.coalesce(pl.col("scope").str.extract(r"^outer_fold_(.+)$"), pl.col("fold_id"))
        per_fold = audit.with_columns(fold_ids.alias("fold_id")).group_by("fold_id").agg(
            pl.first("n_training_groups_selected"),
            pl.col("n_sampled_species").sum().alias("n_training_samples"),
            pl.col("n_sampled_label0").sum().alias("n_training_label0"),
            pl.col("n_sampled_label1").sum().alias("n_training_label1"),
        ).sort("fold_id")
        effective_counts = np.asarray(
            per_fold.get_column("n_training_groups_selected").to_list(),
            dtype=float,
        )
        if requested is not None and np.any(effective_counts != requested):
            return []
        metadata.append(
            {
                "condition_name": values.get("study.condition", "All"),
                "fold_counts": per_fold.to_dicts(),
                "condition_id": str(row["condition_id"]),
                "condition_index": int(row["condition_index"]),
                "training_group_count": requested,
                "full_training_set": requested is None,
                "subsample_repeat_index": int(repeat_index),
                "effective_training_groups_mean": float(np.mean(effective_counts)),
                "effective_training_groups_min": int(np.min(effective_counts)),
                "effective_training_groups_max": int(np.max(effective_counts)),
            }
        )

    group_settings = {
        (bool(row["full_training_set"]), row["training_group_count"])
        for row in metadata
    }
    repeat_indices = {
        int(row["subsample_repeat_index"])
        for row in metadata
    }
    names = {row["condition_name"] for row in metadata}
    return metadata if max(len(group_settings), len(repeat_indices), len(names)) >= 2 else []


def _build_training_group_sensitivity(
    condition_metrics: pl.DataFrame,
    manifest_rows: Sequence[dict[str, Any]],
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame] | None:
    metadata_rows = _training_group_sensitivity_metadata(manifest_rows)
    if not metadata_rows:
        return None

    grouped_metadata: dict[tuple[str, bool, int | None], list[dict[str, Any]]] = {}
    for row in metadata_rows:
        key = (row["condition_name"], bool(row["full_training_set"]), row["training_group_count"])
        grouped_metadata.setdefault(key, []).append(row)

    by_repeat = pl.DataFrame(
        [{key: value for key, value in row.items() if key != "fold_counts"}
         for row in metadata_rows],
        schema_overrides={"training_group_count": pl.Int64},
    ).join(
        condition_metrics.drop("condition_index", "condition_label"),
        on="condition_id", maintain_order="left",
    )
    condition_columns = (
        "condition_id", "condition_index", "condition_name", "training_group_count",
        "full_training_set", "subsample_repeat_index",
    )
    by_fold = pl.DataFrame(
        [
            {**{key: row[key] for key in condition_columns}, **fold}
            for row in metadata_rows
            for fold in row["fold_counts"]
        ],
        schema_overrides={"training_group_count": pl.Int64},
    )

    output: list[dict[str, Any]] = []
    for (name, full_training_set, requested), group_rows in grouped_metadata.items():
        condition_ids = [str(row["condition_id"]) for row in group_rows]
        effective_means = [float(row["effective_training_groups_mean"]) for row in group_rows]
        sampled = [fold["n_training_samples"] for row in group_rows for fold in row["fold_counts"]]
        effective_min = min(int(row["effective_training_groups_min"]) for row in group_rows)
        effective_max = max(int(row["effective_training_groups_max"]) for row in group_rows)
        repeat_indices = {int(row["subsample_repeat_index"]) for row in group_rows}
        group_scores = by_repeat.filter(pl.col("condition_id").is_in(condition_ids))
        for aggregation in ("pooled", "macro"):
            for metric in _METRIC_ORDER:
                finite = np.asarray(
                    group_scores.filter(
                        (pl.col("aggregation") == aggregation) & (pl.col("metric") == metric)
                    )["point_estimate"].drop_nulls().to_list(),
                    dtype=float,
                )
                output.append(
                    {
                        "condition_name": name,
                        "training_group_count": requested,
                        "training_group_count_label": (
                            "All available" if full_training_set else str(requested)
                        ),
                        "full_training_set": full_training_set,
                        "effective_training_groups_mean": float(np.mean(effective_means)),
                        "effective_training_groups_min": effective_min,
                        "effective_training_groups_max": effective_max,
                        "training_runs_median": float(np.median(sampled)) if sampled else None,
                        "training_runs_min": min(sampled) if sampled else None,
                        "training_runs_max": max(sampled) if sampled else None,
                        "n_subset_repeats": len(repeat_indices),
                        "n_conditions": len(group_rows),
                        "aggregation": aggregation,
                        "metric": metric,
                        "n_valid_conditions": int(finite.size),
                        "point_estimate_mean": float(np.mean(finite)) if finite.size else None,
                        "point_estimate_std": (
                            float(np.std(finite, ddof=1)) if finite.size >= 2 else None
                        ),
                        "point_estimate_min": float(np.min(finite)) if finite.size else None,
                        "point_estimate_q1": (
                            float(np.quantile(finite, 0.25)) if finite.size else None
                        ),
                        "point_estimate_median": float(np.median(finite)) if finite.size else None,
                        "point_estimate_q3": (
                            float(np.quantile(finite, 0.75)) if finite.size else None
                        ),
                        "point_estimate_max": float(np.max(finite)) if finite.size else None,
                    }
                )
    summary = pl.DataFrame(output, schema_overrides={"training_group_count": pl.Int64})
    return summary, by_repeat, by_fold


def _training_group_sensitivity_figure(
    sensitivity: pl.DataFrame,
    by_repeat: pl.DataFrame,
    *,
    output_dir: Path,
) -> tuple[Path, ...]:
    names = sensitivity["condition_name"].unique(maintain_order=True).to_list()
    colors = [figure_colors().base, "#0072B2", "#D55E00", "#9467BD", "#00865F"]
    markers = ["o", "^", "x", "s", "*", "D", "v", "P", "<", ">"]
    line_styles = ["-", "--", "-.", ":"]
    styles = [
        (colors[i % len(colors)], markers[i % len(markers)], line_styles[i % len(line_styles)])
        for i in range(len(names))
    ]
    sizes = np.unique(sensitivity["effective_training_groups_mean"].to_numpy())
    tick_indices = np.linspace(0, len(sizes) - 1, min(len(sizes), 5)).round().astype(int)
    x_ticks = sizes[tick_indices]
    x_labels = [f"{count:g}" for count in x_ticks]
    group_name = split_group_label(short=True).lower()
    x_label = f"Number of training {group_name}s"
    legend = [
        Line2D([], [], label=name, color=color, marker=marker, linestyle=line_style,
               markersize=4, linewidth=1.2)
        for name, (color, marker, line_style) in zip(names, styles, strict=True)
    ]
    size_keys = ["condition_name", "training_group_count"]
    points = by_repeat.filter(pl.col("point_estimate").is_not_null()).join(
        sensitivity.select(*size_keys, "effective_training_groups_mean").unique(),
        on=size_keys, nulls_equal=True, suffix="_plotted",
    )

    paths: list[Path] = []
    for aggregation in sensitivity["aggregation"].unique(maintain_order=True):
        metrics = sensitivity.filter(pl.col("aggregation") == aggregation)
        for spread in ("points", "iqr"):
            fig, axes = plt.subplots(
                2, 3, figsize=(9.2, 5.25), sharex=True, squeeze=False, layout="constrained"
            )
            for axis, metric in zip(axes.flat, _METRIC_ORDER, strict=True):
                metric_rows = metrics.filter(pl.col("metric") == metric)
                for name, (color, marker, line_style) in zip(names, styles, strict=True):
                    rows = metric_rows.filter(pl.col("condition_name") == name).sort(
                        "effective_training_groups_mean"
                    )
                    x = rows["effective_training_groups_mean"].to_numpy()
                    median = np.asarray(rows["point_estimate_median"].to_list(), dtype=float)
                    if not np.isfinite(median).any():
                        continue
                    if spread == "points":
                        replicate_points = points.filter(
                            (pl.col("aggregation") == aggregation)
                            & (pl.col("metric") == metric)
                            & (pl.col("condition_name") == name)
                        )
                        axis.scatter(
                            replicate_points["effective_training_groups_mean_plotted"].to_numpy(),
                            replicate_points["point_estimate"].to_numpy(),
                            marker=marker, color=color, alpha=0.45,
                            s=11 if marker == "x" else 8,
                            linewidths=0.7 if marker == "x" else 0,
                            clip_on=False, zorder=2,
                        )
                    else:
                        lower = np.asarray(rows["point_estimate_q1"].to_list(), dtype=float)
                        upper = np.asarray(rows["point_estimate_q3"].to_list(), dtype=float)
                        axis.fill_between(x, lower, upper, color=color, alpha=0.18, linewidth=0)
                    axis.plot(
                        x, median, color=color, marker=marker if spread == "iqr" else "None",
                        linestyle=line_style,
                        markersize=3.5, linewidth=1.15, clip_on=False, zorder=3,
                    )
                axis.set_xticks(x_ticks, labels=x_labels)
                axis.set_ylabel(_METRIC_LABELS[metric])
                if metric in {"roc_auc", "average_precision", "balanced_accuracy"}:
                    axis.set_ylim(0, 1)
                elif metric == "mcc":
                    axis.set_ylim(-1, 1)
                else:
                    maximum = metric_rows["point_estimate_max"].max()
                    if isinstance(maximum, (int, float)):
                        axis.set_ylim(0, 1.07 * maximum if maximum > 0 else 0.01)
                axis.spines[["top", "right"]].set_visible(False)
                axis.set_axisbelow(True)
                axis.grid(axis="y", alpha=0.25)
            fig.supxlabel(x_label)
            if len(legend) > 1:
                fig.legend(
                    handles=legend, loc="outside upper center", ncol=min(len(legend), 4),
                    frameon=False,
                )
            paths.extend(_save_figure_formats(
                fig, output_dir / f"training_group_sensitivity_{aggregation}_{spread}"
            ))

    samples = sensitivity.filter(
        (pl.col("aggregation") == "pooled") & (pl.col("metric") == "mcc")
        & pl.col("training_runs_median").is_not_null()
    )
    if samples.height:
        fig, axis = plt.subplots(figsize=(5.6, 3.5))
        for name, (color, marker, line_style) in zip(names, styles, strict=True):
            rows = samples.filter(pl.col("condition_name") == name).sort(
                "effective_training_groups_mean"
            )
            x, median = (
                rows["effective_training_groups_mean"].to_numpy(),
                rows["training_runs_median"].to_numpy(),
            )
            axis.errorbar(
                x, median,
                yerr=np.vstack((median - rows["training_runs_min"].to_numpy(),
                                rows["training_runs_max"].to_numpy() - median)),
                color=color, marker=marker, linestyle=line_style,
                linewidth=1.2, markersize=4, capsize=2, label=name,
            )
        axis.set_xticks(x_ticks, labels=x_labels)
        axis.set_xlabel(x_label)
        axis.set_ylabel("Number of training runs")
        axis.set_yscale("log")
        if len(names) > 1:
            axis.legend(frameon=False)
        fig.tight_layout()
        paths.extend(_save_figure_formats(fig, output_dir / "training_sample_counts"))
    return tuple(paths)


def _datasets_are_comparable(metadata_rows: Sequence[dict[str, Any]]) -> bool:
    if len({m.get("dataset_fingerprint") for m in metadata_rows}) == 1:
        return True
    # Sequence aggregation is a study condition. Using TPM as gene weights
    # adds an input role, while the underlying sequences and phenotype cohort
    # must remain identical. Retain and verify the complete active-input hashes.
    role_hashes: dict[str, str] = {}
    alignment_axes: set[tuple[str, ...]] = set()
    for metadata in metadata_rows:
        mode = metadata.get("feature_mode", "expression")
        if mode not in {"expression", "amino_acid", "combined"}:
            return False
        inputs = metadata.get("input_sha256")
        if not isinstance(inputs, dict):
            return False
        sequence = mode in {"amino_acid", "combined"}
        weighted = sequence and metadata.get("aggregation") == "tpm_weighted_frequency"
        if weighted != ("sequence_tpm" in inputs):
            return False
        try:
            if dataset_fingerprint(inputs, feature_mode=mode) != metadata.get(
                "dataset_fingerprint"
            ):
                return False
            for role, digest in inputs.items():
                if role in role_hashes and role_hashes[role] != digest:
                    return False
                role_hashes[role] = digest
            if sequence:
                alignment_axes.add(tuple(sorted(k for k in inputs if k.startswith("alignment:"))))
        except ProvenanceError:
            return False
    return len(alignment_axes) <= 1


def generate_study_report(
    study_dir: Path,
    manifest_rows: Sequence[dict[str, Any]],
) -> StudyReportArtifacts:
    """Aggregate all completed conditions and write symmetric study comparisons."""
    ordered_rows = sorted(manifest_rows, key=lambda row: int(row["condition_index"]))
    if len(ordered_rows) < 2:
        raise StudyError("A study report requires at least two completed conditions")
    incomplete = [
        str(row["condition_id"])
        for row in ordered_rows
        if not condition_run_is_complete(row)
    ]
    if incomplete:
        raise StudyError("Study contains incomplete conditions: " + ", ".join(incomplete))

    metadata_rows: list[dict[str, Any]] = []
    for row in ordered_rows:
        metadata_path = Path(str(row["run_dir"])) / "run_metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata_rows.append(metadata)
    split_fingerprints = {metadata.get("split_fingerprint") for metadata in metadata_rows}
    if len(split_fingerprints) != 1 or not _datasets_are_comparable(metadata_rows):
        raise StudyError("Study conditions do not share one dataset and split fingerprint")

    metric_rows = [metric for row in ordered_rows for metric in _condition_metric_rows(row)]
    all_scores = pl.DataFrame(
        metric_rows, schema_overrides={"point_estimate": pl.Float64, "n_valid_folds": pl.Int64},
    ).sort(["condition_index", "aggregation", "metric"])
    condition_metrics = all_scores.filter(pl.col("aggregation") == "pooled")
    pairwise_rows = _pairwise_rows(ordered_rows, condition_metrics)
    pairwise = pl.DataFrame(pairwise_rows).sort(
        ["condition_a_index", "condition_b_index", "metric"]
    )

    tables_dir = study_dir / "tables"
    figures_dir = study_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    write_tsv(condition_metrics, tables_dir / "condition_metrics.tsv")
    write_tsv(pairwise, tables_dir / "pairwise_comparisons.tsv")
    sensitivity = _build_training_group_sensitivity(all_scores, ordered_rows)
    training_group_sensitivity = None
    training_group_figure_paths: tuple[Path, ...] = ()
    if sensitivity is not None:
        training_group_sensitivity, by_repeat, by_fold = sensitivity
        write_tsv(training_group_sensitivity, tables_dir / "training_group_sensitivity.tsv")
        write_tsv(by_repeat, tables_dir / "training_group_sensitivity_by_repeat.tsv")
        write_tsv(by_fold, tables_dir / "training_set_composition_by_fold.tsv")
        training_group_figure_paths = _training_group_sensitivity_figure(
            training_group_sensitivity, by_repeat,
            output_dir=figures_dir,
        )
    figure_paths = (
        *_condition_metric_figure(condition_metrics, output_dir=figures_dir),
        *_ranked_feature_sensitivity_figures(
            condition_metrics,
            pairwise,
            ordered_rows,
            output_dir=figures_dir,
        ),
        *training_group_figure_paths,
    )
    return StudyReportArtifacts(
        condition_metrics=condition_metrics,
        pairwise_comparisons=pairwise,
        training_group_sensitivity=training_group_sensitivity,
        figure_paths=figure_paths,
    )
