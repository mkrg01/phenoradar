"""Vector figure generation for run, predict, and report artifacts."""

from __future__ import annotations

import json
import re
import textwrap
from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import nullcontext
from functools import wraps
from hashlib import sha256
from inspect import signature
from math import fsum
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter
from typing import Any, Literal, cast

import matplotlib
import numpy as np
import polars as pl
from matplotlib.artist import Artist
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import to_rgba
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.layout_engine import ConstrainedLayoutEngine
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnnotationBbox, HPacker, OffsetBox, TextArea
from matplotlib.patches import Patch
from matplotlib.textpath import TextToPath
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import Bbox
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from phenoradar.abstention import prediction_label_expr
from phenoradar.colors import (
    CONFUSION_GROUP_ORDER,
    binary_trait_colors,
    confusion_group_colors,
    figure_colors,
    sequential_heatmap_colormap,
    use_figure_colors,
)
from phenoradar.config.schema import DEFAULT_TOP_FEATURES, FigureColorsConfig, FigureFormat
from phenoradar.cv_display import fold_group_labels
from phenoradar.figure_population import (
    population_figure_path,
    prediction_figure_populations,
    remove_legacy_figure,
)
from phenoradar.figure_runtime import (
    FigureWorkers,
    candidate_pdf_worker_count,
    figure_formats,
    figure_group_labels,
    figure_trait_state_labels,
    probability_axis_label,
    split_group_label,
    trait_heading,
    trait_label,
    use_figure_formats,
    use_group_labels,
    use_trait_state_labels,
)
from phenoradar.group_summary import GroupSummaryError, finite_group_probabilities
from phenoradar.metrics import (
    FIXED_PROBABILITY_THRESHOLD_VALUE,
    binary_probability_metrics,
    metric_contract,
    metric_direction,
    metric_higher_is_better,
)
from phenoradar.timing import TimingRecorder

matplotlib.use("Agg")
from matplotlib import pyplot as plt

matplotlib.rcParams["svg.fonttype"] = "none"
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
matplotlib.rcParams["svg.hashsalt"] = "phenoradar"
matplotlib.rcParams["font.family"] = "sans-serif"
matplotlib.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]
matplotlib.rcParams["font.size"] = 7
matplotlib.rcParams["axes.labelsize"] = 7
matplotlib.rcParams["axes.titlesize"] = 7
matplotlib.rcParams["axes.spines.top"] = False
matplotlib.rcParams["axes.spines.right"] = False
matplotlib.rcParams["axes.edgecolor"] = "#222222"
matplotlib.rcParams["axes.linewidth"] = 0.6
matplotlib.rcParams["xtick.labelsize"] = 6
matplotlib.rcParams["ytick.labelsize"] = 6
matplotlib.rcParams["xtick.major.width"] = 0.6
matplotlib.rcParams["ytick.major.width"] = 0.6
matplotlib.rcParams["legend.fontsize"] = 6
matplotlib.rcParams["legend.title_fontsize"] = 7
matplotlib.rcParams["grid.color"] = "#e6e6e6"
matplotlib.rcParams["grid.linewidth"] = 0.5


class FigureError(ValueError):
    """Raised when figure generation cannot proceed."""


_FIG_DPI = 100
_NATURE_SINGLE_COLUMN_WIDTH_PX = 350
_NATURE_ONE_AND_HALF_COLUMN_WIDTH_PX = 535
_NATURE_DOUBLE_COLUMN_WIDTH_PX = 720
_CURVE_PANEL_SIZE_PX = _NATURE_SINGLE_COLUMN_WIDTH_PX
_TITLE_FONTSIZE = 7
_SUBTITLE_FONTSIZE = 6
_LABEL_FONTSIZE = 7
_LOG2_TPM_LABEL = r"$\log_2(\mathrm{TPM}+1)$"
_TICK_FONTSIZE = 6
_ANNOTATION_FONTSIZE = 6
_MONO_FONTSIZE = 6
_MODEL_SELECTION_SAMPLE_SET_LIMIT = 1
_FEATURE_IMPORTANCE_TOP_WIDTH_PX = _NATURE_DOUBLE_COLUMN_WIDTH_PX
_FEATURE_IMPORTANCE_AXIS_LABEL_FONTSIZE = _LABEL_FONTSIZE
_FEATURE_ANNOTATION_LABEL_PADDING_PX = 40
_COEFFICIENTS_TOP_WIDTH_PX = _NATURE_DOUBLE_COLUMN_WIDTH_PX
_COEFFICIENTS_AXIS_LABEL_FONTSIZE = _LABEL_FONTSIZE
_FEATURE_FILTER_FIGURE_DEFAULT_STAGE_ORDER = (
    "n_features_before",
    "n_features_after_sparse_feature_filter",
    "n_features_after_low_variance",
    "n_features_after_ranked_feature_filter",
    "n_features_after_correlation",
    "n_features_after_all",
)
_FEATURE_FILTER_FIGURE_STAGE_LABELS = {
    "alignment_sites": "Alignment sites",
    "observed_sites": "Coverage-filtered sites",
    "variable_sites": "Variable sites",
    "retained_sites": "Rank-filtered sites",
    "n_features_before": "Input",
    "n_features_after_sparse_feature_filter": "Sparse feature",
    "n_features_after_low_variance": "Low variance",
    "n_features_after_ranked_feature_filter": "Ranked filter",
    "n_features_after_correlation": "Correlation",
    "n_features_after_all": "Final",
}
_RUN_FIGURE_STAGES = ("cv", "model", "external_test", "inference")
_PERFORMANCE_METRICS = (
    ("balanced_accuracy", "Balanced accuracy"),
    ("mcc", "MCC"),
    ("roc_auc", "ROC AUC"),
    ("pr_auc", "Average precision"),
    ("brier", "Brier score"),
    ("log_loss", "Log loss"),
)
type _FigureJob = tuple[
    str,
    Callable[..., None],
    tuple[Any, ...],
    dict[str, Any],
    bool,
]


def _prediction_population_figures(
    *prediction_names: str,
    require_two_labels: bool = False,
) -> Callable[[Callable[..., None]], Callable[..., None]]:
    """Render both populations from the same plotting implementation."""

    def decorate(func: Callable[..., None]) -> Callable[..., None]:
        parameters = signature(func)

        @wraps(func)
        def render(*args: Any, **kwargs: Any) -> None:
            bound = parameters.bind(*args, **kwargs)
            inputs = {name: bound.arguments[name] for name in prediction_names}
            if ("fold_groups" in parameters.parameters and "oof_predictions" in inputs
                    and bound.arguments.get("fold_groups") is None):
                bound.arguments["fold_groups"] = fold_group_labels(inputs["oof_predictions"]) or {}
            paths = {
                name: value for name, value in bound.arguments.items() if name.endswith("out_path")
            }
            for suffix, frames in prediction_figure_populations(inputs):
                call = {**bound.arguments, **frames}
                outputs = {
                    name: population_figure_path(path, suffix) for name, path in paths.items()
                }
                call.update(outputs)
                message = None
                if suffix and any(frame.height == 0 for frame in frames.values()):
                    message = (
                        "No accepted species in one or more populations.\nNo data to evaluate."
                    )
                elif suffix and require_two_labels:
                    frame = next(iter(frames.values()))
                    label = "true_label" if "true_label" in frame.columns else "label"
                    if frame[label].drop_nulls().n_unique() < 2:
                        message = (
                            "ROC/PR is undefined: accepted species contain fewer than two labels."
                        )
                if message is None:
                    func(**call)
                else:
                    for path in outputs.values():
                        _write_message_figure(
                            title="",
                            message=message,
                            out_path=path,
                            width_px=_NATURE_DOUBLE_COLUMN_WIDTH_PX,
                            height_px=220,
                        )

        return render

    return decorate


def _figure_size_inches(width_px: int, height_px: int) -> tuple[float, float]:
    return width_px / _FIG_DPI, height_px / _FIG_DPI


def _fold_labels(fold_ids: list[str], fold_groups: dict[str, str] | None) -> list[str]:
    return [(fold_groups or {}).get(value, value) for value in fold_ids]


def _fold_axis_width_px(fold_count: int, *, base_px: int = 140, per_fold_px: int = 44) -> int:
    return min(
        _NATURE_DOUBLE_COLUMN_WIDTH_PX,
        max(_NATURE_ONE_AND_HALF_COLUMN_WIDTH_PX, base_px + fold_count * per_fold_px),
    )


def _label_text_width_px(labels: list[str], *, fontsize_px: int, padding: int = 32) -> float:
    max_chars = max(
        (len(line) for label in labels for line in str(label).splitlines()),
        default=0,
    )
    return max_chars * fontsize_px * (_FIG_DPI / 72) * 0.62 + padding


def _label_left_margin(labels: list[str], *, width_px: int, fontsize_px: int) -> float:
    label_px = _label_text_width_px(labels, fontsize_px=fontsize_px)
    return min(0.34, max(0.16, label_px / width_px))


def _feature_label_row_height_px(labels: list[str]) -> int:
    max_lines = max((len(label.splitlines()) for label in labels), default=1)
    return max(20, 10 + max_lines * 11)


def _feature_label_axis_title(_labels: list[str]) -> str:
    return ("Feature" if any(re.search(r":\d+[A-Z]$", label) for label in _labels)
            else "Orthogroup")


def _orthogroup_annotation_lookup(
    orthogroup_annotations: pl.DataFrame | None,
) -> dict[str, str]:
    if orthogroup_annotations is None:
        return {}
    required = {"feature", "orthogroup_annotation"}
    if not required.issubset(orthogroup_annotations.columns):
        raise FigureError("orthogroup annotation table schema is invalid for feature labels")
    lookup: dict[str, str] = {}
    for row in orthogroup_annotations.select(
        [
            pl.col("feature").cast(pl.String, strict=False).alias("feature"),
            pl.col("orthogroup_annotation")
            .cast(pl.String, strict=False)
            .alias("orthogroup_annotation"),
        ]
    ).iter_rows(named=True):
        feature = row["feature"]
        annotation = row["orthogroup_annotation"]
        if feature is None or annotation is None:
            continue
        feature_text = str(feature).strip()
        annotation_text = str(annotation).strip()
        if feature_text and annotation_text:
            lookup[feature_text] = annotation_text
    return lookup


def _feature_address(feature: str) -> tuple[str, str]:
    """Return the OG annotation key and a readable expression/AA/site identifier."""
    try:
        address = json.loads(feature)
    except (ValueError, TypeError):
        address = None
    if (isinstance(address, list) and len(address) in {2, 3}
            and isinstance(address[1], int)):
        suffix = f" {address[2]}" if len(address) == 3 else ""
        return str(address[0]), f"{address[0]}:{address[1]}{suffix}"
    if isinstance(address, list) and len(address) == 2 and address[0] == "expression":
        return str(address[1]), f"{address[1]} (expression)"
    return feature, feature


def _feature_axis_labels(
    features: list[str],
    orthogroup_annotations: pl.DataFrame | None,
) -> list[str]:
    annotation_lookup = _orthogroup_annotation_lookup(orthogroup_annotations)
    labels: list[str] = []
    for feature in features:
        og, display = _feature_address(feature)
        suffix = display[len(og):]
        if suffix.startswith(":"):
            suffix = suffix.replace(" ", "")
        display = og + suffix
        annotation = annotation_lookup.get(feature, annotation_lookup.get(og))
        labels.append(display if annotation is None else textwrap.fill(
            f"{' '.join(annotation.split())} ({og}){suffix}", width=48))
    return labels


def _feature_axis_layout(
    labels: list[str],
    *,
    base_width_px: int,
    base_left: float,
    base_right: float,
    fontsize_px: int,
) -> tuple[int, float, float]:
    label_width_px = _label_text_width_px(
        labels,
        fontsize_px=fontsize_px,
        padding=_FEATURE_ANNOTATION_LABEL_PADDING_PX,
    )
    left = max(base_left, min(0.52, label_width_px / base_width_px))
    return base_width_px, left, base_right


def _compact_bottom_margin(height_px: int) -> float:
    return min(0.24, max(0.065, 42 / height_px))


def _save_figure(
    fig: Figure, out_path: Path, *,
    formats: tuple[FigureFormat, ...] | None = None, layout: bool = True,
    compact: bool = False,
) -> None:
    try:
        if layout:
            _publication_layout(fig)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        for extension in formats or figure_formats.get():
            path = out_path.with_suffix(f".{extension}")
            fig.savefig(
                path,
                format=extension,
                dpi=_FIG_DPI if layout else "figure",
                bbox_inches="tight" if compact else None,
                pad_inches=6 / 72,
                metadata={"Date": None} if extension == "svg" else {
                    "Creator": "PhenoRadar", "CreationDate": None, "ModDate": None,
                },
            )
            remove_legacy_figure(path)
    finally:
        plt.close(fig)


def _publication_layout(fig: Figure) -> None:
    """Measure decorations before export, keeping a consistent six-point gutter.

    Constrained layout accounts for tick labels, panel titles and colorbars without
    cropping or changing the intended page size. Figure-level footers/legends get
    their own band, outside the axes layout.
    """
    canvas = cast(Any, FigureCanvasAgg(fig))
    renderer = canvas.get_renderer()
    bottom, top = 0.0, 1.0
    automatic_titles = [
        getattr(fig, name, None) for name in ("_supxlabel", "_supylabel", "_suptitle")
    ]
    for artist in [*fig.legends, *fig.texts]:
        if artist in automatic_titles:
            continue
        if not artist.get_visible():
            continue
        bounds = artist.get_window_extent(renderer).transformed(fig.transFigure.inverted())
        if bounds.y1 < 0.25:
            bottom = max(bottom, bounds.y1 + 6 / 72 / fig.get_figheight())
        elif bounds.y0 > 0.75 or artist.get_gid() == "phenoradar-header":
            top = min(top, bounds.y0 - 6 / 72 / fig.get_figheight())
    if fig.get_layout_engine() is None:
        fig.set_layout_engine(
            "constrained", w_pad=6 / 72, h_pad=6 / 72,
            wspace=0.04, hspace=0.04, rect=(0, bottom, 1, top - bottom),
        )
    canvas.draw()


def _legend_above(
    ax: Any, *, handles: list[Any] | None = None, ncol: int = 3,
    align: Literal["left", "right"] = "left",
) -> None:
    """Give legends a separate row, so they cannot obscure data."""
    ax.legend(
        handles=handles, loc=f"lower {align}",
        bbox_to_anchor=(1.0 if align == "right" else 0.0, 1.02),
        ncol=ncol, frameon=False, borderaxespad=0.0,
        columnspacing=1.2, handlelength=1.6,
    )


def _save_pdf_figure(fig: Figure, out_path: Path, *, title: str) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    renderer = cast(Any, FigureCanvasAgg(fig)).get_renderer()
    bounds = fig.get_tightbbox(renderer)
    horizontal_pad = 0.025 * fig.get_figwidth()
    fig.savefig(
        out_path,
        format="pdf",
        dpi=_FIG_DPI,
        bbox_inches=Bbox.from_extents(
            bounds.x0 - horizontal_pad, 0,
            bounds.x1 + horizontal_pad, bounds.y1 + 5 / 72,
        ),
        metadata={
            "Title": title,
            "Creator": "PhenoRadar",
            "CreationDate": None,
            "ModDate": None,
        },
    )
    plt.close(fig)


def _stage_figure_dirs(run_dir: Path) -> dict[str, Path]:
    figure_dirs = {stage: run_dir / stage / "figures" for stage in _RUN_FIGURE_STAGES}
    for figures_dir in figure_dirs.values():
        figures_dir.mkdir(parents=True, exist_ok=True)
    return figure_dirs


def _top_feature_importance_features(
    feature_importance: pl.DataFrame,
    *,
    top_features: int,
) -> list[str]:
    required = {"feature", "importance_mean"}
    if top_features < 1 or not required.issubset(feature_importance.columns):
        return []
    top = feature_importance.sort(
        by=["importance_mean", "feature"],
        descending=[True, False],
    ).head(top_features)
    return [str(value) for value in top.select("feature").to_series().to_list()]


def _top_coefficient_features(
    coefficients: pl.DataFrame,
    *,
    top_features: int,
) -> list[str]:
    required = {"feature", "coef_mean", "method"}
    if top_features < 1 or not required.issubset(coefficients.columns):
        return []
    linear = coefficients.filter(pl.col("method") == "coef_signed").drop_nulls("coef_mean")
    if linear.height == 0:
        return []
    top = (
        linear.with_columns(pl.col("coef_mean").abs().alias("__abs_coef"))
        .sort(
            by=["__abs_coef", "feature"],
            descending=[True, False],
        )
        .head(top_features)
    )
    return [str(value) for value in top.select("feature").to_series().to_list()]


def _feature_label_annotations_subset(
    orthogroup_annotations: pl.DataFrame | None,
    *,
    feature_importance: pl.DataFrame,
    coefficients: pl.DataFrame,
    top_features: int,
) -> pl.DataFrame | None:
    if orthogroup_annotations is None:
        return None
    required = {"feature", "orthogroup_annotation"}
    if not required.issubset(orthogroup_annotations.columns):
        return orthogroup_annotations

    features = figure_annotation_features(
        feature_importance=feature_importance,
        coefficients=coefficients,
        top_features=top_features,
    )
    if not features:
        return orthogroup_annotations
    return orthogroup_annotations.select(
        [
            pl.col("feature").cast(pl.String, strict=False).str.strip_chars().alias("feature"),
            pl.col("orthogroup_annotation")
            .cast(pl.String, strict=False)
            .alias("orthogroup_annotation"),
        ]
    ).filter(pl.col("feature").is_in(
        sorted(set(features) | {_feature_address(f)[0] for f in features})
    ))


def figure_annotation_features(
    *,
    feature_importance: pl.DataFrame,
    coefficients: pl.DataFrame,
    top_features: int,
) -> list[str]:
    """Return sorted feature names whose labels can appear in run figures."""
    features = _top_feature_importance_features(feature_importance, top_features=top_features)
    if not features:
        features = _top_coefficient_features(coefficients, top_features=top_features)
    return sorted({feature.strip() for feature in features if feature.strip()})


def _execute_figure_job(
    name: str,
    func: Callable[..., None],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    catch_figure_error: bool,
    formats: tuple[FigureFormat, ...],
    labels: dict[int, str] | None = None,
    group_labels: tuple[str, str] = ("Group", "Group"),
    colors: FigureColorsConfig | None = None,
) -> tuple[str, list[str], float, float]:
    started = perf_counter()
    try:
        with (
            use_figure_formats(formats), use_trait_state_labels(labels),
            use_group_labels(group_labels),
            use_figure_colors(colors),
        ):
            func(*args, **kwargs)
    except FigureError as exc:
        if catch_figure_error:
            return name, [str(exc)], started, perf_counter()
        raise
    return name, [], started, perf_counter()


def _run_figure_jobs(
    jobs: list[_FigureJob], *, parallel_workers: int,
    timing_recorder: TimingRecorder | None = None,
    workers: FigureWorkers | None = None,
) -> list[str]:
    if not jobs:
        return []
    formats = figure_formats.get()
    labels = figure_trait_state_labels.get()
    group_labels = figure_group_labels.get()
    colors = figure_colors()
    worker_count = max(1, min(int(parallel_workers), len(jobs)))
    if worker_count == 1:
        sequential_warnings: list[str] = []
        for name, func, args, kwargs, catch_figure_error in jobs:
            _job_name, job_warnings, started, ended = _execute_figure_job(
                name,
                func,
                args,
                kwargs,
                catch_figure_error,
                formats,
                labels,
                group_labels,
                colors,
            )
            if timing_recorder is not None:
                timing_recorder.record_interval(started, ended, scope="figure_job", stage=name)
            sequential_warnings.extend(job_warnings)
        return sequential_warnings

    warnings_by_index: dict[int, list[str]] = {}
    with (
        nullcontext(workers.executor()) if workers is not None
        else ProcessPoolExecutor(max_workers=worker_count, mp_context=get_context("spawn"))
    ) as executor:
        future_to_index = {
            executor.submit(
                _execute_figure_job,
                name,
                func,
                args,
                kwargs,
                catch_figure_error,
                formats,
                labels,
                group_labels,
                colors,
            ): index
            for index, (name, func, args, kwargs, catch_figure_error) in enumerate(jobs)
        }
        for future in as_completed(future_to_index):
            index = future_to_index[future]
            _job_name, job_warnings, started, ended = future.result()
            if timing_recorder is not None:
                timing_recorder.record_interval(started, ended, scope="figure_job", stage=_job_name)
            warnings_by_index[index] = job_warnings

    ordered_warnings: list[str] = []
    for index in range(len(jobs)):
        ordered_warnings.extend(warnings_by_index.get(index, []))
    return ordered_warnings


def _write_message_figure(
    *,
    title: str,
    message: str,
    out_path: Path,
    width_px: int,
    height_px: int,
) -> None:
    fig, ax = plt.subplots(figsize=_figure_size_inches(width_px, height_px), dpi=_FIG_DPI)
    fig.patch.set_facecolor("white")
    fig.suptitle(title, x=0.01, ha="left", fontsize=_TITLE_FONTSIZE)
    ax.axis("off")
    ax.text(
        0.01,
        0.60,
        message,
        transform=ax.transAxes,
        fontsize=_MONO_FONTSIZE,
        fontfamily="monospace",
    )
    _save_figure(fig, out_path)


def _plot_horizontal_values(
    *,
    title: str,
    subtitle: str | None,
    labels: list[str],
    values: list[float],
    out_path: Path,
    color: str,
    width_px: int,
    min_height_px: int,
    row_height_px: int,
    base_height_px: int,
    left_margin: float,
    right_margin: float,
    x_label: str,
    y_tick_fontsize: int,
    value_formatter: Callable[[float], str] | None = None,
    show_values: bool = True,
    label_fontfamily: str = "monospace",
) -> None:
    if value_formatter is None:

        def value_formatter(value: float) -> str:
            return f"{value:.8f}"

    max_value = max(values) if values else 1.0
    if np.isclose(max_value, 0.0):
        max_value = 1.0

    height_px = max(min_height_px, base_height_px + len(labels) * row_height_px)
    fig, ax = plt.subplots(figsize=_figure_size_inches(width_px, height_px), dpi=_FIG_DPI)
    fig.patch.set_facecolor("white")

    y_pos = np.arange(len(labels), dtype=float)
    bars = ax.barh(y_pos, values, color=color, height=0.65)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=y_tick_fontsize, fontfamily=label_fontfamily)
    ax.invert_yaxis()

    right_limit = max_value * (1.15 if show_values else 1.05)
    ax.set_xlim(0.0, right_limit)
    ax.grid(axis="x", color=figure_colors().grid, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.set_xlabel(x_label, fontsize=_LABEL_FONTSIZE)

    if show_values:
        value_offset = right_limit * 0.01
        for bar, value in zip(bars, values, strict=True):
            y = bar.get_y() + bar.get_height() / 2
            ax.text(
                float(value) + value_offset,
                y,
                value_formatter(float(value)),
                va="center",
                ha="left",
                fontsize=_MONO_FONTSIZE,
                fontfamily="monospace",
            )

    fig.subplots_adjust(
        left=left_margin,
        right=right_margin,
        top=0.96,
        bottom=_compact_bottom_margin(height_px),
    )
    _save_figure(fig, out_path)


def _format_float(value: float | None) -> str:
    if value is None or np.isnan(value):
        return "NaN"
    return f"{value:.8f}"


def _format_feature_count_label(value: float) -> str:
    rounded = round(value)
    if np.isclose(value, rounded):
        return f"{int(rounded):,}"
    return f"{value:,.1f}"


def _feature_filter_figure_stage_order(stage_order: Sequence[str] | None) -> list[str]:
    requested = _FEATURE_FILTER_FIGURE_DEFAULT_STAGE_ORDER if stage_order is None else stage_order
    normalized: list[str] = []
    seen: set[str] = set()
    for stage in requested:
        if stage not in _FEATURE_FILTER_FIGURE_STAGE_LABELS or stage in seen:
            continue
        normalized.append(stage)
        seen.add(stage)
    if normalized:
        return normalized
    return list(_FEATURE_FILTER_FIGURE_DEFAULT_STAGE_ORDER)


def _ellipsize_label(label: str, *, max_chars: int) -> str:
    if len(label) <= max_chars:
        return label
    return f"{label[: max_chars - 3]}..."


def _padded_domain(
    values: list[float], *, include_zero: bool, min_pad: float = 0.05
) -> tuple[float, float]:
    finite = [float(v) for v in values if not np.isnan(v)]
    if not finite:
        return -1.0, 1.0
    lower = min(finite)
    upper = max(finite)
    if include_zero:
        lower = min(lower, 0.0)
        upper = max(upper, 0.0)
    if np.isclose(lower, upper):
        pad = max(abs(lower) * 0.1, min_pad)
        return lower - pad, upper + pad
    pad = max((upper - lower) * 0.08, min_pad)
    return lower - pad, upper + pad


def _score_domain_with_zero_floor(values: np.ndarray) -> tuple[float, float]:
    lower, upper = _padded_domain(values.tolist(), include_zero=True)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return lower, upper
    if float(np.min(finite)) >= 0.0:
        lower = 0.0
    return lower, upper


def _place_x_axis_at_zero(ax: Any) -> None:
    ax.spines["bottom"].set_position(("data", 0.0))
    ax.spines["bottom"].set_color(figure_colors().foreground)
    ax.spines["bottom"].set_linewidth(0.8)
    ax.xaxis.set_ticks_position("bottom")
    ax.xaxis.set_label_position("bottom")


def _performance_axis(ax: Any, metric: str, values: Sequence[float]) -> None:
    finite = [value for value in values if np.isfinite(value)]
    if metric in ("brier", "log_loss"):
        maximum = max(max(finite, default=0.0), 0.001)
        scale = MaxNLocator(nbins=3, steps=[1, 2, 4, 5, 6, 8, 10])
        lower, upper = 0.0, float(scale.tick_values(0, maximum)[-1])
        ticks = np.linspace(lower, upper, 3)
    else:
        lower, upper = 0.0, 1.0
        minimum = min(finite, default=0.0)
        if metric == "mcc" and minimum < 0:
            lower = -1.0
        ticks = np.linspace(lower, upper, 3)
    padding = (upper - lower) * 0.055
    ax.set_xlim(lower - padding, upper + padding)
    ax.set_xticks(ticks, [f"{tick:.4g}" for tick in ticks], fontsize=_TICK_FONTSIZE)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_bounds(lower, upper)
    ax.tick_params(axis="x", length=2.4, pad=3)
    ax.tick_params(axis="y", length=0, pad=4)
    ax.grid(axis="x", color="#e4e4e4", linewidth=0.45)
    ax.grid(axis="y", color="#eeeeee", linewidth=0.35)
    ax.set_axisbelow(True)


def _format_performance_value(value: float) -> str:
    if 0 < abs(value) < 0.00005:
        return f"{value:.2g}"
    decimals = 4
    label = f"{value:.{decimals}f}"
    while abs(value) < 1 and abs(float(label)) == 1:
        decimals += 1
        label = f"{value:.{decimals}f}"
    return label


def _performance_value_marker(
    ax: Any, value: float | None, position: float, marker: str, *, filled: bool,
) -> None:
    if value is None or not np.isfinite(value):
        ax.text(0.5, position, "NA", transform=ax.get_yaxis_transform(),
                ha="center", va="center", fontsize=_ANNOTATION_FONTSIZE,
                color=figure_colors().base)
        return
    ax.scatter(value, position, marker=marker, s=16,
               facecolor=figure_colors().foreground if filled else "white",
               edgecolor=figure_colors().foreground,
               linewidth=0.7, zorder=3)
    lower, upper = ax.get_xlim()
    right_side = value < lower + (upper - lower) * 0.52
    value_label = _format_performance_value(value)
    ax.annotate(value_label, (value, position),
                xytext=(4 if right_side else -4, 0), textcoords="offset points",
                ha="left" if right_side else "right", va="center",
                fontsize=_ANNOTATION_FONTSIZE)


def _performance_panel_title(label: str) -> str:
    return {"Balanced accuracy": "Balanced\naccuracy",
            "Average precision": "Average\nprecision"}.get(label, label)


def _cv_metrics_overview(
    metrics_cv: pl.DataFrame, out_path: Path, *, fold_groups: dict[str, str] | None = None,
) -> None:
    required = {"aggregate_scope", "fold_id", "metric", "metric_value"}
    if not required.issubset(metrics_cv.columns):
        raise FigureError("metrics_cv.tsv schema is invalid for performance_metrics.svg")
    aggregate = metrics_cv.filter(
        pl.col("aggregate_scope").is_in(["macro", "micro"]) & (pl.col("fold_id") == "NA")
    )
    present = set(aggregate["metric"].to_list())
    metrics = [(name, label) for name, label in _PERFORMANCE_METRICS if name in present]
    if not metrics:
        raise FigureError("metrics_cv.tsv does not contain macro/micro aggregate rows")

    per_fold = metrics_cv.filter(pl.col("fold_id").is_not_null() & (pl.col("fold_id") != "NA"))
    fold_ids = sorted(
        {str(value) for value in per_fold["fold_id"].to_list()},
        key=lambda value: (0, int(value)) if value.isdigit() else (1, value),
    )
    fold_labels = _fold_labels(fold_ids, fold_groups)
    positions = np.arange(len(fold_ids))
    summary_positions = [len(fold_ids) + 0.4, len(fold_ids) + 1.7]
    panel_height = min(680, max(175, 11 * len(fold_ids) + 105))
    fig, axes = plt.subplots(
        1, len(metrics), squeeze=False, sharey=True,
        figsize=_figure_size_inches(_NATURE_DOUBLE_COLUMN_WIDTH_PX, panel_height),
        dpi=_FIG_DPI,
    )
    fig.patch.set_facecolor("white")
    for index, (ax, (metric, label)) in enumerate(zip(axes.flat, metrics, strict=True)):
        metric_folds = per_fold.filter(pl.col("metric") == metric)
        fold_lookup = dict(metric_folds.select("fold_id", "metric_value").iter_rows())
        values = np.asarray([fold_lookup.get(fold) for fold in fold_ids], dtype=float)
        finite = np.isfinite(values)
        ax.scatter(values[finite], positions[finite], s=10,
            color=figure_colors().foreground, zorder=3)
        for pos in positions[~finite]:
            ax.text(0.5, pos, "NA", transform=ax.get_yaxis_transform(),
                    ha="center", va="center", fontsize=_ANNOTATION_FONTSIZE,
                    color=figure_colors().base)
        aggregate_lookup = dict(aggregate.filter(pl.col("metric") == metric).select(
            "aggregate_scope", "metric_value"
        ).iter_rows())
        summary = [aggregate_lookup.get(scope) for scope in ("macro", "micro")]
        limits = values[finite].tolist() + [value for value in summary if value is not None]
        _performance_axis(ax, metric, limits)
        if fold_ids:
            ax.axhline(len(fold_ids) - 0.35, color="#aaaaaa", linewidth=0.6)
        for value, position, marker, filled in zip(
            summary, summary_positions, ("D", "s"), (True, False), strict=True,
        ):
            _performance_value_marker(ax, value, position, marker, filled=filled)
        ax.set_ylim(summary_positions[-1] + 0.65, -0.5)
        tick_step = max(1, (len(fold_ids) + 39) // 40)
        ax.set_yticks([*positions[::tick_step], *summary_positions],
                      [*fold_labels[::tick_step], "Macro mean", "Pooled"],
                      fontsize=_TICK_FONTSIZE)
        ax.tick_params(axis="y", labelleft=index == 0)
        ax.set_title(_performance_panel_title(label), fontsize=_LABEL_FONTSIZE, pad=7)
        if index == 0 and fold_ids:
            ax.annotate(split_group_label(short=True) if fold_groups else "Fold", (0, 1),
                        xycoords="axes fraction",
                        xytext=(-5, 6), textcoords="offset points", ha="right", va="bottom",
                        fontsize=_LABEL_FONTSIZE)
    _save_figure(fig, out_path)


def _cv_population_metric_rows(oof_predictions: pl.DataFrame) -> list[dict[str, Any]]:
    """Evaluate the pooled CV predictions and each held-out fold identically."""
    def evaluate(frame: pl.DataFrame) -> dict[str, float]:
        return binary_probability_metrics(
            frame["label"].to_numpy(), frame["prob"].to_numpy(),
            threshold=FIXED_PROBABILITY_THRESHOLD_VALUE,
        )

    pooled = evaluate(oof_predictions)
    folds = [(str(frame["fold_id"][0]), evaluate(frame))
             for frame in oof_predictions.partition_by("fold_id")]
    rows: list[dict[str, Any]] = []
    for name, value in pooled.items():
        finite = [scores[name] for _, scores in folds if np.isfinite(scores[name])]
        rows.extend({"fold_id": fold_id, "aggregate_scope": "NA", "metric": name,
                     "metric_value": scores[name]} for fold_id, scores in folds)
        for scope, score in (("micro", value), ("macro", np.mean(finite) if finite else np.nan)):
            rows.append({"fold_id": "NA", "aggregate_scope": scope, "metric": name,
                         "metric_value": float(score)})
    return rows


@_prediction_population_figures("oof_predictions")
def _cv_metrics_by_population(
    oof_predictions: pl.DataFrame, out_path: Path, *, fold_groups: dict[str, str] | None = None,
) -> None:
    _cv_metrics_overview(pl.DataFrame(_cv_population_metric_rows(oof_predictions)), out_path,
                         fold_groups=fold_groups)


def _group_bootstrap_metrics_figure(
    group_bootstrap_metrics: pl.DataFrame,
    out_path: Path,
) -> None:
    required_columns = {
        "metric",
        "point_estimate",
        "ci_lower",
        "ci_upper",
        "confidence_level",
        "n_resamples",
        "n_valid_resamples",
        "n_groups",
        "group_col",
    }
    if not required_columns.issubset(group_bootstrap_metrics.columns):
        raise FigureError(
            "group_bootstrap_metrics.tsv schema is invalid for "
            "performance_metrics_group_bootstrap.svg"
        )
    data = group_bootstrap_metrics.filter(
        pl.col("point_estimate").is_not_null()
        & pl.col("point_estimate").is_finite()
        & pl.col("ci_lower").is_not_null()
        & pl.col("ci_lower").is_finite()
        & pl.col("ci_upper").is_not_null()
        & pl.col("ci_upper").is_finite()
    )
    if data.height == 0:
        raise FigureError("group_bootstrap_metrics.tsv contains no finite confidence intervals")

    preferred_order = [
        "roc_auc",
        "pr_auc",
        "balanced_accuracy",
        "mcc",
        "brier",
        "log_loss",
    ]
    rows_by_metric = {str(row["metric"]): row for row in data.iter_rows(named=True)}
    metric_names = [name for name in preferred_order if name in rows_by_metric] + sorted(
        set(rows_by_metric) - set(preferred_order)
    )
    rows = [rows_by_metric[name] for name in metric_names]
    point_estimates = np.asarray([float(row["point_estimate"]) for row in rows])
    ci_lower = np.asarray([float(row["ci_lower"]) for row in rows])
    ci_upper = np.asarray([float(row["ci_upper"]) for row in rows])
    labels: list[str] = []
    for metric_name in metric_names:
        try:
            labels.append(str(metric_contract(metric_name)["display_name"]))
        except ValueError:
            labels.append(metric_name)

    y_pos = np.arange(len(rows), dtype=float)
    width_px = _NATURE_ONE_AND_HALF_COLUMN_WIDTH_PX
    height_px = max(280, 120 + len(rows) * 34)
    fig, ax = plt.subplots(
        figsize=_figure_size_inches(width_px, height_px),
        dpi=_FIG_DPI,
    )
    fig.patch.set_facecolor("white")
    ax.hlines(y_pos, ci_lower, ci_upper, color=figure_colors().base, linewidth=1.4)
    ax.scatter(point_estimates, y_pos, color=figure_colors().base, s=18, zorder=3)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=_TICK_FONTSIZE)
    ax.invert_yaxis()

    x_min, x_max = _padded_domain(
        [*ci_lower.tolist(), *ci_upper.tolist(), *point_estimates.tolist()],
        include_zero=True,
    )
    ax.set_xlim(x_min, x_max)
    if x_min <= 0.0 <= x_max:
        ax.axvline(0.0, color=figure_colors().base, linewidth=0.7)
    ax.set_xlabel("Metric value", fontsize=_LABEL_FONTSIZE)
    ax.grid(axis="x", color=figure_colors().grid, linewidth=0.5)
    ax.set_axisbelow(True)
    fig.subplots_adjust(left=0.31, right=0.985, top=0.89, bottom=0.16)
    _save_figure(fig, out_path)


def _cv_loss_by_split(
    loss_by_split_cv: pl.DataFrame, out_path: Path, *, fold_groups: dict[str, str] | None = None,
) -> None:
    required_columns = {"fold_id", "split", "metric", "metric_value"}
    if not required_columns.issubset(loss_by_split_cv.columns):
        raise FigureError("loss_by_split_cv.tsv schema is invalid for log_loss_by_split.svg")

    data = (
        loss_by_split_cv.select(
            pl.col("fold_id").cast(pl.String, strict=False).alias("__fold_id"),
            pl.col("split").cast(pl.String, strict=False).alias("__split"),
            pl.col("metric").cast(pl.String, strict=False).alias("__metric"),
            pl.col("metric_value").cast(pl.Float64, strict=False).alias("__metric_value"),
        )
        .filter(
            pl.col("__fold_id").is_not_null()
            & (pl.col("__fold_id") != "")
            & pl.col("__split").is_not_null()
            & (pl.col("__split") != "")
            & (pl.col("__metric") == "log_loss")
            & pl.col("__metric_value").is_not_null()
            & pl.col("__metric_value").is_finite()
        )
        .sort(["__fold_id", "__split"])
    )
    if data.height == 0:
        raise FigureError("loss_by_split_cv.tsv is empty; cannot draw log_loss_by_split.svg")

    fold_ids = [str(v) for v in data.select("__fold_id").unique().to_series().to_list()]
    fold_ids = sorted(
        fold_ids,
        key=lambda value: (0, int(value)) if value.isdigit() else (1, value),
    )
    split_values = [str(v) for v in data.select("__split").unique().to_series().to_list()]
    split_order = [value for value in ["train", "validation"] if value in split_values]
    split_order.extend(sorted(set(split_values) - set(split_order)))
    if not fold_ids or not split_order:
        raise FigureError("loss_by_split_cv.tsv is empty; cannot draw log_loss_by_split.svg")

    x_positions = np.arange(len(fold_ids), dtype=float)
    y_values: list[float] = []

    fig, ax = plt.subplots(
        figsize=_figure_size_inches(_fold_axis_width_px(len(fold_ids)), 360),
        dpi=_FIG_DPI,
    )
    fig.patch.set_facecolor("white")

    for split in split_order:
        values: list[float] = []
        for fold_id in fold_ids:
            subset = data.filter((pl.col("__fold_id") == fold_id) & (pl.col("__split") == split))
            if subset.height == 0:
                values.append(np.nan)
                continue
            value = subset.select("__metric_value").to_series().to_list()[0]
            values.append(float(value))
        series = np.array(values, dtype=float)
        mask = np.isfinite(series)
        if np.any(mask):
            ax.plot(
                x_positions[mask],
                series[mask],
                linewidth=1.0,
                marker="o" if split == "train" else "s",
                markersize=3.0,
                color=figure_colors().base if split == "train" else figure_colors().foreground,
                linestyle="-" if split == "train" else "--",
                label=split,
            )
            y_values.extend(series[mask].tolist())

    if not y_values:
        raise FigureError("loss_by_split_cv.tsv has no finite rows for log_loss_by_split.svg")

    y_min, y_max = _padded_domain(y_values, include_zero=False, min_pad=0.01)
    ax.set_xlim(-0.4, len(fold_ids) - 0.6)
    ax.set_ylim(y_min, y_max)
    ax.set_xticks(x_positions)
    ax.set_xticklabels(_fold_labels(fold_ids, fold_groups), fontsize=_TICK_FONTSIZE)
    ax.set_xlabel(split_group_label(held_out=True) if fold_groups else "CV fold",
                  fontsize=_LABEL_FONTSIZE)
    ax.set_ylabel("Log loss", fontsize=_LABEL_FONTSIZE)
    ax.grid(axis="y", color=figure_colors().grid, linewidth=0.5)
    ax.set_axisbelow(True)
    _legend_above(ax)

    fig.subplots_adjust(left=0.09, right=0.99, top=0.96, bottom=0.16)
    _save_figure(fig, out_path)


def _final_refit_loss_by_split(loss_by_split_final_refit: pl.DataFrame, out_path: Path) -> None:
    required_columns = {"split", "metric", "metric_value"}
    if not required_columns.issubset(loss_by_split_final_refit.columns):
        raise FigureError(
            "loss_by_split_final_refit.tsv schema is invalid for log_loss_by_split.svg"
        )

    data = (
        loss_by_split_final_refit.select(
            pl.col("split").cast(pl.String, strict=False).alias("__split"),
            pl.col("metric").cast(pl.String, strict=False).alias("__metric"),
            pl.col("metric_value").cast(pl.Float64, strict=False).alias("__metric_value"),
        )
        .filter(
            pl.col("__split").is_not_null()
            & (pl.col("__split") != "")
            & (pl.col("__metric") == "log_loss")
            & pl.col("__metric_value").is_not_null()
            & pl.col("__metric_value").is_finite()
        )
        .group_by("__split")
        .agg(pl.col("__metric_value").mean().alias("__metric_value"))
    )
    if data.height == 0:
        raise FigureError(
            "loss_by_split_final_refit.tsv is empty; cannot draw log_loss_by_split.svg"
        )

    split_values = [str(v) for v in data.select("__split").to_series().to_list()]
    split_order = [value for value in ["train", "external_test"] if value in split_values]
    split_order.extend(sorted(set(split_values) - set(split_order)))

    labels: list[str] = []
    values: list[float] = []
    for split in split_order:
        subset = data.filter(pl.col("__split") == split)
        if subset.height == 0:
            continue
        labels.append({"train": "Training set", "external_test": "External test set"}.get(
            split, split.replace("_", " ").capitalize(),
        ))
        values.append(float(subset.select("__metric_value").to_series().to_list()[0]))

    if not values:
        raise FigureError(
            "loss_by_split_final_refit.tsv is empty; cannot draw log_loss_by_split.svg"
        )

    _plot_horizontal_values(
        title="Final Refit Loss by Split",
        subtitle="Final log_loss on refit train and external_test",
        labels=labels,
        values=values,
        out_path=out_path,
        color=figure_colors().base,
        width_px=_NATURE_ONE_AND_HALF_COLUMN_WIDTH_PX,
        min_height_px=170,
        row_height_px=26,
        base_height_px=64,
        left_margin=_label_left_margin(
            labels,
            width_px=_NATURE_ONE_AND_HALF_COLUMN_WIDTH_PX,
            fontsize_px=_TICK_FONTSIZE,
        ),
        right_margin=0.96,
        x_label="Log loss",
        show_values=False,
        label_fontfamily="sans-serif",
        y_tick_fontsize=_TICK_FONTSIZE,
    )


def _feature_importance_top(
    feature_importance: pl.DataFrame,
    out_path: Path,
    feature_importance_by_fold: pl.DataFrame | None = None,
    top_features: int = DEFAULT_TOP_FEATURES,
    orthogroup_annotations: pl.DataFrame | None = None,
    x_label: str = "Mean feature importance per fold",
) -> None:
    required = {"feature", "importance_mean"}
    if not required.issubset(feature_importance.columns):
        raise FigureError("feature_importance.tsv schema is invalid for feature_importance_top.svg")
    if top_features < 1:
        raise FigureError("figures.top_features must be >= 1")

    top = feature_importance.sort(
        by=["importance_mean", "feature"],
        descending=[True, False],
    ).head(top_features)
    if top.height == 0:
        raise FigureError("feature_importance.tsv is empty; cannot draw feature_importance_top.svg")

    features = [str(v) for v in top.select("feature").to_series().to_list()]
    feature_labels = _feature_axis_labels(features, orthogroup_annotations)
    feature_axis_title = _feature_label_axis_title(feature_labels)
    row_height_px = _feature_label_row_height_px(feature_labels)
    base_width_px = _FEATURE_IMPORTANCE_TOP_WIDTH_PX
    base_left = _label_left_margin(
        features,
        width_px=base_width_px,
        fontsize_px=_MONO_FONTSIZE,
    )
    values = [float(v) for v in top.select("importance_mean").to_series().to_list()]
    if feature_importance_by_fold is not None:
        fold_required = {"fold_id", "feature", "importance_mean"}
        if not fold_required.issubset(feature_importance_by_fold.columns):
            raise FigureError(
                "feature_importance_by_fold.tsv schema is invalid for feature_importance_top.svg"
            )
        fold_data = feature_importance_by_fold.select(
            pl.col("fold_id").cast(pl.String, strict=False).alias("__fold_id"),
            pl.col("feature").cast(pl.String, strict=False).alias("__feature"),
            pl.col("importance_mean").cast(pl.Float64, strict=False).alias("__value"),
        ).filter(
            pl.col("__feature").is_in(features)
            & pl.col("__value").is_not_null()
            & pl.col("__value").is_finite()
        )
        single_model = feature_importance_by_fold["fold_id"].drop_nulls().n_unique() == 1
        if single_model and x_label == "Mean feature importance per fold":
            x_label = "Feature importance"
        if fold_data.height > 0 and not single_model:
            feature_to_values = {
                feature: np.array(
                    fold_data.filter(pl.col("__feature") == feature)
                    .sort("__fold_id")
                    .select("__value")
                    .to_series()
                    .to_list(),
                    dtype=float,
                )
                for feature in features
            }
            max_value = max(
                [max(values) if values else 0.0]
                + [
                    float(np.max(feature_values))
                    for feature_values in feature_to_values.values()
                    if feature_values.size > 0
                ]
            )
            if np.isclose(max_value, 0.0):
                max_value = 1.0

            height_px = max(240, 70 + len(features) * row_height_px)
            width_px, left_margin, right_margin = _feature_axis_layout(
                feature_labels,
                base_width_px=base_width_px,
                base_left=base_left,
                base_right=0.985,
                fontsize_px=_MONO_FONTSIZE,
            )
            fig, ax = plt.subplots(
                figsize=_figure_size_inches(width_px, height_px),
                dpi=_FIG_DPI,
            )
            fig.patch.set_facecolor("white")

            y_pos = np.arange(len(features), dtype=float)
            plot_values = [
                feature_to_values[feature]
                if feature_to_values[feature].size > 0
                else np.array([0.0], dtype=float)
                for feature in features
            ]
            ax.boxplot(
                plot_values,
                orientation="horizontal",
                positions=y_pos,
                widths=0.58,
                patch_artist=True,
                showmeans=True,
                boxprops={
                    "facecolor": figure_colors().distribution_fill,
                    "edgecolor": figure_colors().base,
                    "linewidth": 0.8,
                },
                whiskerprops={"color": figure_colors().base, "linewidth": 0.8},
                capprops={"color": figure_colors().base, "linewidth": 0.8},
                medianprops={"color": figure_colors().summary_marker, "linewidth": 0.9},
                meanprops={
                    "marker": "D",
                    "markerfacecolor": figure_colors().summary_marker,
                    "markeredgecolor": figure_colors().summary_marker,
                    "markersize": 3.0,
                    "zorder": 5,
                },
                flierprops={"marker": ""},
            )
            for y, feature in zip(y_pos, features, strict=True):
                feature_values = feature_to_values[feature]
                if feature_values.size == 0:
                    continue
                offsets = _deterministic_offsets(feature_values.size, 0.16)
                ax.scatter(
                    feature_values,
                    y + offsets,
                    s=12,
                    facecolors="white",
                    edgecolors=figure_colors().base,
                    linewidths=0.5,
                    alpha=0.78,
                    zorder=4,
                )
            ax.set_yticks(y_pos)
            ax.set_yticklabels(feature_labels, fontsize=_MONO_FONTSIZE, fontfamily="monospace")
            ax.set_ylabel(
                feature_axis_title,
                fontsize=_FEATURE_IMPORTANCE_AXIS_LABEL_FONTSIZE,
            )
            ax.invert_yaxis()
            ax.set_xlim(0.0, max_value * 1.15)
            ax.set_xlabel(x_label, fontsize=_FEATURE_IMPORTANCE_AXIS_LABEL_FONTSIZE)
            ax.grid(axis="x", color=figure_colors().grid, linewidth=0.5)
            ax.set_axisbelow(True)
            fig.subplots_adjust(
                left=left_margin,
                right=right_margin,
                top=0.985,
                bottom=_compact_bottom_margin(height_px),
            )
            _save_figure(fig, out_path)
            return

    max_value = max(values) if values else 1.0
    if np.isclose(max_value, 0.0):
        max_value = 1.0

    height_px = max(220, 60 + len(features) * row_height_px)
    width_px, left_margin, right_margin = _feature_axis_layout(
        feature_labels,
        base_width_px=base_width_px,
        base_left=base_left,
        base_right=0.98,
        fontsize_px=_MONO_FONTSIZE,
    )
    fig, ax = plt.subplots(
        figsize=_figure_size_inches(width_px, height_px),
        dpi=_FIG_DPI,
    )
    fig.patch.set_facecolor("white")

    y_pos = np.arange(len(features), dtype=float)
    bars = ax.barh(y_pos, values, color=figure_colors().base, height=0.65)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(feature_labels, fontsize=_MONO_FONTSIZE, fontfamily="monospace")
    ax.set_ylabel(feature_axis_title, fontsize=_FEATURE_IMPORTANCE_AXIS_LABEL_FONTSIZE)
    ax.invert_yaxis()

    right_limit = max_value * 1.15
    ax.set_xlim(0.0, right_limit)
    ax.set_xlabel(x_label, fontsize=_FEATURE_IMPORTANCE_AXIS_LABEL_FONTSIZE)
    ax.grid(axis="x", color=figure_colors().grid, linewidth=0.5)
    ax.set_axisbelow(True)

    value_offset = right_limit * 0.01
    for bar, value in zip(bars, values, strict=True):
        y = bar.get_y() + bar.get_height() / 2
        ax.text(
            value + value_offset,
            y,
            f"{value:.8f}",
            va="center",
            ha="left",
            fontsize=_MONO_FONTSIZE,
            fontfamily="monospace",
        )

    fig.subplots_adjust(
        left=left_margin,
        right=right_margin,
        top=0.985,
        bottom=_compact_bottom_margin(height_px),
    )
    _save_figure(fig, out_path)


def _feature_importance_and_coefficients(
    importance: pl.DataFrame, coefficients: pl.DataFrame,
    importance_by_fold: pl.DataFrame, coefficients_by_fold: pl.DataFrame,
    out_path: Path, *, top_features: int,
    orthogroup_annotations: pl.DataFrame | None = None,
) -> None:
    """Compare fold distributions for the same importance-ranked features."""
    signed = coefficients.filter(pl.col("method") == "coef_signed")
    if signed.is_empty():
        return
    signed_features = set(signed["feature"].to_list())
    features = [feature for feature in _top_feature_importance_features(
        importance, top_features=top_features,
    ) if feature in signed_features]
    if not features:
        return
    labels = _feature_axis_labels(features, orthogroup_annotations)
    height = max(2.5, 1.0 + sum(0.24 + 0.12 * label.count("\n") for label in labels))
    fig, axes = plt.subplots(1, 2, figsize=(7.2, height), sharey=True)
    multiple_models = importance_by_fold["fold_id"].drop_nulls().n_unique() > 1
    for ax, means, folds, column, xlabel in (
        (axes[0], importance, importance_by_fold, "importance_mean", "Feature importance"),
        (axes[1], signed, coefficients_by_fold.filter(pl.col("method") == "coef_signed"),
         "coef_mean", "Signed coefficient"),
    ):
        mean_lookup = dict(means.select("feature", column).iter_rows())
        for y, feature in enumerate(features):
            values = folds.filter(pl.col("feature") == feature)[column].drop_nulls().to_numpy()
            values = values[np.isfinite(values)]
            if values.size:
                if multiple_models:
                    _fold_distribution_boxplot(ax, values, y)
                else:
                    ax.barh(y, values[0], color=figure_colors().base, height=0.65)
            mean = mean_lookup.get(feature)
            if multiple_models and mean is not None and np.isfinite(mean):
                ax.scatter(mean, y, marker="D", s=23, color=figure_colors().foreground,
                           edgecolor="white", linewidth=0.35, zorder=4)
        ax.set_xlabel(xlabel)
        ax.grid(axis="x", color=figure_colors().grid, linewidth=0.55)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(len(features) - 0.5, -0.5)
    axes[0].set_xlim(left=0)
    axes[0].set_yticks(range(len(features)), labels)
    axes[1].tick_params(axis="y", labelleft=False)
    axes[1].spines["left"].set_visible(False)
    axes[1].axvline(0, color=figure_colors().threshold, linewidth=0.65)
    limit = max(abs(x) for x in axes[1].get_xlim())
    axes[1].set_xlim(-limit, limit)
    if multiple_models:
        fig.legend(handles=[
            Line2D([], [], marker="o", linestyle="none", color=figure_colors().fold_point,
                   markersize=3, label="Outer-fold model"),
            Line2D([], [], marker="D",
            color=figure_colors().foreground, linestyle="none", markersize=4,
                   label="Mean across folds"),
        ], loc="upper right", bbox_to_anchor=(0.985, 0.995), frameon=False, ncols=2)
    _save_figure(fig, out_path)


def _feature_importance_by_fold_heatmap(
    feature_importance: pl.DataFrame,
    feature_importance_by_fold: pl.DataFrame,
    out_path: Path,
    top_features: int = DEFAULT_TOP_FEATURES,
    orthogroup_annotations: pl.DataFrame | None = None,
    fold_groups: dict[str, str] | None = None,
) -> None:
    required = {"feature", "importance_mean"}
    if not required.issubset(feature_importance.columns):
        raise FigureError(
            "feature_importance.tsv schema is invalid for feature_importance_by_fold_heatmap.svg"
        )
    fold_required = {"fold_id", "feature", "importance_mean"}
    if not fold_required.issubset(feature_importance_by_fold.columns):
        raise FigureError(
            "feature_importance_by_fold.tsv schema is invalid for "
            "feature_importance_by_fold_heatmap.svg"
        )
    if top_features < 1:
        raise FigureError("figures.top_features must be >= 1")

    top = feature_importance.sort(
        by=["importance_mean", "feature"],
        descending=[True, False],
    ).head(top_features)
    if top.height == 0:
        raise FigureError(
            "feature_importance.tsv is empty; cannot draw feature_importance_by_fold_heatmap.svg"
        )

    features = [str(v) for v in top.select("feature").to_series().to_list()]
    feature_labels = _feature_axis_labels(features, orthogroup_annotations)
    feature_axis_title = _feature_label_axis_title(feature_labels)
    data = (
        feature_importance_by_fold.select(
            pl.col("fold_id").cast(pl.String, strict=False).alias("__fold_id"),
            pl.col("feature").cast(pl.String, strict=False).alias("__feature"),
            pl.col("importance_mean").cast(pl.Float64, strict=False).alias("__value"),
        )
        .filter(
            pl.col("__feature").is_in(features)
            & pl.col("__fold_id").is_not_null()
            & (pl.col("__fold_id") != "")
            & pl.col("__feature").is_not_null()
            & (pl.col("__feature") != "")
            & pl.col("__value").is_not_null()
            & pl.col("__value").is_finite()
        )
        .group_by(["__feature", "__fold_id"])
        .agg(pl.col("__value").mean().alias("__value"))
    )
    if data.height == 0:
        _write_message_figure(
            title="Feature Importance by Fold Heatmap",
            message="No fold-level feature importance rows match the selected top features.",
            out_path=out_path,
            width_px=_FEATURE_IMPORTANCE_TOP_WIDTH_PX,
            height_px=360,
        )
        return

    fold_ids = [str(v) for v in data.select("__fold_id").unique().to_series().to_list()]
    fold_ids = sorted(
        fold_ids,
        key=lambda value: (0, int(value)) if value.isdigit() else (1, value),
    )
    if not fold_ids:
        _write_message_figure(
            title="Feature Importance by Fold Heatmap",
            message="No CV folds are available in feature_importance_by_fold.tsv.",
            out_path=out_path,
            width_px=_FEATURE_IMPORTANCE_TOP_WIDTH_PX,
            height_px=360,
        )
        return

    feature_index = {feature: idx for idx, feature in enumerate(features)}
    fold_index = {fold_id: idx for idx, fold_id in enumerate(fold_ids)}
    importance_matrix = np.full((len(features), len(fold_ids)), np.nan, dtype=float)
    for row in data.iter_rows(named=True):
        feature_name = str(row["__feature"])
        fold_id = str(row["__fold_id"])
        importance_matrix[feature_index[feature_name], fold_index[fold_id]] = float(row["__value"])

    finite_values = importance_matrix[np.isfinite(importance_matrix)]
    max_value = float(np.max(finite_values)) if finite_values.size > 0 else 1.0
    if np.isclose(max_value, 0.0):
        max_value = 1.0

    row_height_px = _feature_label_row_height_px(feature_labels)
    height_px = max(260, 95 + len(features) * row_height_px)
    base_width_px = _fold_axis_width_px(len(fold_ids), base_px=260, per_fold_px=44)
    base_left = _label_left_margin(
        features,
        width_px=base_width_px,
        fontsize_px=_MONO_FONTSIZE,
    )
    width_px, left_margin, right_margin = _feature_axis_layout(
        feature_labels,
        base_width_px=base_width_px,
        base_left=base_left,
        base_right=0.94,
        fontsize_px=_MONO_FONTSIZE,
    )
    fig, ax = plt.subplots(figsize=_figure_size_inches(width_px, height_px), dpi=_FIG_DPI)
    fig.patch.set_facecolor("white")

    cmap = sequential_heatmap_colormap("phenoradar_feature_importance_blues").copy()
    cmap.set_bad("#ffffff")
    image = ax.imshow(
        np.ma.masked_invalid(importance_matrix),
        aspect="auto",
        cmap=cmap,
        interpolation="nearest",
        vmin=0.0,
        vmax=max_value,
    )
    ax.set_xticks(np.arange(len(fold_ids), dtype=float))
    ax.set_xticklabels(_fold_labels(fold_ids, fold_groups), fontsize=_TICK_FONTSIZE)
    ax.set_yticks(np.arange(len(features), dtype=float))
    ax.set_yticklabels(feature_labels, fontsize=_MONO_FONTSIZE, fontfamily="monospace")
    ax.set_xlabel(split_group_label(held_out=True) if fold_groups else "CV fold",
                  fontsize=_FEATURE_IMPORTANCE_AXIS_LABEL_FONTSIZE)
    ax.set_ylabel(feature_axis_title, fontsize=_FEATURE_IMPORTANCE_AXIS_LABEL_FONTSIZE)
    ax.set_xticks(np.arange(-0.5, len(fold_ids), 1.0), minor=True)
    ax.set_yticks(np.arange(-0.5, len(features), 1.0), minor=True)
    ax.grid(which="minor", color="#ffffff", linewidth=0.5)
    ax.tick_params(which="minor", bottom=False, left=False)

    if len(features) <= 12 and len(fold_ids) <= 8:
        for row_index in range(len(features)):
            for col_index in range(len(fold_ids)):
                value = importance_matrix[row_index, col_index]
                if not np.isfinite(value):
                    continue
                color = "#ffffff" if value > max_value * 0.55 else figure_colors().foreground
                ax.text(
                    col_index,
                    row_index,
                    f"{value:.3g}",
                    ha="center",
                    va="center",
                    fontsize=_MONO_FONTSIZE,
                    color=color,
                    fontfamily="monospace",
                )

    colorbar = fig.colorbar(image, ax=ax, use_gridspec=False, fraction=0.025, pad=0.02)
    colorbar.set_label(
        "Mean feature importance per fold",
        rotation=90,
        fontsize=_FEATURE_IMPORTANCE_AXIS_LABEL_FONTSIZE,
    )
    colorbar.ax.tick_params(labelsize=_TICK_FONTSIZE)
    fig.subplots_adjust(
        left=left_margin,
        right=right_margin,
        top=0.98,
        bottom=_compact_bottom_margin(height_px),
    )
    _save_figure(fig, out_path)


def _coefficients_signed_top(
    coefficients: pl.DataFrame,
    out_path: Path,
    coefficients_by_fold: pl.DataFrame | None = None,
    top_features: int = DEFAULT_TOP_FEATURES,
    orthogroup_annotations: pl.DataFrame | None = None,
    x_label: str = "Signed coefficient",
    feature_importance: pl.DataFrame | None = None,
) -> None:
    required = {"feature", "coef_mean", "method"}
    if not required.issubset(coefficients.columns):
        raise FigureError(
            "coefficients.tsv schema is invalid for feature_coefficients_signed_top.svg"
        )
    if top_features < 1:
        raise FigureError("figures.top_features must be >= 1")

    linear = coefficients.filter(pl.col("method") == "coef_signed").drop_nulls("coef_mean")
    if linear.height == 0:
        return

    if feature_importance is None:
        features = _top_coefficient_features(coefficients, top_features=top_features)
    else:
        features = _top_feature_importance_features(feature_importance, top_features=top_features)
    if not features:
        return
    rank = pl.DataFrame({"feature": features, "__rank": list(range(len(features)))})
    top = rank.join(linear, on="feature", how="inner").sort("__rank")
    if top.height == 0:
        return
    features = [str(v) for v in top["feature"].to_list()]
    feature_labels = _feature_axis_labels(features, orthogroup_annotations)
    feature_axis_title = _feature_label_axis_title(feature_labels)
    row_height_px = _feature_label_row_height_px(feature_labels)
    base_width_px = _COEFFICIENTS_TOP_WIDTH_PX
    base_left = _label_left_margin(
        features,
        width_px=base_width_px,
        fontsize_px=_MONO_FONTSIZE,
    )
    values = [float(v) for v in top.select("coef_mean").to_series().to_list()]
    if coefficients_by_fold is not None:
        fold_required = {"fold_id", "feature", "coef_mean", "method"}
        if not fold_required.issubset(coefficients_by_fold.columns):
            raise FigureError(
                "coefficients_by_fold.tsv schema is invalid for feature_coefficients_signed_top.svg"
            )
        fold_data = (
            coefficients_by_fold.filter(pl.col("method") == "coef_signed")
            .select(
                pl.col("fold_id").cast(pl.String, strict=False).alias("__fold_id"),
                pl.col("feature").cast(pl.String, strict=False).alias("__feature"),
                pl.col("coef_mean").cast(pl.Float64, strict=False).alias("__value"),
            )
            .filter(
                pl.col("__feature").is_in(features)
                & pl.col("__value").is_not_null()
                & pl.col("__value").is_finite()
            )
        )
        single_model = coefficients_by_fold["fold_id"].drop_nulls().n_unique() == 1
        if fold_data.height > 0 and not single_model:
            feature_to_values = {
                feature: np.array(
                    fold_data.filter(pl.col("__feature") == feature)
                    .sort("__fold_id")
                    .select("__value")
                    .to_series()
                    .to_list(),
                    dtype=float,
                )
                for feature in features
            }
            max_abs = max(
                [max(abs(value) for value in values) if values else 0.0]
                + [
                    float(np.max(np.abs(feature_values)))
                    for feature_values in feature_to_values.values()
                    if feature_values.size > 0
                ]
            )
            if np.isclose(max_abs, 0.0):
                max_abs = 1.0

            height_px = max(240, 70 + len(features) * row_height_px)
            width_px, left_margin, right_margin = _feature_axis_layout(
                feature_labels,
                base_width_px=base_width_px,
                base_left=base_left,
                base_right=0.985,
                fontsize_px=_MONO_FONTSIZE,
            )
            fig, ax = plt.subplots(
                figsize=_figure_size_inches(width_px, height_px),
                dpi=_FIG_DPI,
            )
            fig.patch.set_facecolor("white")

            y_pos = np.arange(len(features), dtype=float)
            plot_values = [
                feature_to_values[feature]
                if feature_to_values[feature].size > 0
                else np.array([0.0], dtype=float)
                for feature in features
            ]
            ax.boxplot(
                plot_values,
                orientation="horizontal",
                positions=y_pos,
                widths=0.58,
                patch_artist=True,
                showmeans=True,
                boxprops={
                    "facecolor": figure_colors().distribution_fill,
                    "edgecolor": figure_colors().base,
                    "linewidth": 0.8,
                },
                whiskerprops={"color": figure_colors().base, "linewidth": 0.8},
                capprops={"color": figure_colors().base, "linewidth": 0.8},
                medianprops={"color": figure_colors().summary_marker, "linewidth": 0.9},
                meanprops={
                    "marker": "D",
                    "markerfacecolor": figure_colors().summary_marker,
                    "markeredgecolor": figure_colors().summary_marker,
                    "markersize": 3.0,
                    "zorder": 5,
                },
                flierprops={"marker": ""},
            )
            for y, feature in zip(y_pos, features, strict=True):
                feature_values = feature_to_values[feature]
                if feature_values.size == 0:
                    continue
                offsets = _deterministic_offsets(feature_values.size, 0.16)
                ax.scatter(
                    feature_values,
                    y + offsets,
                    s=12,
                    facecolors="white",
                    edgecolors=figure_colors().base,
                    linewidths=0.5,
                    alpha=0.78,
                    zorder=4,
                )
            ax.set_yticks(y_pos)
            ax.set_yticklabels(feature_labels, fontsize=_MONO_FONTSIZE, fontfamily="monospace")
            ax.set_ylabel(feature_axis_title, fontsize=_COEFFICIENTS_AXIS_LABEL_FONTSIZE)
            ax.invert_yaxis()
            limit = max_abs * 1.15
            ax.set_xlim(-limit, limit)
            ax.set_xlabel(x_label, fontsize=_COEFFICIENTS_AXIS_LABEL_FONTSIZE)
            ax.grid(axis="x", color=figure_colors().grid, linewidth=0.5)
            ax.set_axisbelow(True)
            ax.axvline(0.0, color=figure_colors().base, linewidth=0.8)
            fig.subplots_adjust(
                left=left_margin,
                right=right_margin,
                top=0.985,
                bottom=_compact_bottom_margin(height_px),
            )
            _save_figure(fig, out_path)
            return

    max_abs = max(abs(v) for v in values) if values else 1.0
    if np.isclose(max_abs, 0.0):
        max_abs = 1.0

    height_px = max(220, 60 + len(features) * row_height_px)
    width_px, left_margin, right_margin = _feature_axis_layout(
        feature_labels,
        base_width_px=base_width_px,
        base_left=base_left,
        base_right=0.98,
        fontsize_px=_MONO_FONTSIZE,
    )
    fig, ax = plt.subplots(
        figsize=_figure_size_inches(width_px, height_px),
        dpi=_FIG_DPI,
    )
    fig.patch.set_facecolor("white")

    y_pos = np.arange(len(features), dtype=float)
    bars = ax.barh(y_pos, values, color=figure_colors().base, height=0.65)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(feature_labels, fontsize=_MONO_FONTSIZE, fontfamily="monospace")
    ax.set_ylabel(feature_axis_title, fontsize=_COEFFICIENTS_AXIS_LABEL_FONTSIZE)
    ax.invert_yaxis()

    limit = max_abs * 1.15
    ax.set_xlim(-limit, limit)
    ax.set_xlabel(x_label, fontsize=_COEFFICIENTS_AXIS_LABEL_FONTSIZE)
    ax.grid(axis="x", color=figure_colors().grid, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.axvline(0.0, color=figure_colors().base, linewidth=0.8)
    value_offset = limit * 0.03
    for bar, value in zip(bars, values, strict=True):
        y = bar.get_y() + bar.get_height() / 2
        if value >= 0:
            text_x = value + value_offset
            align = "left"
        else:
            text_x = value - value_offset
            align = "right"
        ax.text(
            text_x,
            y,
            f"{value:.8f}",
            va="center",
            ha=align,
            fontsize=_MONO_FONTSIZE,
            fontfamily="monospace",
        )

    fig.subplots_adjust(
        left=left_margin,
        right=right_margin,
        top=0.985,
        bottom=_compact_bottom_margin(height_px),
    )
    _save_figure(fig, out_path)


def _wrap_title(title: str, font: FontProperties, width: float) -> str:
    """Wrap to a measured width in points, retaining the full annotation."""
    measure = TextToPath().get_text_width_height_descent
    lines: list[str] = []
    line = ""
    for word in title.split():
        candidate = f"{line} {word}" if line else word
        if line and measure(candidate, font, ismath=False)[0] > width:
            lines.append(line)
            line = word
        else:
            line = candidate
        # A long single word must still fit a narrow panel.
        while len(line) > 1 and measure(line, font, ismath=False)[0] > width:
            end = max(
                (i for i in range(1, len(line))
                 if measure(line[:i], font, ismath=False)[0] <= width),
                default=1,
            )
            # Prefer an existing separator to splitting a biological term.
            separator = max(line.rfind("-", 0, end), line.rfind("/", 0, end)) + 1
            if separator > 0:
                end = separator
            lines.append(line[:end])
            line = line[end:]
    return "\n".join([*lines, line])


def _feature_detail_labels(
    features: list[str],
    annotations: pl.DataFrame | None,
    *,
    width_pt: float | None = None,
) -> list[str]:
    """Keep feature coordinates separate from wrapped biological descriptions."""
    lookup = _orthogroup_annotation_lookup(annotations)
    labels = []
    for feature in features:
        og, display = _feature_address(feature)
        annotation = lookup.get(feature, lookup.get(og))
        description = " ".join(annotation.split()) if annotation else ""
        if width_pt is None:
            wrapped = textwrap.fill(description, width=48)
        else:
            font = FontProperties(size=_LABEL_FONTSIZE)
            if (display.startswith(f"{og}:")
                    and TextToPath().get_text_width_height_descent(display, font, ismath=False)[0]
                    > width_pt):
                display = f"{og}:\n{display[len(og) + 1:]}"
            else:
                display = _wrap_title(display, font, width_pt)
            wrapped = _wrap_title(description, font, width_pt)
        labels.append(display + ("\n" + wrapped if wrapped else ""))
    return labels


def _feature_values_by_confusion_figure(
    values: pl.DataFrame,
    predictions: pl.DataFrame,
    features: list[str],
    *,
    value_label: str,
    value_limits: tuple[float, float] | None,
    orthogroup_annotations: pl.DataFrame | None,
    label_col: str,
) -> Figure:
    """Render the same distributions for expression and residue-frequency inputs."""
    required = {"species", label_col, "prob"}
    if not required.issubset(predictions.columns):
        raise FigureError("Feature distributions require species, labels and probabilities")
    if not {"species", "feature", "value"}.issubset(values.columns):
        raise FigureError("Feature distributions require species, feature and value columns")
    predictions = predictions.select(
        pl.col("species").cast(pl.String).str.strip_chars(),
        pl.col(label_col).cast(pl.Int64, strict=False).alias("label"),
        pl.col("prob").cast(pl.Float64, strict=False),
    ).filter(
        pl.col("species").is_not_null()
        & (pl.col("species") != "")
        & pl.col("label").is_not_null()
        & pl.col("prob").is_finite()
        & pl.col("prob").is_between(0, 1)
    )
    if predictions["species"].n_unique() != predictions.height:
        raise FigureError("Feature distributions must contain one row per species")
    _binary_trait_color_map(
        predictions["label"].to_list(),
        source_table_name="predictions",
        figure_name="feature distributions",
    )
    if predictions.is_empty():
        fig, axis = plt.subplots(figsize=(7.2, 2.2))
        axis.axis("off")
        axis.text(
            0.02, 0.5, "No species with usable labels and probabilities.\nNo data to evaluate."
        )
        return fig
    values = values.select(
        pl.col("species").cast(pl.String).str.strip_chars(),
        pl.col("feature").cast(pl.String),
        pl.col("value").cast(pl.Float64, strict=False),
    ).filter(pl.col("feature").is_in(features))
    if values.select("species", "feature").is_duplicated().any():
        raise FigureError("Feature distributions require one value per species and feature")
    targets = {"TP": (1, True), "FN": (1, False), "TN": (0, False), "FP": (0, True)}
    groups = [(group, *targets[group]) for group in CONFUSION_GROUP_ORDER]
    data = values.join(predictions, on="species")
    totals = [
        predictions.filter(
            (pl.col("label") == label)
            & ((pl.col("prob") >= FIXED_PROBABILITY_THRESHOLD_VALUE) == pred)
        ).height
        for _, label, pred in groups
    ]
    ncols = min(5, len(features))
    nrows = (len(features) + ncols - 1) // ncols
    width = _NATURE_DOUBLE_COLUMN_WIDTH_PX / _FIG_DPI
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(width, max(2.4, 1.65 * nrows + 0.45)), squeeze=False,
        layout=ConstrainedLayoutEngine(w_pad=2.5 / 72, h_pad=3 / 72, wspace=0.025, hspace=0.025),
    )
    has_missing_values = False
    for axis, feature in zip(axes.flat, features, strict=False):
        rows = data.filter((pl.col("feature") == feature) & pl.col("value").is_finite())
        observed = [
            rows.filter(
                (pl.col("label") == label)
                & ((pl.col("prob") >= FIXED_PROBABILITY_THRESHOLD_VALUE) == pred)
            )
            .sort(["value", "species"])["value"]
            .to_numpy()
            for _, label, pred in groups
        ]
        has_missing_values |= any(len(frequencies) < total
                                  for frequencies, total in zip(observed, totals, strict=True))
        for position, ((group, _, _), frequencies) in enumerate(
            zip(groups, observed, strict=True), 1
        ):
            color = confusion_group_colors()[group]
            if len(frequencies) >= 3:
                axis.boxplot(
                    [frequencies],
                    positions=[position],
                    widths=0.55,
                    patch_artist=True,
                    showfliers=False,
                    boxprops={"facecolor": color, "alpha": 0.18, "edgecolor": color},
                    medianprops={"color": figure_colors().foreground, "linewidth": 0.8},
                    whiskerprops={"color": color, "linewidth": 0.6},
                    capprops={"color": color, "linewidth": 0.6},
                )
            if len(frequencies):
                kwargs = (
                    {"marker": "x"}
                    if group in {"FP", "FN"}
                    else {
                        "marker": "o",
                        "edgecolors": "none",
                    }
                )
                axis.scatter(
                    position + _deterministic_offsets(len(frequencies), 0.18),
                    frequencies,
                    s=9,
                    color=color,
                    alpha=0.55,
                    linewidths=0.35,
                    zorder=3,
                    **kwargs,
                )
        axis.set_xticks(
            range(1, 5),
            [
                f"{group}\n{len(frequencies)}" if len(frequencies) < total else group
                for (group, _, _), frequencies, total in zip(groups, observed, totals, strict=True)
            ],
        )
        axis.set_xlim(0.55, 4.45)
        if value_limits is not None:
            axis.set_ylim(*value_limits)
            axis.set_yticks([0, 0.5, 1])
        else:
            axis.set_ylim(bottom=0)
    for axis in list(axes.flat)[len(features) :]:
        axis.set_visible(False)
    fig.supylabel(value_label, fontsize=_LABEL_FONTSIZE)
    xlabel = "Classification outcome"
    if has_missing_values:
        xlabel += " (available counts shown when values are missing)"
    fig.supxlabel(xlabel, fontsize=_LABEL_FONTSIZE)

    # Measure the compact layout before adding titles. The title can use the
    # y-tick gutter as well as the data panel without encroaching on its neighbour.
    canvas = cast(Any, FigureCanvasAgg(fig))
    canvas.draw()
    renderer = canvas.get_renderer()
    title_lines_by_row = [0] * nrows
    for col in range(ncols):
        column_axes = [axis for axis in axes[:, col] if axis.get_visible()]
        left = min(axis.get_tightbbox(renderer).x0 for axis in column_axes)
        right = min(axis.bbox.x1 for axis in column_axes)
        label_width = (right - left) * 72 / fig.dpi - 3
        column_titles = _feature_detail_labels(
            features[col::ncols], orthogroup_annotations, width_pt=label_width,
        )
        for row, (axis, title) in enumerate(zip(column_axes, column_titles, strict=True)):
            axis.set_title(title, fontsize=_LABEL_FONTSIZE, loc="left", parse_math=False,
                           x=(left - axis.bbox.x0) / axis.bbox.width, pad=3, linespacing=1.05)
            title_lines_by_row[row] = max(title_lines_by_row[row], title.count("\n") + 1)
    height = max(2.4, 0.45 + sum(1.02 + 0.11 * lines for lines in title_lines_by_row))
    fig.set_figheight(height)
    return fig


def _write_feature_values_by_confusion(
    *,
    values: pl.DataFrame,
    predictions: pl.DataFrame,
    features: list[str],
    out_path: Path,
    value_label: str,
    value_limits: tuple[float, float] | None = None,
    orthogroup_annotations: pl.DataFrame | None = None,
    label_col: str = "label",
) -> None:
    """Use the same population and layout for every requested format."""
    if not features:
        raise FigureError("Feature distributions require at least one feature")
    for suffix, frames in prediction_figure_populations({"predictions": predictions}):
        path = population_figure_path(out_path, suffix)
        frame = frames["predictions"]

        if suffix and frame.is_empty():
            fig, axis = plt.subplots(figsize=(7.2, 2.2))
            axis.axis("off")
            axis.text(0.02, 0.5, "No accepted species. No data to evaluate.")
        else:
            fig = _feature_values_by_confusion_figure(
                values,
                frame,
                features,
                value_label=value_label,
                value_limits=value_limits,
                orthogroup_annotations=orthogroup_annotations,
                label_col=label_col,
            )

        _save_figure(fig, path)


def _top_feature_expression_by_confusion(
    *,
    oof_predictions: pl.DataFrame,
    top_feature_expression: pl.DataFrame,
    feature_importance: pl.DataFrame,
    coefficients: pl.DataFrame,
    out_path: Path,
    top_features: int = DEFAULT_TOP_FEATURES,
    orthogroup_annotations: pl.DataFrame | None = None,
    label_col: str = "label",
    source_table_name: str = "prediction_cv.tsv",
    figure_name: str = "feature_expression_by_confusion.svg",
) -> None:
    prediction_required = {"species", label_col, "prob"}
    expression_required = {"species", "feature", "tpm"}
    importance_required = {"feature", "importance_mean"}
    coefficient_required = {"feature", "coef_mean", "method"}
    if not prediction_required.issubset(oof_predictions.columns):
        raise FigureError(f"{source_table_name} schema is invalid for {figure_name}")
    if not expression_required.issubset(top_feature_expression.columns):
        raise FigureError(f"top-feature expression schema is invalid for {figure_name}")
    if not importance_required.issubset(feature_importance.columns):
        raise FigureError(f"feature_importance.tsv schema is invalid for {figure_name}")
    if not coefficient_required.issubset(coefficients.columns):
        raise FigureError(f"coefficients.tsv schema is invalid for {figure_name}")
    if top_features < 1:
        raise FigureError("figures.top_features must be >= 1")

    top = (
        feature_importance.select(
            pl.col("feature").cast(pl.String, strict=False).str.strip_chars().alias("__feature"),
            pl.col("importance_mean").cast(pl.Float64, strict=False).alias("__importance"),
        )
        .filter(
            pl.col("__feature").is_not_null()
            & (pl.col("__feature") != "")
            & pl.col("__importance").is_not_null()
            & pl.col("__importance").is_finite()
        )
        .sort(["__importance", "__feature"], descending=[True, False])
        .head(top_features)
    )
    features = [str(value) for value in top.get_column("__feature").to_list()]
    if not features:
        raise FigureError(f"feature_importance.tsv is empty; cannot draw {figure_name}")
    if "is_missing" in top_feature_expression.columns:
        top_feature_expression = top_feature_expression.filter(~pl.col("is_missing"))
    expression = top_feature_expression.select(
        pl.col("species").cast(pl.String, strict=False).str.strip_chars().alias("__species"),
        pl.col("feature").cast(pl.String, strict=False).str.strip_chars().alias("__feature"),
        pl.col("tpm").cast(pl.Float64, strict=False).alias("__tpm"),
    ).filter(
        pl.col("__species").is_not_null()
        & (pl.col("__species") != "")
        & pl.col("__feature").is_in(features)
        & pl.col("__tpm").is_not_null()
        & pl.col("__tpm").is_finite()
    )
    if expression.filter(pl.col("__tpm") < 0.0).height > 0:
        raise FigureError(f"top-feature expression contains negative TPM values for {figure_name}")
    values = expression.select(
        pl.col("__species").alias("species"),
        pl.col("__feature").alias("feature"),
        (pl.col("__tpm") + 1.0).log(base=2.0).alias("value"),
    )
    _write_feature_values_by_confusion(
        values=values,
        predictions=oof_predictions,
        features=features,
        out_path=out_path,
        value_label=_LOG2_TPM_LABEL,
        orthogroup_annotations=orthogroup_annotations,
        label_col=label_col,
    )


@_prediction_population_figures("pred_predict")
def _predict_probability_distribution(
    pred_predict: pl.DataFrame,
    out_path: Path,
    *,
    figure_name: str = "probability_distribution.svg",
) -> None:
    if "prob" not in pred_predict.columns:
        raise FigureError(f"prediction_inference.tsv schema is invalid for {figure_name}")

    probs = np.array(pred_predict.select("prob").to_series().to_list(), dtype=float)
    if probs.size == 0:
        raise FigureError(f"prediction_inference.tsv is empty; cannot draw {figure_name}")

    fig, ax = plt.subplots(
        figsize=_figure_size_inches(_NATURE_ONE_AND_HALF_COLUMN_WIDTH_PX, 320),
        dpi=_FIG_DPI,
    )
    fig.patch.set_facecolor("white")

    bins = np.linspace(0.0, 1.0, 11).tolist()
    counts_raw, _bins, bars_raw = ax.hist(
        probs[np.isfinite(probs)],
        bins=bins,
        range=(0.0, 1.0),
        color=figure_colors().candidate_contribution,
        edgecolor=figure_colors().candidate_contribution,
        linewidth=0.0,
    )
    counts = cast(np.ndarray, counts_raw)
    bars = list(cast(Any, bars_raw))
    if "decision_status" in pred_predict.columns:
        abstained = pred_predict["decision_status"].to_numpy() == "abstained"
        missing_counts, _ = np.histogram(probs[abstained & np.isfinite(probs)], bins=bins)
        ax.bar(
            np.asarray(bins[:-1]),
            missing_counts,
            width=np.diff(bins),
            align="edge",
            bottom=counts - missing_counts,
            color=figure_colors().unclassified,
            linewidth=0,
            label="Abstained",
        )
        bars[0].set_label("Accepted")
        _legend_above(ax)
    max_count = int(counts.max()) if counts.size > 0 else 1
    if max_count < 1:
        max_count = 1

    ax.bar_label(
        cast(Any, bars_raw), labels=[f"{int(count):,}" for count in counts],
        padding=2, fontsize=_ANNOTATION_FONTSIZE, color=figure_colors().foreground,
    )
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, max_count * 1.12)
    ax.set_xticks(np.arange(0.0, 1.01, 0.1))
    ax.set_xlabel(probability_axis_label(), fontsize=_LABEL_FONTSIZE)
    ax.set_ylabel("Number of species", fontsize=_LABEL_FONTSIZE)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))

    fig.subplots_adjust(left=0.10, right=0.98, top=0.96, bottom=0.16)
    _save_figure(fig, out_path)


@_prediction_population_figures("pred_predict")
def _predict_uncertainty(pred_predict: pl.DataFrame, out_path: Path, *, required: bool) -> None:
    if "uncertainty_std" not in pred_predict.columns:
        if required:
            raise FigureError(
                "prediction_inference.tsv is missing required column uncertainty_std "
                "for prediction_uncertainty.svg"
            )
        return

    data = (
        pred_predict.select("species", "uncertainty_std")
        .sort(
            by=["uncertainty_std", "species"],
            descending=[True, False],
        )
        .head(30)
    )
    if data.height == 0:
        if required:
            raise FigureError(
                "prediction_inference.tsv is empty; cannot draw prediction_uncertainty.svg"
            )
        return

    species = [str(v) for v in data.select("species").to_series().to_list()]
    values = [float(v) for v in data.select("uncertainty_std").to_series().to_list()]
    max_val = max(values) if values else 1.0
    if np.isclose(max_val, 0.0):
        max_val = 1.0

    height_px = max(220, 70 + len(species) * 18)
    fig, ax = plt.subplots(
        figsize=_figure_size_inches(_NATURE_DOUBLE_COLUMN_WIDTH_PX, height_px),
        dpi=_FIG_DPI,
    )
    fig.patch.set_facecolor("white")

    y_pos = np.arange(len(species), dtype=float)
    bars = ax.barh(y_pos, values, color=figure_colors().base, height=0.65)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(species, fontsize=_MONO_FONTSIZE, fontfamily="monospace")
    ax.invert_yaxis()

    right_limit = max_val * 1.15
    ax.set_xlim(0.0, right_limit)
    ax.set_xlabel("uncertainty_std", fontsize=_LABEL_FONTSIZE)
    ax.grid(axis="x", color=figure_colors().grid, linewidth=0.5)
    ax.set_axisbelow(True)

    value_offset = right_limit * 0.01
    for bar, value in zip(bars, values, strict=True):
        y = bar.get_y() + bar.get_height() / 2
        ax.text(
            value + value_offset,
            y,
            f"{value:.8f}",
            va="center",
            ha="left",
            fontsize=_MONO_FONTSIZE,
            fontfamily="monospace",
        )

    fig.subplots_adjust(
        left=_label_left_margin(
            species,
            width_px=_NATURE_DOUBLE_COLUMN_WIDTH_PX,
            fontsize_px=_MONO_FONTSIZE,
        ),
        right=0.98,
        top=0.98,
        bottom=0.12,
    )
    _save_figure(fig, out_path)


def _deterministic_offsets(count: int, spread: float) -> np.ndarray:
    if count <= 1:
        return np.array([0.0], dtype=float)
    return np.linspace(-spread, spread, num=count, dtype=float)


def _fold_distribution_boxplot(ax: Any, values: np.ndarray, y: int) -> None:
    """Show Tukey boxplots with all individual fold values overlaid."""
    ax.boxplot(
        values,
        orientation="horizontal",
        positions=[y],
        widths=0.55,
        whis=1.5,
        manage_ticks=False,
        patch_artist=True,
        showfliers=False,
        boxprops={
            "facecolor": figure_colors().distribution_fill,
            "edgecolor": figure_colors().base, "linewidth": 0.8,
        },
        whiskerprops={"color": figure_colors().base, "linewidth": 0.8},
        capprops={"color": figure_colors().base, "linewidth": 0.8},
        medianprops={"color": figure_colors().foreground, "linewidth": 1.0},
    )
    ax.scatter(values, y + _deterministic_offsets(values.size, 0.17), s=8,
               color=figure_colors().fold_point, alpha=0.65, linewidths=0, zorder=3)


def _binary_trait_color_map(
    traits: list[int], *, source_table_name: str, figure_name: str
) -> dict[int, str]:
    non_binary = sorted({int(value) for value in traits if int(value) not in (0, 1)})
    if non_binary:
        values = ", ".join(str(value) for value in non_binary)
        raise FigureError(
            f"{source_table_name} contains non-binary trait values for {figure_name}: {values}"
        )
    return dict(binary_trait_colors())


@_prediction_population_figures("predictions")
def _species_probability_by_trait(
    *,
    predictions: pl.DataFrame,
    trait_state_col: str,
    trait_name: str = "trait",
    out_path: Path,
    title: str,
    subtitle: str,
    source_table_name: str,
    figure_name: str,
) -> None:
    required = {"species", trait_state_col, "prob"}
    if not required.issubset(predictions.columns):
        raise FigureError(f"{source_table_name} schema is invalid for {figure_name}")

    data = (
        predictions.select(
            pl.col("species").cast(pl.String, strict=False).alias("__species"),
            pl.col(trait_state_col).cast(pl.Int64, strict=False).alias("__trait"),
            pl.col("prob").cast(pl.Float64, strict=False).alias("__prob"),
        )
        .filter(
            pl.col("__species").is_not_null()
            & (pl.col("__species") != "")
            & pl.col("__trait").is_not_null()
            & pl.col("__prob").is_not_null()
            & pl.col("__prob").is_finite()
        )
        .sort(["__trait", "__species"])
    )
    if data.height == 0:
        raise FigureError(f"{source_table_name} is empty; cannot draw {figure_name}")

    traits = [int(v) for v in data.select("__trait").unique().sort("__trait").to_series().to_list()]
    if not traits:
        raise FigureError(f"{source_table_name} is empty; cannot draw {figure_name}")

    trait_to_color = _binary_trait_color_map(
        traits,
        source_table_name=source_table_name,
        figure_name=figure_name,
    )

    group_probs: list[list[float]] = []
    group_counts: list[int] = []
    x_labels: list[str] = []
    positions = np.arange(1, len(traits) + 1, dtype=float)
    for trait in traits:
        trait_df = data.filter(pl.col("__trait") == trait).sort(["__prob", "__species"])
        probs = [float(v) for v in trait_df.select("__prob").to_series().to_list()]
        if not probs:
            continue
        group_probs.append(probs)
        group_counts.append(len(probs))
        x_labels.append(trait_label(trait))

    if not group_probs:
        raise FigureError(f"{source_table_name} is empty; cannot draw {figure_name}")

    fig, ax = plt.subplots(
        figsize=_figure_size_inches(_NATURE_ONE_AND_HALF_COLUMN_WIDTH_PX, 390),
        dpi=_FIG_DPI,
    )
    fig.patch.set_facecolor("white")

    box = ax.boxplot(
        group_probs,
        positions=positions,
        widths=0.55,
        patch_artist=True,
        showmeans=True,
        showfliers=False,
        manage_ticks=False,
        meanprops={
            "marker": "D",
            "markerfacecolor": figure_colors().foreground,
            "markeredgecolor": figure_colors().foreground,
            "markersize": 3.0,
        },
        medianprops={"linewidth": 0.9, "color": figure_colors().foreground},
        whiskerprops={"linewidth": 0.8, "color": figure_colors().base},
        capprops={"linewidth": 0.8, "color": figure_colors().base},
    )
    for idx, patch in enumerate(box["boxes"]):
        color = trait_to_color[traits[idx]]
        patch.set_facecolor(color)
        patch.set_alpha(0.30)
        patch.set_edgecolor(color)
        patch.set_linewidth(0.8)

    for idx, trait in enumerate(traits):
        trait_df = data.filter(pl.col("__trait") == trait).sort(["__prob", "__species"])
        probs_array = np.array(trait_df.select("__prob").to_series().to_list(), dtype=float)
        offsets = _deterministic_offsets(probs_array.size, 0.17)
        x_values = np.full(probs_array.shape[0], positions[idx], dtype=float) + offsets
        ax.scatter(
            x_values,
            probs_array,
            s=18,
            color=trait_to_color[trait],
            edgecolors="white",
            linewidths=0.4,
            alpha=0.78,
            zorder=3,
        )

    for idx, count in enumerate(group_counts):
        ax.text(
            positions[idx],
            1.02,
            f"n={count}",
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=_ANNOTATION_FONTSIZE,
            color=figure_colors().base,
            clip_on=False,
        )

    ax.set_xlim(0.5, len(traits) + 0.5)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xticks(positions)
    ax.set_xticklabels(x_labels, fontsize=_TICK_FONTSIZE)
    ax.set_xlabel(trait_heading(f"Annotated {trait_name} state", "Annotated trait state"),
                  fontsize=_LABEL_FONTSIZE)
    ax.set_ylabel(probability_axis_label(), fontsize=_LABEL_FONTSIZE)
    ax.axhline(
        0.5,
        color=figure_colors().threshold,
        linewidth=0.8,
        linestyle=(0, (4, 4)),
        zorder=1,
    )
    ax.grid(axis="y", color=figure_colors().grid, linewidth=0.5)
    ax.set_axisbelow(True)

    fig.subplots_adjust(left=0.13, right=0.98, top=0.90, bottom=0.16)
    _save_figure(fig, out_path)


@_prediction_population_figures("oof_predictions", "pred_inference")
def _species_probability_cv_and_inference(
    *,
    oof_predictions: pl.DataFrame,
    pred_inference: pl.DataFrame,
    trait_name: str,
    out_path: Path,
    figure_name: str = "species_probability_cv_and_inference.svg",
) -> None:
    cv_required = {"species", "label", "prob"}
    if not cv_required.issubset(oof_predictions.columns):
        raise FigureError(f"prediction_cv.tsv schema is invalid for {figure_name}")
    inference_required = {"species", "prob"}
    if not inference_required.issubset(pred_inference.columns):
        raise FigureError(f"prediction_inference.tsv schema is invalid for {figure_name}")

    cv_data = (
        oof_predictions.select(
            pl.col("species").cast(pl.String, strict=False).alias("__species"),
            pl.col("label").cast(pl.Int64, strict=False).alias("__trait"),
            pl.col("prob").cast(pl.Float64, strict=False).alias("__prob"),
        )
        .filter(
            pl.col("__species").is_not_null()
            & (pl.col("__species") != "")
            & pl.col("__trait").is_not_null()
            & pl.col("__prob").is_not_null()
            & pl.col("__prob").is_finite()
        )
        .sort(["__trait", "__species"])
    )
    if cv_data.height == 0:
        raise FigureError(f"prediction_cv.tsv is empty; cannot draw {figure_name}")

    inference_data = (
        pred_inference.select(
            pl.col("species").cast(pl.String, strict=False).alias("__species"),
            pl.col("prob").cast(pl.Float64, strict=False).alias("__prob"),
        )
        .filter(
            pl.col("__species").is_not_null()
            & (pl.col("__species") != "")
            & pl.col("__prob").is_not_null()
            & pl.col("__prob").is_finite()
        )
        .sort(["__prob", "__species"])
    )
    if inference_data.height == 0:
        raise FigureError(f"prediction_inference.tsv is empty; cannot draw {figure_name}")

    traits = [
        int(v) for v in cv_data.select("__trait").unique().sort("__trait").to_series().to_list()
    ]
    _binary_trait_color_map(
        traits,
        source_table_name="prediction_cv.tsv",
        figure_name=figure_name,
    )

    groups: list[tuple[str, np.ndarray, str]] = []
    for trait in (0, 1):
        probs = np.array(
            cv_data.filter(pl.col("__trait") == trait)
            .sort(["__prob", "__species"])
            .select("__prob")
            .to_series()
            .to_list(),
            dtype=float,
        )
        groups.append((trait_label(trait), probs, binary_trait_colors()[trait]))
    inference_probs = np.array(
        inference_data.select("__prob").to_series().to_list(),
        dtype=float,
    )
    groups.append(("Unclassified", inference_probs, figure_colors().unclassified))

    positions = np.arange(1, len(groups) + 1, dtype=float)
    box_probs: list[list[float]] = []
    box_positions: list[float] = []
    box_colors: list[str] = []
    for position, (_label, probs, color) in zip(positions, groups, strict=True):
        if probs.size == 0:
            continue
        box_probs.append(probs.tolist())
        box_positions.append(float(position))
        box_colors.append(color)

    if not box_probs:
        raise FigureError(
            f"prediction_cv.tsv and prediction_inference.tsv are empty for {figure_name}"
        )

    fig, ax = plt.subplots(
        figsize=_figure_size_inches(_NATURE_ONE_AND_HALF_COLUMN_WIDTH_PX, 390),
        dpi=_FIG_DPI,
    )
    fig.patch.set_facecolor("white")

    box = ax.boxplot(
        box_probs,
        positions=box_positions,
        widths=0.55,
        patch_artist=True,
        showmeans=True,
        showfliers=False,
        manage_ticks=False,
        meanprops={
            "marker": "D",
            "markerfacecolor": figure_colors().foreground,
            "markeredgecolor": figure_colors().foreground,
            "markersize": 3.0,
        },
        medianprops={"linewidth": 0.9, "color": figure_colors().foreground},
        whiskerprops={"linewidth": 0.8, "color": figure_colors().base},
        capprops={"linewidth": 0.8, "color": figure_colors().base},
    )
    for patch, color in zip(box["boxes"], box_colors, strict=True):
        unannotated = color == figure_colors().unclassified
        patch.set_facecolor(color)
        patch.set_alpha(1.0 if unannotated else 0.30)
        patch.set_edgecolor(figure_colors().unclassified_edge if unannotated else color)
        patch.set_linewidth(0.8)

    for position, (_label, probs, color) in zip(positions, groups, strict=True):
        if probs.size == 0:
            continue
        unannotated = color == figure_colors().unclassified
        offsets = _deterministic_offsets(probs.size, 0.17)
        x_values = np.full(probs.shape[0], position, dtype=float) + offsets
        ax.scatter(
            x_values,
            probs,
            s=18,
            color=color,
            edgecolors=figure_colors().unclassified_edge if unannotated else "white",
            linewidths=0.65 if unannotated else 0.4,
            alpha=1.0 if unannotated else 0.78,
            zorder=3,
        )

    for position, (_label, probs, _color) in zip(positions, groups, strict=True):
        ax.text(
            position,
            1.02,
            f"n={probs.size}",
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=_ANNOTATION_FONTSIZE,
            color=figure_colors().base,
            clip_on=False,
        )

    ax.set_xlim(0.5, len(groups) + 0.5)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xticks(positions)
    ax.set_xticklabels(
        [label for label, _probs, _color in groups],
        fontsize=_TICK_FONTSIZE,
    )
    ax.set_xlabel(trait_heading(f"Annotated {trait_name} state", "Annotated trait state"),
                  fontsize=_LABEL_FONTSIZE)
    ax.set_ylabel(probability_axis_label(), fontsize=_LABEL_FONTSIZE)
    ax.axhline(
        0.5,
        color=figure_colors().threshold,
        linewidth=0.8,
        linestyle=(0, (4, 4)),
        zorder=1,
    )
    ax.grid(axis="y", color=figure_colors().grid, linewidth=0.5)
    ax.set_axisbelow(True)

    fig.subplots_adjust(left=0.13, right=0.98, top=0.90, bottom=0.16)
    _save_figure(fig, out_path)


@_prediction_population_figures("grouped_predictions")
def write_group_probability_figure(
    *,
    grouped_predictions: pl.DataFrame,
    out_path: Path,
    group_display_name: str,
    source_table_name: str,
    figure_name: str,
) -> None:
    """Write a grouped probability distribution figure from joined predictions."""
    try:
        data = finite_group_probabilities(grouped_predictions)
    except GroupSummaryError as exc:
        raise FigureError(str(exc)) from exc
    if data.height == 0:
        raise FigureError(f"{source_table_name} is empty; cannot draw {figure_name}")

    group_order = (
        data.group_by("group_id")
        .agg(
            pl.col("prob").max().alias("__prob_max"),
            pl.col("prob").mean().alias("__prob_mean"),
            pl.len().alias("__n_species"),
        )
        .sort(["__prob_max", "__prob_mean", "group_id"], descending=[True, True, False])
    )
    if group_order.height == 0:
        raise FigureError(f"{source_table_name} has no groups for {figure_name}")

    groups = [
        (str(row["group_id"]), int(row["__n_species"]))
        for row in group_order.iter_rows(named=True)
    ]
    labels = [
        f"{_ellipsize_label(group_id, max_chars=34)} (n={n_species})"
        for group_id, n_species in groups
    ]
    values_by_group: list[np.ndarray] = []
    pred_labels_by_group: list[np.ndarray] = []
    for group_id, _n_species in groups:
        subset = data.filter(pl.col("group_id") == group_id).sort(["prob", "species"])
        values_by_group.append(np.array(subset.select("prob").to_series().to_list(), dtype=float))
        pred_labels_by_group.append(
            np.array(
                subset.select(prediction_label_expr(subset)).to_series().to_list(),
                dtype=float,
            )
        )

    height_px = max(260, 90 + len(groups) * 24)
    width_px = _NATURE_DOUBLE_COLUMN_WIDTH_PX
    fig, ax = plt.subplots(figsize=_figure_size_inches(width_px, height_px), dpi=_FIG_DPI)
    fig.patch.set_facecolor("white")

    y_positions = np.arange(len(groups), dtype=float)
    ax.boxplot(
        [values.tolist() for values in values_by_group],
        orientation="horizontal",
        positions=y_positions,
        widths=0.58,
        patch_artist=True,
        showmeans=True,
        showfliers=False,
        manage_ticks=False,
        boxprops={
            "facecolor": figure_colors().distribution_fill,
            "edgecolor": figure_colors().base, "linewidth": 0.8,
        },
        whiskerprops={"color": figure_colors().base, "linewidth": 0.8},
        capprops={"color": figure_colors().base, "linewidth": 0.8},
        medianprops={"color": figure_colors().summary_marker, "linewidth": 0.9},
        meanprops={
            "marker": "D",
            "markerfacecolor": figure_colors().summary_marker,
            "markeredgecolor": figure_colors().summary_marker,
            "markersize": 3.0,
            "zorder": 5,
        },
        flierprops={"marker": ""},
    )

    for y_value, probs, pred_labels in zip(
        y_positions,
        values_by_group,
        pred_labels_by_group,
        strict=True,
    ):
        plot_y = y_value + _deterministic_offsets(probs.size, 0.18)
        accepted = np.isfinite(pred_labels)
        if accepted.any():
            ax.scatter(
                probs[accepted],
                plot_y[accepted],
                s=16,
                color=[binary_trait_colors()[int(label)] for label in pred_labels[accepted]],
                edgecolors="white",
                linewidths=0.35,
                alpha=0.78,
                zorder=4,
            )
        if (~accepted).any():
            ax.scatter(
                probs[~accepted],
                plot_y[~accepted],
                s=16,
                marker="s",
                facecolors=figure_colors().unclassified,
                edgecolors=figure_colors().unclassified_edge,
                linewidths=0.65,
                zorder=4,
            )

    ax.axvline(0.5, color=figure_colors().threshold, linewidth=0.8, linestyle=(0, (4, 4)))
    ax.set_xlim(-0.02, 1.02)
    ax.set_yticks(y_positions)
    ax.set_yticklabels(labels, fontsize=_MONO_FONTSIZE, fontfamily="monospace")
    ax.set_ylim(len(groups) - 0.5, -0.5)
    ax.set_xlabel(probability_axis_label(), fontsize=_LABEL_FONTSIZE)
    ax.set_ylabel(group_display_name, fontsize=_LABEL_FONTSIZE)
    ax.grid(axis="x", color=figure_colors().grid, linewidth=0.5)
    ax.set_axisbelow(True)
    legend_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=binary_trait_colors()[0],
            markeredgecolor="white",
            markersize=4,
            label=trait_label(0, "pred 0"),
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=binary_trait_colors()[1],
            markeredgecolor="white",
            markersize=4,
            label=trait_label(1, "pred 1"),
        ),
        Line2D(
            [0], [0], color=figure_colors().threshold, linewidth=0.8,
            linestyle=(0, (4, 4)), label="Decision threshold",
        ),
    ]
    if "pred_label_selective" in grouped_predictions.columns:
        legend_handles.append(
            Line2D(
                [0],
                [0],
                marker="s",
                color="none",
                markerfacecolor=figure_colors().unclassified,
                markeredgecolor=figure_colors().unclassified_edge,
                markeredgewidth=0.65,
                markersize=4,
                label="abstained",
            )
        )
    ax.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=3,
        frameon=False,
        borderpad=0.25,
        handlelength=1.2,
        columnspacing=0.9,
    )

    fig.subplots_adjust(
        left=_label_left_margin(
            labels,
            width_px=width_px,
            fontsize_px=int(np.ceil(_MONO_FONTSIZE * _FIG_DPI / 72)),
        ),
        right=0.985,
        top=1.0 - (16 + 14 * int(np.ceil(len(legend_handles) / 3))) / height_px,
        bottom=_compact_bottom_margin(height_px),
    )
    _save_figure(fig, out_path)


@_prediction_population_figures("oof_predictions")
def _cv_fold_trait_probability(
    oof_predictions: pl.DataFrame, out_path: Path, *, trait_name: str = "trait",
    fold_groups: dict[str, str] | None = None,
) -> None:
    required = {"fold_id", "label", "prob"}
    if not required.issubset(oof_predictions.columns):
        raise FigureError(
            "prediction_cv.tsv schema is invalid for species_probability_by_fold_and_trait.svg"
        )

    data = (
        oof_predictions.select(
            pl.col("fold_id").cast(pl.String, strict=False).alias("__fold_id"),
            pl.col("label").cast(pl.Int64, strict=False).alias("__trait"),
            pl.col("prob").cast(pl.Float64, strict=False).alias("__prob"),
        )
        .filter(
            pl.col("__fold_id").is_not_null()
            & (pl.col("__fold_id") != "")
            & pl.col("__trait").is_not_null()
            & pl.col("__prob").is_not_null()
            & pl.col("__prob").is_finite()
        )
        .sort(["__fold_id", "__trait", "__prob"])
    )
    if data.height == 0:
        raise FigureError(
            "prediction_cv.tsv is empty; cannot draw species_probability_by_fold_and_trait.svg"
        )

    fold_ids = [str(v) for v in data.select("__fold_id").unique().to_series().to_list()]
    fold_ids = sorted(
        fold_ids,
        key=lambda value: (0, int(value)) if value.isdigit() else (1, value),
    )
    traits = [int(v) for v in data.select("__trait").unique().sort("__trait").to_series().to_list()]
    if not fold_ids or not traits:
        raise FigureError(
            "prediction_cv.tsv is empty; cannot draw species_probability_by_fold_and_trait.svg"
        )

    fold_centers = np.arange(1, len(fold_ids) + 1, dtype=float)
    if len(traits) == 1:
        trait_offsets = np.array([0.0], dtype=float)
    else:
        trait_offsets = np.linspace(-0.25, 0.25, num=len(traits), dtype=float)
    box_width = min(0.36, 0.72 / max(1, len(traits)))

    trait_to_color = _binary_trait_color_map(
        traits,
        source_table_name="prediction_cv.tsv",
        figure_name="species_probability_by_fold_and_trait.svg",
    )

    width_px = _fold_axis_width_px(len(fold_ids), base_px=140, per_fold_px=44)
    fig, ax = plt.subplots(figsize=_figure_size_inches(width_px, 390), dpi=_FIG_DPI)
    fig.patch.set_facecolor("white")

    for trait_idx, trait in enumerate(traits):
        values_for_box: list[list[float]] = []
        positions_for_box: list[float] = []
        for fold_idx, fold_id in enumerate(fold_ids):
            subset = data.filter((pl.col("__fold_id") == fold_id) & (pl.col("__trait") == trait))
            probs = np.array(subset.select("__prob").to_series().to_list(), dtype=float)
            if probs.size == 0:
                continue
            x_position = fold_centers[fold_idx] + trait_offsets[trait_idx]
            if probs.size >= 3:
                values_for_box.append(probs.tolist())
                positions_for_box.append(float(x_position))
            ax.scatter(x_position, probs.mean(), marker="D", s=14, color=trait_to_color[trait],
                       edgecolors="white", linewidths=0.3, zorder=4)

            offsets = _deterministic_offsets(probs.size, min(0.08, box_width * 0.42))
            ax.scatter(
                np.full(probs.shape[0], x_position, dtype=float) + offsets,
                probs,
                s=8,
                color=trait_to_color[trait],
                linewidths=0,
                alpha=0.55,
                zorder=3,
            )

        if not values_for_box:
            continue

        box = ax.boxplot(
            values_for_box,
            positions=positions_for_box,
            widths=box_width,
            patch_artist=True,
            showmeans=False,
            showfliers=False,
            manage_ticks=False,
            meanprops={
                "marker": "D",
                "markerfacecolor": figure_colors().foreground,
                "markeredgecolor": figure_colors().foreground,
                "markersize": 3.0,
            },
            medianprops={"linewidth": 0.9, "color": figure_colors().foreground},
            whiskerprops={"linewidth": 0.8, "color": figure_colors().base},
            capprops={"linewidth": 0.8, "color": figure_colors().base},
        )
        for patch in box["boxes"]:
            patch.set_facecolor(trait_to_color[trait])
            patch.set_alpha(0.28)
            patch.set_edgecolor(trait_to_color[trait])
            patch.set_linewidth(0.8)

    ax.set_xlim(0.52, len(fold_ids) + 0.48)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xticks(fold_centers)
    ax.set_xticklabels(_fold_labels(fold_ids, fold_groups), fontsize=_TICK_FONTSIZE)
    ax.set_xlabel(split_group_label() if fold_groups else "CV fold",
                  fontsize=_LABEL_FONTSIZE)
    ax.set_ylabel(probability_axis_label(), fontsize=_LABEL_FONTSIZE)
    ax.axhline(0.5, color=figure_colors().threshold, linewidth=0.65, linestyle="--")
    ax.grid(axis="y", color=figure_colors().grid, linewidth=0.5)
    ax.set_axisbelow(True)
    legend_handles = [
        Patch(
            facecolor=to_rgba(trait_to_color[trait], 0.28),
            edgecolor=trait_to_color[trait],
            linewidth=0.8,
            label=trait_label(trait, f"{trait_name}: {trait}"),
        )
        for trait in traits
    ]
    legend_handles_with_mean = [*legend_handles, Line2D([], [], marker="D", linestyle="none",
                               color=figure_colors().foreground, markersize=4, label="Mean")]
    ax.legend(
        handles=legend_handles_with_mean,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.005),
        borderaxespad=0.0,
        ncol=len(legend_handles_with_mean),
        frameon=False,
        framealpha=0.95,
        facecolor="white",
        edgecolor="#dddddd",
        handlelength=1.1,
        handleheight=0.6,
        columnspacing=0.9,
        borderpad=0.25,
        labelspacing=0.2,
    )

    fig.subplots_adjust(left=0.095, right=0.995, top=0.89, bottom=0.14)
    _save_figure(fig, out_path)


def _cv_curve_inputs(oof_predictions: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    required = {"fold_id", "label", "prob"}
    if not required.issubset(oof_predictions.columns):
        raise FigureError("prediction_cv.tsv schema is invalid for ROC/PR curve figures")
    if oof_predictions.height == 0:
        raise FigureError("prediction_cv.tsv is empty; cannot draw ROC/PR curve figures")

    y_true = np.array(oof_predictions.select("label").to_series().to_list(), dtype=int)
    prob = np.array(oof_predictions.select("prob").to_series().to_list(), dtype=float)
    if y_true.size == 0 or np.unique(y_true).size < 2:
        raise FigureError("ROC/PR curve figures could not be drawn (no folds with both labels)")
    return y_true, prob


def _binary_prediction_curve_inputs(
    predictions: pl.DataFrame,
    *,
    label_col: str,
    source_table_name: str,
    figure_name: str,
    empty_message: str,
    degenerate_message: str,
) -> tuple[np.ndarray, np.ndarray]:
    required = {label_col, "prob"}
    if not required.issubset(predictions.columns):
        raise FigureError(f"{source_table_name} schema is invalid for {figure_name}")
    if predictions.height == 0:
        raise FigureError(empty_message)

    data = predictions.select(
        pl.col(label_col).cast(pl.Int64, strict=False).alias("__label"),
        pl.col("prob").cast(pl.Float64, strict=False).alias("__prob"),
    ).filter(
        pl.col("__label").is_not_null()
        & pl.col("__prob").is_not_null()
        & pl.col("__prob").is_finite()
    )
    if data.height == 0:
        raise FigureError(empty_message)

    labels = [int(v) for v in data.select("__label").to_series().to_list()]
    non_binary = sorted({value for value in labels if value not in (0, 1)})
    if non_binary:
        values = ", ".join(str(value) for value in non_binary)
        raise FigureError(
            f"{source_table_name} contains non-binary labels for {figure_name}: {values}"
        )

    y_true = np.array(labels, dtype=int)
    prob = np.array(data.select("__prob").to_series().to_list(), dtype=float)
    if y_true.size == 0 or np.unique(y_true).size < 2:
        raise FigureError(degenerate_message)
    return y_true, prob


def _performance_curve_axes(
    *, is_pr: bool, baseline: float | None, macro: bool = False,
) -> tuple[Figure, Any]:
    # Allow for the two- or three-row legend above the square data panel.
    height_px = _CURVE_PANEL_SIZE_PX + (40 if macro else 28)
    fig, ax = plt.subplots(
        figsize=_figure_size_inches(_CURVE_PANEL_SIZE_PX, height_px),
        dpi=_FIG_DPI,
        layout=ConstrainedLayoutEngine(w_pad=6 / 72, h_pad=6 / 72, compress=True),
    )
    fig.patch.set_facecolor("white")
    if is_pr:
        assert baseline is not None
        prevalence_label = "Mean positive prevalence" if macro else "Positive prevalence"
        ax.axhline(baseline, color=figure_colors().curve_baseline, linewidth=0.7,
                   linestyle=(0, (3, 3)),
                   label=f"{prevalence_label} = {baseline:.3g}", zorder=1)
        ax.set_xlabel("Recall", fontsize=_LABEL_FONTSIZE)
        ax.set_ylabel("Precision", fontsize=_LABEL_FONTSIZE)
    else:
        ax.plot([0, 1], [0, 1], color=figure_colors().curve_baseline, linewidth=0.7,
                   linestyle=(0, (3, 3)),
                label="Chance", zorder=1)
        ax.set_xlabel("False positive rate", fontsize=_LABEL_FONTSIZE)
        ax.set_ylabel("True positive rate", fontsize=_LABEL_FONTSIZE)
    ax.set(xlim=(-0.012, 1.012), ylim=(-0.012, 1.012), aspect="equal")
    ticks = np.linspace(0, 1, 6)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    return fig, ax


def _finish_performance_curve(fig: Figure, ax: Any, path: Path) -> None:
    handles, labels = ax.get_legend_handles_labels()
    # The fitted curve is the final artist. Keep it first in the legend.
    order = [len(handles) - 1, *range(len(handles) - 1)]
    ax.legend([handles[i] for i in order], [labels[i] for i in order],
              loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=1,
              frameon=False, borderaxespad=0.0, handlelength=2.0,
              labelspacing=0.35)
    _save_figure(fig, path, compact=True)


def _roc_curve_cv(y_true: np.ndarray, prob: np.ndarray, out_path: Path) -> None:
    fpr, tpr, _ = roc_curve(y_true, prob)
    roc_auc = float(roc_auc_score(y_true, prob))
    fig, ax = _performance_curve_axes(is_pr=False, baseline=None)
    ax.plot(fpr, tpr, color=figure_colors().foreground, linewidth=1.15,
            label=f"ROC AUC = {_format_performance_value(roc_auc)}", zorder=3)
    _finish_performance_curve(fig, ax, out_path)


def _pr_curve_cv(y_true: np.ndarray, prob: np.ndarray, out_path: Path) -> None:
    precision, recall, _ = precision_recall_curve(y_true, prob)
    # Keep sklearn's threshold order; sorting recall can reorder tied-recall steps.
    average_precision = float(average_precision_score(y_true, prob))
    fig, ax = _performance_curve_axes(is_pr=True, baseline=float(np.mean(y_true)))
    ax.plot(recall, precision,
    color=figure_colors().foreground, linewidth=1.15, drawstyle="steps-post",
            label=f"Average precision = {_format_performance_value(average_precision)}", zorder=3)
    _finish_performance_curve(fig, ax, out_path)


@_prediction_population_figures("oof_predictions", require_two_labels=True)
def _roc_pr_curves_cv(
    oof_predictions: pl.DataFrame,
    *,
    roc_out_path: Path,
    pr_out_path: Path,
) -> None:
    y_true, prob = _cv_curve_inputs(oof_predictions)
    _roc_curve_cv(y_true, prob, roc_out_path)
    _pr_curve_cv(y_true, prob, pr_out_path)



def _mean_roc_points(curves: Sequence[tuple[np.ndarray, np.ndarray]]) -> tuple[
    np.ndarray, np.ndarray,
]:
    # Keep both ends of vertical segments on the common FPR grid. Linear
    # interpolation between breakpoints then preserves the individual ROC areas.
    grid = np.unique(np.concatenate([fpr for fpr, _ in curves]))
    values = []
    for fpr, tpr in curves:
        right = np.interp(grid, fpr, tpr)
        left = right.copy()
        indices = np.searchsorted(fpr, grid, side="left")
        exact = fpr[indices] == grid
        left[exact] = tpr[indices[exact]]
        values.append(np.column_stack((left, right)).ravel())
    return np.repeat(grid, 2), np.mean(values, axis=0)


def _mean_pr_points(curves: Sequence[tuple[np.ndarray, np.ndarray]]) -> tuple[
    np.ndarray, np.ndarray,
]:
    # On an increasing recall grid, AP integrates the precision at the right
    # endpoint of each step. Use the first occurrence of tied recall values.
    grid = np.unique(np.concatenate([recall for recall, _ in curves]))
    values = [precision[::-1][np.searchsorted(recall[::-1], grid, side="left")]
              for recall, precision in curves]
    return grid, np.mean(values, axis=0)


@_prediction_population_figures("oof_predictions", require_two_labels=True)
def _macro_roc_pr_curves_cv(
    oof_predictions: pl.DataFrame, *, roc_out_path: Path, pr_out_path: Path,
) -> None:
    if "fold_id" not in oof_predictions.columns:
        raise FigureError("prediction_cv.tsv is missing fold_id for macro ROC/PR curves")
    _cv_curve_inputs(oof_predictions)
    roc_curves = []
    pr_curves = []
    auc_scores = []
    ap_scores = []
    prevalences = []
    for fold in oof_predictions.partition_by("fold_id"):
        valid = fold.filter(pl.col("label").is_in([0, 1]) & pl.col("prob").is_finite())
        if valid["label"].n_unique() < 2:
            continue
        labels, probabilities = _cv_curve_inputs(valid)
        fpr, tpr, _ = roc_curve(labels, probabilities)
        precision, recall, _ = precision_recall_curve(labels, probabilities)
        roc_curves.append((fpr, tpr))
        pr_curves.append((recall, precision))
        auc_scores.append(roc_auc_score(labels, probabilities))
        ap_scores.append(average_precision_score(labels, probabilities))
        prevalences.append(float(np.mean(labels)))
    if not roc_curves:
        raise FigureError("Macro ROC/PR curves require at least one fold with both labels")

    count = len(roc_curves)
    for is_pr, curves, points, path in (
        (False, roc_curves, _mean_roc_points, roc_out_path),
        (True, pr_curves, _mean_pr_points, pr_out_path),
    ):
        fig, ax = _performance_curve_axes(
            is_pr=is_pr, baseline=float(np.mean(prevalences)) if is_pr else None, macro=True,
        )
        for index, (x, y) in enumerate(curves):
            ax.plot(x, y, color=figure_colors().fold_curve, linewidth=0.65, alpha=0.42,
                    drawstyle="steps-post" if is_pr else "default",
                    label=f"Held-out folds (n = {count})" if index == 0 else None, zorder=2)
        x, y = points(curves)
        metric_label, scores = ("Mean average precision", ap_scores) if is_pr else (
            "Mean ROC AUC", auc_scores,
        )
        label = f"{metric_label} = {_format_performance_value(float(np.mean(scores)))}"
        ax.plot(x, y, color=figure_colors().foreground, linewidth=1.25,
                drawstyle="steps-pre" if is_pr else "default", label=label, zorder=3)
        _finish_performance_curve(fig, ax, path)


@_prediction_population_figures("pred_external_test", require_two_labels=True)
def _external_roc_pr_curves(
    pred_external_test: pl.DataFrame,
    *,
    roc_out_path: Path,
    pr_out_path: Path,
) -> None:
    y_true, prob = _binary_prediction_curve_inputs(
        pred_external_test,
        label_col="true_label",
        source_table_name="prediction_external_test.tsv",
        figure_name="external ROC/PR curve figures",
        empty_message=(
            "prediction_external_test.tsv is empty; cannot draw external ROC/PR curve figures"
        ),
        degenerate_message=(
            "External ROC/PR curve figures could not be drawn (external_test requires both labels)"
        ),
    )
    _roc_curve_cv(y_true, prob, roc_out_path)
    _pr_curve_cv(y_true, prob, pr_out_path)


@_prediction_population_figures("predictions")
def _prediction_confusion_matrix(
    predictions: pl.DataFrame,
    out_path: Path,
    *,
    label_col: str = "label",
) -> None:
    source = "prediction_cv.tsv" if label_col == "label" else "prediction_external_test.tsv"
    if "prob" in predictions.columns:
        predictions = predictions.filter(
            pl.col("prob").is_finite() & pl.col("prob").is_between(0, 1)
        ).with_columns(
            (pl.col("prob") >= FIXED_PROBABILITY_THRESHOLD_VALUE)
            .cast(pl.Int64)
            .alias("pred_label_fixed_threshold")
        )
    required = {label_col, "pred_label_fixed_threshold"}
    if not required.issubset(predictions.columns):
        raise FigureError(f"{source} schema is invalid for {out_path.name}")

    data = predictions.select(
        pl.col(label_col).cast(pl.Int64, strict=False).alias("__true_label"),
        prediction_label_expr(predictions).alias("__pred_label"),
    ).filter(pl.col("__true_label").is_not_null() & pl.col("__pred_label").is_not_null())
    if data.height == 0 and "decision_status" not in predictions.columns:
        raise FigureError(f"{source} is empty; cannot draw {out_path.name}")

    true_labels = [int(v) for v in data.select("__true_label").to_series().to_list()]
    pred_labels = [int(v) for v in data.select("__pred_label").to_series().to_list()]
    non_binary = sorted({value for value in [*true_labels, *pred_labels] if value not in (0, 1)})
    if non_binary:
        values = ", ".join(str(value) for value in non_binary)
        raise FigureError(f"{source} contains non-binary labels for {out_path.name}: {values}")

    matrix = np.zeros((2, 2), dtype=int)
    for true_label, pred_label in zip(true_labels, pred_labels, strict=True):
        matrix[true_label, pred_label] += 1
    row_totals = matrix.sum(axis=1)
    percentages = np.divide(100.0 * matrix, row_totals[:, None],
                            out=np.full((2, 2), np.nan), where=row_totals[:, None] > 0)
    fig, ax = plt.subplots(
        figsize=_figure_size_inches(_NATURE_SINGLE_COLUMN_WIDTH_PX, 300),
        dpi=_FIG_DPI,
        layout=ConstrainedLayoutEngine(w_pad=6 / 72, h_pad=6 / 72, compress=True),
    )
    fig.patch.set_facecolor("white")

    image = ax.imshow(
        percentages,
        cmap=sequential_heatmap_colormap("phenoradar_confusion_matrix_blues").with_extremes(
            bad=figure_colors().unclassified,
        ),
        vmin=0, vmax=100,
    )
    ax.set_xticks([0, 1])
    ax.set_xticklabels([trait_label(0), trait_label(1)], fontsize=_TICK_FONTSIZE)
    ax.set_yticks([0, 1])
    ax.set_yticklabels([trait_label(0), trait_label(1)], fontsize=_TICK_FONTSIZE)
    ax.set_xlabel("Predicted trait state", fontsize=_LABEL_FONTSIZE)
    ax.set_ylabel("Annotated trait state", fontsize=_LABEL_FONTSIZE)
    ax.set_xticks(np.arange(-0.5, 2.0, 1.0), minor=True)
    ax.set_yticks(np.arange(-0.5, 2.0, 1.0), minor=True)
    ax.grid(which="minor", color="#ffffff", linewidth=0.9)
    ax.tick_params(which="minor", bottom=False, left=False)
    for spine in ax.spines.values():
        spine.set_visible(False)

    for row_idx in range(2):
        for col_idx in range(2):
            count = int(matrix[row_idx, col_idx])
            denominator = int(row_totals[row_idx])
            percent = None if denominator == 0 else count / denominator
            text = f"{count}"
            if percent is not None:
                text = f"{text}\n{percent:.1%}"
            text_color = (
                "#ffffff" if percent is not None and percent >= 0.55
                else figure_colors().foreground
            )
            ax.text(
                col_idx,
                row_idx,
                text,
                ha="center",
                va="center",
                fontsize=_LABEL_FONTSIZE,
                color=text_color,
            )

    colorbar = fig.colorbar(image, ax=ax, fraction=0.05, pad=0.04)
    colorbar.set_label("Within-class percentage", rotation=90, fontsize=_LABEL_FONTSIZE)
    colorbar.set_ticks([0, 25, 50, 75, 100])
    colorbar.ax.tick_params(labelsize=_TICK_FONTSIZE)

    _save_figure(fig, out_path, compact=True)


@_prediction_population_figures("oof_predictions", "pred_external_test")
def _cv_external_comparison_by_population(
    oof_predictions: pl.DataFrame, pred_external_test: pl.DataFrame, out_path: Path,
) -> None:
    if pred_external_test.height == 0:
        raise FigureError("External test predictions are empty; cannot compare metrics")
    cv_rows = _cv_population_metric_rows(oof_predictions)
    cv_scores = {(row["aggregate_scope"], row["metric"]): row["metric_value"]
                 for row in cv_rows if row["fold_id"] == "NA"}
    external = binary_probability_metrics(
        pred_external_test["true_label"].to_numpy(), pred_external_test["prob"].to_numpy(),
        threshold=FIXED_PROBABILITY_THRESHOLD_VALUE,
    )
    fig, axes = plt.subplots(
        1, len(_PERFORMANCE_METRICS), squeeze=False, sharey=True,
        figsize=_figure_size_inches(_NATURE_DOUBLE_COLUMN_WIDTH_PX, 185), dpi=_FIG_DPI,
    )
    fig.patch.set_facecolor("white")
    positions = [0.0, 1.0, 2.3]
    test_counts = Counter(pred_external_test["true_label"].to_list())
    test_label = "Test set\n" + "\n".join(
        f"{trait_label(state)} (n = {test_counts[state]:,})" for state in (0, 1)
    )
    labels = ["CV (macro)", "CV (pooled)", test_label]
    metric_axes = zip(axes.flat, _PERFORMANCE_METRICS, strict=True)
    for index, (ax, (metric, title)) in enumerate(metric_axes):
        values = [cv_scores[("macro", metric)], cv_scores[("micro", metric)], external[metric]]
        limits = [row["metric_value"] for row in cv_rows if row["metric"] == metric]
        _performance_axis(ax, metric, [*limits, external[metric]])
        ax.axhline(1.65, color="#aaaaaa", linewidth=0.6)
        for value, position, marker, filled in zip(
            values, positions, ("D", "s", "o"), (True, False, True), strict=True,
        ):
            _performance_value_marker(ax, value, position, marker, filled=filled)
        ax.set_ylim(2.9, -0.6)
        ax.set_yticks(positions, labels, fontsize=_TICK_FONTSIZE)
        ax.tick_params(axis="y", labelleft=index == 0)
        ax.set_title(_performance_panel_title(title), fontsize=_LABEL_FONTSIZE, pad=7)
    _save_figure(fig, out_path)


def _single_report_metric_name(
    data: pl.DataFrame,
    *,
    column: str,
    artifact_name: str,
) -> str:
    metric_names = [
        str(value) for value in data.select(column).drop_nulls().unique().to_series().to_list()
    ]
    if len(metric_names) != 1:
        raise FigureError(f"{artifact_name} must contain exactly one metric name")
    metric_name = metric_names[0]
    try:
        metric_direction(metric_name)
    except ValueError as exc:
        raise FigureError(str(exc)) from exc
    return metric_name


def _report_metric_axis_label(metric_name: str, metric_display_name: str | None = None) -> str:
    direction = metric_direction(metric_name)
    direction_label = "higher is better" if direction == "maximize" else "lower is better"
    metric_label = (
        metric_name if metric_display_name is None else f"{metric_display_name} [{metric_name}]"
    )
    return f"{metric_label} ({direction_label})"


def _report_metric_display_name(frame: pl.DataFrame) -> str | None:
    if "metric_display_name" not in frame.columns:
        return None
    values = frame.select("metric_display_name").drop_nulls().unique().to_series().to_list()
    if len(values) != 1:
        return None
    return str(values[0])


def _report_metric_ranking(report_ranking: pl.DataFrame, out_path: Path) -> None:
    required = {"rank", "run_id", "metric_name", "metric_value"}
    if not required.issubset(report_ranking.columns):
        raise FigureError("report_ranking.tsv schema is invalid for report_metric_ranking.svg")

    if report_ranking.height == 0:
        _write_message_figure(
            title="Report Metric Ranking",
            message="No ranked runs",
            out_path=out_path,
            width_px=_NATURE_DOUBLE_COLUMN_WIDTH_PX,
            height_px=320,
        )
        return

    top = report_ranking.sort("rank").head(30)
    metric_name = _single_report_metric_name(
        top,
        column="metric_name",
        artifact_name="report_ranking.tsv",
    )
    run_ids = [str(v) for v in top.select("run_id").to_series().to_list()]
    values = [float(v) for v in top.select("metric_value").to_series().to_list()]

    _plot_horizontal_values(
        title="Report Metric Ranking",
        subtitle=None,
        labels=run_ids,
        values=values,
        out_path=out_path,
        color=figure_colors().base,
        width_px=_NATURE_DOUBLE_COLUMN_WIDTH_PX,
        min_height_px=260,
        row_height_px=24,
        base_height_px=80,
        left_margin=_label_left_margin(
            run_ids,
            width_px=_NATURE_DOUBLE_COLUMN_WIDTH_PX,
            fontsize_px=_MONO_FONTSIZE,
        ),
        right_margin=0.96,
        x_label=_report_metric_axis_label(metric_name, _report_metric_display_name(top)),
        y_tick_fontsize=_MONO_FONTSIZE,
    )


def _sorted_report_metric_rows(report_runs: pl.DataFrame) -> pl.DataFrame:
    required = {"run_id", "metric_value", "start_time", "primary_metric"}
    if not required.issubset(report_runs.columns):
        raise FigureError("report_runs.tsv schema is invalid for report_metric_comparison.svg")

    comparable = report_runs.drop_nulls("metric_value")
    if comparable.height == 0:
        return comparable
    metric_name = _single_report_metric_name(
        comparable,
        column="primary_metric",
        artifact_name="report_runs.tsv",
    )
    return comparable.sort(
        by=["metric_value", "start_time", "run_id"],
        descending=[metric_higher_is_better(metric_name), False, False],
    ).head(30)


def _report_metric_comparison(report_runs: pl.DataFrame, out_path: Path) -> None:
    comparable = _sorted_report_metric_rows(report_runs)
    if comparable.height == 0:
        _write_message_figure(
            title="Report Metric Comparison",
            message="No comparable runs with metric values",
            out_path=out_path,
            width_px=_NATURE_DOUBLE_COLUMN_WIDTH_PX,
            height_px=320,
        )
        return

    metric_name = _single_report_metric_name(
        comparable,
        column="primary_metric",
        artifact_name="report_runs.tsv",
    )
    run_ids = [str(v) for v in comparable.select("run_id").to_series().to_list()]
    values = [float(v) for v in comparable.select("metric_value").to_series().to_list()]

    _plot_horizontal_values(
        title="Report Metric Comparison",
        subtitle=None,
        labels=run_ids,
        values=values,
        out_path=out_path,
        color=figure_colors().base,
        width_px=_NATURE_DOUBLE_COLUMN_WIDTH_PX,
        min_height_px=260,
        row_height_px=24,
        base_height_px=80,
        left_margin=_label_left_margin(
            run_ids,
            width_px=_NATURE_DOUBLE_COLUMN_WIDTH_PX,
            fontsize_px=_MONO_FONTSIZE,
        ),
        right_margin=0.96,
        x_label=_report_metric_axis_label(metric_name, _report_metric_display_name(comparable)),
        y_tick_fontsize=_MONO_FONTSIZE,
    )


def _report_stage_breakdown(report_runs: pl.DataFrame, out_path: Path) -> None:
    if "execution_stage" not in report_runs.columns:
        raise FigureError("report_runs.tsv schema is invalid for report_stage_breakdown.svg")

    counts = (
        report_runs.group_by("execution_stage")
        .len()
        .sort(by=["len", "execution_stage"], descending=[True, False])
    )
    if counts.height <= 1:
        return

    stages = [str(v) for v in counts.select("execution_stage").to_series().to_list()]
    values = [float(v) for v in counts.select("len").to_series().to_list()]

    def _as_int(value: float) -> str:
        return str(int(round(value)))

    _plot_horizontal_values(
        title="Report Stage Breakdown",
        subtitle=None,
        labels=stages,
        values=values,
        out_path=out_path,
        color=figure_colors().base,
        width_px=_NATURE_ONE_AND_HALF_COLUMN_WIDTH_PX,
        min_height_px=220,
        row_height_px=40,
        base_height_px=80,
        left_margin=_label_left_margin(
            stages,
            width_px=_NATURE_ONE_AND_HALF_COLUMN_WIDTH_PX,
            fontsize_px=_TICK_FONTSIZE,
        ),
        right_margin=0.96,
        x_label="count",
        y_tick_fontsize=_TICK_FONTSIZE,
        value_formatter=_as_int,
    )


def _summarize_model_selection_trials_for_figure(
    model_selection_trials: pl.DataFrame,
) -> pl.DataFrame:
    required = {
        "fold_id",
        "sample_set_id",
        "candidate_index",
        "metric_name",
        "metric_value",
    }
    if not required.issubset(model_selection_trials.columns):
        raise FigureError(
            "model_selection_trials.tsv schema is invalid for the model-selection figure"
        )

    scored = model_selection_trials
    if "params_json" not in scored.columns:
        scored = scored.with_columns(pl.lit("{}").alias("params_json"))

    scored = scored.with_columns(
        pl.col("metric_value").cast(pl.Float64, strict=False).alias("_metric_value_raw")
    ).with_columns(
        pl.when(pl.col("_metric_value_raw").is_finite())
        .then(pl.col("_metric_value_raw"))
        .otherwise(None)
        .alias("_metric_value_valid")
    )
    summary = scored.group_by(
        ["fold_id", "sample_set_id", "candidate_index", "metric_name", "params_json"]
    ).agg(
        [
            pl.len().alias("n_inner_folds"),
            pl.col("_metric_value_valid").count().alias("n_valid_inner_folds"),
            pl.col("_metric_value_valid").mean().alias("metric_value_mean"),
            pl.col("_metric_value_valid").std(ddof=1).alias("metric_value_std"),
        ]
    )
    return summary.with_columns(
        pl.when(pl.col("n_valid_inner_folds") > 1)
        .then(pl.col("metric_value_std") / pl.col("n_valid_inner_folds").cast(pl.Float64).sqrt())
        .otherwise(pl.lit(None, dtype=pl.Float64))
        .alias("metric_value_se")
    ).sort(["fold_id", "sample_set_id", "candidate_index"])


def _params_dict(params_json: str | None) -> dict[str, Any] | None:
    if params_json is None:
        return None
    raw = params_json.strip()
    if raw == "":
        return None

    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, dict):
        return None
    return parsed


def _model_selection_metric_axis_label(metric_names: Sequence[str]) -> str:
    unique = sorted({str(value) for value in metric_names})
    if len(unique) != 1:
        return "Score"
    return {
        "mcc": "MCC",
        "balanced_accuracy": "Balanced Accuracy",
        "log_loss": "Log Loss",
    }.get(unique[0], unique[0].replace("_", " ").title())


def _model_selection_higher_is_better(metric_name: str) -> bool:
    return metric_higher_is_better(metric_name)


def _numeric_param_from_json(params_json: str | None, key: str) -> float | None:
    params = _params_dict(params_json)
    if params is None or key not in params:
        return None
    try:
        value = float(params[key])
    except (TypeError, ValueError):
        return None
    if not np.isfinite(value):
        return None
    return value


def _model_selection_summary_with_se(
    model_selection_trials_summary: pl.DataFrame,
) -> pl.DataFrame:
    summary = model_selection_trials_summary
    if "params_json" not in summary.columns:
        summary = summary.with_columns(pl.lit("{}").alias("params_json"))
    if "metric_value_std" not in summary.columns:
        summary = summary.with_columns(pl.lit(None, dtype=pl.Float64).alias("metric_value_std"))
    if "metric_value_se" not in summary.columns:
        if "n_valid_inner_folds" in summary.columns:
            summary = summary.with_columns(
                pl.when(pl.col("n_valid_inner_folds").cast(pl.Float64, strict=False) > 1)
                .then(
                    pl.col("metric_value_std").cast(pl.Float64, strict=False)
                    / pl.col("n_valid_inner_folds").cast(pl.Float64, strict=False).sqrt()
                )
                .otherwise(pl.lit(None, dtype=pl.Float64))
                .alias("metric_value_se")
            )
        else:
            summary = summary.with_columns(pl.col("metric_value_std").alias("metric_value_se"))
    return summary


def _model_selection_figure_rule(
    selected: pl.DataFrame | None, *, selection_scope: str,
) -> str:
    """Use the recorded rule for this stage; legacy tables default to best."""
    if selected is None or selected.height == 0 or "selection_rule" not in selected.columns:
        return "best"
    if "selection_scope" not in selected.columns:
        raise FigureError("model_selection_selected.tsv is missing selection_scope")
    rules = (
        selected.filter(pl.col("selection_scope") == selection_scope)
        .get_column("selection_rule").drop_nulls().unique().to_list()
    )
    if not rules:
        return "best"
    if len(rules) != 1 or rules[0] not in {"best", "one_se"}:
        raise FigureError(f"Invalid or mixed model-selection rules for {selection_scope}: {rules}")
    return str(rules[0])


def _model_selection_curve(
    model_selection_trials_summary: pl.DataFrame,
    model_selection_selected: pl.DataFrame | None,
    out_path: Path,
    *,
    max_sample_sets_per_fold: int,
    selection_rule: str = "best",
    selection_scope: str = "outer_fold",
    panel_scope_label: str = "fold",
    fold_groups: dict[str, str] | None = None,
) -> None:
    if selection_rule not in {"best", "one_se"}:
        raise FigureError(f"Invalid model-selection rule: {selection_rule}")
    show_one_se = selection_rule == "one_se"
    required = {
        "fold_id",
        "sample_set_id",
        "candidate_index",
        "metric_name",
        "metric_value_mean",
    }
    if not required.issubset(model_selection_trials_summary.columns):
        raise FigureError(
            "model_selection_trials_summary.tsv schema is invalid for "
            f"{out_path.name}"
        )

    summary = _model_selection_summary_with_se(model_selection_trials_summary)
    data = (
        summary.select(
            pl.col("fold_id").cast(pl.String, strict=False).alias("__fold_id"),
            pl.col("sample_set_id").cast(pl.Int64, strict=False).alias("__sample_set_id"),
            pl.col("candidate_index").cast(pl.Int64, strict=False).alias("__candidate_index"),
            pl.col("metric_name").cast(pl.String, strict=False).alias("__metric_name"),
            pl.col("metric_value_mean").cast(pl.Float64, strict=False).alias("__mean"),
            pl.col("metric_value_se").cast(pl.Float64, strict=False).alias("__se"),
            pl.col("params_json").cast(pl.String, strict=False).alias("__params_json"),
        )
        .with_columns(
            pl.when(pl.col("__se").is_null() | pl.col("__se").is_nan() | (pl.col("__se") < 0.0))
            .then(0.0)
            .otherwise(pl.col("__se"))
            .alias("__se_plot")
        )
        .filter(
            pl.col("__fold_id").is_not_null()
            & (pl.col("__fold_id") != "")
            & pl.col("__sample_set_id").is_not_null()
            & pl.col("__candidate_index").is_not_null()
            & pl.col("__metric_name").is_not_null()
            & (pl.col("__metric_name") != "")
            & pl.col("__mean").is_not_null()
            & pl.col("__mean").is_finite()
        )
    )
    if data.height == 0:
        return

    if max_sample_sets_per_fold < 1:
        raise FigureError("max_sample_sets_per_fold must be >= 1")

    selected_by_key: dict[tuple[str, int], int] = {}
    if model_selection_selected is not None:
        selected_required = {
            "selection_scope",
            "fold_id",
            "sample_set_id",
            "candidate_index",
            "rank",
        }
        if not selected_required.issubset(model_selection_selected.columns):
            raise FigureError(
                "model_selection_selected.tsv schema is invalid for "
                f"{out_path.name}"
            )
        selected_rows = (
            model_selection_selected.select(
                pl.col("selection_scope").cast(pl.String, strict=False).alias("__scope"),
                pl.col("fold_id").cast(pl.String, strict=False).alias("__fold_id"),
                pl.col("sample_set_id").cast(pl.Int64, strict=False).alias("__sample_set_id"),
                pl.col("candidate_index").cast(pl.Int64, strict=False).alias("__candidate_index"),
                pl.col("rank").cast(pl.Int64, strict=False).alias("__rank"),
            )
            .filter(
                (pl.col("__scope") == selection_scope)
                & (pl.col("__rank") == 1)
                & pl.col("__fold_id").is_not_null()
                & pl.col("__sample_set_id").is_not_null()
                & pl.col("__candidate_index").is_not_null()
            )
            .to_dicts()
        )
        for row in selected_rows:
            selected_by_key[(str(row["__fold_id"]), int(row["__sample_set_id"]))] = int(
                row["__candidate_index"]
            )

    fold_ids = [str(v) for v in data.select("__fold_id").unique().to_series().to_list()]
    fold_ids = sorted(
        fold_ids,
        key=lambda value: (0, int(value)) if value.isdigit() else (1, value),
    )
    panels: list[dict[str, Any]] = []
    all_x: list[float] = []
    all_y: list[float] = []
    x_labels: list[str] = []

    for fold_id in fold_ids:
        sample_set_ids = sorted(
            int(v)
            for v in data.filter(pl.col("__fold_id") == fold_id)
            .select("__sample_set_id")
            .unique()
            .to_series()
            .to_list()
        )[:max_sample_sets_per_fold]
        for sample_set_id in sample_set_ids:
            panel_data = data.filter(
                (pl.col("__fold_id") == fold_id) & (pl.col("__sample_set_id") == sample_set_id)
            ).sort("__candidate_index")
            if panel_data.height == 0:
                continue

            rows = panel_data.to_dicts()
            x_values = np.array([int(row["__candidate_index"]) for row in rows], dtype=float)
            x_label = "Setting index"
            for param_name in ("lambda", "C"):
                param_values = [
                    _numeric_param_from_json(
                        None if row["__params_json"] is None else str(row["__params_json"]),
                        param_name,
                    )
                    for row in rows
                ]
                other_params = [
                    {
                        key: value
                        for key, value in (_params_dict(row["__params_json"]) or {}).items()
                        if key != param_name
                    }
                    for row in rows
                ]
                if (
                    all(value is not None and value > 0.0 for value in param_values)
                    and len(set(param_values)) == len(rows)
                    and all(params == other_params[0] for params in other_params)
                ):
                    x_values = np.log10(
                        np.array(
                            [value for value in param_values if value is not None], dtype=float
                        )
                    )
                    x_label = (r"$\log_{10}(\lambda)$" if param_name == "lambda"
                               else r"$\log_{10}(C)$")
                    break
            means = np.array([float(row["__mean"]) for row in rows], dtype=float)
            ses = np.array([float(row["__se_plot"]) for row in rows], dtype=float)
            candidate_indices = [int(row["__candidate_index"]) for row in rows]
            metric_names = [str(row["__metric_name"]) for row in rows]
            metric_name = metric_names[0]
            higher_is_better = _model_selection_higher_is_better(metric_name)
            best_offset = int(np.argmax(means) if higher_is_better else np.argmin(means))
            best_mean = float(means[best_offset])
            best_se = float(ses[best_offset])
            threshold = None
            eligible = np.zeros(means.size, dtype=bool)
            if show_one_se:
                threshold = best_mean - best_se if higher_is_better else best_mean + best_se
                eligible = means >= threshold if higher_is_better else means <= threshold
            selected_candidate = selected_by_key.get((fold_id, sample_set_id))

            order = np.argsort(x_values)
            panels.append(
                {
                    "fold_id": fold_id,
                    "sample_set_id": sample_set_id,
                    "x": x_values[order],
                    "means": means[order],
                    "ses": ses[order],
                    "eligible": eligible[order],
                    "candidate_indices": [candidate_indices[int(index)] for index in order],
                    "metric_names": metric_names,
                    "metric_name": metric_name,
                    "threshold": threshold,
                    "best_candidate": candidate_indices[best_offset],
                    "selected_candidate": selected_candidate,
                    "x_label": x_label,
                }
            )
            all_x.extend(x_values.tolist())
            for mean, se in zip(means.tolist(), ses.tolist(), strict=True):
                all_y.extend([mean - se, mean + se])
            if threshold is not None:
                all_y.append(threshold)
            x_labels.append(x_label)

    if not panels:
        return

    x_label = x_labels[0] if len(set(x_labels)) == 1 else "Setting index"
    if len(set(x_labels)) > 1:
        # A shared axis label must describe the coordinates in every panel.
        all_x = []
        for panel in panels:
            indices = np.asarray(panel["candidate_indices"], dtype=int)
            order = np.argsort(indices)
            panel["x"] = indices[order].astype(float)
            panel["candidate_indices"] = indices[order].tolist()
            for key in ("means", "ses", "eligible"):
                panel[key] = panel[key][order]
            all_x.extend(panel["x"].tolist())
    metric_axis_label = _model_selection_metric_axis_label(
        [panel["metric_name"] for panel in panels]
    )
    if metric_axis_label == "Log Loss":
        metric_axis_label = "Log loss"
    x_min, x_max = _padded_domain(all_x, include_zero=False)
    y_min, y_max = _padded_domain(all_y, include_zero=False)

    n_panels = len(panels)
    max_cols = min(5, n_panels)
    n_cols = min(
        range(1, max_cols + 1),
        key=lambda cols: (
            abs((cols / int(np.ceil(n_panels / cols))) - 1.4)
            + (int(np.ceil(n_panels / cols)) * cols - n_panels) * 0.15,
            int(np.ceil(n_panels / cols)) * cols - n_panels,
        ),
    )
    n_rows = int(np.ceil(n_panels / n_cols))
    fig_width_px = min(
        _NATURE_DOUBLE_COLUMN_WIDTH_PX,
        max(_NATURE_ONE_AND_HALF_COLUMN_WIDTH_PX, 230 * n_cols + 80),
    )
    fig_height_px = max(250, 130 * n_rows + 90 if n_panels > 1 else 250)
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=_figure_size_inches(fig_width_px, fig_height_px),
        dpi=_FIG_DPI,
        squeeze=False,
        sharex=True,
        sharey=True,
    )
    fig.patch.set_facecolor("white")

    for panel_index, panel in enumerate(panels):
        row_index, col_index = divmod(panel_index, n_cols)
        ax = axes[row_index][col_index]
        x_values = np.asarray(panel["x"], dtype=float)
        means = np.asarray(panel["means"], dtype=float)
        ses = np.asarray(panel["ses"], dtype=float)
        eligible = np.asarray(panel["eligible"], dtype=bool)
        candidate_indices = [int(value) for value in panel["candidate_indices"]]
        ax.plot(x_values, means, color=figure_colors().base, linewidth=0.8, alpha=0.75)
        ax.errorbar(
            x_values,
            means,
            yerr=ses,
            fmt="none",
            ecolor=figure_colors().base,
            elinewidth=0.8,
            capsize=2.2,
            zorder=1,
        )
        ax.scatter(
            x_values[~eligible],
            means[~eligible],
            s=18,
            color=figure_colors().base,
            edgecolor="white",
            linewidth=0.4,
            zorder=2,
            label="Setting",
        )
        if show_one_se:
            ax.scatter(
                x_values[eligible],
                means[eligible],
                s=24,
                facecolor="white",
                edgecolor=figure_colors().base,
                linewidth=0.8,
                zorder=3,
                label="Within one-SE",
            )
            ax.axhline(
                float(panel["threshold"]),
                color=figure_colors().threshold,
                linewidth=0.9,
                linestyle="--",
                label="one-SE threshold",
            )

        best_candidate = int(panel["best_candidate"])
        if show_one_se and best_candidate in candidate_indices:
            best_offset = candidate_indices.index(best_candidate)
            ax.scatter(
                [x_values[best_offset]],
                [means[best_offset]],
                marker="D",
                s=28,
                color=figure_colors().base,
                edgecolor="white",
                linewidth=0.4,
                zorder=4,
                label="Best mean",
            )
        selected_candidate = panel["selected_candidate"]
        if selected_candidate is not None and int(selected_candidate) in candidate_indices:
            selected_offset = candidate_indices.index(int(selected_candidate))
            ax.scatter(
                [x_values[selected_offset]],
                [means[selected_offset]],
                marker="*",
                s=72,
                color=figure_colors().selected_candidate,
                edgecolor="white",
                linewidth=0.55,
                zorder=5,
                label="Selected setting",
            )

        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        ax.grid(color=figure_colors().grid, linewidth=0.5)
        ax.set_axisbelow(True)
        if selection_scope == "final_refit":
            title = f"Sample set {panel['sample_set_id']}" if n_panels > 1 else ""
        else:
            label = split_group_label(short=True) if fold_groups else panel_scope_label.capitalize()
            identifier = (fold_groups or {}).get(str(panel["fold_id"]), str(panel["fold_id"]))
            title = f"{label} {identifier}"
            if int(panel["sample_set_id"]) != 0:
                title += f", sample_set={panel['sample_set_id']}"
        ax.set_title(title, fontsize=_LABEL_FONTSIZE, pad=5.0)
        ax.tick_params(axis="y", labelleft=col_index == 0)
        ax.tick_params(axis="x", labelbottom=panel_index + n_cols >= n_panels)
        if x_label == "Setting index":
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))

    for panel_index in range(n_panels, n_rows * n_cols):
        row_index, col_index = divmod(panel_index, n_cols)
        axes[row_index][col_index].axis("off")

    y_label = ("Mean validation log loss" if metric_axis_label == "Log loss"
               else f"Mean validation {metric_axis_label}")
    if n_panels == 1:
        axes[0, 0].set(xlabel=x_label, ylabel=y_label)
    else:
        fig.supxlabel(x_label, fontsize=_LABEL_FONTSIZE)
        fig.supylabel(y_label, fontsize=_LABEL_FONTSIZE)

    legend_handles = [
        Line2D(
            [0], [0], marker="o", color=figure_colors().base, linewidth=0.8,
            markerfacecolor=figure_colors().base, markersize=6, label="Inner CV mean ± SE",
        ),
    ]
    if show_one_se:
        legend_handles.extend([
            Line2D(
                [0], [0], marker="o", color="none", markerfacecolor="white",
                markeredgecolor=figure_colors().base, label="Within one-SE",
            ),
            Line2D(
                [0], [0], color=figure_colors().threshold, linestyle="--",
                label="one-SE threshold",
            ),
            Line2D(
                [0], [0], marker="D", color="none", markerfacecolor=figure_colors().base,
                label="Best mean",
            ),
        ])
    if any(panel["selected_candidate"] is not None for panel in panels):
        legend_handles.append(Line2D(
            [0], [0], marker="*", color="none", markerfacecolor=figure_colors().selected_candidate,
            markeredgecolor="white", markeredgewidth=0.55, markersize=9, label="Selected setting",
        ))
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        ncol=min(3, len(legend_handles)),
        frameon=False,
        bbox_to_anchor=(0.5, 0.995),
    )
    fig.subplots_adjust(left=0.10, right=0.995, top=0.93, bottom=0.18, wspace=0.30, hspace=0.48)
    _save_figure(fig, out_path)


def _feature_filter_funnel(
    feature_filter_counts_summary: pl.DataFrame,
    out_path: Path,
    *,
    stage_order: Sequence[str] | None = None,
    scopes: Sequence[str] | None = None,
) -> None:
    required = {
        "scope",
        "stage",
        "n_records",
        "n_features_min",
        "n_features_q1",
        "n_features_median",
        "n_features_q3",
        "n_features_max",
    }
    if not required.issubset(feature_filter_counts_summary.columns):
        raise FigureError(
            "feature_filter_counts_summary.tsv schema is invalid for feature_filter_funnel.svg"
        )
    stage_order = _feature_filter_figure_stage_order(stage_order)
    data = feature_filter_counts_summary.filter(pl.col("stage").is_in(stage_order))
    if scopes is not None:
        scope_values = [str(scope) for scope in scopes]
        data = data.filter(pl.col("scope").is_in(scope_values))
    if data.height == 0:
        _write_message_figure(
            title="Feature Filter Funnel",
            message="No feature-filter summary rows are available.",
            out_path=out_path,
            width_px=_NATURE_SINGLE_COLUMN_WIDTH_PX,
            height_px=320,
        )
        return

    available_stages = set(data["stage"].unique().to_list())
    stage_order = [stage for stage in stage_order if stage in available_stages]
    scopes = sorted(str(v) for v in data.select("scope").unique().to_series().to_list())
    x_positions = np.arange(len(stage_order), dtype=float)
    # Up to three steps fit comfortably in one journal column. More steps need
    # additional horizontal space for tick labels and the annotated counts.
    width_px = min(
        _NATURE_DOUBLE_COLUMN_WIDTH_PX,
        max(_NATURE_SINGLE_COLUMN_WIDTH_PX, 50 + 100 * len(stage_order)),
    )
    fig, ax = plt.subplots(
        figsize=_figure_size_inches(width_px, 340),
        dpi=_FIG_DPI,
    )
    fig.patch.set_facecolor("white")

    palette = figure_colors()
    colors = [palette.base, palette.accent_orange,
              palette.accent_green, palette.accent_purple]
    for scope_index, scope in enumerate(scopes):
        scope_rows = data.filter(pl.col("scope") == scope)
        stage_to_stats: dict[str, tuple[float, float, float, float, float]] = {}
        for row in scope_rows.iter_rows(named=True):
            stage = str(row["stage"])
            minimum = float(row["n_features_min"])
            q1_raw = row["n_features_q1"]
            median_raw = row["n_features_median"]
            q3_raw = row["n_features_q3"]
            maximum = float(row["n_features_max"])
            q1 = np.nan if q1_raw is None else float(q1_raw)
            median = np.nan if median_raw is None else float(median_raw)
            q3 = np.nan if q3_raw is None else float(q3_raw)
            stage_to_stats[stage] = (minimum, q1, median, q3, maximum)
        y_min: list[float] = []
        y_q1: list[float] = []
        y_median: list[float] = []
        y_q3: list[float] = []
        y_max: list[float] = []
        for stage in stage_order:
            stats = stage_to_stats.get(stage)
            if stats is None:
                y_min.append(np.nan)
                y_q1.append(np.nan)
                y_median.append(np.nan)
                y_q3.append(np.nan)
                y_max.append(np.nan)
                continue
            y_min.append(stats[0])
            y_q1.append(stats[1])
            y_median.append(stats[2])
            y_q3.append(stats[3])
            y_max.append(stats[4])
        color = colors[scope_index % len(colors)]
        y_min_array = np.array(y_min, dtype=float)
        y_q1_array = np.array(y_q1, dtype=float)
        y_median_array = np.array(y_median, dtype=float)
        y_q3_array = np.array(y_q3, dtype=float)
        y_max_array = np.array(y_max, dtype=float)
        finite_mask = np.isfinite(y_median_array)
        if not np.any(finite_mask):
            continue
        if scope_rows.filter(pl.col("n_records") > 1).height > 0:
            iqr_mask = finite_mask & np.isfinite(y_q1_array) & np.isfinite(y_q3_array)
            if np.any(iqr_mask):
                ax.fill_between(
                    x_positions[iqr_mask],
                    y_q1_array[iqr_mask],
                    y_q3_array[iqr_mask],
                    color=color,
                    alpha=0.22,
                    edgecolor="none",
                    linewidth=0.0,
                )
            ax.plot(
                x_positions[finite_mask],
                y_min_array[finite_mask],
                linestyle="--",
                linewidth=0.7,
                color=color,
                alpha=0.9,
            )
            ax.plot(
                x_positions[finite_mask],
                y_max_array[finite_mask],
                linestyle="--",
                linewidth=0.7,
                color=color,
                alpha=0.9,
            )
        ax.plot(
            x_positions[finite_mask],
            y_median_array[finite_mask],
            marker="o",
            linewidth=1.0,
            color=color,
        )
        for x_value, y_value in zip(
            x_positions[finite_mask],
            y_median_array[finite_mask],
            strict=True,
        ):
            ax.annotate(
                _format_feature_count_label(float(y_value)),
                xy=(x_value, y_value),
                xytext=(0, 6 + (scope_index % len(colors)) * 5),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=_MONO_FONTSIZE,
                fontfamily="monospace",
                color=color,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5},
            )

    ax.set_xticks(x_positions)
    ax.set_xlim(-0.5, len(stage_order) - 0.5)
    ax.set_xticklabels(
        [_FEATURE_FILTER_FIGURE_STAGE_LABELS[stage] for stage in stage_order],
        fontsize=_TICK_FONTSIZE,
    )
    site_units = any(
        stage in {"alignment_sites", "observed_sites", "variable_sites", "retained_sites"}
        for stage in stage_order
    )
    ax.set_xlabel("Site filtering step" if site_units else "Feature selection step",
                  fontsize=_LABEL_FONTSIZE)
    ax.set_ylabel("Number of sites" if site_units else "Number of selected features",
                  fontsize=_LABEL_FONTSIZE)
    ax.margins(y=0.15)
    ax.set_ylim(0.0, max(1.0, ax.get_ylim()[1], ax.dataLim.ymax * 1.15))
    ax.grid(axis="y", color=figure_colors().grid, linewidth=0.5)
    ax.set_axisbelow(True)
    if data.filter(pl.col("n_records") > 1).height > 0:
        legend_color = colors[0]
        legend_handles = [
            Line2D(
                [0],
                [0],
                color=legend_color,
                marker="o",
                linewidth=1.0,
                markersize=3.0,
                label="median",
            ),
            Patch(
                facecolor=to_rgba(legend_color, 0.22),
                edgecolor="none",
                label="IQR (25-75%)",
            ),
            Line2D(
                [0],
                [0],
                color=legend_color,
                linestyle="--",
                linewidth=0.7,
                label="min-max",
            ),
        ]
        _legend_above(ax, handles=legend_handles, align="right")
    fig.subplots_adjust(left=0.08, right=0.99, top=0.96, bottom=0.16)
    _save_figure(fig, out_path)


def _non_zero_feature_count_by_fold(
    model_sparsity: pl.DataFrame, out_path: Path, *, fold_groups: dict[str, str] | None = None,
) -> None:
    required = {"scope", "fold_id", "n_nonzero_features"}
    if not required.issubset(model_sparsity.columns):
        raise FigureError(
            "model_sparsity.tsv schema is invalid for nonzero_feature_count_by_fold.svg"
        )

    data = (
        model_sparsity.select(
            pl.col("scope").cast(pl.String, strict=False).alias("__scope"),
            pl.col("fold_id").cast(pl.String, strict=False).alias("__fold_id"),
            pl.col("n_nonzero_features").cast(pl.Float64, strict=False).alias("__count"),
        )
        .filter(
            (pl.col("__scope") == "outer_fold")
            & pl.col("__fold_id").is_not_null()
            & (pl.col("__fold_id") != "")
            & pl.col("__count").is_not_null()
            & pl.col("__count").is_finite()
        )
        .sort(["__fold_id", "__count"])
    )
    if data.height == 0:
        _write_message_figure(
            title="Non-zero Feature Count by Fold",
            message="No outer-fold non-zero feature counts are available in model_sparsity.tsv.",
            out_path=out_path,
            width_px=_NATURE_ONE_AND_HALF_COLUMN_WIDTH_PX,
            height_px=320,
        )
        return

    fold_ids = [str(v) for v in data.select("__fold_id").unique().to_series().to_list()]
    fold_ids = sorted(
        fold_ids,
        key=lambda value: (0, int(value)) if value.isdigit() else (1, value),
    )
    if not fold_ids:
        _write_message_figure(
            title="Non-zero Feature Count by Fold",
            message="No outer-fold non-zero feature counts are available in model_sparsity.tsv.",
            out_path=out_path,
            width_px=_NATURE_ONE_AND_HALF_COLUMN_WIDTH_PX,
            height_px=320,
        )
        return

    fold_centers = np.arange(1, len(fold_ids) + 1, dtype=float)
    values_by_fold: list[np.ndarray] = []
    all_values: list[float] = []
    for fold_id in fold_ids:
        subset = data.filter(pl.col("__fold_id") == fold_id)
        values = np.array(subset.select("__count").to_series().to_list(), dtype=float)
        values_by_fold.append(values)
        all_values.extend(values.tolist())

    y_max = max(all_values) if all_values else 1.0
    if np.isclose(y_max, 0.0):
        y_max = 1.0

    width_px = _fold_axis_width_px(len(fold_ids), base_px=140, per_fold_px=44)
    fig, ax = plt.subplots(figsize=_figure_size_inches(width_px, 340), dpi=_FIG_DPI)
    fig.patch.set_facecolor("white")

    single_model = all(values.size == 1 for values in values_by_fold)
    if single_model:
        ax.bar(fold_centers, [values[0] for values in values_by_fold], width=0.65,
               color=figure_colors().base, linewidth=0, zorder=3)
    else:
        for fold_idx, center in enumerate(fold_centers):
            if fold_idx % 2 == 0:
                ax.axvspan(center - 0.48, center + 0.48, color="#f7f7f7", zorder=0)
        for boundary in np.arange(1.5, len(fold_ids), 1.0):
            ax.axvline(boundary, color="#d9d9d9", linewidth=0.5, zorder=1)

    box_values: list[list[float]] = []
    box_positions: list[float] = []
    for center, values in zip(fold_centers, values_by_fold, strict=True):
        if values.size > 1:
            box_values.append(values.tolist())
            box_positions.append(float(center))
    if box_values:
        box = ax.boxplot(
            box_values,
            positions=box_positions,
            widths=0.42,
            patch_artist=True,
            showmeans=True,
            showfliers=False,
            manage_ticks=False,
            meanprops={
                "marker": "D",
                "markerfacecolor": figure_colors().foreground,
                "markeredgecolor": figure_colors().foreground,
                "markersize": 3.0,
            },
            medianprops={"linewidth": 0.9, "color": figure_colors().foreground},
            whiskerprops={"linewidth": 0.8, "color": figure_colors().base},
            capprops={"linewidth": 0.8, "color": figure_colors().base},
        )
        for patch in box["boxes"]:
            patch.set_facecolor(figure_colors().base)
            patch.set_alpha(0.22)
            patch.set_edgecolor(figure_colors().base)
            patch.set_linewidth(0.8)

    for center, values in zip(fold_centers, values_by_fold, strict=True):
        if single_model or values.size == 0:
            continue
        offsets = _deterministic_offsets(values.size, 0.15)
        ax.scatter(
            np.full(values.shape[0], center, dtype=float) + offsets,
            values,
            s=18,
            color=figure_colors().base,
            edgecolors="white",
            linewidths=0.4,
            alpha=0.78,
            zorder=3,
        )

    for center, values in zip(fold_centers, values_by_fold, strict=True):
        if single_model or values.size == 0:
            continue
        ax.text(
            center,
            1.02,
            f"n={values.size}",
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=_ANNOTATION_FONTSIZE,
            color=figure_colors().base,
            clip_on=False,
        )

    ax.set_xlim(0.52, len(fold_ids) + 0.48)
    ax.set_ylim(0.0, y_max * 1.15)
    ax.set_xticks(fold_centers)
    ax.set_xticklabels(_fold_labels(fold_ids, fold_groups), fontsize=_TICK_FONTSIZE)
    ax.set_xlabel(split_group_label(held_out=True) if fold_groups else "CV fold",
                  fontsize=_LABEL_FONTSIZE)
    ax.set_ylabel("Number of non-zero features" + ("" if single_model else " per model"),
                  fontsize=_LABEL_FONTSIZE)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(axis="y", color=figure_colors().grid, linewidth=0.5)
    ax.set_axisbelow(True)

    fig.subplots_adjust(left=0.12, right=0.995, top=0.90, bottom=0.15)
    _save_figure(fig, out_path)


def _feature_set_jaccard_heatmap(
    feature_stability_by_fold_pair: pl.DataFrame,
    out_path: Path,
    *, fold_groups: dict[str, str] | None = None,
) -> None:
    required = {"fold_id_a", "fold_id_b", "jaccard"}
    if not required.issubset(feature_stability_by_fold_pair.columns):
        raise FigureError(
            "feature_stability_by_fold_pair.tsv schema is invalid for "
            "feature_selection_jaccard_heatmap.svg"
        )
    if feature_stability_by_fold_pair.height == 0:
        _write_message_figure(
            title="Feature-set Jaccard by Fold",
            message="At least two outer folds are required for pairwise stability.",
            out_path=out_path,
            width_px=_NATURE_ONE_AND_HALF_COLUMN_WIDTH_PX,
            height_px=300,
        )
        return

    pair_data = feature_stability_by_fold_pair.select(
        pl.col("fold_id_a").cast(pl.String, strict=False).alias("fold_id_a"),
        pl.col("fold_id_b").cast(pl.String, strict=False).alias("fold_id_b"),
        pl.col("jaccard").cast(pl.Float64, strict=False).alias("jaccard"),
    ).filter(
        pl.col("fold_id_a").is_not_null()
        & pl.col("fold_id_b").is_not_null()
        & (pl.col("fold_id_a") != "")
        & (pl.col("fold_id_b") != "")
    )
    fold_ids = sorted(
        set(str(value) for value in pair_data["fold_id_a"].to_list())
        | set(str(value) for value in pair_data["fold_id_b"].to_list()),
        key=lambda value: (0, int(value)) if value.isdigit() else (1, value),
    )
    if not fold_ids:
        raise FigureError("No fold identifiers are available for Jaccard heatmap")

    fold_index = {fold_id: index for index, fold_id in enumerate(fold_ids)}
    matrix = np.full((len(fold_ids), len(fold_ids)), np.nan, dtype=float)
    np.fill_diagonal(matrix, 1.0)
    for row in pair_data.iter_rows(named=True):
        value = row["jaccard"]
        if value is None or not np.isfinite(float(value)):
            continue
        index_a = fold_index[str(row["fold_id_a"])]
        index_b = fold_index[str(row["fold_id_b"])]
        matrix[index_a, index_b] = float(value)
        matrix[index_b, index_a] = float(value)

    width_px = _fold_axis_width_px(len(fold_ids), base_px=260, per_fold_px=36)
    width_px = max(_NATURE_ONE_AND_HALF_COLUMN_WIDTH_PX, width_px)
    height_px = max(420, 145 + len(fold_ids) * 24)
    fig, ax = plt.subplots(figsize=_figure_size_inches(width_px, height_px), dpi=_FIG_DPI)
    fig.patch.set_facecolor("white")
    cmap = sequential_heatmap_colormap("phenoradar_feature_importance_blues").copy()
    cmap.set_bad("#ffffff")
    image = ax.imshow(
        np.ma.masked_invalid(matrix),
        aspect="equal",
        cmap=cmap,
        interpolation="nearest",
        vmin=0.0,
        vmax=1.0,
    )
    positions = np.arange(len(fold_ids), dtype=float)
    ax.set_xticks(positions)
    ax.set_xticklabels(_fold_labels(fold_ids, fold_groups), rotation=90, fontsize=_TICK_FONTSIZE)
    ax.set_yticks(positions)
    ax.set_yticklabels(_fold_labels(fold_ids, fold_groups), fontsize=_TICK_FONTSIZE)
    ax.set_xlabel(split_group_label(held_out=True) if fold_groups else "Outer CV fold",
                  fontsize=_LABEL_FONTSIZE)
    ax.set_ylabel(split_group_label(held_out=True) if fold_groups else "Outer CV fold",
                  fontsize=_LABEL_FONTSIZE)
    ax.set_xticks(np.arange(-0.5, len(fold_ids), 1.0), minor=True)
    ax.set_yticks(np.arange(-0.5, len(fold_ids), 1.0), minor=True)
    ax.grid(which="minor", color="#ffffff", linewidth=0.5)
    ax.tick_params(which="minor", bottom=False, left=False)
    if len(fold_ids) <= 10:
        for row_index in range(len(fold_ids)):
            for col_index in range(len(fold_ids)):
                value = matrix[row_index, col_index]
                if not np.isfinite(value):
                    continue
                color = "#ffffff" if value > 0.55 else figure_colors().foreground
                ax.text(
                    col_index,
                    row_index,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    fontsize=_MONO_FONTSIZE,
                    color=color,
                    fontfamily="monospace",
                )
    colorbar = fig.colorbar(image, ax=ax, use_gridspec=False, fraction=0.035, pad=0.03)
    colorbar.set_label("Jaccard similarity", fontsize=_LABEL_FONTSIZE)
    colorbar.ax.tick_params(labelsize=_TICK_FONTSIZE)
    fig.subplots_adjust(left=0.12, right=0.92, top=0.98, bottom=0.16)
    _save_figure(fig, out_path)


def write_run_figures(
    *,
    run_dir: Path,
    metrics_cv: pl.DataFrame,
    oof_predictions: pl.DataFrame,
    feature_importance: pl.DataFrame,
    coefficients: pl.DataFrame,
    ensemble_model_probs: pl.DataFrame | None,
    model_selection_trials: pl.DataFrame | None,
    feature_importance_by_fold: pl.DataFrame | None = None,
    coefficients_by_fold: pl.DataFrame | None = None,
    feature_stability_by_fold_pair: pl.DataFrame | None = None,
    loss_by_split_cv: pl.DataFrame | None = None,
    loss_by_split_final_refit: pl.DataFrame | None = None,
    pred_external_test: pl.DataFrame | None = None,
    pred_inference: pl.DataFrame | None = None,
    classification_summary: pl.DataFrame | None = None,
    trait_name: str = "trait",
    model_selection_trials_summary: pl.DataFrame | None = None,
    model_selection_selected: pl.DataFrame | None = None,
    feature_filter_counts_summary: pl.DataFrame | None = None,
    model_sparsity: pl.DataFrame | None = None,
    model_sparsity_summary: pl.DataFrame | None = None,
    top_feature_expression: pl.DataFrame | None = None,
    final_refit_feature_importance: pl.DataFrame | None = None,
    final_refit_coefficients: pl.DataFrame | None = None,
    final_refit_feature_importance_by_model: pl.DataFrame | None = None,
    final_refit_coefficients_by_model: pl.DataFrame | None = None,
    final_refit_model_selection_trials_summary: pl.DataFrame | None = None,
    final_refit_top_feature_expression_external: pl.DataFrame | None = None,
    feature_filter_funnel_stage_order: Sequence[str] | None = None,
    top_features: int = DEFAULT_TOP_FEATURES,
    orthogroup_annotations: pl.DataFrame | None = None,
    parallel_workers: int = 1,
    timing_recorder: TimingRecorder | None = None,
    workers: FigureWorkers | None = None,
    group_bootstrap_metrics: pl.DataFrame | None = None,
    cv_group_labels: dict[str, str] | None = None,
) -> list[str]:
    """Write run-level figures under <run_dir>/<stage>/figures.

    ``classification_summary`` remains accepted for existing callers. Metric
    comparisons use prediction tables so accepted-only populations and fold means
    can be evaluated with the same definitions.
    """
    stage_dirs = _stage_figure_dirs(run_dir)
    cv_dir = stage_dirs["cv"]
    model_dir = stage_dirs["model"]
    external_test_dir = stage_dirs["external_test"]
    inference_dir = stage_dirs["inference"]
    feature_label_annotations = _feature_label_annotations_subset(
        orthogroup_annotations,
        feature_importance=feature_importance,
        coefficients=coefficients,
        top_features=top_features,
    )
    final_refit_feature_label_annotations = (
        None
        if final_refit_feature_importance is None or final_refit_coefficients is None
        else _feature_label_annotations_subset(
            orthogroup_annotations,
            feature_importance=final_refit_feature_importance,
            coefficients=final_refit_coefficients,
            top_features=top_features,
        )
    )
    jobs: list[_FigureJob] = []
    fold_groups = (fold_group_labels(oof_predictions) if cv_group_labels is None
                   else cv_group_labels) or {}

    def add_job(
        name: str,
        func: Callable[..., None],
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
        *,
        catch_figure_error: bool = False,
    ) -> None:
        options = {} if kwargs is None else dict(kwargs)
        if "fold_groups" in signature(func).parameters and not name.startswith("final_refit"):
            options["fold_groups"] = fold_groups
        jobs.append((name, func, args, options, catch_figure_error))

    if "decision_status" in oof_predictions.columns:
        add_job(
            "cv_metrics_overview",
            _cv_metrics_by_population,
            (oof_predictions, cv_dir / "performance_metrics.svg"),
        )
    else:
        add_job(
            "cv_metrics_overview",
            _cv_metrics_overview,
            (metrics_cv, cv_dir / "performance_metrics.svg"),
        )
    add_job(
        "cv_confusion_matrix",
        _prediction_confusion_matrix,
        (oof_predictions, cv_dir / "confusion_matrix.svg"),
        catch_figure_error=True,
    )
    if group_bootstrap_metrics is not None:
        add_job(
            "group_bootstrap_metrics",
            _group_bootstrap_metrics_figure,
            (group_bootstrap_metrics, cv_dir / "performance_metrics_group_bootstrap.svg"),
            catch_figure_error=True,
        )
    if loss_by_split_cv is not None:
        add_job(
            "cv_loss_by_split",
            _cv_loss_by_split,
            (loss_by_split_cv, cv_dir / "log_loss_by_split.svg"),
        )
    if loss_by_split_final_refit is not None:
        add_job(
            "final_refit_loss_by_split",
            _final_refit_loss_by_split,
            (loss_by_split_final_refit, external_test_dir / "log_loss_by_split.svg"),
        )
    add_job(
        "feature_importance_top",
        _feature_importance_top,
        (feature_importance, cv_dir / "feature_importance_top.svg"),
        {
            "feature_importance_by_fold": feature_importance_by_fold,
            "top_features": top_features,
            "orthogroup_annotations": feature_label_annotations,
        },
    )
    if feature_importance_by_fold is not None:
        add_job(
            "feature_importance_by_fold_heatmap",
            _feature_importance_by_fold_heatmap,
            (
                feature_importance,
                feature_importance_by_fold,
                cv_dir / "feature_importance_by_fold_heatmap.svg",
            ),
            {
                "top_features": top_features,
                "orthogroup_annotations": feature_label_annotations,
            },
        )
    add_job(
        "coefficients_signed_top",
        _coefficients_signed_top,
        (coefficients, cv_dir / "feature_coefficients_signed_top.svg"),
        {
            "coefficients_by_fold": coefficients_by_fold,
            "feature_importance": feature_importance,
            "top_features": top_features,
            "orthogroup_annotations": feature_label_annotations,
        },
    )
    if feature_importance_by_fold is not None and coefficients_by_fold is not None:
        add_job(
            "feature_importance_and_coefficients", _feature_importance_and_coefficients,
            (feature_importance, coefficients, feature_importance_by_fold, coefficients_by_fold,
             cv_dir / "feature_importance_and_coefficients.svg"),
            {"top_features": top_features, "orthogroup_annotations": feature_label_annotations},
        )
    if final_refit_feature_importance is not None:
        final_importance_replicates: pl.DataFrame | None = None
        if final_refit_feature_importance_by_model is not None:
            required = {"model_index", "feature", "importance", "method"}
            if not required.issubset(final_refit_feature_importance_by_model.columns):
                raise FigureError("final_refit_feature_importance_by_model.tsv schema is invalid")
            final_importance_replicates = final_refit_feature_importance_by_model.select(
                pl.col("model_index").cast(pl.String, strict=False).alias("fold_id"),
                "feature",
                pl.col("importance").alias("importance_mean"),
                "method",
            )
        add_job(
            "final_refit_feature_importance_top",
            _feature_importance_top,
            (
                final_refit_feature_importance,
                model_dir / "feature_importance_top.svg",
            ),
            {
                "feature_importance_by_fold": final_importance_replicates,
                "top_features": top_features,
                "orthogroup_annotations": final_refit_feature_label_annotations,
                "x_label": "Feature importance",
            },
        )
    if final_refit_coefficients is not None:
        final_coefficient_replicates: pl.DataFrame | None = None
        if final_refit_coefficients_by_model is not None:
            required = {"model_index", "feature", "coefficient", "method", "reason"}
            if not required.issubset(final_refit_coefficients_by_model.columns):
                raise FigureError("final_refit_coefficients_by_model.tsv schema is invalid")
            final_coefficient_replicates = final_refit_coefficients_by_model.select(
                pl.col("model_index").cast(pl.String, strict=False).alias("fold_id"),
                "feature",
                pl.col("coefficient").alias("coef_mean"),
                "method",
                "reason",
            )
        add_job(
            "final_refit_coefficients_signed_top",
            _coefficients_signed_top,
            (
                final_refit_coefficients,
                model_dir / "feature_coefficients_signed_top.svg",
            ),
            {
                "coefficients_by_fold": final_coefficient_replicates,
                "feature_importance": final_refit_feature_importance,
                "top_features": top_features,
                "orthogroup_annotations": final_refit_feature_label_annotations,
            },
        )
    if top_feature_expression is not None:
        add_job(
            "top_feature_expression_by_confusion",
            _top_feature_expression_by_confusion,
            kwargs={
                "oof_predictions": oof_predictions,
                "top_feature_expression": top_feature_expression,
                "feature_importance": feature_importance,
                "coefficients": coefficients,
                "out_path": cv_dir / "feature_expression_by_confusion.svg",
                "top_features": top_features,
                "orthogroup_annotations": feature_label_annotations,
            },
            catch_figure_error=True,
        )
    if (
        pred_external_test is not None
        and pred_external_test.height > 0
        and final_refit_top_feature_expression_external is not None
        and final_refit_feature_importance is not None
        and final_refit_coefficients is not None
    ):
        add_job(
            "external_top_feature_expression_by_confusion",
            _top_feature_expression_by_confusion,
            kwargs={
                "oof_predictions": pred_external_test,
                "top_feature_expression": final_refit_top_feature_expression_external,
                "feature_importance": final_refit_feature_importance,
                "coefficients": final_refit_coefficients,
                "out_path": external_test_dir / "feature_expression_by_confusion.svg",
                "top_features": top_features,
                "orthogroup_annotations": final_refit_feature_label_annotations,
                "label_col": "true_label",
                "source_table_name": "prediction_external_test.tsv",
                "figure_name": "feature_expression_by_confusion.svg",
            },
            catch_figure_error=True,
        )
    if feature_stability_by_fold_pair is not None:
        add_job(
            "feature_set_jaccard_heatmap",
            _feature_set_jaccard_heatmap,
            (
                feature_stability_by_fold_pair,
                cv_dir / "feature_selection_jaccard_heatmap.svg",
            ),
        )
    add_job(
        "cv_species_probability_by_trait",
        _species_probability_by_trait,
        kwargs={
            "predictions": oof_predictions,
            "trait_state_col": "label",
            "trait_name": trait_name,
            "out_path": cv_dir / "species_probability_by_trait.svg",
            "title": "CV Species Probability by Trait",
            "subtitle": "Out-of-fold probabilities grouped by annotated trait state",
            "source_table_name": "prediction_cv.tsv",
            "figure_name": "species_probability_by_trait.svg",
        },
    )
    add_job(
        "cv_fold_trait_probability",
        _cv_fold_trait_probability,
        (oof_predictions, cv_dir / "species_probability_by_fold_and_trait.svg"),
        {"trait_name": trait_name},
    )
    add_job(
        "roc_pr_curves_cv",
        _roc_pr_curves_cv,
        (oof_predictions,),
        {
            "roc_out_path": cv_dir / "roc_curve_pooled.svg",
            "pr_out_path": cv_dir / "pr_curve_pooled.svg",
        },
        catch_figure_error=True,
    )
    add_job(
        "macro_roc_pr_curves_cv",
        _macro_roc_pr_curves_cv,
        (oof_predictions,),
        {
            "roc_out_path": cv_dir / "roc_curve_macro.svg",
            "pr_out_path": cv_dir / "pr_curve_macro.svg",
        },
        catch_figure_error=True,
    )
    selection_summary = model_selection_trials_summary
    if selection_summary is None and model_selection_trials is not None:
        selection_summary = _summarize_model_selection_trials_for_figure(model_selection_trials)
    if selection_summary is not None:
        rule = _model_selection_figure_rule(model_selection_selected, selection_scope="outer_fold")
        name = "model_selection_one_se_curve" if rule == "one_se" else "model_selection"
        add_job(
            name,
            _model_selection_curve,
            (selection_summary, model_selection_selected, cv_dir / "model_selection_curve.svg"),
            {"max_sample_sets_per_fold": _MODEL_SELECTION_SAMPLE_SET_LIMIT, "selection_rule": rule},
        )
    if final_refit_model_selection_trials_summary is not None:
        final_selection_summary = final_refit_model_selection_trials_summary.with_columns(
            pl.when(pl.col("fold_id").cast(pl.String, strict=False) == "NA")
            .then(pl.lit("final_refit"))
            .otherwise(pl.col("fold_id").cast(pl.String, strict=False))
            .alias("fold_id")
        )
        final_selection_selected = model_selection_selected
        if final_selection_selected is not None:
            final_selection_selected = final_selection_selected.with_columns(
                pl.when(
                    (pl.col("selection_scope") == "final_refit")
                    & (pl.col("fold_id").cast(pl.String, strict=False) == "NA")
                )
                .then(pl.lit("final_refit"))
                .otherwise(pl.col("fold_id").cast(pl.String, strict=False))
                .alias("fold_id")
            )
        rule = _model_selection_figure_rule(final_selection_selected, selection_scope="final_refit")
        name = (
            "final_refit_model_selection_one_se_curve" if rule == "one_se"
            else "final_refit_model_selection"
        )
        add_job(
            name,
            _model_selection_curve,
            (
                final_selection_summary, final_selection_selected,
                model_dir / "model_selection_curve.svg",
            ),
            {
                "max_sample_sets_per_fold": _MODEL_SELECTION_SAMPLE_SET_LIMIT,
                "selection_rule": rule,
                "selection_scope": "final_refit",
            },
        )
    if feature_filter_counts_summary is not None:
        add_job(
            "cv_feature_filter_funnel",
            _feature_filter_funnel,
            (feature_filter_counts_summary, cv_dir / "feature_filter_funnel.svg"),
            {
                "stage_order": feature_filter_funnel_stage_order,
                "scopes": ("outer_fold",),
            },
        )
        final_refit_feature_filter = feature_filter_counts_summary.filter(
            pl.col("scope") == "final_refit"
        )
        if final_refit_feature_filter.height > 0:
            add_job(
                "final_refit_feature_filter_funnel",
                _feature_filter_funnel,
                (
                    feature_filter_counts_summary,
                    model_dir / "feature_filter_funnel.svg",
                ),
                {
                    "stage_order": feature_filter_funnel_stage_order,
                    "scopes": ("final_refit",),
                },
            )
    if model_sparsity is not None:
        add_job(
            "non_zero_feature_count_by_fold",
            _non_zero_feature_count_by_fold,
            (model_sparsity, cv_dir / "nonzero_feature_count_by_fold.svg"),
        )
    if pred_external_test is not None:
        add_job(
            "cv_external_metric_comparison",
            _cv_external_comparison_by_population,
            (
                oof_predictions, pred_external_test,
                external_test_dir / "performance_metrics_cv_vs_external_test.svg",
            ),
            catch_figure_error=True,
        )
        add_job(
            "external_confusion_matrix",
            _prediction_confusion_matrix,
            (pred_external_test, external_test_dir / "confusion_matrix.svg"),
            {"label_col": "true_label"},
            catch_figure_error=True,
        )
        add_job(
            "external_species_probability_by_trait",
            _species_probability_by_trait,
            kwargs={
                "predictions": pred_external_test,
                "trait_state_col": "true_label",
                "trait_name": trait_name,
                "out_path": external_test_dir / "species_probability_by_trait.svg",
                "title": "External Test Species Probability by Trait",
                "subtitle": "Final-refit probabilities grouped by annotated trait state",
                "source_table_name": "prediction_external_test.tsv",
                "figure_name": "species_probability_by_trait.svg",
            },
            catch_figure_error=True,
        )
        add_job(
            "external_roc_pr_curves",
            _external_roc_pr_curves,
            (pred_external_test,),
            {
                "roc_out_path": external_test_dir / "roc_curve_pooled.svg",
                "pr_out_path": external_test_dir / "pr_curve_pooled.svg",
            },
            catch_figure_error=True,
        )
    if pred_inference is not None:
        add_job(
            "inference_probability_distribution",
            _predict_probability_distribution,
            (pred_inference, inference_dir / "probability_distribution.svg"),
            {"figure_name": "probability_distribution.svg"},
            catch_figure_error=True,
        )
        add_job(
            "species_probability_cv_and_inference",
            _species_probability_cv_and_inference,
            kwargs={
                "oof_predictions": oof_predictions,
                "pred_inference": pred_inference,
                "trait_name": trait_name,
                "out_path": inference_dir / "species_probability_cv_and_inference.svg",
            },
            catch_figure_error=True,
        )
    return _run_figure_jobs(
        jobs, parallel_workers=parallel_workers, timing_recorder=timing_recorder, workers=workers
    )


_CANDIDATE_MANIFEST_SCHEMA = {
    "species": pl.String,
    "family": pl.String,
    "prob": pl.Float64,
    "probability_bin": pl.String,
    "phylo_group": pl.String,
    "phylo_prob": pl.Float64,
    "n_cross_fold_predictions": pl.Int64,
    "cross_fold_prob_min": pl.Float64,
    "cross_fold_prob_q1": pl.Float64,
    "cross_fold_prob_median": pl.Float64,
    "cross_fold_prob_q3": pl.Float64,
    "cross_fold_prob_max": pl.Float64,
    "n_features": pl.Int64,
    "figure_path": pl.String,
}
_CV_SPECIES_EVIDENCE_MANIFEST_SCHEMA = {
    "fold_id": pl.String,
    "species": pl.String,
    "group_id": pl.String,
    "true_label": pl.Int8,
    "pred_label": pl.Int8,
    "confusion_group": pl.String,
    "prob": pl.Float64,
    "log_loss": pl.Float64,
    "uncertainty_std": pl.Float64,
    "n_model_predictions": pl.Int64,
    "model_prob_min": pl.Float64,
    "model_prob_q1": pl.Float64,
    "model_prob_median": pl.Float64,
    "model_prob_q3": pl.Float64,
    "model_prob_max": pl.Float64,
    "n_features": pl.Int64,
    "figure_path": pl.String,
}


def _candidate_probability_bin(probability: float) -> str:
    if not np.isfinite(probability) or probability < 0.0 or probability > 1.0:
        raise FigureError("Candidate probability must be finite and within [0, 1]")
    if probability >= 0.95:
        return "p_095_100"
    if probability >= 0.90:
        return "p_090_095"
    if probability >= 0.85:
        return "p_085_090"
    if probability >= 0.80:
        return "p_080_085"
    return "p_050_080"


def _candidate_filename(species: str, *, used_names: set[str]) -> str:
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", species.strip()).strip("._-")
    if not stem:
        stem = "candidate"
    filename = f"{stem}.pdf"
    if filename in used_names:
        digest = sha256(species.encode("utf-8")).hexdigest()[:8]
        filename = f"{stem}_{digest}.pdf"
    used_names.add(filename)
    return filename


def _candidate_feature_labels(
    features: list[str],
    orthogroup_annotations: pl.DataFrame | None,
    *,
    fig: Figure,
    max_width_px: float,
    fontsize: float,
) -> list[str]:
    lookup = (
        _orthogroup_annotation_lookup(orthogroup_annotations)
        if orthogroup_annotations is not None and orthogroup_annotations.height else {}
    )
    renderer = cast(Any, FigureCanvasAgg(fig)).get_renderer()
    font = FontProperties(size=fontsize)
    labels: list[str] = []
    for feature in features:
        parts = [lookup[feature], feature] if feature in lookup else [feature]
        lines = []
        for part in parts:
            width = 39
            wrapped = textwrap.wrap(part, width=width, break_on_hyphens=False)
            while width > 1 and any(
                renderer.get_text_width_height_descent(line, font, ismath=False)[0] > max_width_px
                for line in wrapped
            ):
                width -= 1
                wrapped = textwrap.wrap(part, width=width, break_on_hyphens=False)
            lines.extend(wrapped)
        labels.append("\n".join(lines))
    return labels


def _evidence_model_rows(
    predictions: pl.DataFrame, context: str
) -> tuple[str, list[tuple[str, float]]]:
    if "prob" not in predictions.columns:
        return "", []

    def numeric_first(value: str) -> tuple[int, int | str]:
        return (0, int(value)) if value.isdigit() else (1, value)

    if context == "external_test":
        members = [
            (str(row["fold_id"]), int(row["model_index"]), float(row["prob"]))
            for row in predictions.iter_rows(named=True)
            if row["prob"] is not None and np.isfinite(row["prob"])
        ]
        members.sort(key=lambda row: (numeric_first(row[0]), row[1]))
        counts = Counter(fold for fold, _, _ in members)
        if any(count > 1 for count in counts.values()):
            return "Outer CV fold / member", [(f"{fold}/{i}", prob) for fold, i, prob in members]
        return "Outer CV fold", [(fold, prob) for fold, _, prob in members]

    identifier, axis_label = {
        "candidate": ("fold_id", "Outer CV fold"),
        "cv_error": ("model_index", "Held-out fold member"),
        "predict": ("model_index", "Bundle member"),
    }[context]
    if (
        context == "cv_error"
        and "model_index" not in predictions.columns
        and "fold_id" in predictions.columns
        and predictions.height == 1
    ):
        identifier, axis_label = "fold_id", "Held-out fold"
    if identifier not in predictions.columns:
        axis_label = "Model"
    rows = []
    for index, row in enumerate(predictions.iter_rows(named=True), start=1):
        probability = float(row["prob"]) if row["prob"] is not None else np.nan
        if np.isfinite(probability):
            model_id = row.get(identifier, index)
            rows.append(("Unknown" if model_id is None else str(model_id), probability))
    rows.sort(key=lambda row: numeric_first(row[0]))
    return axis_label, rows


def _evidence_model_input_values(
    frame: pl.DataFrame, *, target: bool = False,
) -> list[list[float | None]]:
    prefix = "target_" if target else ""
    scalar = frame[f"{prefix}model_input"].to_list()
    member_column = f"{prefix}model_inputs_by_member"
    if member_column not in frame.columns:
        return [[value] for value in scalar]
    return [
        [value] if members is None else list(json.loads(members).values())
        for value, members in zip(scalar, frame[member_column], strict=True)
    ]


def _draw_evidence_expression(
    ax: Any,
    features: list[str],
    reference: pl.DataFrame,
    target: np.ndarray,
    trait_name: str,
    target_label: str,
    *,
    model_input_label: str | None = None,
    target_positions: np.ndarray | None = None,
) -> None:
    positions = np.arange(len(features))
    reference_groups = reference.partition_by(["label", "feature"], as_dict=True)
    reference_values: list[np.ndarray] = []
    handles: list[Any] = []
    rng = np.random.default_rng(19)

    for label, direction, marker in ((0, -1, "o"), (1, 1, "^")):
        sample_positions: list[int] = []
        samples: list[np.ndarray] = []
        for i, feature in enumerate(features):
            group = reference_groups.get((label, feature))
            if group is not None:
                if model_input_label is None:
                    values = np.asarray(group["log2_tpm_plus1"].to_numpy(), dtype=float)
                elif "model_input" in group.columns:
                    values = np.asarray([
                        value for row in _evidence_model_input_values(group) for value in row
                    ], dtype=float)
                else:
                    continue
                values = values[np.isfinite(values)]
                if values.size:
                    sample_positions.append(i)
                    samples.append(values)
        if not samples:
            continue
        reference_values.extend(samples)
        color = binary_trait_colors()[label]
        group_positions = np.asarray(sample_positions)
        point_positions = np.repeat(
            group_positions + direction * 0.145, [sample.size for sample in samples]
        )
        point_positions += rng.uniform(-0.052, 0.052, size=point_positions.size)
        ax.scatter(
            np.concatenate(samples), point_positions,
            s=3, marker=marker, color=color, alpha=0.50, linewidths=0,
        )
        ax.boxplot(
            samples, positions=group_positions + direction * 0.32, widths=0.16,
            orientation="horizontal",
            manage_ticks=False, showfliers=False, patch_artist=True,
            boxprops={"facecolor": "white", "edgecolor": color, "linewidth": 0.55},
            whiskerprops={"color": color, "linewidth": 0.50},
            capprops={"color": color, "linewidth": 0.50},
            medianprops={"color": color, "linewidth": 0.75},
        )
        group_display_name = trait_label(
            label, ("Non-C4", "C4")[label] if trait_name == "C4" else f"Known {label}"
        )
        handles.append(Line2D(
            [], [], marker=marker, markersize=3, color=color, linestyle="none",
            label=group_display_name,
        ))

    valid = np.isfinite(target)
    plotted_positions = positions if target_positions is None else target_positions
    ax.scatter(
        target[valid], plotted_positions[valid], marker="D", s=10,
        color=figure_colors().foreground, edgecolors="white", linewidths=0.35, zorder=4,
    )
    values = np.concatenate([target[valid], *reference_values])
    if model_input_label is None:
        if not handles:
            handles.append(Line2D([], [], linestyle="none", label="Reference unavailable"))
        handles.append(Line2D(
            [], [], marker="D", markersize=3, color=figure_colors().foreground, linestyle="none",
            label=target_label,
        ))
        ax.legend(
            handles=handles, loc="lower right", bbox_to_anchor=(1, 1.01),
            ncol=len(handles), frameon=False, borderaxespad=0, columnspacing=1,
            handletextpad=0.4, handlelength=1.2,
        )
        expression_max = max(float(values.max()), 1.0) if values.size else 1.0
        ax.set_xlim(-0.02 * expression_max, 1.04 * expression_max)
        ax.set_xlabel(f"Expression ({_LOG2_TPM_LABEL})")
    else:
        low = float(values.min(initial=0.0))
        high = float(values.max(initial=0.0))
        padding = 0.04 * max(high - low, 1.0)
        ax.set_xlim(low - padding, high + padding)
        ax.axvline(0, color=figure_colors().base, linewidth=0.55, zorder=0)
        ax.set_xlabel(model_input_label)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))
    ax.tick_params(axis="y", left=False, labelleft=False)


def _draw_evidence_probabilities(
    ax: Any,
    candidate: dict[str, Any],
    model_label: str,
    model_rows: list[tuple[str, float]],
    evidence_context: str,
    trait_name: str,
    probability_threshold: float,
) -> None:
    aggregate_label = {
        "candidate": "Final refit", "external_test": "Final refit",
        "cv_error": "OOF aggregate", "predict": "Bundle prediction",
    }[evidence_context]
    single_cv_model = (
        evidence_context == "cv_error"
        and len(model_rows) == 1 and candidate.get("n_models") in (None, 1)
    )
    if single_cv_model:
        model_label = "Held-out fold"
        model_rows = [(str(candidate["fold_id"]), model_rows[0][1])]
    if not model_rows and evidence_context != "external_test":
        model_rows = [(aggregate_label, float(candidate["prob"]))]
    elif not single_cv_model:
        is_final_refit = evidence_context in {"candidate", "external_test"}
        ax.axvline(
            float(candidate["prob"]), linestyle="-" if is_final_refit else "--",
            color=figure_colors().accent_red if is_final_refit else figure_colors().foreground,
            linewidth=1.15 if is_final_refit else 0.8,
            label=aggregate_label, zorder=3,
        )
    ax.axvline(0.5, linestyle=":", color=figure_colors().foreground, linewidth=0.95, zorder=4)
    if probability_threshold != FIXED_PROBABILITY_THRESHOLD_VALUE:
        ax.axvline(
            probability_threshold, linestyle=":", color=figure_colors().threshold,
            linewidth=0.75, label="Decision threshold", zorder=4,
        )
    if model_rows:
        identifiers, probabilities = zip(*model_rows, strict=True)
        positions = np.arange(len(model_rows))
        panel_height_pt = ax.get_position().height * ax.figure.get_figheight() * 72
        bar_height = min(0.55, 4 * len(model_rows) / panel_height_pt)
        ax.barh(positions, probabilities, height=bar_height,
            color=figure_colors().candidate_probability, zorder=2)
        ax.set_yticks(positions, identifiers)
        if identifiers != (aggregate_label,):
            ax.set_ylabel(model_label)
    else:
        ax.set_yticks([])
    ax.set_ylim(max(len(model_rows), 1) - 0.5, -0.5)
    ax.set_xlim(0, 1.05)
    ax.set_xticks([0, 0.5, 1])
    ax.set_xlabel(textwrap.fill(f"{trait_label(1, trait_name)} probability", width=24))
    ax.tick_params(axis="y", length=2)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(
            loc="lower left", bbox_to_anchor=(0.18, 1.01),
            frameon=False, borderaxespad=0, handlelength=1.4,
        )


def _evidence_score_equation(
    intercept: float, shown: float, feature_sum: float, *, mean: bool = False,
) -> str:
    total_cents = round(fsum((intercept, feature_sum)) * 100)
    intercept_cents = round(intercept * 100)
    feature_cents = total_cents - intercept_cents
    other = feature_sum - shown
    # Keep a shared intercept fixed and balance rounding across the two OG subtotals.
    if other == 0:
        shown_cents = feature_cents
    elif shown == 0:
        shown_cents = 0
    else:
        shown_cents = round((feature_cents + (shown - other) * 100) / 2)
    other_cents = feature_cents - shown_cents
    intercept_text = f"{intercept_cents / 100:.2f}".replace("-", "−")
    total_text = f"{total_cents / 100:+.2f}".replace("-", "−")
    terms = " ".join(
        f"{'−' if cents < 0 else '+'} {abs(cents) / 100:.2f} ({name})"
        for cents, name in [(shown_cents, "shown OGs"), (other_cents, "other OGs")]
    )
    return f"{intercept_text} (intercept) {terms} = {total_text}" + (" (mean)" if mean else "")


def _species_label(
    species: str, names: dict[str, str], *, include_run: bool = False, fontsize: float = 8,
) -> OffsetBox:
    """Format a species identifier, retaining an upright accession and rank markers."""
    accession = re.search(r"[_ ]((?:SRR|ERR|DRR)\d+)$", species)
    name = names.get(species) or (species[:accession.start()] if accession else species)
    name = name.replace("_", " ")
    name = re.sub(r"[- ](subsp|var|f)\.?[- ]", r" \1. ", name)
    parts = re.split(r"(\b(?:subsp|var|f)\. )", name)
    labels: list[Artist] = [
        TextArea(part, textprops={
            "fontsize": fontsize, "fontstyle": "normal" if i % 2 else "italic",
            "color": figure_colors().foreground,
        }) for i, part in enumerate(parts) if part
    ]
    if include_run and accession:
        labels.append(TextArea(f" ({accession.group(1)})", textprops={
            "fontsize": fontsize, "color": figure_colors().foreground,
        }))
    return HPacker(children=labels, align="baseline", pad=0, sep=0)


def _draw_evidence_title(fig: Figure, species: str) -> None:
    label = _species_label(species, {}, include_run=True, fontsize=9)
    label.set_figure(fig)
    renderer = cast(Any, FigureCanvasAgg(fig)).get_renderer()
    left = fig.axes[0].get_position().x0
    label_bbox = label.get_bbox(renderer)
    required_width = (label_bbox.width + 5 * fig.dpi / 72) / (1 - left)
    if required_width > fig.bbox.width:
        fig.set_figwidth(required_width / fig.dpi)
    # Place the title just above the panel legends, aligned with the first panel.
    body_top = fig.get_tightbbox(renderer).y1 * fig.dpi
    title_top = body_top + 3.5 * fig.dpi / 72 + label_bbox.height
    fig.add_artist(AnnotationBbox(
        label, (left, title_top / fig.bbox.height),
        xycoords=fig.transFigure, box_alignment=(0, 1),
        frameon=False, pad=0, annotation_clip=False,
    ))


def _candidate_evidence_figure(
    *,
    candidate: dict[str, Any],
    candidate_features: pl.DataFrame,
    reference_expression: pl.DataFrame,
    cross_fold_predictions: pl.DataFrame,
    orthogroup_annotations: pl.DataFrame | None,
    trait_name: str,
    out_path: Path,
    evidence_context: str = "candidate",
    probability_threshold: float = FIXED_PROBABILITY_THRESHOLD_VALUE,
    model_input_standardized: bool = False,
) -> None:
    if evidence_context not in {"candidate", "external_test", "cv_error", "predict"}:
        raise FigureError(f"Unsupported species evidence context: {evidence_context}")
    is_cv_error = evidence_context == "cv_error"
    is_external_error = evidence_context == "external_test"
    title_prefix = {
        "cv_error": "CV misclassification evidence",
        "external_test": "External test misclassification evidence",
    }.get(evidence_context, "Candidate evidence")
    title = f"{title_prefix}: {candidate['species']}"
    model_label, model_rows = _evidence_model_rows(cross_fold_predictions, evidence_context)
    if is_external_error and candidate_features.is_empty():
        body_height = max(2.4, 0.114 * len(model_rows) + 0.9)
        height = body_height + 7 / 25.4
        fig, axis = plt.subplots(
            figsize=(3.1, height), dpi=_FIG_DPI,
        )
        fig.subplots_adjust(left=0.25, bottom=0.19 * body_height / height,
                            top=0.83 * body_height / height)
        _draw_evidence_probabilities(
            axis, candidate, model_label, model_rows, evidence_context, trait_name,
            probability_threshold,
        )
        fig.text(0.56, 0.035, "No nonzero feature contributions", ha="center", fontsize=7)
        _draw_evidence_title(fig, str(candidate["species"]))
        _save_pdf_figure(fig, out_path, title=title)
        return
    expression_col = (
        "target_log2_tpm_plus1" if is_cv_error or is_external_error
        else "candidate_log2_tpm_plus1"
    )
    required_features = {
        "feature",
        "local_rank",
        "contribution_mean",
        expression_col,
    }
    missing_features = sorted(required_features - set(candidate_features.columns))
    if missing_features:
        raise FigureError(
            "Candidate feature evidence schema is invalid: " + ", ".join(missing_features)
        )
    if candidate_features.height == 0:
        raise FigureError("Candidate feature evidence is empty")
    required_reference = {"feature", "label", "log2_tpm_plus1"}
    missing_reference = sorted(required_reference - set(reference_expression.columns))
    if missing_reference:
        raise FigureError(
            "Candidate reference expression schema is invalid: " + ", ".join(missing_reference)
        )

    ordered = candidate_features.sort("local_rank")
    features = ordered["feature"].to_list()
    contributions = np.asarray(ordered["contribution_mean"].to_numpy(), dtype=float)
    expression = np.asarray(ordered[expression_col].to_numpy(), dtype=float)
    show_model_input = "target_model_input" in ordered.columns
    # The empty grid column reserves space for the full annotation and feature ID.
    width_mm = 245 if show_model_input else 180
    widths = (1.45, 2.58, 1.65, 3.7, 3.7) if show_model_input else (1.45, 2.58, 1.65, 3.7)
    fig = plt.figure(figsize=(width_mm / 25.4, 155 / 25.4), dpi=_FIG_DPI)
    grid = fig.add_gridspec(
        1, len(widths), width_ratios=widths,
        left=0.077, right=0.975, wspace=0.15,
    )
    ax_stability = fig.add_subplot(grid[0, 0])
    ax_contribution = fig.add_subplot(grid[0, 2])
    ax_expression = fig.add_subplot(grid[0, 3], sharey=ax_contribution)
    label_space = ax_contribution.get_position().x0 - ax_stability.get_position().x1
    label_fontsize = 5.7
    labels = _candidate_feature_labels(
        features, orthogroup_annotations, fig=fig,
        max_width_px=label_space * fig.bbox.width - 9 * _FIG_DPI / 72,
        fontsize=label_fontsize,
    )
    max_lines = max(len(label.splitlines()) for label in labels)
    row_height_mm = max(6.65, (6 * max_lines + 1) * 25.4 / 72)
    height_mm = 7 + max(95, 22 + max(row_height_mm * len(features), 2.9 * len(model_rows)))
    fig.set_size_inches(width_mm / 25.4, height_mm / 25.4)
    grid.update(top=1 - 17 / height_mm, bottom=12 / height_mm)
    _draw_evidence_probabilities(
        ax_stability, candidate, model_label, model_rows, evidence_context, trait_name,
        probability_threshold,
    )

    positions = np.arange(len(features))
    panel_height_pt = (height_mm - 29) * 72 / 25.4
    contribution_height = min(0.56, 6 * len(features) / panel_height_pt)
    ax_contribution.barh(positions, contributions, height=contribution_height,
        color=figure_colors().candidate_contribution)
    ax_contribution.axvline(0, color=figure_colors().foreground, linewidth=0.65)
    contribution_limit = max(float(np.max(np.abs(contributions))), 1e-9) * 1.12
    ax_contribution.set_xlim(-contribution_limit, contribution_limit)
    ax_contribution.xaxis.set_major_locator(MaxNLocator(nbins=4, symmetric=True, min_n_ticks=3))
    score_label = {
        "log_odds": f"{trait_label(1, trait_name)} log-odds",
        "decision_score": "decision score",
    }.get(str(candidate.get("linear_score_kind")), "linear score")
    ax_contribution.set_xlabel(f"Contribution to {score_label}")
    intercept = candidate.get("linear_score_intercept")
    feature_sum = candidate.get("linear_score_feature_sum")
    if (
        intercept is not None and feature_sum is not None
        and np.isfinite([intercept, feature_sum]).all()
    ):
        equation = _evidence_score_equation(
            intercept, fsum(contributions), feature_sum,
            mean=candidate.get("n_models", 1) > 1,
        )
        # The OG labels and contribution bars share the space between neighboring panels.
        left = ax_stability.get_position().x1
        right = ax_expression.get_position().x0
        box = ax_contribution.get_position()
        renderer = cast(Any, FigureCanvasAgg(fig)).get_renderer()
        width, _, _ = renderer.get_text_width_height_descent(
            equation, FontProperties(size=_TICK_FONTSIZE), ismath=False,
        )
        available = (right - left) * fig.bbox.width - 6 * _FIG_DPI / 72
        legend = ax_contribution.legend(
            handles=[Line2D([], [], linestyle="none", label=equation)],
            loc="lower center", bbox_to_anchor=((left + right) / 2, box.y1 + 0.01 * box.height),
            bbox_transform=fig.transFigure, frameon=False, borderaxespad=0,
            handlelength=0, handletextpad=0,
        )
        legend.get_texts()[0].set_fontsize(_TICK_FONTSIZE * min(1.0, available / width))
    ax_contribution.set_yticks(
        positions, labels, fontsize=label_fontsize, linespacing=1.02, parse_math=False,
    )
    ax_contribution.set_ylim(len(features) - 0.5, -0.5)
    ax_contribution.tick_params(axis="y", length=0, pad=2)

    target_label = {
        "cv_error": "OOF species", "external_test": "External test species",
    }.get(evidence_context, "Focal sample")
    _draw_evidence_expression(
        ax_expression, features, reference_expression, expression, trait_name, target_label,
    )
    panels = [ax_stability, ax_contribution, ax_expression]
    if show_model_input:
        ax_model = fig.add_subplot(grid[0, 4], sharey=ax_contribution)
        model_inputs = _evidence_model_input_values(ordered, target=True)
        model_input_label = "Model input (z-score)" if model_input_standardized else "Model input"
        target_positions = np.repeat(
            np.arange(len(features)), [len(values) for values in model_inputs],
        )
        _draw_evidence_expression(
            ax_model, features, reference_expression,
            np.asarray([value for values in model_inputs for value in values], dtype=float),
            trait_name, target_label, model_input_label=model_input_label,
            target_positions=target_positions,
        )
        panels.append(ax_model)
    for ax in panels[1:]:
        ax.spines["left"].set_visible(False)

    _draw_evidence_title(fig, str(candidate["species"]))
    _save_pdf_figure(fig, out_path, title=title)


def write_candidate_evidence_figures(
    *,
    run_dir: Path,
    candidates: pl.DataFrame,
    features: pl.DataFrame,
    reference_expression: pl.DataFrame,
    cross_fold_predictions: pl.DataFrame,
    trait_name: str,
    orthogroup_annotations: pl.DataFrame | None = None,
    parallel_workers: int = 1,
    timing_recorder: TimingRecorder | None = None,
    workers: FigureWorkers | None = None,
    evidence_context: str = "candidate",
    probability_threshold: float = FIXED_PROBABILITY_THRESHOLD_VALUE,
    model_input_standardized: bool = False,
) -> tuple[pl.DataFrame, list[str]]:
    """Write evidence for accepted inference candidates or external test errors."""
    external = evidence_context == "external_test"
    if candidates.is_empty() or (features.is_empty() and not external):
        return pl.DataFrame(schema=_CANDIDATE_MANIFEST_SCHEMA), []
    required_candidates = {"species", "prob", "family"}
    missing_candidates = sorted(required_candidates - set(candidates.columns))
    if missing_candidates:
        raise FigureError(
            "Candidate evidence candidates schema is invalid: " + ", ".join(missing_candidates)
        )

    stage = "external_test" if external else "inference"
    output_root = run_dir / stage / "figures" / (
        "species_evidence" if external else "candidate_evidence"
    )
    output_root.mkdir(parents=True, exist_ok=True)
    jobs: list[_FigureJob] = []
    manifest_rows: list[dict[str, Any]] = []
    used_names_by_directory: dict[str, set[str]] = {}
    ordered_candidates = (
        candidates.sort(["confusion_group", "log_loss", "species"], descending=[False, True, False])
        if external else candidates.sort(["prob", "species"], descending=[True, False])
    )
    for candidate in ordered_candidates.iter_rows(named=True):
        species = str(candidate["species"])
        probability = float(candidate["prob"])
        probability_bin = None
        phylo_group = None
        phylo_probability = None
        if external:
            directory = _species_evidence_directory(candidate)
        else:
            probability_bin = _candidate_probability_bin(probability)
            phylo_group = "all"
            if "phylo_prob" in candidates.columns:
                raw_probability = candidate["phylo_prob"]
                if raw_probability is not None and np.isfinite(raw_probability) and (
                    0.0 <= raw_probability <= 1.0
                ):
                    phylo_probability = float(raw_probability)
                    phylo_group = "phylo_1" if phylo_probability >= 0.5 else "phylo_0"
                else:
                    phylo_group = "phylo_unclassified"
            directory = f"{phylo_group}/{probability_bin}"
        used_names = used_names_by_directory.setdefault(directory, set())
        filename = _candidate_filename(species, used_names=used_names)
        relative_path = Path(directory) / filename
        out_path = output_root / relative_path
        candidate_features = features.filter(pl.col("species") == species).sort("local_rank")
        if candidate_features.is_empty() and not external:
            continue
        feature_names = candidate_features.get_column("feature").to_list()
        reference_subset = reference_expression.filter(pl.col("feature").is_in(feature_names))
        cross_fold_subset = cross_fold_predictions.filter(pl.col("species") == species)
        jobs.append(
            (
                f"{output_root.name}_{species}",
                _candidate_evidence_figure,
                (),
                {
                    "candidate": candidate,
                    "candidate_features": candidate_features,
                    "reference_expression": reference_subset,
                    "cross_fold_predictions": cross_fold_subset,
                    "orthogroup_annotations": orthogroup_annotations,
                    "trait_name": trait_name,
                    "out_path": out_path,
                    "evidence_context": evidence_context,
                    "probability_threshold": probability_threshold,
                    "model_input_standardized": model_input_standardized,
                },
                False,
            )
        )
        fold_values = np.asarray(
            cross_fold_subset.get_column("prob").to_list()
            if "prob" in cross_fold_subset.columns
            else [],
            dtype=float,
        )
        fold_values = fold_values[np.isfinite(fold_values)]
        if fold_values.size:
            q1, median, q3 = np.quantile(fold_values, [0.25, 0.50, 0.75])
            fold_min: float | None = float(np.min(fold_values))
            fold_max: float | None = float(np.max(fold_values))
            fold_q1: float | None = float(q1)
            fold_median: float | None = float(median)
            fold_q3: float | None = float(q3)
        else:
            fold_min = fold_q1 = fold_median = fold_q3 = fold_max = None
        manifest_rows.append(
            {
                "species": species,
                "family": str(candidate["family"]),
                "prob": probability,
                "probability_bin": probability_bin,
                "phylo_group": phylo_group,
                "phylo_prob": phylo_probability,
                "n_cross_fold_predictions": int(fold_values.size),
                "cross_fold_prob_min": fold_min,
                "cross_fold_prob_q1": fold_q1,
                "cross_fold_prob_median": fold_median,
                "cross_fold_prob_q3": fold_q3,
                "cross_fold_prob_max": fold_max,
                "n_features": candidate_features.height,
                "figure_path": relative_path.as_posix(),
            }
        )

    worker_count = candidate_pdf_worker_count(parallel_workers, len(jobs))
    if worker_count and workers is not None and worker_count != workers.max_workers:
        workers.close()
        workers = None
    warnings = _run_figure_jobs(
        jobs, parallel_workers=worker_count, timing_recorder=timing_recorder, workers=workers
    )
    manifest = pl.DataFrame(manifest_rows, schema=_CANDIDATE_MANIFEST_SCHEMA).sort(
        ["prob", "species"], descending=[True, False]
    )
    if external or evidence_context == "predict":
        model_count = "n_model_predictions" if external else "n_bundle_models"
        manifest = manifest.rename({
            name: name.replace("cross_fold", "model") for name in manifest.columns
            if name.startswith("cross_fold_")
        }).rename({"n_cross_fold_predictions": model_count})
    if external:
        manifest = manifest.drop("probability_bin", "phylo_group", "phylo_prob").join(
            candidates.select(
                "species", "true_label", "pred_label", "confusion_group",
                "log_loss", "decision_status",
            ),
            on="species", how="left",
            maintain_order="left",
        ).sort(["confusion_group", "log_loss", "species"], descending=[False, True, False])
    manifest.write_csv(
        output_root / ("species_manifest.tsv" if external else "candidate_manifest.tsv"),
        separator="\t",
        float_precision=8,
        null_value="NA",
    )
    return manifest, warnings


def _species_evidence_directory(target: dict[str, Any]) -> str:
    confusion_group = target["confusion_group"]
    if confusion_group not in {"FN", "FP"}:
        raise FigureError(f"Species evidence confusion group must be FN or FP: {confusion_group}")
    directory = "false_negative" if confusion_group == "FN" else "false_positive"
    return f"abstained/{directory}" if target.get("decision_status") == "abstained" else directory


def write_cv_species_evidence_figures(
    *,
    run_dir: Path,
    species_evidence: pl.DataFrame,
    features: pl.DataFrame,
    reference_expression: pl.DataFrame,
    ensemble_model_probs: pl.DataFrame | None,
    trait_name: str,
    orthogroup_annotations: pl.DataFrame | None = None,
    model_input_standardized: bool = False,
    parallel_workers: int = 1,
    timing_recorder: TimingRecorder | None = None,
    workers: FigureWorkers | None = None,
) -> tuple[pl.DataFrame, list[str]]:
    """Write one candidate-evidence-style PDF per misclassified OOF species."""
    if species_evidence.height == 0 or features.height == 0:
        return pl.DataFrame(schema=_CV_SPECIES_EVIDENCE_MANIFEST_SCHEMA), []
    required_species = {
        "fold_id",
        "species",
        "group_id",
        "label",
        "pred_label",
        "confusion_group",
        "prob",
        "log_loss",
        "uncertainty_std",
    }
    missing_species = sorted(required_species - set(species_evidence.columns))
    if missing_species:
        raise FigureError(
            "CV species evidence schema is invalid: " + ", ".join(missing_species)
        )
    required_features = {
        "fold_id",
        "species",
        "feature",
        "local_rank",
        "contribution_mean",
        "target_log2_tpm_plus1",
    }
    missing_features = sorted(required_features - set(features.columns))
    if missing_features:
        raise FigureError(
            "CV species feature evidence schema is invalid: "
            + ", ".join(missing_features)
        )
    required_reference = {
        "fold_id",
        "target_species",
        "species",
        "label",
        "feature",
        "log2_tpm_plus1",
    }
    missing_reference = sorted(required_reference - set(reference_expression.columns))
    if missing_reference:
        raise FigureError(
            "CV species reference-expression schema is invalid: "
            + ", ".join(missing_reference)
        )
    if ensemble_model_probs is not None and ensemble_model_probs.height > 0:
        required_model_probs = {"fold_id", "species", "prob"}
        missing_model_probs = sorted(required_model_probs - set(ensemble_model_probs.columns))
        if missing_model_probs:
            raise FigureError(
                "ensemble_model_probs.tsv schema is invalid for CV species evidence: "
                + ", ".join(missing_model_probs)
            )

    output_root = run_dir / "cv" / "figures" / "species_evidence"
    output_root.mkdir(parents=True, exist_ok=True)
    jobs: list[_FigureJob] = []
    manifest_rows: list[dict[str, Any]] = []
    used_names_by_group: dict[str, set[str]] = {}
    ordered_species = species_evidence.sort(
        ["confusion_group", "log_loss", "species"],
        descending=[False, True, False],
    )
    for target in ordered_species.iter_rows(named=True):
        species = str(target["species"])
        fold_id = str(target["fold_id"])
        confusion_group = str(target["confusion_group"])
        directory = _species_evidence_directory(target)
        used_names = used_names_by_group.setdefault(directory, set())
        filename = _candidate_filename(species, used_names=used_names)
        relative_path = Path(directory) / filename
        out_path = output_root / relative_path
        target_features = features.filter(
            (pl.col("fold_id") == fold_id) & (pl.col("species") == species)
        ).sort("local_rank")
        if target_features.height == 0:
            continue
        feature_names = target_features.get_column("feature").to_list()
        reference_subset = reference_expression.filter(
            (pl.col("fold_id") == fold_id)
            & (pl.col("target_species") == species)
            & pl.col("feature").is_in(feature_names)
        )
        if ensemble_model_probs is None:
            model_prob_subset = pl.DataFrame({
                "fold_id": [fold_id], "prob": [float(target["prob"])],
            })
        else:
            model_prob_subset = ensemble_model_probs.filter(
                (pl.col("fold_id") == fold_id) & (pl.col("species") == species)
            )
        jobs.append(
            (
                f"cv_species_evidence_{fold_id}_{species}",
                _candidate_evidence_figure,
                (),
                {
                    "candidate": target,
                    "candidate_features": target_features,
                    "reference_expression": reference_subset,
                    "cross_fold_predictions": model_prob_subset,
                    "orthogroup_annotations": orthogroup_annotations,
                    "trait_name": trait_name,
                    "out_path": out_path,
                    "evidence_context": "cv_error",
                    "model_input_standardized": model_input_standardized,
                },
                False,
            )
        )
        model_values = np.asarray(
            model_prob_subset.get_column("prob").to_list()
            if "prob" in model_prob_subset.columns
            else [],
            dtype=float,
        )
        model_values = model_values[np.isfinite(model_values)]
        if model_values.size:
            q1, median, q3 = np.quantile(model_values, [0.25, 0.50, 0.75])
            model_min: float | None = float(np.min(model_values))
            model_max: float | None = float(np.max(model_values))
            model_q1: float | None = float(q1)
            model_median: float | None = float(median)
            model_q3: float | None = float(q3)
        else:
            model_min = model_q1 = model_median = model_q3 = model_max = None
        uncertainty = target.get("uncertainty_std")
        manifest_rows.append(
            {
                "fold_id": fold_id,
                "species": species,
                "group_id": str(target["group_id"]),
                "true_label": int(target["label"]),
                "pred_label": int(target["pred_label"]),
                "confusion_group": confusion_group,
                "prob": float(target["prob"]),
                "log_loss": float(target["log_loss"]),
                "uncertainty_std": (
                    None if uncertainty is None else float(uncertainty)
                ),
                "n_model_predictions": int(model_values.size),
                "model_prob_min": model_min,
                "model_prob_q1": model_q1,
                "model_prob_median": model_median,
                "model_prob_q3": model_q3,
                "model_prob_max": model_max,
                "n_features": target_features.height,
                "figure_path": relative_path.as_posix(),
            }
        )

    warnings = _run_figure_jobs(
        jobs, parallel_workers=parallel_workers, timing_recorder=timing_recorder, workers=workers
    )
    manifest = pl.DataFrame(
        manifest_rows, schema=_CV_SPECIES_EVIDENCE_MANIFEST_SCHEMA
    ).sort(
        ["confusion_group", "log_loss", "species"],
        descending=[False, True, False],
    )
    manifest.write_csv(
        output_root / "species_manifest.tsv",
        separator="\t",
        float_precision=8,
        null_value="NA",
    )
    return manifest, warnings


def write_predict_figures(
    *,
    run_dir: Path,
    pred_predict: pl.DataFrame,
    require_uncertainty: bool = False,
    stage: str = "inference",
) -> None:
    """Write predict-level figures under <run_dir>/<stage>/figures."""
    inference_dir = run_dir / stage / "figures"
    inference_dir.mkdir(parents=True, exist_ok=True)
    _predict_probability_distribution(
        pred_predict,
        inference_dir / "probability_distribution.svg",
    )
    _predict_uncertainty(
        pred_predict,
        inference_dir / "prediction_uncertainty.svg",
        required=require_uncertainty,
    )


def write_report_figures(
    *,
    report_dir: Path,
    report_runs: pl.DataFrame,
    report_ranking: pl.DataFrame,
) -> None:
    """Write report-level SVG figures under <report_dir>/figures."""
    figures_dir = report_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    _report_metric_ranking(report_ranking, figures_dir / "report_metric_ranking.svg")
    _report_metric_comparison(report_runs, figures_dir / "report_metric_comparison.svg")
    _report_stage_breakdown(report_runs, figures_dir / "report_stage_breakdown.svg")
