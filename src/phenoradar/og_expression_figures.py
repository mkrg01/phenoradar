"""Raw orthogroup expression by CV group and observed trait, shared across modes."""

from __future__ import annotations

import math
import textwrap
from pathlib import Path
from typing import Any, cast
from urllib.parse import quote

import numpy as np
import polars as pl
from matplotlib import pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import TwoSlopeNorm, to_rgba
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.textpath import TextToPath
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import offset_copy

from phenoradar.colors import (
    binary_trait_colors,
    figure_colors,
    trait_probability_colormap,
)
from phenoradar.config import AppConfig
from phenoradar.config.schema import FigureFormat
from phenoradar.cv import CVError, ExpressionMatrixBuilder
from phenoradar.cv_display import ordered_prediction_groups, with_cv_groups
from phenoradar.figure_population import (
    population_figure_path,
    prediction_figure_populations,
    write_population_message,
)
from phenoradar.figure_runtime import (
    split_group_label,
    trait_heading,
    trait_label,
    use_figure_settings,
)
from phenoradar.figures import (
    _LOG2_TPM_LABEL,
    _feature_address,
    _orthogroup_annotation_lookup,
    _save_figure,
    _top_feature_importance_features,
    _wrap_title,
)
from phenoradar.tree_prediction import _cell_text_color

_DISTRIBUTION = "og_expression_by_group_trait"
_HEATMAP = "og_expression_by_group_trait_heatmap"
_CONTRAST_HEATMAP = "og_expression_by_group_trait_contrast_heatmap"


def expression_orthogroups(importance: pl.DataFrame, limit: int) -> list[str]:
    """Keep the rank of the selected features while collapsing repeated OGs."""
    return list(dict.fromkeys(_feature_address(name)[0] for name in
                             _top_feature_importance_features(importance, top_features=limit)))


def read_og_expression(
    config: AppConfig, species: list[str], orthogroups: list[str],
    *, expression_builder: ExpressionMatrixBuilder | None = None,
) -> pl.DataFrame:
    """Read only selected coordinates; absent rows stay absent, explicit zeros stay zero.

    Reuse the training reader's normalization, duplicate summation and validation,
    filtering OGs before aggregation so memory is bounded by the selected subset.
    No fitted preprocessing or absent-feature fill is applied to this diagnostic.
    """
    if expression_builder is not None:
        cached = expression_builder.cached_observations(species, orthogroups)
        if cached is not None:
            return cached
    builder = ExpressionMatrixBuilder(config, absent_feature_fill="nan")
    try:
        rows = builder._normalized_rows_for_species(species).filter(
            pl.col("__feature").is_in(orthogroups))
        values = builder._aggregate_normalized_rows(rows).collect(engine="streaming")
        builder._validate_tpm_frame(values)
        return values.select(pl.col("__species").alias("species"),
                             pl.col("__feature").alias("orthogroup"),
                             pl.col("__value").alias("tpm"))
    finally:
        builder.close()


def expression_tables(
    values: pl.DataFrame, predictions: pl.DataFrame, orthogroups: list[str],
    *, annotations: pl.DataFrame | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Summarize species equally; heatmap medians are on the displayed log scale."""
    if predictions["species"].n_unique() != predictions.height:
        raise ValueError("OG expression requires one CV row per species")
    if predictions["group_id"].null_count() or predictions.filter(
        ~pl.col("label").is_in([0, 1]) | pl.col("label").is_null()
    ).height:
        raise ValueError("OG expression requires groups and observed binary labels")
    predictions = predictions.with_columns(pl.col("group_id").cast(pl.String))
    groups = ordered_prediction_groups(predictions)
    lookup = _orthogroup_annotation_lookup(annotations)
    observed = values.join(predictions.select("species", "group_id", "label"), on="species",
                           how="inner", validate="m:1").with_columns(
        (pl.col("tpm") + 1).log(base=2).alias("log2_tpm_plus1"))
    if observed.select("species", "orthogroup").is_duplicated().any():
        raise ValueError("OG expression requires aggregated species/OG coordinates")
    if observed.filter(~pl.col("tpm").is_finite() | (pl.col("tpm") < 0) |
                       pl.col("tpm").is_null()).height:
        raise ValueError("OG expression requires finite, non-negative observed TPM")
    stats: list[dict[str, Any]] = []
    points: list[pl.DataFrame] = []
    for rank, og in enumerate(dict.fromkeys(orthogroups), 1):
        for group_index, group in enumerate(groups):
            for trait, offset in [(0, -.19), (1, .19)]:
                members = predictions.filter((pl.col("group_id") == group) &
                                             (pl.col("label") == trait))
                part = observed.filter((pl.col("orthogroup") == og) &
                                       (pl.col("group_id") == group) &
                                       (pl.col("label") == trait)).sort(
                                           ["log2_tpm_plus1", "species"])
                n = part.height
                quantiles = np.percentile(part["log2_tpm_plus1"], [25, 50, 75]) if n else [None]*3
                stats.append({"orthogroup": og, "og_rank": rank,
                    "orthogroup_annotation": lookup.get(og), "group_id": group,
                    "group_index": group_index, "trait": trait,
                    "n_total": members.height, "n_observed": n, "n_missing": members.height-n,
                    "n_zero": int((part["tpm"] == 0).sum()),
                    "median_tpm": part["tpm"].median(), "mean_tpm": part["tpm"].mean(),
                    "q25_log2_tpm_plus1": quantiles[0], "median_log2_tpm_plus1": quantiles[1],
                    "q75_log2_tpm_plus1": quantiles[2]})
                if n:
                    dx = np.linspace(-.115, .115, n) if n > 1 else np.zeros(n)
                    points.append(part.with_row_index("within_stratum_rank", offset=1).with_columns(
                        pl.lit(rank).alias("og_rank"), pl.lit(group_index).alias("group_index"),
                        pl.Series("plot_x", group_index + offset + dx)))
    summary = pl.DataFrame(stats, schema_overrides={
        "orthogroup_annotation": pl.String,
        **dict.fromkeys(["median_tpm", "mean_tpm", "q25_log2_tpm_plus1",
                         "median_log2_tpm_plus1", "q75_log2_tpm_plus1"], pl.Float64)})
    point_table = pl.concat(points) if points else observed.head(0).with_columns(
        pl.lit(None, dtype=pl.UInt32).alias("within_stratum_rank"),
        pl.lit(None, dtype=pl.Int32).alias("og_rank"),
        pl.lit(None, dtype=pl.Int32).alias("group_index"),
        pl.lit(None, dtype=pl.Float64).alias("plot_x"))
    return summary, point_table


def _distribution_figure(
    summary: pl.DataFrame, points: pl.DataFrame, rank: int, *, trait_name: str = "Trait",
) -> Figure:
    groups = summary.select("group_index", "group_id").unique().sort("group_index")["group_id"]
    og = summary.filter(pl.col("og_rank") == rank).row(0, named=True)
    name_font = FontProperties(size=9, weight="bold")
    tick_font = FontProperties(size=7)
    measure = TextToPath().get_text_width_height_descent
    group_width = max(.31, (max(measure(g, tick_font, ismath=False)[0] for g in groups) + 6) / 72)
    count_labels = [trait_label(trait, rf"$n_{trait}$") for trait in (0, 1)]
    count_width = max(measure(label, tick_font, ismath=False)[0] for label in count_labels)
    left, right = max(.62, (count_width + 12) / 72), .14
    legend_labels = [trait_label(trait, f"{trait_name}: {trait}") for trait in [0, 1]]
    legend_width = max(1.25, (sum(measure(label, tick_font, ismath=False)[0]
                                  for label in legend_labels) + 32) / 72)
    name = " ".join((og["orthogroup_annotation"] or "").split())
    title = f"{name} ({og['orthogroup']})" if name else og["orthogroup"]
    # A long word or ID still has a place on the same page as the legend.
    longest_word = max(measure(word, name_font, ismath=False)[0] for word in title.split())
    width = max(5.0, len(groups) * group_width + left + right,
                longest_word / 72 + left + right + legend_width)
    plot_width = width - left - right
    title = _wrap_title(title, name_font, (plot_width - legend_width) * 72)
    # Reserve two count rows between the title and the plot.
    header_height = .39 + .16 * len(title.splitlines())
    plot_height = 1.75
    height = .13 + header_height + plot_height + .52
    fig = plt.figure(figsize=(width, height), facecolor="white")
    handles = [
        Line2D([], [], marker="o", ms=4, lw=0, color=binary_trait_colors()[trait],
               markeredgecolor="none", label=label)
        for trait, label in enumerate(legend_labels)
    ]
    top = height - .13
    fig.legend(handles=handles, ncol=2, frameon=False, loc="upper right",
               bbox_to_anchor=(1 - right/width, top/height), borderaxespad=0,
               fontsize=7, handlelength=.8, handletextpad=.4, columnspacing=.9)
    fig.text(left/width, top/height, title, fontproperties=name_font, va="top",
             color=figure_colors().foreground)
    bottom = top - header_height - plot_height
    ax = fig.add_axes((left/width, bottom/height, plot_width/width, plot_height/height))
    values = points.filter(pl.col("orthogroup") == og["orthogroup"])
    maximum = values["log2_tpm_plus1"].to_numpy().max() if values.height else 0
    upper = max(3., float(maximum) * 1.05)
    ax.set(xlim=(-.5, len(groups)-.5), ylim=(-.34, upper))
    ax.set_xticks(range(len(groups)), groups, fontproperties=tick_font)
    ax.tick_params(axis="x", length=0, pad=3, colors="#303030")
    ax.tick_params(axis="y", labelsize=7, length=2.5, width=.55, colors="#303030")
    ax.set_ylabel(_LOG2_TPM_LABEL, fontsize=8, labelpad=5)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("bottom", "left"):
        ax.spines[spine].set_color(figure_colors().base)
        ax.spines[spine].set_linewidth(.55)
    ticks = MaxNLocator(nbins=4, integer=True).tick_values(0, upper)
    ax.set_yticks([tick for tick in ticks if 0 <= tick <= upper])
    ax.grid(axis="y", color="#e5e5e5", lw=.45)
    ax.set_axisbelow(True)
    for boundary in np.arange(.5, len(groups)-.5):
        ax.axvline(boundary, color="#e5e5e5", lw=.45, zorder=0)

    strata = values.partition_by(["group_index", "label"], as_dict=True)
    for trait, offset in [(0, -.19), (1, .19)]:
        color = binary_trait_colors()[trait]
        count_color = color
        count_y = 13 - trait * 8
        count_transform = offset_copy(ax.get_xaxis_transform(), fig=fig,
                                      y=count_y, units="points")
        count_key = offset_copy(ax.transAxes, fig=fig, x=-5, y=count_y, units="points")
        ax.text(0, 1, count_labels[trait], transform=count_key,
                ha="right", va="bottom", fontsize=6.5, color=count_color)
        for i in range(len(groups)):
            part = strata.get((i, trait))
            n = part.height if part is not None else 0
            ax.text(i, 1, str(n), transform=count_transform, ha="center", va="bottom",
                    fontsize=6.5, color=count_color if n else figure_colors().histogram)
            if part is None:
                continue
            y = part["log2_tpm_plus1"].to_numpy()
            if n >= 3:
                line = {"color": color, "linewidth": .65}
                ax.boxplot([y], positions=[i+offset], widths=.29, manage_ticks=False,
                           patch_artist=True, showfliers=False, zorder=2,
                           boxprops={"facecolor": to_rgba(color, .13), "edgecolor": color,
                                     "linewidth": .65},
                           medianprops={"color": figure_colors().foreground,
                                        "linewidth": .8, "zorder": 4},
                           whiskerprops=line, capprops=line)
            ax.scatter(part["plot_x"], y, s=6 if n < 45 else 4, color=color,
                       alpha=.69 if n < 45 else .48, edgecolors="none", zorder=3)
    fig.text((left + plot_width/2)/width, .14/height, split_group_label(), ha="center",
             va="bottom", fontsize=8)
    return fig


def _heatmap_figure(summary: pl.DataFrame, *, trait_name: str = "Trait") -> Figure:
    ogs = summary.unique("og_rank", maintain_order=True).sort("og_rank")
    context = summary.select("group_index", "group_id", "trait", "n_total").unique().sort(
        "group_index", "trait")
    labels = [(textwrap.fill(" ".join((r["orthogroup_annotation"] or "").split()), 32,
                            break_long_words=False, break_on_hyphens=False) + "\n"
               if r["orthogroup_annotation"] else "") + f"({r['orthogroup']})"
              for r in ogs.iter_rows(named=True)]
    fig = plt.figure()
    canvas = cast(Any, FigureCanvasAgg(fig))
    renderer = canvas.get_renderer()
    probes = [fig.text(0, 0, label, fontsize=7.2) for label in labels]
    header = max(t.get_window_extent(renderer).width for t in probes)/fig.dpi + .4
    column = max(.54, max(t.get_window_extent(renderer).height for t in probes)/fig.dpi + .13)
    for t in probes:
        t.remove()
    group_heading = split_group_label(short=True)
    probes = [fig.text(0, 0, g, fontsize=8)
              for g in [group_heading, *context["group_id"].unique()]]
    group_width = max(t.get_window_extent(renderer).width for t in probes)/fig.dpi
    for t in probes:
        t.remove()
    heading = trait_heading(trait_name)
    trait_probes = [fig.text(0, 0, label, fontsize=8)
                    for label in [heading, trait_label(0), trait_label(1)]]
    trait_width = max(t.get_window_extent(renderer).width for t in trait_probes) / fig.dpi
    trait_extra = max(0., trait_width - .30 + .06)
    for probe in trait_probes:
        probe.remove()
    metadata_width = max(1.6, group_width + 1.25) + trait_extra
    matrix_width = max(4.5, column*ogs.height)
    height = header + max(.7, context.height*.22) + 1.15
    width = metadata_width + matrix_width + .5
    fig.set_size_inches(width, height)
    grid = fig.add_gridspec(1, 2, width_ratios=[metadata_width, matrix_width], wspace=.015,
                           left=.025, right=.99, top=1-header/height, bottom=1.1/height)
    meta, ax = fig.add_subplot(grid[0]), fig.add_subplot(grid[1])
    for pane in [meta, ax]:
        pane.set_ylim(context.height, 0)
        pane.set_yticks([])
        for spine in pane.spines.values():
            spine.set_visible(False)
    meta.set(xlim=(0, metadata_width), xticks=[])
    matrix = summary.sort("group_index", "trait", "og_rank")[
        "median_log2_tpm_plus1"].to_numpy().reshape(context.height, ogs.height)
    cmap = plt.get_cmap("viridis").with_extremes(
        bad=figure_colors().missing_expression,
    )
    maximum = max(1, math.ceil(np.nanmax(matrix))) if np.isfinite(matrix).any() else 1
    image = ax.imshow(matrix, cmap=cmap, vmin=0, vmax=maximum,
        extent=(0, ogs.height, context.height, 0), aspect="auto", interpolation="nearest")
    ax.set_xticks(np.arange(ogs.height)+.5, labels, rotation=90, ha="left", va="center",
                  rotation_mode="anchor", fontsize=7.2)
    ax.tick_params(axis="x", top=True, bottom=False, labeltop=True, labelbottom=False,
                   length=0, pad=7)
    for j in range(1, ogs.height):
        ax.axvline(j, color="white", lw=.25)
    for r in range(1, context.height):
        ax.axhline(r, color="white", lw=.25)
    trait_x, n_x = metadata_width - .76 - trait_extra/2, metadata_width - .3
    for r, row in enumerate(context.iter_rows(named=True)):
        if row["trait"] == 0:
            if row["group_index"] % 2 == 0:
                meta.axhspan(r, r+2, color="#f5f5f5", zorder=0)
            meta.text(.02, r+1, row["group_id"], va="center", fontsize=8)
            if r:
                for pane in [meta, ax]:
                    pane.axhline(r, color=figure_colors().histogram, lw=.65)
        color = binary_trait_colors()[row["trait"]]
        meta.add_patch(Rectangle(
            (trait_x-(.3+trait_extra)/2, r+.15), .3+trait_extra, .7, facecolor=color, lw=0,
        ))
        meta.text(trait_x, r+.5, trait_label(row["trait"]), ha="center", va="center",
                  color=_cell_text_color(color), fontsize=7.5)
        meta.text(n_x, r+.5, str(row["n_total"]), ha="center", va="center", fontsize=7.5)
        for missing_index in np.flatnonzero(~np.isfinite(matrix[r])):
            ax.text(missing_index+.5, r+.5, "NA", ha="center", va="center",
                    fontsize=5.5, color="#444444")
    for x, label in [(.02, group_heading), (trait_x, heading), (n_x, "n total")]:
        meta.text(x, -.25, label, ha="left" if x == .02 else "center", va="bottom", fontsize=8)
    cax = fig.add_axes((.30, .40/height, .55, .12/height))
    cbar = fig.colorbar(image, cax=cax, orientation="horizontal")
    cbar.ax.tick_params(labelsize=7, length=2, pad=2)
    cbar.set_label(f"Median {_LOG2_TPM_LABEL}", fontsize=8, labelpad=3)
    return fig


def _contrast_heatmap(summary: pl.DataFrame, *, trait_name: str) -> Figure:
    ogs = summary.unique("og_rank", maintain_order=True).sort("og_rank")
    context = summary.select("group_index", "group_id", "trait", "n_total").unique().sort(
        "group_index", "trait",
    )
    groups = context.unique("group_index", maintain_order=True)["group_id"].to_list()
    matrix = summary.sort("og_rank", "group_index", "trait")[
        "median_log2_tpm_plus1"
    ].to_numpy().reshape(ogs.height, len(groups), 2)
    difference = matrix[:, :, 1] - matrix[:, :, 0]
    limit = max(2, math.ceil(np.abs(difference[np.isfinite(difference)]).max(initial=0)))
    labels = [textwrap.fill(f"{row['orthogroup_annotation']} ({row['orthogroup']})", 42)
              if row["orthogroup_annotation"] else row["orthogroup"]
              for row in ogs.iter_rows(named=True)]
    height = max(2.8, 1.2 + sum(0.22 + .11 * label.count("\n") for label in labels))
    fig = plt.figure(figsize=(max(7.2, 3.3 + .20 * len(groups)), height), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=[.45, height - 1.2], width_ratios=[1, .035])
    meta = fig.add_subplot(grid[0, 0])
    ax = fig.add_subplot(grid[1, 0], sharex=meta)
    cax = fig.add_subplot(grid[1, 1])
    image = ax.pcolormesh(difference, cmap=trait_probability_colormap(),
                          norm=TwoSlopeNorm(vcenter=0, vmin=-limit, vmax=limit),
                          edgecolors="white", linewidth=.4)
    ax.set(xlim=(0, len(groups)), ylim=(ogs.height, 0))
    ax.set_xticks(np.arange(len(groups)) + .5, groups)
    ax.set_yticks(np.arange(ogs.height) + .5, labels, fontsize=7)
    ax.set_xlabel(split_group_label())
    ax.tick_params(length=0)
    for row, col in np.argwhere(~np.isfinite(difference)):
        ax.text(col + .5, row + .5, "NA", ha="center", va="center", fontsize=5.5)
    meta.set_ylim(2, 0)
    meta.set_yticks([.5, 1.5], [
        f"{trait_label(trait, f'{trait_name} = {trait}')} (n)" for trait in (0, 1)
    ])
    meta.tick_params(length=0, labelbottom=False)
    for row in context.iter_rows(named=True):
        meta.text(row["group_index"] + .5, row["trait"] + .5, str(row["n_total"]),
                  ha="center", va="center", fontsize=7, color=binary_trait_colors()[row["trait"]])
    for pane in (ax, meta):
        for spine in pane.spines.values():
            spine.set_visible(False)
    bar = fig.colorbar(image, cax=cax)
    bar.set_label(f"Difference in median {_LOG2_TPM_LABEL} ({trait_label(1)} − {trait_label(0)})")
    return fig


def write_group_trait_expression(
    run_dir: Path, config: AppConfig, predictions: pl.DataFrame, orthogroups: list[str],
    *, annotations: pl.DataFrame | None = None,
    expression_builder: ExpressionMatrixBuilder | None = None,
    render: bool = True,
) -> list[str]:
    """Write CV diagnostics when optional OG-level TPM is available in AA mode."""
    tpm_path = Path(config.dataset.orthogroup_tpm.path)
    if not orthogroups or predictions.is_empty() or not tpm_path.is_file():
        return []
    if "group_id" not in predictions.columns:
        predictions = with_cv_groups(predictions, metadata_path=Path(config.dataset.metadata.path),
            sample_id_col=config.dataset.metadata.sample_id_col,
            group_col=config.dataset.metadata.split_group_col,
        )
    try:
        values = read_og_expression(
            config, predictions["species"].to_list(), orthogroups,
            expression_builder=expression_builder,
        )
    except (CVError, OSError, pl.exceptions.PolarsError) as exc:
        return [f"OG expression figures skipped: {exc}"]
    if values.is_empty():
        return ["OG expression figures skipped: "
                "no selected species/OG coordinates in dataset.orthogroup_tpm.path."]
    formats: tuple[FigureFormat, ...] = tuple(config.report.figures.formats)
    for suffix, population in prediction_figure_populations({"cv": predictions}):
        figure_dir = population_figure_path(run_dir / "cv/figures" / "placeholder", suffix).parent
        table_dir = population_figure_path(run_dir / "cv/tables" / "placeholder", suffix).parent
        table_dir.mkdir(parents=True, exist_ok=True)
        if render:
            figure_dir.mkdir(parents=True, exist_ok=True)
            og_dir = figure_dir / _DISTRIBUTION
            og_dir.mkdir(exist_ok=True)
            # Clear previous diagnostics before regenerating the current outputs.
            for path in [*og_dir.glob("*.svg"), *og_dir.glob("*.pdf"),
                         *(figure_dir / f"{stem}.{ext}" for stem in (_HEATMAP, _CONTRAST_HEATMAP)
                           for ext in ("svg", "pdf"))]:
                path.unlink(missing_ok=True)
            if population["cv"].is_empty():
                write_population_message(
                    og_dir / "no_accepted_species.svg", "No accepted species.", formats=formats,
                )
                write_population_message(
                    figure_dir / f"{_HEATMAP}.svg", "No accepted species.", formats=formats,
                )
        if population["cv"].is_empty():
            for name in ["og_expression_group_trait_summary", "og_expression_species"]:
                (table_dir / f"{name}.tsv").unlink(missing_ok=True)
            continue
        summary, points = expression_tables(values, population["cv"], orthogroups,
                                            annotations=annotations)
        summary.write_csv(table_dir / "og_expression_group_trait_summary.tsv", separator="\t")
        points.write_csv(table_dir / "og_expression_species.tsv", separator="\t")
        if render:
            render_group_trait_expression(summary, points, figure_dir, config)
    return []


def render_group_trait_expression(
    summary: pl.DataFrame, points: pl.DataFrame, figure_dir: Path, config: AppConfig,
) -> None:
    """Render the expression figures from previously constructed summary and point tables."""
    og_dir = figure_dir / _DISTRIBUTION
    og_dir.mkdir(parents=True, exist_ok=True)
    formats = tuple(config.report.figures.formats)
    with use_figure_settings(config.report.figures), plt.rc_context({
        "font.family": "DejaVu Sans", "font.size": 8, "svg.fonttype": "none",
        "pdf.fonttype": 42, "axes.spines.top": False,
        "axes.spines.right": False, "axes.linewidth": .65,
    }):
        ranked_ogs = summary.select("og_rank", "orthogroup").unique(maintain_order=True)
        rank_width = max(2, len(str(ranked_ogs.height)))
        for rank, orthogroup in ranked_ogs.iter_rows():
            fig = _distribution_figure(
                summary, points, rank, trait_name=config.dataset.metadata.trait_state_col,
            )
            og_id = quote(orthogroup, safe="")
            _save_figure(
                fig, og_dir / f"{rank:0{rank_width}d}_{og_id}.svg",
                formats=formats, layout=False,
            )
        fig = _heatmap_figure(summary, trait_name=config.dataset.metadata.trait_state_col)
        _save_figure(fig, figure_dir / f"{_HEATMAP}.svg", formats=formats, layout=False)
        fig = _contrast_heatmap(summary, trait_name=config.dataset.metadata.trait_state_col)
        _save_figure(fig, figure_dir / f"{_CONTRAST_HEATMAP}.svg",
                     formats=formats, layout=False)
