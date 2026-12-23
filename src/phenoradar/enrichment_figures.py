"""Publication plots for signed orthogroup enrichment."""

from __future__ import annotations

from math import ceil, log10, sqrt
from pathlib import Path
from textwrap import fill
from typing import TYPE_CHECKING

from matplotlib import rc_context
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.layout_engine import ConstrainedLayoutEngine
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator, NullLocator

from phenoradar.colors import coefficient_group_colors, figure_colors
from phenoradar.config.schema import CoefficientGroup, FigureFormat

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from phenoradar.orthogroup_enrichment import EnrichmentTest

_MAX_DISPLAY_TERMS = 12
_FIGURE_WIDTH = 180 / 25.4
_AXIS_COLOR = "#29343C"
_FIGURE_STYLE = {
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "svg.hashsalt": "phenoradar-go",
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7.5,
    "text.color": _AXIS_COLOR,
    "axes.labelsize": 8,
    "axes.labelcolor": _AXIS_COLOR,
    "axes.edgecolor": _AXIS_COLOR,
    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "xtick.color": _AXIS_COLOR,
    "ytick.color": _AXIS_COLOR,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7.5,
    "xtick.major.size": 2.5,
    "xtick.major.width": 0.6,
    "legend.fontsize": 7,
    "legend.title_fontsize": 7,
    "grid.color": "#E2E7EB",
    "grid.linewidth": 0.45,
}


def _figure(height: float) -> Figure:
    return Figure(
        figsize=(_FIGURE_WIDTH, height),
        layout=ConstrainedLayoutEngine(w_pad=0.085, h_pad=0.055, hspace=0.03),
    )


def _save(fig: Figure, destination: Path, formats: list[FigureFormat]) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    for extension in formats:
        metadata: dict[str, str | None] = (
            {"Date": None}
            if extension == "svg"
            else {"Creator": "PhenoRadar", "CreationDate": None, "ModDate": None}
        )
        fig.savefig(destination.with_suffix(f".{extension}"), metadata=metadata)


def _term_rows(
    term_ids: list[str],
    terms: dict[str, str],
) -> tuple[list[str], list[float], float]:
    labels: list[str] = []
    centers: list[float] = []
    height = 0.0
    for term_id in term_ids:
        name = terms[term_id]
        label = fill(f"{name} ({term_id})" if name != term_id else term_id, 43)
        labels.append(label)
        row_height = 0.24 + 0.13 * label.count("\n")
        centers.append(height + row_height / 2)
        height += row_height
    return labels, centers, height


def _set_term_axis(ax: Axes, labels: list[str], centers: list[float], height: float) -> None:
    ax.set_yticks(centers, labels)
    ax.set_ylim(height, 0)
    ax.tick_params(axis="y", length=0, pad=5)
    ax.set_axisbelow(True)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))


def _empty_plot(
    destination: Path,
    label: str,
    formats: list[FigureFormat],
) -> None:
    fig = _figure(1.2)
    ax = fig.subplots()
    ax.set_axis_off()
    ax.text(0.5, 0.5, label, ha="center", va="center", transform=ax.transAxes)
    _save(fig, destination, formats)


def _plot_scope(
    destination: Path,
    shown: list[EnrichmentTest],
    terms: dict[str, str],
    fdr: float,
    color_max: float,
    area_per_og: float,
    formats: list[FigureFormat],
) -> None:
    labels, centers, height = _term_rows([test.term_id for test in shown], terms)
    fig = _figure(max(2.3, height + 0.88))
    grid = fig.add_gridspec(2, 1, height_ratios=[0.43, max(height, 1.42)])
    legend_ax = fig.add_subplot(grid[0])
    legend_ax.set_axis_off()
    ax = fig.add_subplot(grid[1])
    dots = ax.scatter(
        [test.fold_enrichment for test in shown],
        centers,
        c=[-log10(max(test.adjusted_p_value, 1e-300)) for test in shown],
        s=[area_per_og * test.selected_hits for test in shown],
        cmap=LinearSegmentedColormap.from_list(
            "adjusted_p_blue", figure_colors().enrichment_pvalue_scale,
        ),
        vmin=0,
        vmax=color_max,
        edgecolors="none",
        linewidths=0,
        zorder=3,
    )
    _set_term_axis(ax, labels, centers, height)
    for label, test in zip(ax.get_yticklabels(), shown, strict=True):
        if test.adjusted_p_value < fdr:
            label.set_color(figure_colors().enrichment_significant)
    ax.grid(axis="y")
    ax.set_xlim(left=0)
    ax.set_xlabel("Fold enrichment")
    colorbar = fig.colorbar(
        dots,
        ax=ax,
        pad=0.035,
        shrink=0.77,
        aspect=20,
        label=r"$-\log_{10}$(BH-adjusted $P$)",
    )
    colorbar.locator = MaxNLocator(nbins=4, integer=True)
    colorbar.update_ticks()
    colorbar.ax.spines["outline"].set_linewidth(0.45)

    hits = sorted({test.selected_hits for test in shown})
    sizes = hits if len(hits) <= 5 else [hits[0], hits[len(hits) // 2], hits[-1]]
    legend_ax.legend(
        handles=[
            Line2D(
                [],
                [],
                linestyle="none",
                marker="o",
                color="#5C7283",
                markeredgewidth=0,
                label=str(size),
                markersize=sqrt(area_per_og * size),
            )
            for size in sizes
        ],
        title="Selected OGs" if len(sizes) == len(hits) else "Selected OGs (size scale)",
        alignment="left",
        loc="center left",
        ncols=len(sizes),
        frameon=False,
        handletextpad=0.3,
        columnspacing=1.0,
        borderaxespad=0,
    )
    legend_ax.text(
        1, 0.5, f"BH-adjusted $P$ < {fdr:g}",
        transform=legend_ax.transAxes,
        ha="right",
        va="center",
        color=figure_colors().enrichment_significant,
        fontsize=7,
    )
    _save(fig, destination, formats)


def plot_scopes(
    scopes: list[tuple[Path, list[EnrichmentTest]]],
    terms: dict[str, str],
    fdr: float,
    formats: list[FigureFormat],
    *,
    term_kind: str,
) -> None:
    """Draw signed reports with the same count and significance scales in every scope."""
    panels = [
        (destination, tests, [test for test in tests if test.selected_hits][:_MAX_DISPLAY_TERMS])
        for destination, tests in scopes
    ]
    max_count = max((test.selected_hits for _, _, shown in panels for test in shown), default=1)
    min_p = min((test.adjusted_p_value for _, _, shown in panels for test in shown), default=1.0)
    color_max = max(2, ceil(-log10(max(min_p, 1e-300))))
    area_per_og = min(20.0, 121.0 / max_count)
    with rc_context(_FIGURE_STYLE):
        for destination, tests, shown in panels:
            if not shown:
                label = (
                    "No selected OGs matched the tested terms."
                    if tests
                    else f"No testable {term_kind}."
                )
                _empty_plot(destination, label, formats)
                continue
            _plot_scope(destination, shown, terms, fdr, color_max, area_per_og, formats)


def plot_fold_summary(
    destination: Path,
    group: CoefficientGroup,
    summary: list[tuple[str, int, int, float]],
    terms: dict[str, str],
    n_folds: int,
    formats: list[FigureFormat],
    *,
    term_kind: str,
) -> None:
    shown = [row for row in summary if row[1] > 0][:_MAX_DISPLAY_TERMS]
    with rc_context(_FIGURE_STYLE):
        if not shown:
            _empty_plot(destination, f"No {term_kind} passed the FDR threshold.", formats)
            return

        labels, centers, height = _term_rows([row[0] for row in shown], terms)
        fig = _figure(height + 0.44)
        ax = fig.subplots()
        _set_term_axis(ax, labels, centers, height)
        ax.barh(
            centers, [row[1] for row in shown],
            color=coefficient_group_colors()[group], height=0.13,
        )
        ax.grid(axis="x")
        for position, (_, significant, tested, _) in zip(centers, shown, strict=True):
            ax.annotate(
                f"{significant}/{tested}",
                (significant, position),
                xytext=(3, 0),
                textcoords="offset points",
                ha="left",
                va="center",
                color=_AXIS_COLOR,
                fontsize=7,
                annotation_clip=False,
            )
        ax.set_xlim(0, n_folds)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
        ax.set_xlabel("CV folds with significant enrichment")
        _save(fig, destination, formats)


def plot_enrichment_summary(
    destination: Path,
    cv_results: dict[CoefficientGroup, dict[str, list[EnrichmentTest]]],
    final_results: dict[CoefficientGroup, list[EnrichmentTest]],
    final_counts: dict[CoefficientGroup, dict[str, int]],
    terms: dict[str, str], fdr: float, formats: list[FigureFormat],
) -> None:
    """Show the union of significant bins in CV or the final model, with exact OG counts."""
    with rc_context(_FIGURE_STYLE):
        rows = []
        for group, results in cv_results.items():
            final = {test.term_id: test for test in final_results[group]}
            significant = {term: sum(test.adjusted_p_value < fdr for test in tests)
                           for term, tests in results.items()}
            shown = {term for term, n in significant.items() if n} | {
                term for term, test in final.items() if test.adjusted_p_value < fdr
            }
            for term in sorted(shown, key=lambda t: (-significant.get(t, 0),
                    final[t].adjusted_p_value if t in final else 1., t)):
                rows.append((group, term, final.get(term), significant.get(term, 0),
                             len(results.get(term, [])), final_counts[group].get(term, 0)))
        if not rows:
            _empty_plot(destination, "No MapMan bins passed the FDR threshold.", formats)
            return
        labels, centers, height = _term_rows([row[1] for row in rows], terms)
        fig = _figure(max(2.6, height + 1.2 + .25 * len({row[0] for row in rows})))
        left, right = fig.subplots(1, 2, sharey=True, gridspec_kw={"width_ratios": [1.15, 1]})
        # Add a small heading band at each coefficient-group boundary.
        offset = 0.0
        previous = None
        ticks, tick_labels, tick_colors = [], [], []
        group_colors = coefficient_group_colors()
        significant_color = figure_colors().enrichment_significant
        for index, (row, label) in enumerate(zip(rows, labels, strict=True)):
            if row[0] != previous:
                ticks.append(centers[index] + offset)
                tick_labels.append(f"{row[0].capitalize()} coefficients")
                tick_colors.append(group_colors[row[0]])
                offset += .25
                previous = row[0]
            centers[index] += offset
            ticks.append(centers[index])
            tick_labels.append(label)
            test = row[2]
            tick_colors.append(significant_color if test is not None and test.adjusted_p_value < fdr
                               else _AXIS_COLOR)
        left.set_yticks(ticks, tick_labels)
        for label, color in zip(left.get_yticklabels(), tick_colors, strict=True):
            label.set_color(color)
            if label.get_text().endswith(" coefficients"):
                label.set_fontweight("bold")
        left.set_ylim(height + offset, 0)
        maximum = max((row[2].fold_enrichment for row in rows if row[2] is not None), default=1.)
        minimum = min((row[2].fold_enrichment for row in rows
                       if row[2] is not None and row[2].fold_enrichment > 0), default=1.)
        floor = min(.5, minimum / 2)
        if any(row[2] is not None and row[2].fold_enrichment == 0 for row in rows):
            left.set_xscale("symlog", linthresh=floor)
            left.set_xlim(0, max(2., maximum * 3))
        else:
            left.set_xscale("log")
            left.set_xlim(min(.9, minimum * .8), max(2., maximum * 3))
        left.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        left.xaxis.set_minor_locator(NullLocator())
        left.axvline(1, color=figure_colors().threshold, ls="--", lw=.65)
        for y, row in zip(centers, rows, strict=True):
            group, _, test, significant_count, tested, count = row
            color = group_colors[group]
            if test is not None:
                left.scatter(test.fold_enrichment, y, s=35, edgecolors=color,
                             facecolors=color if test.adjusted_p_value < fdr else "white",
                             linewidths=1.1, zorder=3)
                left.annotate(f"{count} OG{'s' if count != 1 else ''}", (test.fold_enrichment, y),
                              xytext=(5, 0), textcoords="offset points", va="center", fontsize=7)
            else:
                left.text(.02, y, f"NA ({count} OG{'s' if count != 1 else ''})",
                          transform=left.get_yaxis_transform(), va="center", fontsize=7)
            if tested:
                percent = significant_count / tested * 100
                right.barh(y, percent, height=.14, color=color)
                right.text(percent + 2, y, f"{significant_count}/{tested}", va="center", fontsize=7)
            else:
                right.text(2, y, "NA", va="center", fontsize=7)
        left.set(title="Final model", xlabel="Fold enrichment")
        right.set(title="Cross-validation", xlabel="Significant CV folds (%)", xlim=(0, 120))
        right.set_xticks([0, 25, 50, 75, 100])
        right.tick_params(axis="y", labelleft=False)
        for ax in (left, right):
            ax.tick_params(axis="y", length=0)
            ax.grid(axis="x")
            ax.set_axisbelow(True)
        # Titles above the axes leave a separate band for the significance legend.
        legend = fig.legend(handles=[
            Line2D([], [], marker="o", color=_AXIS_COLOR, ls="none",
                   label=f"BH-adjusted $P < {fdr:g}$"),
            Line2D([], [], marker="o", markerfacecolor="white", markeredgecolor=_AXIS_COLOR,
                   ls="none", label=rf"BH-adjusted $P \geq {fdr:g}$"),
        ], loc="outside upper right", frameon=False, ncols=2)
        legend.get_texts()[0].set_color(significant_color)
        _save(fig, destination, formats)
