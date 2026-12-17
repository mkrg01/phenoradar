"""Publication plots for signed orthogroup GO enrichment."""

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
from matplotlib.ticker import MaxNLocator

from phenoradar.config.schema import FigureFormat

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from phenoradar.go_enrichment import GOTest
    from phenoradar.go_ontology import GOTerm

_MAX_DISPLAY_TERMS = 12
_FIGURE_WIDTH = 180 / 25.4
_AXIS_COLOR = "#29343C"
_SIGN_COLORS = {"positive": "#A33B4B", "negative": "#326589"}
_P_VALUE_CMAP = LinearSegmentedColormap.from_list(
    "adjusted_p_blue",
    ["#C4DCEB", "#73A8CB", "#3676A3", "#163F62"],
)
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
    terms: dict[str, GOTerm],
) -> tuple[list[str], list[float], float]:
    labels = [fill(terms[term].name, 43) for term in term_ids]
    centers: list[float] = []
    height = 0.0
    for label in labels:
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
    shown: list[GOTest],
    terms: dict[str, GOTerm],
    fdr: float,
    color_max: float,
    area_per_og: float,
    formats: list[FigureFormat],
) -> None:
    labels, centers, height = _term_rows([test.go_id for test in shown], terms)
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
        cmap=_P_VALUE_CMAP,
        vmin=0,
        vmax=color_max,
        edgecolors=[_AXIS_COLOR if test.adjusted_p_value < fdr else "none" for test in shown],
        linewidths=0.65,
        zorder=3,
    )
    _set_term_axis(ax, labels, centers, height)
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
    sizes = sorted({hits[0], hits[len(hits) // 2], hits[-1]})
    size_legend = legend_ax.legend(
        handles=[
            Line2D(
                [],
                [],
                linestyle="none",
                marker="o",
                color="#5C7283",
                label=str(size),
                markersize=sqrt(area_per_og * size),
            )
            for size in sizes
        ],
        title="Selected OGs",
        alignment="left",
        loc="center left",
        ncols=len(sizes),
        frameon=False,
        handletextpad=0.3,
        columnspacing=1.0,
        borderaxespad=0,
    )
    legend_ax.add_artist(size_legend)
    threshold = Line2D(
        [],
        [],
        linestyle="none",
        marker="o",
        markersize=5.5,
        markerfacecolor="white",
        markeredgecolor=_AXIS_COLOR,
        markeredgewidth=0.65,
        label=f"BH-adjusted $P$ < {fdr:g}",
    )
    legend_ax.legend(
        handles=[threshold],
        loc="center right",
        frameon=False,
        handletextpad=0.4,
        borderaxespad=0,
    )
    _save(fig, destination, formats)


def plot_scopes(
    scopes: list[tuple[Path, list[GOTest]]],
    terms: dict[str, GOTerm],
    fdr: float,
    formats: list[FigureFormat],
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
                    else "No testable GO terms."
                )
                _empty_plot(destination, label, formats)
                continue
            _plot_scope(destination, shown, terms, fdr, color_max, area_per_og, formats)


def plot_fold_summary(
    destination: Path,
    sign: str,
    summary: list[tuple[str, int, int, float]],
    terms: dict[str, GOTerm],
    n_folds: int,
    formats: list[FigureFormat],
) -> None:
    shown = [row for row in summary if row[1] > 0][:_MAX_DISPLAY_TERMS]
    with rc_context(_FIGURE_STYLE):
        if not shown:
            _empty_plot(destination, "No GO terms passed the FDR threshold.", formats)
            return

        labels, centers, height = _term_rows([row[0] for row in shown], terms)
        fig = _figure(max(1.5, height + 0.44))
        ax = fig.subplots()
        _set_term_axis(ax, labels, centers, height)
        ax.barh(centers, [row[1] for row in shown], color=_SIGN_COLORS[sign], height=0.13)
        ax.grid(axis="x")
        for position, (_, significant, tested, _) in zip(centers, shown, strict=True):
            inside = significant > n_folds * 0.85
            ax.annotate(
                f"{significant}/{tested}",
                (significant, position),
                xytext=(-3 if inside else 3, 0),
                textcoords="offset points",
                ha="right" if inside else "left",
                va="center",
                color="white" if inside else _AXIS_COLOR,
                fontsize=7,
            )
        ax.set_xlim(0, n_folds)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
        ax.set_xlabel("Significant CV folds")
        _save(fig, destination, formats)
