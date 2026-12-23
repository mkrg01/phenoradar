"""Shared, configurable colors for PhenoRadar figures."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from types import MappingProxyType
from typing import Final

import matplotlib
from matplotlib.colors import Colormap, LinearSegmentedColormap

from phenoradar.config.schema import FigureColorsConfig

_DEFAULT_COLORS = FigureColorsConfig()
_figure_colors: ContextVar[FigureColorsConfig] = ContextVar(
    "figure_colors", default=_DEFAULT_COLORS,
)


def figure_colors() -> FigureColorsConfig:
    return _figure_colors.get()


@contextmanager
def use_figure_colors(colors: FigureColorsConfig | None) -> Iterator[None]:
    palette = colors if colors is not None else _DEFAULT_COLORS
    token = _figure_colors.set(palette)
    try:
        with matplotlib.rc_context({
            "axes.edgecolor": palette.foreground,
            "grid.color": palette.grid,
        }):
            yield
    finally:
        _figure_colors.reset(token)


def binary_trait_colors() -> dict[int, str]:
    palette = figure_colors()
    return {0: palette.trait_0, 1: palette.trait_1}


def coefficient_group_colors() -> dict[str, str]:
    palette = figure_colors()
    return {"positive": palette.trait_1, "negative": palette.trait_0,
            "all": palette.all_coefficients}


def confusion_group_colors() -> dict[str, str]:
    palette = figure_colors()
    return {"TP": palette.trait_1, "FN": palette.false_negative,
            "TN": palette.trait_0, "FP": palette.false_positive}


# Retain the default palette for callers that explicitly need the standard colors.
BINARY_TRAIT_COLORS: Final[Mapping[int, str]] = MappingProxyType(binary_trait_colors())
COEFFICIENT_GROUP_COLORS: Final[Mapping[str, str]] = MappingProxyType(coefficient_group_colors())
MISSING_TRAIT_COLOR: Final = _DEFAULT_COLORS.unclassified
MISSING_TRAIT_EDGE_COLOR: Final = _DEFAULT_COLORS.unclassified_edge
CONFUSION_GROUP_COLORS: Final[Mapping[str, str]] = MappingProxyType(confusion_group_colors())

CONFUSION_GROUP_ORDER: Final[tuple[str, ...]] = ("TP", "FN", "TN", "FP")
CONFUSION_GROUP_LABELS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "TP": "true positive",
        "FN": "false negative",
        "TN": "true negative",
        "FP": "false positive",
    }
)


def trait_probability_colormap() -> LinearSegmentedColormap:
    palette = figure_colors()
    colormap = LinearSegmentedColormap.from_list(
        "trait_probability", [palette.trait_0, palette.probability_midpoint, palette.trait_1],
    )
    colormap.set_bad(palette.unclassified)
    return colormap


def sequential_heatmap_colormap(name: str) -> LinearSegmentedColormap:
    return LinearSegmentedColormap.from_list(name, figure_colors().sequential_heatmap)


def configured_colormap(name: str) -> Colormap:
    palette = figure_colors()
    stops = {"viridis": palette.expression_scale, "coolwarm": palette.zscore_scale}.get(name)
    return (LinearSegmentedColormap.from_list(name, stops) if stops is not None
            else matplotlib.colormaps[name])
