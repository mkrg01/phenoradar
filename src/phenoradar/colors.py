"""Shared colors for PhenoRadar figures."""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Final

from matplotlib.colors import LinearSegmentedColormap

BINARY_TRAIT_COLORS: Final[Mapping[int, str]] = MappingProxyType(
    {0: "#293449", 1: "#00865F"}
)
COEFFICIENT_GROUP_COLORS: Final[Mapping[str, str]] = MappingProxyType({
    "positive": BINARY_TRAIT_COLORS[1],
    "negative": BINARY_TRAIT_COLORS[0],
    "all": "#11678D",
})
MISSING_TRAIT_COLOR: Final = "#CBD0D6"
MISSING_TRAIT_EDGE_COLOR: Final = "#737D89"

CONFUSION_GROUP_ORDER: Final[tuple[str, ...]] = ("TP", "FN", "TN", "FP")
CONFUSION_GROUP_COLORS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "TP": BINARY_TRAIT_COLORS[1],
        "FN": "#AE4980",
        "TN": BINARY_TRAIT_COLORS[0],
        "FP": "#BE5A27",
    }
)
CONFUSION_GROUP_LABELS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "TP": "true positive",
        "FN": "false negative",
        "TN": "true negative",
        "FP": "false positive",
    }
)


def trait_probability_colormap() -> LinearSegmentedColormap:
    colormap = LinearSegmentedColormap.from_list(
        "trait_probability", [BINARY_TRAIT_COLORS[0], "#ffffff", BINARY_TRAIT_COLORS[1]]
    )
    colormap.set_bad(MISSING_TRAIT_COLOR)
    return colormap
