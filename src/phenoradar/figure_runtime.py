"""Scope figure formats and reuse workers across groups of rendering jobs."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from contextlib import AbstractContextManager, contextmanager, nullcontext
from contextvars import ContextVar
from multiprocessing import get_context
from typing import Literal

from phenoradar.colors import use_figure_colors
from phenoradar.config.schema import DEFAULT_FIGURE_FORMATS, FigureFormat, FiguresConfig, TreeAxis
from phenoradar.resource_budget import memory_budget

figure_formats: ContextVar[tuple[FigureFormat, ...]] = ContextVar(
    "figure_formats", default=DEFAULT_FIGURE_FORMATS,
)


@contextmanager
def use_figure_formats(formats: Sequence[FigureFormat]) -> Iterator[None]:
    """Apply a format selection within one run or a spawned rendering job."""
    token = figure_formats.set(tuple(formats))
    try:
        yield
    finally:
        figure_formats.reset(token)


figure_trait_state_labels: ContextVar[dict[int, str] | None] = ContextVar(
    "figure_trait_state_labels", default=None,
)

figure_group_labels: ContextVar[tuple[str, str]] = ContextVar(
    "figure_group_labels", default=("Group", "Group"),
)


@contextmanager
def use_group_labels(labels: tuple[str, str]) -> Iterator[None]:
    token = figure_group_labels.set(labels)
    try:
        yield
    finally:
        figure_group_labels.reset(token)


def split_group_label(*, short: bool = False, held_out: bool = False) -> str:
    long_label, short_label = figure_group_labels.get()
    if held_out:
        return f"Held-out {short_label.lower()}"
    return short_label if short else long_label


@contextmanager
def use_trait_state_labels(labels: dict[int, str] | None) -> Iterator[None]:
    token = figure_trait_state_labels.set(labels)
    try:
        yield
    finally:
        figure_trait_state_labels.reset(token)


figure_tree_axis: ContextVar[TreeAxis] = ContextVar("figure_tree_axis", default="default")


@contextmanager
def use_tree_axis(mode: TreeAxis) -> Iterator[None]:
    token = figure_tree_axis.set(mode)
    try:
        yield
    finally:
        figure_tree_axis.reset(token)


@contextmanager
def use_figure_settings(settings: FiguresConfig, *, amino_acid: bool = False) -> Iterator[None]:
    # Match AA evidence panels on systems whose default Arial lacks subscript digits.
    labels = getattr(settings, "trait_state_labels", None)
    font: AbstractContextManager[None] = nullcontext()
    if amino_acid and labels and any(not label.isascii() for label in labels.values()):
        from matplotlib import rc_context

        font = rc_context({"font.family": "DejaVu Sans"})
    long_label = settings.group_display_name or "Group"
    short_label = settings.group_short_display_name or long_label
    with (
        font,
        use_figure_formats(settings.formats),
        use_trait_state_labels(labels),
        use_group_labels((long_label, short_label)),
        use_tree_axis(getattr(settings, "tree_axis", "default")),
        use_figure_colors(getattr(settings, "colors", None)),
    ):
        yield


def trait_label(state: int, fallback: str | None = None) -> str:
    """Return the display name for a binary state, retaining the default wording if unset."""
    labels = figure_trait_state_labels.get()
    return labels.get(state, str(state)) if labels is not None else (
        str(state) if fallback is None else fallback
    )


def trait_heading(default: str, named: str = "Trait") -> str:
    return named if figure_trait_state_labels.get() is not None else default


def probability_heading() -> str:
    """Compact probability label for figure columns and legends."""
    return trait_heading("Probability", f"{trait_label(1)} probability")


def probability_axis_label(
    source: Literal["phylogeny", "expression", "amino_acid"] | None = None,
) -> str:
    """Identify the positive state on probability axes when display names are configured."""
    positive = trait_label(1)
    if source is None:
        return trait_heading("Predicted probability", f"Predicted probability of {positive}")
    if source == "amino_acid":
        return trait_heading(
            "Probability from amino acids", f"{positive} probability from amino acids"
        )
    default_source = "gene expression" if source == "expression" else source
    return trait_heading(
        f"Probability from {default_source}", f"{positive} probability from {source}"
    )


# Include headroom over the measured memory footprint of a PDF process.
_CANDIDATE_PDF_WORKER_BYTES = 1536 * 1024**2


def candidate_pdf_worker_count(parallel_workers: int, pdf_count: int) -> int:
    """Limit candidate PDF rendering by CPUs, jobs, and available memory."""
    limit = min(max(1, int(parallel_workers)), pdf_count)
    if limit <= 1:
        return limit
    memory_workers = memory_budget() * 4 // (5 * _CANDIDATE_PDF_WORKER_BYTES)
    return max(1, min(limit, memory_workers))


class FigureWorkers:
    """Lazily start one bounded pool and release it at the end of figure generation."""

    def __init__(self, max_workers: int) -> None:
        self._max_workers = max(1, int(max_workers))
        self._executor: ProcessPoolExecutor | None = None

    @property
    def max_workers(self) -> int:
        return self._max_workers

    def executor(self) -> ProcessPoolExecutor:
        if self._executor is None:
            self._executor = ProcessPoolExecutor(
                max_workers=self._max_workers, mp_context=get_context("spawn")
            )
        return self._executor

    def __enter__(self) -> FigureWorkers:
        return self

    def __exit__(self, _exc_type: object, _exc: object, _traceback: object) -> None:
        self.close()

    def close(self) -> None:
        """Release the pool so another rendering stage can use the slots."""
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None
