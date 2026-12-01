from collections.abc import Iterator

import pytest


@pytest.fixture
def svg_figures() -> Iterator[None]:
    from phenoradar.figure_runtime import use_figure_formats

    with use_figure_formats(("svg",)):
        yield
