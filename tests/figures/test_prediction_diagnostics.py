from pathlib import Path

import numpy as np
import polars as pl
import pytest
from matplotlib.colors import to_hex
from matplotlib.figure import Figure

from phenoradar import figures
from phenoradar.amino_acid_diagnostics import write_frequency_by_confusion
from phenoradar.colors import (
    binary_trait_colors,
    coefficient_group_colors,
    configured_colormap,
    confusion_group_colors,
    figure_colors,
    trait_probability_colormap,
)
from phenoradar.config.schema import FigureColorsConfig, FiguresConfig
from phenoradar.figure_runtime import use_figure_formats, use_figure_settings, use_trait_labels


@pytest.mark.usefixtures("svg_figures")
def test_cv_and_external_diagnostics_share_populations_and_counts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cv = pl.DataFrame(
        {
            "species": ["tn", "fp", "fn", "tp"],
            "label": [0, 0, 1, 1],
            "prob": [0.0, 0.8, 0.2, 1.0],
            "decision_status": ["accepted", "abstained", "abstained", "accepted"],
        }
    )
    original = cv.clone()
    rendered: dict[Path, Figure] = {}
    save = figures._save_figure

    def record(fig: Figure, path: Path, **kwargs) -> None:
        rendered[path] = fig
        save(fig, path, **kwargs)

    monkeypatch.setattr(figures, "_save_figure", record)
    for name, data, label in [
        ("cv", cv, "label"),
        ("external", cv.rename({"label": "true_label"}), "true_label"),
    ]:
        figures._prediction_confusion_matrix(data, tmp_path / f"{name}_matrix.svg", label_col=label)
        for subdir, expected in [
            ("", [[50, 50], [50, 50]]),
            ("accepted_only", [[100, 0], [0, 100]]),
        ]:
            matrix = rendered[tmp_path / subdir / f"{name}_matrix.svg"].axes[0].images[0]
            np.testing.assert_array_equal(matrix.get_array(), expected)
            assert not list(tmp_path.rglob("*.caption.txt"))
            matrix_path = tmp_path / subdir / f"{name}_matrix.svg"
            assert "Threshold p" not in matrix_path.read_text()
    assert cv.equals(original)


def test_expression_and_frequency_share_layout_counts_and_species_values(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    predictions = pl.DataFrame(
        {"species": list("abcd"), "label": [0, 0, 1, 1], "prob": [0.1, 0.9, 0.1, 0.9]}
    )
    tables = tmp_path / "cv/tables"
    tables.mkdir(parents=True)
    feature = '["OG1",2,"A"]'
    pl.DataFrame(
        {"species": list("abcd"), "feature": [feature] * 4, "frequency": [0.0, 0.2, 0.4, None]}
    ).write_csv(tables / "top_amino_acid_frequencies.tsv", separator="\t")
    rendered: dict[Path, Figure] = {}
    save = figures._save_figure

    def record(fig: Figure, path: Path, **kwargs) -> None:
        rendered[path] = fig
        save(fig, path, **kwargs)

    monkeypatch.setattr(figures, "_save_figure", record)
    expression_path = tmp_path / "expression.svg"
    with use_figure_formats(("svg", "pdf")):
        write_frequency_by_confusion(tmp_path, predictions, 1)
        figures._top_feature_expression_by_confusion(
            oof_predictions=predictions,
            top_feature_expression=pl.DataFrame(
                {"species": list("abcd"), "feature": ["OG1"] * 4, "tpm": [0.0, 3.0, 15.0, None]}
            ),
            feature_importance=pl.DataFrame({"feature": ["OG1"], "importance_mean": [1.0]}),
            coefficients=pl.DataFrame(
                {"feature": ["OG1"], "coef_mean": [1.0], "method": ["coef_signed"]}
            ),
            out_path=expression_path,
        )
    frequency = rendered[tmp_path / "cv/figures/amino_acid_frequency_by_confusion.svg"]
    expression = rendered[expression_path]
    assert tuple(frequency.get_size_inches()) == tuple(expression.get_size_inches())
    for fig, expected in [(frequency, [0.4, 0.0, 0.2]), (expression, [4.0, 0.0, 2.0])]:
        axis = fig.axes[0]
        assert [tick.get_text() for tick in axis.get_xticklabels()] == [
            "TP\n0",
            "FN",
            "TN",
            "FP",
        ]
        # TP is missing; the remaining values must move with their actual group.
        np.testing.assert_array_equal(
            [points.get_offsets()[0, 0] for points in axis.collections], [2.0, 3.0, 4.0]
        )
        np.testing.assert_allclose(
            [points.get_offsets()[0, 1] for points in axis.collections], expected
        )
    assert expression_path.with_suffix(".pdf").exists()


def test_distribution_artwork_shares_layout_without_caption_sidecars(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    predictions = pl.DataFrame({"species": ["sp1"], "label": [1], "prob": [0.7]})
    path = tmp_path / "distribution.svg"
    saved: list[tuple[Figure, Path]] = []
    savefig = Figure.savefig

    def record(fig: Figure, filename: Path, **kwargs) -> None:
        saved.append((fig, filename))
        savefig(fig, filename, **kwargs)

    monkeypatch.setattr(Figure, "savefig", record)
    with use_figure_formats(("svg", "pdf")):
        figures._write_feature_values_by_confusion(
            values=pl.DataFrame({"species": ["sp1"], "feature": ["OG1"], "value": [0.0]}),
            predictions=predictions,
            features=["OG1"],
            out_path=path,
            value_label="Residue frequency",
        )
    assert [filename for _, filename in saved] == [path, path.with_suffix(".pdf")]
    assert saved[0][0] is saved[1][0]
    svg = path.read_text()
    assert "Classification outcome" in svg
    assert "n=1/1" not in svg
    for text in ["Missing values", "available / total", "1.5 IQR", "p &gt;="]:
        assert text not in svg
    assert not path.with_suffix(".caption.txt").exists()
    assert path.with_suffix(".pdf").exists()

@pytest.mark.usefixtures("svg_figures")
def test_custom_trait_labels_reach_parallel_confusion_figures(tmp_path: Path) -> None:
    predictions = pl.DataFrame({
        "species": ["a", "b"], "label": [0, 1], "prob": [0.1, 0.9],
    })
    jobs = [
        (name, figures._prediction_confusion_matrix,
         (predictions, tmp_path / f"{name}.svg"), {"label_col": "label"}, False)
        for name in ("cv", "test")
    ]
    with use_trait_labels({0: "C₃", 1: "C₄"}):
        assert not figures._run_figure_jobs(jobs, parallel_workers=2)
    for name in ("cv", "test"):
        svg = (tmp_path / f"{name}.svg").read_text()
        assert "C₃" in svg and "C₄" in svg
    figures._prediction_confusion_matrix(predictions, tmp_path / "default.svg", label_col="label")
    assert "C₃" not in (tmp_path / "default.svg").read_text()


def test_custom_group_labels_and_colors_reach_parallel_fold_figures(tmp_path: Path) -> None:
    predictions = pl.DataFrame({
        "species": ["a", "b", "c", "d"], "label": [0, 1, 0, 1],
        "prob": [0.1, 0.9, 0.2, 0.8], "fold_id": ["0", "0", "1", "1"],
    })
    jobs = [
        (name, figures._cv_fold_trait_probability,
         (predictions, tmp_path / f"{name}.svg"), {"fold_groups": {"0": "A", "1": "B"}}, False)
        for name in ("first", "second")
    ]
    settings = FiguresConfig(
        formats=["svg"], group_label="Study site", group_short_label="Site",
        colors=FigureColorsConfig(trait_0="#440099", trait_1="#995500"),
    )
    with use_figure_settings(settings, group_col="phylogenetic_block_id"):
        assert not figures._run_figure_jobs(jobs, parallel_workers=2)
    for name in ("first", "second"):
        svg = (tmp_path / f"{name}.svg").read_text()
        assert "Study site" in svg
        assert "#440099" in svg and "#995500" in svg


def test_figure_palette_tracks_traits_and_restores_defaults() -> None:
    defaults = figure_colors()
    settings = FiguresConfig(colors=FigureColorsConfig(
        trait_0="#440099", trait_1="#995500", unclassified="#123456",
        expression_scale=["#ffffff", "#222222"],
    ))
    with use_figure_settings(settings):
        assert binary_trait_colors() == {0: "#440099", 1: "#995500"}
        assert coefficient_group_colors()["positive"] == "#995500"
        assert confusion_group_colors()["TN"] == "#440099"
        cmap = trait_probability_colormap()
        assert to_hex(cmap(0.0)) == "#440099"
        assert to_hex(cmap(1.0)) == "#995500"
        assert to_hex(cmap(float("nan"))) == "#123456"
        assert to_hex(configured_colormap("viridis")(1.0)) == "#222222"
    assert figure_colors() == defaults
