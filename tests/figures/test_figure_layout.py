"""Layout checks use rendered text extents, so regressions cannot hide in valid SVGs."""

from itertools import combinations
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import polars as pl
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import to_hex
from matplotlib.figure import Figure
from matplotlib.offsetbox import AnnotationBbox
from matplotlib.text import Text

from phenoradar import enrichment_figures, figures
from phenoradar.config.schema import FigureColorsConfig, FiguresConfig
from phenoradar.figure_runtime import (
    split_group_label,
    use_figure_formats,
    use_figure_settings,
    use_trait_state_labels,
)
from phenoradar.phylogenetic_figures import (
    _candidate_scatter,
    _comparison_scatter,
    _tree_comparison,
    write_phylogenetic_figures,
)
from phenoradar.phylogenetic_imputation import PhylogeneticImputationArtifacts


@pytest.fixture
def rendered(monkeypatch: pytest.MonkeyPatch) -> list[Figure]:
    result: list[Figure] = []
    save = figures._save_figure

    def capture(fig: Figure, path: Path, **kwargs) -> None:
        save(fig, path, **kwargs)
        result.append(fig)

    monkeypatch.setattr(figures, "_save_figure", capture)
    monkeypatch.setattr("phenoradar.phylogenetic_figures._save_figure", capture)
    return result


def assert_text_inside_canvas(fig: Figure) -> None:
    # New Matplotlib releases detach the renderer when pyplot closes a figure.
    canvas_agg = FigureCanvasAgg(fig)
    canvas_agg.draw()
    renderer = canvas_agg.get_renderer()
    canvas = fig.bbox.padded(1)
    artists = list(fig.texts)
    for ax in fig.axes:
        artists.extend(ax.texts)
        if ax.axison:
            artists.extend([ax.title, ax._left_title, ax._right_title,
                            ax.xaxis.label, ax.yaxis.label])
            for axis in (ax.xaxis, ax.yaxis):
                for tick in axis._update_ticks():
                    artists.extend([tick.label1, tick.label2])
    for artist in artists:
        if not artist.get_visible() or not artist.get_text():
            continue
        box = Text.get_window_extent(artist, renderer)
        assert canvas.contains(box.x0, box.y0), artist.get_text()
        assert canvas.contains(box.x1, box.y1), artist.get_text()


@pytest.mark.parametrize("selection_rule", ["best", "one_se"])
def test_model_selection_panels_have_separate_label_space(
    tmp_path: Path, rendered: list[Figure], selection_rule: str,
) -> None:
    summary = pl.DataFrame([
        {"fold_id": str(fold), "sample_set_id": 0, "candidate_index": candidate,
         "metric_name": "log_loss", "metric_value_mean": 0.3 + 0.1 * candidate,
         "metric_value_std": 0.03, "n_valid_inner_folds": 3,
         "params_json": '{"C":' + str(10 ** (candidate / 2 - 3)) + '}'}
        for fold in range(5) for candidate in range(4)
    ])
    selected = pl.DataFrame({
        "selection_scope": ["outer_fold"] * 5, "fold_id": [str(fold) for fold in range(5)],
        "sample_set_id": [0] * 5, "candidate_index": [0] * 5, "rank": [1] * 5,
    })
    settings = FiguresConfig(formats=["svg"], colors=FigureColorsConfig(base="#555566"))
    with use_figure_settings(settings):
        figures._model_selection_curve(
            summary, selected, tmp_path / "model_selection_curve.svg",
            max_sample_sets_per_fold=1, selection_rule=selection_rule,
        )
    fig = rendered[-1]
    assert_text_inside_canvas(fig)
    renderer = fig.canvas.get_renderer()
    boxes = [ax.get_tightbbox(renderer) for ax in fig.axes if ax.axison]
    for first, second in combinations(boxes, 2):
        assert not first.overlaps(second)
    assert fig.get_figwidth() <= 7.2
    assert any(text.get_text() == "Best mean" for text in fig.legends[0].get_texts()) == (
        selection_rule == "one_se"
    )
    assert fig._supxlabel.get_text() == r"$\log_{10}(C)$"
    assert fig._supylabel.get_text() == "Mean validation log loss"
    assert all(not ax.get_xlabel() and not ax.get_ylabel() for ax in fig.axes if ax.axison)
    assert not fig._supxlabel.get_window_extent(renderer).overlaps(
        fig.legends[0].get_window_extent(renderer),
    )
    selected = next(handle for handle in fig.legends[0].legend_handles
                    if handle.get_label() == "Selected setting")
    mean = next(handle for handle in fig.legends[0].legend_handles
                if handle.get_label() == "Inner CV mean ± SE")
    assert selected.get_markersize() == 1.5 * mean.get_markersize()
    assert to_hex(selected.get_markerfacecolor()) == "#d55e00"
    assert to_hex(selected.get_markeredgecolor()) == "#ffffff"
    # Rule-specific artists, not just their legend text, must be absent for best.
    for ax in fig.axes:
        if ax.axison:
            assert to_hex(ax.lines[0].get_color()) == "#555566"
            star = next(mark for mark in ax.collections if mark.get_label() == "Selected setting")
            assert to_hex(star.get_facecolor()[0]) == "#d55e00"
            assert to_hex(star.get_edgecolor()[0]) == "#ffffff"
            assert any(line.get_label() == "one-SE threshold" for line in ax.lines) == (
                selection_rule == "one_se"
            )
            assert any(mark.get_label() == "Best mean" for mark in ax.collections) == (
                selection_rule == "one_se"
            )
            assert any(mark.get_label() == "Within one-SE" for mark in ax.collections) == (
                selection_rule == "one_se"
            )
            assert any(len(mark.get_segments()) > 0 for mark in ax.collections
                       if hasattr(mark, "get_segments"))



@pytest.mark.parametrize("parameter_rows", [
    ['{"lambda":1}', '{"lambda":10}', '{"C":1}', '{"C":10}'],
    ['{"lambda":1,"alpha":0.1}', '{"lambda":1,"alpha":0.9}'] * 2,
])
def test_selection_curve_uses_candidate_coordinates_for_mixed_parameter_axes(
    tmp_path: Path, rendered: list[Figure], parameter_rows: list[str],
) -> None:
    summary = pl.DataFrame({
        "fold_id": ["0", "0", "1", "1"], "sample_set_id": [0] * 4,
        "candidate_index": [2, 4, 2, 4], "metric_name": ["mcc"] * 4,
        "metric_value_mean": [0.3, 0.5, 0.4, 0.6], "metric_value_se": [0.02] * 4,
        "params_json": parameter_rows,
    })
    figures._model_selection_curve(
        summary, None, tmp_path / "model_selection_curve.svg", max_sample_sets_per_fold=1,
    )
    assert rendered[-1]._supxlabel.get_text() == "Setting index"
    for ax in rendered[-1].axes:
        if ax.axison:
            assert ax.lines[0].get_xdata().tolist() == [2.0, 4.0]


def test_long_feature_labels_and_colorbar_fit_on_page(
    tmp_path: Path, rendered: list[Figure],
) -> None:
    features = [f"OG{i}" for i in range(12)]
    importance = pl.DataFrame({"feature": features, "importance_mean": [0.1] * 12})
    annotations = pl.DataFrame({
        "feature": features,
        "orthogroup_annotation": [
            "A very long photosynthetic enzyme annotation with multiple domains and cofactors"
        ] * 12,
    })
    by_fold = pl.DataFrame([
        {"fold_id": str(fold), "feature": feature, "importance_mean": 0.1}
        for fold in range(3) for feature in features
    ])
    figures._feature_importance_by_fold_heatmap(
        importance, by_fold, tmp_path / "heatmap.svg", orthogroup_annotations=annotations,
    )
    fig = rendered[-1]
    assert_text_inside_canvas(fig)
    renderer = fig.canvas.get_renderer()
    labels = [label.get_window_extent(renderer) for label in fig.axes[0].get_yticklabels()]
    for first, second in combinations(labels, 2):
        assert not first.overlaps(second)
    assert not fig.axes[0].get_tightbbox(renderer).overlaps(fig.axes[1].get_tightbbox(renderer))
    assert fig.get_figwidth() <= 7.2


def test_metric_row_labels_are_outside_data_panels(tmp_path: Path, rendered: list[Figure]) -> None:
    metrics = pl.DataFrame([
        {"aggregate_scope": scope, "fold_id": fold, "metric": metric, "metric_value": 1.0}
        for scope, fold in [("fold", "1"), ("fold", "2"), ("macro", None), ("pooled", None)]
        for metric in [
            "mcc", "balanced_accuracy", "roc_auc", "average_precision", "brier", "log_loss"
        ]
    ])
    figures._cv_metrics_overview(metrics, tmp_path / "metrics.svg")
    fig = rendered[-1]
    assert_text_inside_canvas(fig)
    renderer = fig.canvas.get_renderer()
    labels = fig.axes[0].get_yticklabels()
    assert [label.get_text() for label in labels] == ["1", "2", "Macro mean", "Pooled"]
    assert len(fig.axes) == 6
    for label in labels:
        box = label.get_window_extent(renderer)
        assert all(not ax.bbox.overlaps(box) for ax in fig.axes)
    for ax in fig.axes[1:]:
        assert not ax.get_yticklabels()


@pytest.mark.parametrize("with_abstention", [False, True])
def test_phylogenetic_probability_comparison_shows_points_and_marginals(
    tmp_path: Path, rendered: list[Figure], with_abstention: bool,
) -> None:
    rows = [
        {"species": f"Long_species_name_with_subspecies_{i}", "phylo_prob": 0.02,
         "prob": 0.98, "prob_difference": 0.96}
        for i in range(10)
    ]
    if with_abstention:
        for i, row in enumerate(rows):
            row["decision_status"] = "abstained" if i == 0 else "accepted"
    rows.append({"species": "missing", "phylo_prob": None, "prob": 0.2,
                 "prob_difference": None})
    artifacts = PhylogeneticImputationArtifacts(comparison=pl.DataFrame(rows))
    _comparison_scatter(artifacts, tmp_path / "phylogeny.svg")
    fig = rendered[-1]
    assert_text_inside_canvas(fig)
    ax, top, right, *legend = fig.axes
    assert len(ax.lines) == 0
    assert not ax.texts
    assert ax.get_xlabel() == "Probability from phylogeny"
    assert ax.get_ylabel() == "Probability from gene expression"
    assert sum(len(points.get_offsets()) for points in ax.collections) == 10
    assert sum(patch.get_height() for patch in top.patches) == 10
    assert sum(patch.get_width() for patch in right.patches) == 10
    assert top.get_yscale() == right.get_xscale() == "log"
    assert bool(legend) == with_abstention
    if with_abstention:
        assert [text.get_text() for text in legend[0].get_legend().get_texts()] == [
            "Accepted", "Abstained",
        ]


def test_positive_candidate_labels_stay_near_right_of_points(
    tmp_path: Path, rendered: list[Figure],
) -> None:
    data = [
        ("Flaveria_anomala_SRR1001", 0.22, 0.986),
        ("Flaveria_brownii_SRR1002", 0.22, 0.980),
        ("Helanthium_bolivianum_SRR1003", 0.003, 0.96),
        ("Phyllospadix_iwatensis_DRR1004", 0.02, 0.952),
        ("Cistanthe_longiscapa_ERR1005", 0.031, 0.940),
        ("Triticum_turgidum-subsp-dicoccum_SRR1006", 0.019, 0.778),
        ("Flaveria_ramosissima_SRR1007", 0.49, 0.894),
        ("arbitrary_id", 0.07, 0.70),
        ("at_phylogenetic_threshold", 0.5, 0.99),
        ("at_model_threshold", 0.1, 0.5),
        ("negative", 0.12, 0.49),
        ("missing", None, 0.9),
        ("nonfinite", float("nan"), 0.95),
    ]
    artifacts = PhylogeneticImputationArtifacts(comparison=pl.DataFrame(
        data, schema=["species", "phylo_prob", "prob"], orient="row",
    ))
    metadata_path = tmp_path / "metadata.tsv"
    metadata_path.write_text("sample\tscientific_name\narbitrary_id\tExample species\n")
    path = tmp_path / "inference/figures/phylogenetic_positive_candidates.svg"
    path.parent.mkdir(parents=True)
    with use_figure_formats(("svg", "pdf")):
        write_phylogenetic_figures(
            artifacts, run_dir=tmp_path, branch_length_mode="unit",
            metadata_path=str(metadata_path), sample_id_col="sample",
        )
    assert path.with_name("model_vs_phylogenetic_probability.pdf").exists()
    fig = rendered[-1]
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    renderer = canvas.get_renderer()
    ax = fig.axes[0]
    points = ax.collections[0].get_offsets()
    expected = {(x, y) for _, x, y in data if x is not None and x < 0.5 <= y}
    assert set(map(tuple, points)) == expected
    labels = [artist for artist in ax.artists if isinstance(artist, AnnotationBbox)]
    assert len(labels) == len(expected)
    boxes = [label.get_window_extent(renderer) for label in labels]
    for box in boxes:
        assert fig.bbox.contains(box.x0, box.y0) and fig.bbox.contains(box.x1, box.y1)
    assert all(not a.overlaps(b) for a, b in combinations(boxes, 2))
    assert all(any(0 < box.x0 - px < 60 * fig.dpi / 72
                   and abs((box.y0 + box.y1) / 2 - py) < 60 * fig.dpi / 72
                   for px, py in ax.transData.transform(points)) for box in boxes)
    text_parts = [[child.get_children()[0] for child in label.offsetbox.get_children()]
                  for label in labels]
    assert any([part.get_text() for part in parts] == ["Example species"] for parts in text_parts)
    trinomial = next(parts for parts in text_parts if len(parts) == 3)
    assert [part.get_text() for part in trinomial] == ["Triticum turgidum ", "subsp. ", "dicoccum"]
    assert [part.get_fontstyle() for part in trinomial] == ["italic", "normal", "italic"]
    assert all("SRR" not in part.get_text() for parts in text_parts for part in parts)
    assert path.exists() and path.with_suffix(".pdf").exists()


@pytest.mark.parametrize(("source", "n"), [("amino_acid", 26), ("expression", 80)])
def test_candidate_plot_labels_every_point_in_crowded_groups(
    tmp_path: Path, rendered: list[Figure], source: str, n: int,
) -> None:
    rows = [{
        "species": f"Genus_species{i}",
        "phylo_prob": 0.03 if n == 80 else (i % 7) / 100,
        "prob": 0.95 if n == 80 else 1 - i / 1000,
        "decision_status": "abstained" if i == 0 else "accepted",
    } for i in range(n)]
    artifacts = PhylogeneticImputationArtifacts(comparison=pl.DataFrame(rows), model_source=source)
    path = tmp_path / "candidates.svg"
    _candidate_scatter(artifacts, path)
    fig = rendered[-1]
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    ax = fig.axes[0]
    assert sum(len(points.get_offsets()) for points in ax.collections) == n
    labels = [artist for artist in ax.artists if isinstance(artist, AnnotationBbox)]
    assert len(labels) == n
    assert {label.offsetbox.get_children()[0].get_children()[0].get_text() for label in labels} == {
        f"Genus species{i}" for i in range(n)
    }
    boxes = [label.get_window_extent(canvas.get_renderer()) for label in labels]
    assert all(fig.bbox.contains(b.x0, b.y0) and fig.bbox.contains(b.x1, b.y1) for b in boxes)
    assert all(not a.overlaps(b) for a, b in combinations(boxes, 2))
    assert not fig.texts
    assert [text.get_text() for text in fig.legends[0].get_texts()] == ["Accepted", "Abstained"]


def test_empty_candidate_plot_is_omitted(tmp_path: Path) -> None:
    _candidate_scatter(PhylogeneticImputationArtifacts(comparison=pl.DataFrame([
        {"species": "other", "phylo_prob": 0.9, "prob": 0.8},
    ])), tmp_path / "empty.svg")
    assert not (tmp_path / "empty.svg").exists()


def test_candidate_probability_limits_can_end_at_the_thresholds(
    tmp_path: Path, rendered: list[Figure],
) -> None:
    artifacts = PhylogeneticImputationArtifacts(comparison=pl.DataFrame([
        {"species": "Genus_species1", "phylo_prob": 0.0, "prob": 1.0},
        {"species": "Genus_species2", "phylo_prob": 0.2, "prob": 0.5},
    ]))
    _candidate_scatter(artifacts, tmp_path / "candidates.pdf", padding=0)
    ax = rendered[-1].axes[0]
    assert ax.get_xlim() == (0, .5)
    assert ax.get_ylim() == (.5, 1)
    assert not ax.collections[0].get_clip_on()

def test_probability_axes_identify_configured_positive_trait(
    tmp_path: Path, rendered: list[Figure],
) -> None:
    artifacts = PhylogeneticImputationArtifacts(comparison=pl.DataFrame({
        "species": ["a", "b"], "phylo_prob": [0.1, 0.9], "prob": [0.8, 0.9],
        "prob_difference": [0.7, 0.0],
    }))
    with use_trait_state_labels({0: "C₃", 1: "C₄"}):
        known = pl.DataFrame({"species": ["a", "b"], "label": [0, 1], "prob": [0.1, 0.9]})
        unknown = pl.DataFrame({"species": ["c"], "prob": [0.8]})
        figures._species_probability_by_trait(
            predictions=known, trait_state_col="label", trait_name="C4",
            out_path=tmp_path / "by_trait.svg", title="", subtitle="",
            source_table_name="prediction_cv.tsv", figure_name="by_trait.svg",
        )
        assert rendered[-1].axes[0].get_xlabel() == "Annotated trait state"
        figures._species_probability_cv_and_inference(
            oof_predictions=known, pred_inference=unknown, trait_name="C4",
            out_path=tmp_path / "cv_and_inference.svg",
        )
        assert rendered[-1].axes[0].get_xlabel() == "Annotated trait state"
        figures._predict_probability_distribution(
            pl.DataFrame({"prob": [0.8, 0.9]}), tmp_path / "distribution.svg",
        )
        assert rendered[-1].axes[0].get_xlabel() == "Predicted probability of C₄"
        for plot in (_comparison_scatter, _candidate_scatter):
            plot(artifacts, tmp_path / "comparison.svg")
            ax = rendered[-1].axes[0]
            assert ax.get_xlabel() == "C₄ probability from phylogeny"
            assert ax.get_ylabel() == "C₄ probability from expression"
            assert_text_inside_canvas(rendered[-1])

@pytest.mark.usefixtures("svg_figures")
def test_compact_confusion_matrix_and_square_curve_panels(
    tmp_path: Path, rendered: list[Figure],
) -> None:
    predictions = pl.DataFrame({
        "fold_id": ["1", "1", "2", "2"],
        "label": [0, 1, 0, 1], "prob": [0.1, 0.9, 0.2, 0.8],
    })
    with use_trait_state_labels({0: "C₃", 1: "C₄"}):
        figures._prediction_confusion_matrix(predictions, tmp_path / "matrix.svg")
        matrix = rendered[-1]
        assert_text_inside_canvas(matrix)
        ax, colorbar = matrix.axes
        assert ax.get_xlabel() == "Predicted trait state"
        assert ax.get_ylabel() == "Annotated trait state"
        assert ax.bbox.width == pytest.approx(ax.bbox.height)
        assert ax.bbox.height == pytest.approx(colorbar.bbox.height, abs=3)
        viewbox = ET.parse(tmp_path / "matrix.svg").getroot().get("viewBox", "")
        _, _, width, height = map(float, viewbox.split())
        assert height < width

        figures._roc_pr_curves_cv(
            predictions, roc_out_path=tmp_path / "roc.svg", pr_out_path=tmp_path / "pr.svg",
        )
        for fig in rendered[-2:]:
            assert_text_inside_canvas(fig)
            assert fig.axes[0].bbox.width == pytest.approx(fig.axes[0].bbox.height)

def test_enrichment_summary_bar_height_tracks_number_of_terms(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    bar_heights = []

    def capture(fig: Figure, _destination: Path, _formats: list[str]) -> None:
        canvas = FigureCanvasAgg(fig)
        canvas.draw()
        renderer = canvas.get_renderer()
        bar_heights.append(fig.axes[0].patches[0].get_window_extent(renderer).height)

    monkeypatch.setattr(enrichment_figures, "_save", capture)
    for count in (1, 5):
        rows = [(str(i), 5, 10, 1.5) for i in range(count)]
        enrichment_figures.plot_fold_summary(
            tmp_path / "summary.pdf", "positive", rows,
            {term: f"Term {term}" for term, _, _, _ in rows}, 10, ["pdf"],
            term_kind="MapMan bins",
        )
    assert bar_heights[0] == pytest.approx(bar_heights[1], abs=2)

@pytest.mark.parametrize("tree_axis", ["default", "age"])
def test_tall_phylogenetic_tree_uses_fixed_legend_and_colorbar_spacing(
    tmp_path: Path, rendered: list[Figure], tree_axis: str,
) -> None:
    pytest.importorskip("ete4")
    from phenoradar.phylogenetic_imputation import prepare_tree

    species = [f"species{i}" for i in range(100)]
    tree_path = tmp_path / "tree.nwk"
    tree_path.write_text("(" + ",".join(f"{name}:1" for name in species) + ");")
    tree = prepare_tree(tree_path, "input")
    artifacts = PhylogeneticImputationArtifacts(
        tree=tree,
        annotation=pl.DataFrame({
            "species": species, "observed_trait": [0, 1, None, None, None] + [0, 1] * 47 + [0],
            "prob": [None, None, .8, .1, None] + [.1, .9] * 47 + [.1],
            "phylo_prob": [0.0, 1.0, .7, .2, None] + [.2, .8] * 47 + [.2],
            "prob_difference": [-.1, .1] * 50, "is_prediction_target": [False] * 100,
        }),
        nodes=pl.DataFrame({
            "branch_id": [node.props["phylo_id"] for node in tree.traverse()],
            "p_1": [.5] * (len(species) + 1),
        }),
    )
    external = pl.DataFrame({
        "species": ["species1"], "prob": [.234], "decision_status": ["abstained"],
    })
    with use_figure_settings(FiguresConfig(tree_axis=tree_axis)):
        _tree_comparison(
            artifacts, tmp_path / "tree.pdf", "input", external_test_predictions=external,
        )
    assert artifacts.annotation["prob"][1] is None
    fig = rendered[-1]
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    ax = fig.axes[0]
    if tree_axis == "age":
        assert ax.get_xlabel() == "Age (Ma)"
        assert ax.xaxis_inverted() and 0 in ax.get_xticks()
        assert max(ax.get_xticks()) == 1
    else:
        assert ax.get_xlabel() == "Input branch length"
        assert not ax.xaxis_inverted()
    legend = ax.get_legend()
    gap = legend.get_window_extent(canvas.get_renderer()).y0 - ax.bbox.y1
    assert 0 <= gap * 72 / fig.dpi < 10
    legend_labels = {text.get_text(): text for text in legend.get_texts()}
    assert "Unavailable" not in legend_labels
    assert legend_labels["Bold: annotated"].get_fontweight() == "bold"
    assert legend_labels["Regular: inferred"].get_fontweight() == "normal"
    assert not legend.get_window_extent(canvas.get_renderer()).overlaps(
        fig.axes[2].title.get_window_extent(canvas.get_renderer()),
    )
    assert (ax.bbox.y0 - fig.axes[4].bbox.y1) * 72 / fig.dpi < 45
    assert [axis.get_title() for axis in fig.axes[1:4]] == ["", "Phylogeny", "Expression"]
    labels = {label.get_text(): label for label in fig.axes[1].texts}
    assert labels["species0"].get_fontweight() == labels["species1"].get_fontweight() == "bold"
    assert labels["species0"].get_color() == "#293449"
    assert labels["species1"].get_color() == "#00865F"
    assert labels["species2"].get_fontweight() == labels["species3"].get_fontweight() == "normal"
    assert labels["species2"].get_color() == "#00865F"
    assert labels["species3"].get_color() == "#293449"
    assert labels["species4"].get_color() == "#737D89"
    assert [text.get_text() for text in fig.axes[2].texts[:5]] == [
        "0.000", "1.000", "0.700", "0.200", "NA",
    ]
    assert [text.get_text() for text in fig.axes[3].texts[:5]] == [
        "NA", "0.234*", "0.800", "0.100", "NA",
    ]
    assert fig.axes[3].bbox.width * 72 / fig.dpi < 50


def test_single_model_feature_plots_and_filter_funnel(
    tmp_path: Path, rendered: list[Figure],
) -> None:
    importance = pl.DataFrame({"feature": ["OG1", "OG2"], "importance_mean": [.7, .3]})
    coefficients = pl.DataFrame({
        "feature": ["OG1", "OG2"], "coef_mean": [.7, -.3], "method": ["coef_signed"] * 2,
    })
    by_fold = importance.with_columns(pl.lit("0").alias("fold_id"))
    coef_by_fold = coefficients.with_columns(pl.lit("0").alias("fold_id"))
    figures._feature_importance_top(importance, tmp_path / "importance.pdf", by_fold)
    figures._coefficients_signed_top(coefficients, tmp_path / "coefficients.pdf", coef_by_fold)
    figures._feature_importance_and_coefficients(
        importance, coefficients, by_fold, coef_by_fold, tmp_path / "combined.pdf", top_features=2,
    )
    for fig in rendered:
        assert not fig.legends
        for ax in fig.axes:
            assert len(ax.patches) == 2
            assert len(ax.collections) == 0
            centers = [bar.get_y() + bar.get_height() / 2 for bar in ax.patches]
            assert centers == pytest.approx([0, 1])
    assert rendered[1].axes[0].get_xlabel() == "Signed coefficient"
    counts = pl.DataFrame({
        "scope": ["final_refit"] * 2,
        "stage": ["n_features_before", "n_features_after_sparse_feature_filter"],
        "n_records": [1, 1],
        **{f"n_features_{stat}": [100, 60] for stat in ("min", "q1", "median", "q3", "max")},
    })
    figures._feature_filter_funnel(counts, tmp_path / "funnel.pdf")
    funnel = rendered[-1]
    ax = funnel.axes[0]
    assert funnel.get_figwidth() == pytest.approx(3.5)
    assert [label.get_text() for label in ax.get_xticklabels()] == ["Input", "Sparse feature"]
    assert_text_inside_canvas(funnel)
    assert ax.get_legend() is None
    assert len(ax.lines) == 1 and ax.lines[0].get_marker() == "o"
    assert len(ax.collections) == 0
    assert [text.get_text() for text in ax.texts] == ["100", "60"]


@pytest.mark.parametrize(("stages", "width"), [
    (["alignment_sites", "observed_sites", "variable_sites"], 3.5),
    (["alignment_sites", "observed_sites", "variable_sites", "retained_sites"], 4.5),
    (list(figures._FEATURE_FILTER_FIGURE_DEFAULT_STAGE_ORDER), 4.5),
])
def test_filter_funnel_width_follows_displayed_stages(
    tmp_path: Path, rendered: list[Figure], stages: list[str], width: float,
) -> None:
    n = len(stages)
    counts = pl.DataFrame({
        "scope": ["outer_fold"] * n, "stage": stages, "n_records": [20] * n,
        **{f"n_features_{stat}": [34_103_113 - 1_000_000 * index for index in range(n)]
           for stat in ("min", "q1", "median", "q3", "max")},
    })
    figures._feature_filter_funnel(counts, tmp_path / "funnel.pdf", stage_order=stages)
    fig = rendered[-1]
    assert fig.get_figwidth() == pytest.approx(width)
    assert_text_inside_canvas(fig)
    ax = fig.axes[0]
    renderer = fig.canvas.get_renderer()
    boxes = [label.get_window_extent(renderer) for label in ax.get_xticklabels()]
    for annotation in ax.texts:
        bounds = annotation.get_window_extent(renderer)
        assert ax.bbox.contains(bounds.x0, bounds.y0)
        assert ax.bbox.contains(bounds.x1, bounds.y1)
        assert to_hex(annotation.get_bbox_patch().get_facecolor()) == "#ffffff"
    assert len(boxes) == n
    assert not any(a.overlaps(b) for a, b in combinations(boxes, 2))
    legend = ax.get_legend()
    assert legend is not None
    bounds = legend.get_window_extent(renderer)
    canvas = fig.bbox.padded(1)
    assert canvas.contains(bounds.x0, bounds.y0) and canvas.contains(bounds.x1, bounds.y1)


def test_evidence_title_preserves_species_format_and_run_accession() -> None:
    fig = Figure(figsize=(4, 2))
    ax = fig.add_axes((0.12, 0.15, 0.76, 0.62), xticks=[], yticks=[])
    figures._draw_evidence_title(fig, "Triticum_turgidum-subsp-dicoccum_SRR1234")
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    title = fig.artists[0]
    assert isinstance(title, AnnotationBbox)
    parts = [child.get_children()[0] for child in title.offsetbox.get_children()]
    assert [part.get_text() for part in parts] == [
        "Triticum turgidum ", "subsp. ", "dicoccum", " (SRR1234)",
    ]
    assert [part.get_fontstyle() for part in parts] == ["italic", "normal", "italic", "normal"]
    box = title.get_window_extent(canvas.get_renderer())
    assert fig.bbox.contains(box.x0, box.y0) and fig.bbox.contains(box.x1, box.y1)
    assert box.x0 == pytest.approx(ax.bbox.x0)
    assert (box.y0 - ax.bbox.y1) * 72 / fig.dpi == pytest.approx(3.5)

def test_fold_boxplot_uses_tukey_whiskers_and_retains_all_points() -> None:
    from matplotlib import pyplot as plt

    fig, ax = plt.subplots()
    values = np.array([0.0, 1.0, 1.0, 2.0, 2.0, 10.0])
    figures._fold_distribution_boxplot(ax, values, 0)
    assert max(float(np.max(line.get_xdata())) for line in ax.lines) == 2.0
    assert sorted(ax.collections[0].get_offsets()[:, 0]) == values.tolist()
    plt.close(fig)


def test_twenty_feature_and_model_selection_panels_fit_five_columns(
    tmp_path: Path, rendered: list[Figure],
) -> None:
    features = [f"OG{i}" for i in range(20)]
    predictions = pl.DataFrame({
        "species": ["a", "b", "c", "d"], "label": [0, 0, 1, 1], "prob": [.1, .8, .2, .9],
    })
    values = pl.DataFrame([
        {"species": species, "feature": feature, "value": float(index)}
        for feature in features for index, species in enumerate(predictions["species"])
    ])
    annotations = pl.DataFrame({
        "feature": features,
        "orthogroup_annotation": [
            "Long chloroplastic protein annotation with a phosphoribosylaminoimidazole domain"
        ] * len(features),
    })
    figures._write_feature_values_by_confusion(
        values=values, predictions=predictions, features=features,
        out_path=tmp_path / "features.pdf", value_label="Expression",
        orthogroup_annotations=annotations,
    )
    fig = rendered[-1]
    assert fig.axes[0].get_subplotspec().get_gridspec().get_geometry() == (4, 5)
    assert_text_inside_canvas(fig)
    old_titles = figures._feature_detail_labels(features, annotations, width_pt=7.2 * 72 / 5 - 38)
    new_titles = [ax._left_title.get_text() for ax in fig.axes]
    assert sum(title.count("\n") for title in new_titles) < sum(
        title.count("\n") for title in old_titles
    )
    for old, new in zip(old_titles, new_titles, strict=True):
        assert "".join(new.split()) == "".join(old.split())
    renderer = fig.canvas.get_renderer()
    for row in range(4):
        titles = [ax._left_title.get_window_extent(renderer) for ax in fig.axes[row*5:row*5+5]]
        assert all(not first.overlaps(second) for first, second in combinations(titles, 2))
    assert all(tick.get_text() in {"TP", "FN", "TN", "FP"} for ax in fig.axes
               for tick in ax.get_xticklabels())

    summary = pl.DataFrame([
        {"fold_id": str(fold), "sample_set_id": 0, "candidate_index": candidate,
         "metric_name": "log_loss", "metric_value_mean": .2 + .1 * candidate,
         "metric_value_std": .03, "params_json": '{"lambda":' + str(10 ** (candidate - 5)) + '}'}
        for fold in range(20) for candidate in range(3)
    ])
    with use_figure_settings(FiguresConfig(
        group_display_name="Phylogenetic block", group_short_display_name="Block",
    )):
        figures._model_selection_curve(
            summary, None, tmp_path / "selection.pdf", max_sample_sets_per_fold=1,
            fold_groups={str(i): str(i + 1) for i in range(20)},
        )
    fig = rendered[-1]
    assert fig.axes[0].get_subplotspec().get_gridspec().get_geometry() == (4, 5)
    assert_text_inside_canvas(fig)
    assert fig.axes[0].get_title() == "Block 1"
    assert all(ax.get_xlim() == fig.axes[0].get_xlim() for ax in fig.axes)
    assert all(ax.get_ylim() == fig.axes[0].get_ylim() for ax in fig.axes)
    assert not fig.axes[0].get_xticklabels() and not fig.axes[1].get_yticklabels()
    assert fig.axes[-1].get_xticklabels()


def test_group_display_names_follow_config() -> None:
    with use_figure_settings(FiguresConfig()):
        assert split_group_label() == "Group"
        assert split_group_label(held_out=True) == "Held-out group"
    with use_figure_settings(FiguresConfig(
        group_display_name="Phylogenetic block", group_short_display_name="Block",
    )):
        assert split_group_label() == "Phylogenetic block"
        assert split_group_label(short=True) == "Block"
        assert split_group_label(held_out=True) == "Held-out block"
    with use_figure_settings(FiguresConfig(group_display_name="Study site")):
        assert split_group_label() == "Study site"
        assert split_group_label(short=True) == "Study site"
    with use_figure_settings(FiguresConfig(group_short_display_name="Pair")):
        assert split_group_label() == "Group"
        assert split_group_label(held_out=True) == "Held-out pair"
    assert split_group_label() == "Group"
