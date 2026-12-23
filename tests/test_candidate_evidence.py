from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from sklearn.preprocessing import StandardScaler

from phenoradar import figures
from phenoradar.candidate_evidence import build_candidate_evidence_artifacts
from phenoradar.config import load_and_resolve_config
from phenoradar.cv import (
    ExpressionMatrixBuilder,
    FinalModelEntry,
    OuterInferencePlan,
    OuterInferenceSampleSet,
    OuterPredictionContext,
    RunExpressionCache,
    _build_cv_species_evidence,
    apply_expression_transform,
    predict_external_cv_members,
)
from phenoradar.figure_runtime import FigureWorkers
from phenoradar.figures import (
    write_candidate_evidence_figures,
    write_cv_species_evidence_figures,
)
from phenoradar.glmnet import GlmnetLogisticRegression
from phenoradar.missing_expression import NeutralStandardScaler


def _write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def _candidate_fixture(tmp_path: Path) -> tuple[Path, Path, Path]:
    metadata = _write(
        tmp_path / "metadata.tsv",
        "\n".join(
            [
                "species\tC4\tfamily",
                "known_0a\t0\tFamily one",
                "known_0b\t0\tFamily one",
                "known_1a\t1\tFamily two",
                "known_1b\t1\tFamily two",
                "candidate_a\t\tFamily three",
            ]
        )
        + "\n",
    )
    tpm = _write(
        tmp_path / "tpm.tsv",
        "\n".join(
            [
                "species\torthogroup\ttpm",
                "known_0a\tOG1\t1",
                "known_0a\tOG2\t10",
                "known_0b\tOG1\t2",
                "known_0b\tOG2\t8",
                "known_1a\tOG1\t8",
                "known_1a\tOG2\t2",
                "known_1b\tOG1\t9",
                "known_1b\tOG2\t1",
                "candidate_a\tOG1\t16",
                "candidate_a\tOG2\t1",
            ]
        )
        + "\n",
    )
    config = _write(
        tmp_path / "config.yml",
        f"""
dataset:
  metadata:
    path: {metadata}
  orthogroup_tpm:
    path: {tpm}
preprocess:
  expression:
    ranked_feature_filter:
      method: none
""".strip()
        + "\n",
    )
    return metadata, tpm, config


@pytest.mark.parametrize("group_col", ["family", "order"])
@pytest.mark.parametrize("include_model_reference", [False, True])
@pytest.mark.parametrize("persistent", [False, True])
def test_build_candidate_evidence_uses_candidate_local_contribution(
    tmp_path: Path, group_col: str, include_model_reference: bool,
    persistent: bool, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _metadata, _tpm, config_path = _candidate_fixture(tmp_path)
    config = load_and_resolve_config([config_path])
    config.dataset.metadata.summary_group_col = group_col
    split_manifest = pl.DataFrame(
        {
            "species": ["known_0a", "known_0b", "known_1a", "known_1b"],
            "pool": ["train", "validation", "train", "validation"],
            "label": [0, 0, 1, 1],
        }
    )
    train_transformed = np.log1p(np.array([[1.0, 10.0], [2.0, 8.0], [8.0, 2.0], [9.0, 1.0]]))
    scaler = StandardScaler().fit(train_transformed)
    model = GlmnetLogisticRegression()
    model.coef_ = np.array([1.5, -0.5], dtype=float)
    model.intercept_ = -0.3
    final_refit = SimpleNamespace(
        pred_inference=pl.DataFrame(
            {
                "species": ["candidate_a"],
                "prob": [0.97],
                "pred_label_fixed_threshold": [1],
            }
        ),
        model_entries=[
            FinalModelEntry(
                feature_names=["OG1", "OG2"],
                scaler=scaler,
                model=model,
            )
        ],
        transform_feature_names=["OG1", "OG2"],
    )
    cross_fold = pl.DataFrame(
        {
            "fold_id": ["1", "2"],
            "species": ["candidate_a", "candidate_a"],
            "prob": [0.90, 0.95],
        }
    )

    expression_builder = None
    if persistent:
        with RunExpressionCache(cache_directory=tmp_path / "cache") as cache:
            expression_builder = cache.get_builder(config)
            expression_builder.cache_species(
                ["known_0a", "known_0b", "known_1a", "known_1b", "candidate_a"]
            )
        monkeypatch.setattr(
            expression_builder, "_raw_long_scan_for_species",
            lambda *_args, **_kwargs: (_ for _ in ()).throw(
                AssertionError("Candidate evidence must reuse normalized input")
            ),
        )
    artifacts = build_candidate_evidence_artifacts(
        config=config,
        split_manifest=split_manifest,
        final_refit=final_refit,  # type: ignore[arg-type]
        cross_fold_predictions=cross_fold,
        top_features=1,
        include_model_reference=include_model_reference,
        expression_builder=expression_builder,
    )

    assert artifacts.candidates.row(0, named=True)["family"] == "Family three"
    assert artifacts.candidates.item(0, "linear_score_intercept") == -0.3
    assert artifacts.candidates.item(0, "linear_score_feature_sum") == pytest.approx(
        (scaler.transform(np.log1p([[16.0, 1.0]])) @ model.coef_).item()
    )
    assert artifacts.warnings == []
    assert artifacts.features.height == 1
    assert artifacts.features.row(0, named=True)["feature"] == "OG1"
    assert artifacts.features.row(0, named=True)["local_rank"] == 1
    assert artifacts.features.item(0, "target_model_input") == pytest.approx(
        scaler.transform(np.log1p([[16.0, 1.0]]))[0, 0]
    )
    assert artifacts.reference_expression.height == (8 if include_model_reference else 4)
    np.testing.assert_allclose(
        artifacts.reference_expression.filter(pl.col("feature") == "OG1")["model_input"],
        scaler.transform(train_transformed)[:, 0],
    )
    assert artifacts.cross_fold_predictions.height == 2


def test_neutral_candidate_evidence_reuses_active_tpm_and_preserves_ensemble_zeros(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, _, config_path = _candidate_fixture(tmp_path)
    config = load_and_resolve_config([config_path])
    config.preprocess.expression.missing_expression.method = "neutral"
    known = ["known_0a", "known_0b", "known_1a", "known_1b"]
    split = pl.DataFrame({
        "species": known, "pool": ["train", "validation", "train", "validation"],
        "label": [0, 0, 1, 1],
    })
    scaler = NeutralStandardScaler().fit(np.log1p([[1.0, 10.0], [9.0, 1.0]]))
    models = [GlmnetLogisticRegression(), GlmnetLogisticRegression()]
    models[0].coef_ = np.array([1.5, 0.0])
    models[1].coef_ = np.zeros(2)
    refit = SimpleNamespace(
        pred_inference=pl.DataFrame({
            "species": ["candidate_a"], "prob": [0.97], "pred_label_fixed_threshold": [1],
        }),
        model_entries=[FinalModelEntry(["OG1", "OG2"], scaler, model) for model in models],
        transform_feature_names=["OG1", "OG2"],
    )
    kwargs = dict(
        config=config, split_manifest=split, final_refit=refit,
        cross_fold_predictions=None, top_features=2, include_model_reference=True,
    )
    with monkeypatch.context() as original:
        original.setattr(
            "phenoradar.candidate_evidence._compact_prediction_entry",
            lambda _config, names, scaler, model: FinalModelEntry(names, scaler, model),
        )
        baseline = build_candidate_evidence_artifacts(**kwargs)
    with RunExpressionCache(cache_directory=tmp_path / "cache") as cache:
        builder = cache.get_builder(config)
        builder.cache_species([*known, "candidate_a"])
        builder.build_matrix(["candidate_a"], feature_order=["OG1"])
        uncached = builder._build_matrix_uncached

        def read_uncached(species, features=None):
            assert "candidate_a" not in species, "Expected the final prediction TPM cache"
            return uncached(species, features)

        monkeypatch.setattr(builder, "_build_matrix_uncached", read_uncached)
        actual = build_candidate_evidence_artifacts(**kwargs, expression_builder=builder)
    assert actual.features.equals(baseline.features)
    assert actual.reference_expression.equals(baseline.reference_expression)
    assert actual.features["contribution_min"].to_list() == [0.0]


def test_reference_snapshot_is_available_without_positive_inference(tmp_path: Path) -> None:
    _, _, path = _candidate_fixture(tmp_path)
    config = load_and_resolve_config([path])
    split = pl.DataFrame({
        "species": ["known_0a", "known_0b", "known_1a", "known_1b", "candidate_a"],
        "pool": ["train", "validation", "train", "validation", "discovery_inference"],
        "label": [0, 0, 1, 1, None],
    })
    model = GlmnetLogisticRegression()
    model.coef_ = np.array([1.0, -1.0])
    refit = SimpleNamespace(
        pred_inference=pl.DataFrame({
            "species": ["candidate_a"], "prob": [0.1], "pred_label_fixed_threshold": [0],
        }),
        model_entries=[FinalModelEntry(feature_names=["OG1", "OG2"], scaler=None, model=model)],
    )
    evidence = build_candidate_evidence_artifacts(
        config=config, split_manifest=split, final_refit=refit,
        cross_fold_predictions=None, top_features=1, include_model_reference=True,
    )
    assert evidence.features.is_empty()
    assert evidence.reference_expression.height == 8
    assert "candidate_a" not in evidence.reference_expression["species"].to_list()


def test_candidate_rank_model_inputs_keep_the_full_rank_context(tmp_path: Path) -> None:
    _, _, path = _candidate_fixture(tmp_path)
    config = load_and_resolve_config([path])
    config.preprocess.expression.expression_transform.method = "sample_rank"
    config.preprocess.expression.feature_scaling.method = "none"
    split = pl.DataFrame({
        "species": ["known_0a", "known_0b", "known_1a", "known_1b"],
        "pool": ["train", "validation", "train", "validation"],
        "label": [0, 0, 1, 1],
    })
    model = GlmnetLogisticRegression()
    model.coef_ = np.array([1.0])
    refit = SimpleNamespace(
        pred_inference=pl.DataFrame({
            "species": ["candidate_a"], "prob": [0.9], "pred_label_fixed_threshold": [1],
        }),
        transform_feature_names=["OG1", "OG2"],
        model_entries=[FinalModelEntry(["OG1"], None, model)],
    )
    evidence = build_candidate_evidence_artifacts(
        config=config, split_manifest=split, final_refit=refit,
        cross_fold_predictions=None, top_features=1, include_model_reference=True,
    )
    transformed = apply_expression_transform(
        np.array([[1., 10.], [2., 8.], [8., 2.], [9., 1.], [16., 1.]]), "sample_rank",
    )[:, 0]
    assert evidence.reference_expression["feature"].unique().to_list() == ["OG1"]
    np.testing.assert_array_equal(evidence.reference_expression["model_input"], transformed[:4])
    np.testing.assert_array_equal(
        evidence.reference_expression["transformed_expression"], transformed[:4],
    )
    assert evidence.features.item(0, "target_model_input") == transformed[-1]


def test_external_cv_members_keep_full_rank_schema_and_member_identity(tmp_path: Path) -> None:
    _, _, path = _candidate_fixture(tmp_path)
    config = load_and_resolve_config([path])
    config.preprocess.expression.expression_transform.method = "sample_rank"
    config.preprocess.expression.feature_scaling.method = "none"
    models = []
    for coefficient in (1.5, -0.4):
        model = GlmnetLogisticRegression()
        model.coef_ = np.array([coefficient])
        model.intercept_ = 0.0
        model.n_features_in_ = 1
        models.append(model)
    context = OuterPredictionContext(
        plans=(OuterInferencePlan(
            fold_id="2", sample_sets=[OuterInferenceSampleSet(
                sample_set_id=3, feature_names=["OG1"], scaler=None,
                models=models, candidate_indices=[6, 8],
            )],
        ),),
        feature_names=["OG1", "OG2"],
    )
    predictions = predict_external_cv_members(
        config, context, ExpressionMatrixBuilder(config), ["candidate_a"],
    )
    expected_rank = apply_expression_transform(np.array([[16.0, 1.0]]), "sample_rank")[:, :1]
    assert predictions["fold_id"].to_list() == ["2", "2"]
    assert predictions["model_index"].to_list() == [0, 1]
    assert predictions["sample_set_id"].to_list() == [3, 3]
    assert predictions["candidate_index"].to_list() == [6, 8]
    np.testing.assert_allclose(
        predictions["prob"], [model.predict_proba(expected_rank)[0, 1] for model in models],
    )


def test_evidence_score_equation_rounds_the_subtotals_to_the_displayed_total() -> None:
    assert figures._evidence_score_equation(
        -4.97498857, 5.458085, 5.25840211,
    ) == "−4.97 (intercept) + 5.45 (shown OGs) − 0.20 (other OGs) = +0.28"


def test_evidence_pdf_has_equal_horizontal_margins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    fig = Figure(figsize=(6, 3))
    ax = fig.add_axes((0.18, 0.2, 0.78, 0.7))
    ax.set_ylabel("Probability")
    ax.plot([0, 1], [0, 1])
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    content = fig.get_tightbbox(canvas.get_renderer())
    savefig = fig.savefig

    def verify_and_save(*args, **kwargs) -> None:
        bounds = kwargs["bbox_inches"]
        pad = 0.025 * fig.get_figwidth()
        assert content.x0 - bounds.x0 == pytest.approx(pad)
        assert bounds.x1 - content.x1 == pytest.approx(pad)
        assert bounds.width < fig.get_figwidth()
        savefig(*args, **kwargs)

    monkeypatch.setattr(fig, "savefig", verify_and_save)
    output = tmp_path / "evidence.pdf"
    figures._save_pdf_figure(fig, output, title="Evidence")
    assert output.read_bytes().startswith(b"%PDF")


@pytest.mark.parametrize("context", ["candidate", "external_test"])
def test_write_candidate_evidence_figures_writes_probability_bin_pdf_and_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, context: str,
) -> None:
    candidates = pl.DataFrame(
        {
            "species": ["Candidate species"],
            "prob": [0.97],
            "family": ["Family three"],
            "linear_score_kind": ["log_odds"],
            "linear_score_intercept": [-0.4],
            "linear_score_feature_sum": [1.7],
            "n_models": [2],
        }
    )
    features = pl.DataFrame(
        {
            "species": ["Candidate species", "Candidate species"],
            "feature": ["OG1", "OG2"],
            "local_rank": [1, 2],
            "contribution_mean": [1.2, -0.4],
            "candidate_log2_tpm_plus1": [4.1, 1.0],
            "target_model_input": [1.6, -1.4],
        }
    )
    reference_expression = pl.DataFrame(
        {
            "species": ["s0a", "s0b", "s1a", "s1b"] * 2,
            "label": [0, 0, 1, 1] * 2,
            "feature": ["OG1"] * 4 + ["OG2"] * 4,
            "log2_tpm_plus1": [0.8, 1.2, 3.6, 4.0, 2.8, 3.0, 0.7, 1.1],
            "model_input": [-1.2, -1.1, 1.1, 1.5, 1.0, 1.2, -1.0, -0.9],
        }
    )
    cross_fold = pl.DataFrame(
        {
            "fold_id": ["10", "2", "30"],
            "species": ["Candidate species"] * 3,
            "prob": [0.88, 0.92, 0.95],
        }
    )
    if context == "external_test":
        candidates = candidates.with_columns(
            pl.lit(0).alias("true_label"), pl.lit(1).alias("pred_label"),
            pl.lit("FP").alias("confusion_group"), pl.lit("accepted").alias("decision_status"),
            pl.lit(3.5).alias("log_loss"),
        )
        features = features.rename({"candidate_log2_tpm_plus1": "target_log2_tpm_plus1"})
        cross_fold = cross_fold.with_columns(pl.lit(0).alias("model_index"))
    long_annotation = (
        "beta carbonic anhydrase with a long and informative annotation for a gene "
        "in a photosynthesis-related family"
    )
    annotations = pl.DataFrame(
        {
            "feature": ["OG1", "OG2"],
            "orthogroup_annotation": [
                long_annotation,
                "phosphoenolpyruvate carboxylase",
            ],
        }
    )

    save_pdf = figures._save_pdf_figure

    def verify_and_save(fig: Figure, path: Path, *, title: str) -> None:
        probability, contribution, expression, model_input = fig.axes
        assert all(not ax.get_title(loc="left") for ax in fig.axes)
        assert probability.get_position().x1 < contribution.get_position().x0
        assert contribution.get_position().x1 < expression.get_position().x0
        assert probability.get_xlim()[0] == 0
        assert contribution.get_xlabel() == "Contribution to C4 log-odds"
        assert expression.get_xlabel() == r"Expression ($\log_2(\mathrm{TPM}+1)$)"
        assert contribution.get_ylim() == expression.get_ylim() == model_input.get_ylim()
        equation, = contribution.get_legend().get_texts()
        assert equation.get_text() == (
            "−0.40 (intercept) + 0.80 (shown OGs) + 0.90 (other OGs) = +1.30 (mean)"
        )
        canvas = FigureCanvasAgg(fig)
        canvas.draw()
        renderer = canvas.get_renderer()
        title_box = fig.artists[0]
        title_bounds = title_box.get_window_extent(renderer)
        legend_top = max(
            legend.get_window_extent(renderer).y1
            for ax in fig.axes if (legend := ax.get_legend()) is not None
        )
        assert title_bounds.x0 == pytest.approx(probability.bbox.x0, abs=0.5)
        assert 0 < (title_bounds.y0 - legend_top) * 72 / fig.dpi < 8
        equation_bottom = equation.get_window_extent(renderer).y0
        for panel in (probability, expression):
            label = panel.get_legend().get_texts()[0]
            assert label.get_window_extent(renderer).y0 == pytest.approx(equation_bottom, abs=0.5)
        assert [tick.get_text() for tick in probability.get_yticklabels()] == ["2", "10", "30"]
        np.testing.assert_allclose(
            [bar.get_width() for bar in probability.patches], [0.92, 0.88, 0.95],
        )
        final_refit = next(line for line in probability.lines if line.get_label() == "Final refit")
        assert final_refit.get_linestyle() == "-"
        assert final_refit.get_color() == "#B3261E"
        threshold = next(line for line in probability.lines if list(line.get_xdata()) == [0.5, 0.5])
        assert threshold.get_linestyle() == ":"
        assert threshold.get_color() == "#222222"
        assert model_input.get_xlabel() == "Model input (z-score)"
        np.testing.assert_allclose(model_input.collections[-1].get_offsets()[:, 0], [1.6, -1.4])
        first_label = contribution.get_yticklabels()[0].get_text()
        assert " ".join(first_label.split()) == f"{long_annotation} OG1"
        target_label = "External test species" if context == "external_test" else "Focal sample"
        assert target_label in [text.get_text() for text in expression.get_legend().get_texts()]
        assert len(expression.patches) == 4
        assert [len(points.get_offsets()) for points in expression.collections] == [4, 4, 2]
        save_pdf(fig, path, title=title)

    monkeypatch.setattr(figures, "_save_pdf_figure", verify_and_save)
    manifest, warnings = write_candidate_evidence_figures(
        run_dir=tmp_path,
        candidates=candidates,
        features=features,
        reference_expression=reference_expression,
        cross_fold_predictions=cross_fold,
        trait_name="C4",
        orthogroup_annotations=annotations,
        parallel_workers=1,
        evidence_context=context,
        model_input_standardized=True,
    )

    assert warnings == []
    assert manifest.height == 1
    row = manifest.row(0, named=True)
    if context == "external_test":
        assert row["n_model_predictions"] == 3
        assert row["true_label"] == 0
        assert row["figure_path"] == "false_positive/Candidate_species.pdf"
        root = tmp_path / "external_test" / "figures" / "species_evidence"
        assert (root / "species_manifest.tsv").exists()
    else:
        assert row["probability_bin"] == "p_095_100"
        assert row["phylo_group"] == "all"
        assert row["phylo_prob"] is None
        assert row["figure_path"] == "all/p_095_100/Candidate_species.pdf"
        assert row["n_cross_fold_predictions"] == 3
        root = tmp_path / "inference" / "figures" / "candidate_evidence"
        assert (root / "candidate_manifest.tsv").exists()
    pdf_path = root / str(row["figure_path"])
    assert pdf_path.exists()
    assert pdf_path.read_bytes().startswith(b"%PDF")


def test_candidate_pdf_releases_shared_pool_under_memory_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    species = ["candidate_a", "candidate_b", "candidate_c", "candidate_d"]
    candidates = pl.DataFrame({"species": species, "prob": [0.9] * 4, "family": ["F"] * 4})
    features = pl.DataFrame({"species": species, "feature": ["OG1"] * 4, "local_rank": [1] * 4})

    def run_jobs(jobs, *, parallel_workers, timing_recorder, workers):
        assert len(jobs) == 4
        assert parallel_workers == 2
        assert workers is None
        return []

    monkeypatch.setattr("phenoradar.figure_runtime.memory_budget", lambda: 4 * 1024**3)
    monkeypatch.setattr("phenoradar.figures._run_figure_jobs", run_jobs)
    with FigureWorkers(4) as shared_workers:
        old_pool = shared_workers.executor()
        manifest, _ = write_candidate_evidence_figures(
            run_dir=tmp_path,
            candidates=candidates,
            features=features,
            reference_expression=pl.DataFrame({"feature": ["OG1"]}),
            cross_fold_predictions=pl.DataFrame({"species": species, "prob": [0.9] * 4}),
            trait_name="C4",
            parallel_workers=19,
            workers=shared_workers,
        )
        with pytest.raises(RuntimeError, match="shutdown"):
            old_pool.submit(int)
        assert shared_workers.executor() is not old_pool
    assert manifest.height == 4


@pytest.mark.parametrize("context", ["candidate", "predict"])
def test_candidate_evidence_groups_by_phylogenetic_probability(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, context: str,
) -> None:
    species = ["below", "boundary", "above", "missing", "nan"]
    candidates = pl.DataFrame({
        "species": species, "family": ["Family"] * 5, "prob": [0.97] * 5,
        "phylo_prob": [0.49, 0.5, 0.9, None, float("nan")],
    })
    features = pl.DataFrame({
        "species": species, "feature": ["OG1"] * 5, "local_rank": [1] * 5,
    })

    def write_pdf(*, out_path: Path, **kwargs: object) -> None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(b"%PDF")

    monkeypatch.setattr(figures, "_candidate_evidence_figure", write_pdf)
    manifest, warnings = write_candidate_evidence_figures(
        run_dir=tmp_path, candidates=candidates, features=features,
        reference_expression=pl.DataFrame({"feature": ["OG1"]}),
        cross_fold_predictions=pl.DataFrame({"species": species, "prob": [0.97] * 5}),
        trait_name="C4", evidence_context=context,
    )
    assert not warnings
    root = tmp_path / "inference/figures/candidate_evidence"
    expected = {
        "below": "phylo_0", "boundary": "phylo_1", "above": "phylo_1",
        "missing": "phylo_unclassified", "nan": "phylo_unclassified",
    }
    assert dict(manifest.select("species", "phylo_group").iter_rows()) == expected
    assert manifest["probability_bin"].to_list() == ["p_095_100"] * 5
    for row in manifest.iter_rows(named=True):
        path = f"{expected[row['species']]}/p_095_100/{row['species']}.pdf"
        assert row["figure_path"] == path
        assert (root / path).is_file()
    assert manifest.filter(pl.col("phylo_group") == "phylo_unclassified")[
        "phylo_prob"
    ].null_count() == 2
    assert len(list(root.rglob("*.pdf"))) == len(species)


@pytest.mark.parametrize("ensemble", [False, True])
def test_build_cv_species_evidence_uses_held_out_fold_models_and_training_reference(
    tmp_path: Path,
    ensemble: bool,
) -> None:
    _metadata, _tpm, config_path = _candidate_fixture(tmp_path)
    config = load_and_resolve_config([config_path])
    config.preprocess.expression.expression_transform.pseudocount = 10.0
    x_train_raw = np.array(
        [[1.0, 10.0], [2.0, 8.0], [8.0, 2.0], [9.0, 1.0]], dtype=float
    )
    training = np.log1p(x_train_raw / 10.0)
    scalers = [StandardScaler().fit(training)]
    if ensemble:
        scalers.append(StandardScaler().fit(training[1:]))
    model = GlmnetLogisticRegression()
    model.coef_ = np.array([1.5, -0.5], dtype=float)
    model.intercept_ = -0.3

    species, features, reference, warnings = _build_cv_species_evidence(
        config=config,
        fold_id="2",
        model_entries=[
            FinalModelEntry(
                feature_names=["OG1", "OG2"],
                scaler=scaler,
                model=model,
            ) for scaler in scalers
        ],
        feature_names=["OG1", "OG2"],
        train_species=["known_0a", "known_0b", "known_1a", "known_1b"],
        valid_species=["held_out_species"],
        valid_group_ids=["held_out_group"],
        y_train=np.array([0, 0, 1, 1], dtype=int),
        y_valid=np.array([1], dtype=int),
        x_train_raw=x_train_raw,
        x_valid_raw=np.array([[1.0, 10.0]], dtype=float),
        reference_indices=np.array([0, 2], dtype=int),
        mean_prob=np.array([0.1], dtype=float),
        uncertainty_std=None,
        fixed_threshold=0.5,
        top_features=1,
    )

    assert warnings == []
    assert species.row(0, named=True) == {
        "fold_id": "2",
        "species": "held_out_species",
        "group_id": "held_out_group",
        "label": 1,
        "pred_label": 0,
        "confusion_group": "FN",
        "prob": 0.1,
        "log_loss": pytest.approx(-np.log(0.1)),
        "uncertainty_std": None,
        "n_models": len(scalers),
        "linear_score_kind": "log_odds",
        "linear_score_intercept": -0.3,
        "linear_score_feature_sum": pytest.approx(
            np.mean([(scaler.transform(training)[0] @ model.coef_) for scaler in scalers])
        ),
    }
    assert features.height == 1
    assert features.row(0, named=True)["feature"] == "OG1"
    model_inputs = np.column_stack([scaler.transform(training)[:, 0] for scaler in scalers])
    assert features.item(0, "contribution_mean") == pytest.approx(1.5 * model_inputs[0].mean())
    assert reference.height == 2
    assert set(reference.get_column("species")) == {"known_0a", "known_1a"}
    assert set(reference.get_column("target_species")) == {"held_out_species"}
    if ensemble:
        assert features.item(0, "target_model_input") is None
        assert json.loads(features.item(0, "target_model_inputs_by_member")) == {
            str(member): pytest.approx(model_inputs[0, member]) for member in range(len(scalers))
        }
        actual = [list(json.loads(row).values()) for row in reference["model_inputs_by_member"]]
        np.testing.assert_allclose(actual, model_inputs[[0, 2]])
    else:
        assert features.item(0, "target_model_input") == pytest.approx(model_inputs[0, 0])
        np.testing.assert_allclose(reference.get_column("model_input"), model_inputs[[0, 2], 0])


@pytest.mark.parametrize(
    ("decision_status", "n_models", "save_members"),
    [("accepted", 1, False), ("accepted", 1, True), ("accepted", 2, True), ("abstained", 2, True)],
)
def test_write_cv_species_evidence_figures_writes_error_pdf_and_manifest(
    tmp_path: Path, decision_status: str, n_models: int, save_members: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    species_evidence = pl.DataFrame(
        {
            "decision_status": [decision_status],
            "fold_id": ["2"],
            "species": ["Held out species"],
            "group_id": ["g2"],
            "label": [1],
            "pred_label": [0],
            "confusion_group": ["FN"],
            "prob": [0.12],
            "log_loss": [-np.log(0.12)],
            "uncertainty_std": [0.03],
            "n_models": [n_models],
            "linear_score_kind": ["log_odds"],
            "linear_score_intercept": [-0.9],
            "linear_score_feature_sum": [-1.1],
        }
    )
    features = pl.DataFrame(
        {
            "fold_id": ["2", "2"],
            "species": ["Held out species", "Held out species"],
            "feature": ["OG1", "OG2"],
            "local_rank": [1, 2],
            "contribution_mean": [-1.2, 0.4],
            "target_log2_tpm_plus1": [1.0, 3.2],
            "target_model_input": [-2.0, 1.2],
        }
    )
    reference_expression = pl.DataFrame(
        {
            "fold_id": ["2"] * 8,
            "target_species": ["Held out species"] * 8,
            "species": ["s0a", "s0b", "s1a", "s1b"] * 2,
            "label": [0, 0, 1, 1] * 2,
            "feature": ["OG1"] * 4 + ["OG2"] * 4,
            "log2_tpm_plus1": [0.8, 1.2, 3.6, 4.0, 2.8, 3.0, 0.7, 1.1],
            "model_input": [-2.5, -1.0, 0.6, 1.0, 0.8, 1.0, -0.7, -0.1],
        }
    )
    if n_models > 1:
        features = features.with_columns(
            pl.Series("target_model_input", [None, 1.2], dtype=pl.Float64),
            pl.Series("target_model_inputs_by_member", ['{"0":-2.0,"1":-1.6}', None]),
        )
        reference_expression = reference_expression.with_columns(
            pl.Series("model_inputs_by_member", ['{"0":-2.5,"1":-3.0}'] + [None] * 7),
            pl.when(pl.int_range(pl.len()) == 0).then(None).otherwise(pl.col("model_input"))
            .alias("model_input"),
        )
    probabilities = [0.12] if n_models == 1 else [0.10, 0.14]
    ensemble_model_probs = pl.DataFrame(
        {
            "fold_id": ["2"] * n_models,
            "model_index": list(range(n_models)),
            "species": ["Held out species"] * n_models,
            "prob": probabilities,
        }
    ) if save_members else None
    save_pdf = figures._save_pdf_figure

    def verify_and_save(fig: Figure, path: Path, *, title: str) -> None:
        panel_a = fig.axes[0]
        panel_b = fig.axes[1]
        panel_d = fig.axes[3]
        assert panel_b.get_xlabel() == "Contribution to C4 log-odds"
        equation, = panel_b.get_legend().get_texts()
        expected_equation = "−0.90 (intercept) − 0.80 (shown OGs) − 0.30 (other OGs) = −2.00"
        assert equation.get_text() == expected_equation + (" (mean)" if n_models > 1 else "")
        assert panel_d.get_xlabel() == "Model input (z-score)"
        assert panel_d.get_xlim()[0] < (-2.5 if n_models == 1 else -3.0)
        expected = [-2.0, 1.2] if n_models == 1 else [-2.0, -1.6, 1.2]
        np.testing.assert_allclose(panel_d.collections[-1].get_offsets()[:, 0], expected)
        np.testing.assert_allclose([bar.get_width() for bar in panel_a.patches], probabilities)
        panel_height_pt = panel_a.get_position().height * fig.get_figheight() * 72
        assert all(
            bar.get_height() * panel_height_pt / n_models <= 4.0001 for bar in panel_a.patches
        )
        threshold = panel_a.lines[-1]
        assert threshold.get_linestyle() == ":"
        assert list(threshold.get_xdata()) == [0.5, 0.5]
        tick_labels = [tick.get_text() for tick in panel_a.get_yticklabels()]
        if n_models == 1:
            assert tick_labels == ["2"]
            assert len(panel_a.lines) == 1
            assert panel_a.get_legend() is None
        else:
            assert tick_labels == ["0", "1"]
            assert panel_a.lines[0].get_label() == "OOF aggregate"
            np.testing.assert_allclose(panel_a.lines[0].get_xdata(), [0.12, 0.12])
        save_pdf(fig, path, title=title)

    monkeypatch.setattr(figures, "_save_pdf_figure", verify_and_save)
    manifest, warnings = write_cv_species_evidence_figures(
        run_dir=tmp_path,
        species_evidence=species_evidence,
        features=features,
        reference_expression=reference_expression,
        ensemble_model_probs=ensemble_model_probs,
        trait_name="C4",
        model_input_standardized=True,
        parallel_workers=1,
    )

    assert warnings == []
    assert manifest.height == 1
    row = manifest.row(0, named=True)
    assert row["confusion_group"] == "FN"
    assert row["n_model_predictions"] == n_models
    root = tmp_path / "cv" / "figures" / "species_evidence"
    pdf_path = root / str(row["figure_path"])
    assert ("abstained/" in row["figure_path"]) == (decision_status == "abstained")
    assert pdf_path.exists()
    assert pdf_path.read_bytes().startswith(b"%PDF")
    assert (root / "species_manifest.tsv").exists()
