"""Local sequence diagnostics must reproduce the prediction without held-out references."""

from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import polars as pl
import pytest
import yaml
from scipy.special import expit
from test_amino_acid import fixture_config

from phenoradar import figures
from phenoradar.amino_acid_evidence import (
    EvidenceError,
    _check_folds,
    _effects,
    _frequencies,
    _observations,
    _read,
    _score,
    _targets,
    _training,
    write_amino_acid_evidence,
)
from phenoradar.amino_acid_evidence_figures import _frequency_summary, draw_residue_frequencies
from phenoradar.amino_acid_fold_predictions import (
    FOLD_TABLES,
    _Predictor,
    _score_folds,
    recover_fold_predictions,
)
from phenoradar.amino_acid_run import run_amino_acid
from phenoradar.config import load_and_resolve_config
from phenoradar.figure_runtime import use_trait_state_labels


def test_errors_use_fixed_predictions_and_candidates_require_acceptance():
    data = pl.DataFrame({
        "species": ["a", "b", "c", "d"], "true_label": [1, 0, 1, 0], "fold_id": ["9"] * 4,
        "prob": [.2, .7, .8, .2], "pred_label_fixed_threshold": [0, 1, 1, 0],
        "pred_label_selective": [0, None, 1, 0],
        "decision_status": ["accepted", "abstained", "accepted", "accepted"],
    })
    cv = _targets(data, "cv")
    assert cv["species"].to_list() == ["a", "b"]
    assert cv["confusion_group"].to_list() == ["FN", "FP"]
    assert cv["scope"].to_list() == ["outer_fold_9"] * 2
    assert _targets(data, "inference")["species"].to_list() == ["c"]


@pytest.mark.parametrize("scope", ["outer_fold_7", "final_refit"])
def test_training_references_use_recorded_members_only(tmp_path: Path, scope: str):
    manifest = pl.DataFrame({
        "fold_id": ["7"] * 5, "group_id": ["g", "g", "g", "other", "g"],
        "species": ["a", "b", "omitted", "unused", "held"],
        "pool": ["train"] * 4 + ["validation"], "label": [0, 1, 0, 1, 1],
    })
    audit = pl.DataFrame({
        "scope": [scope, scope, "outer_fold_9"], "group_id": ["g", "other", "g"],
        "selected": [True, False, True], "sampled_species_json": ['["a","b"]', '[]', '["held"]'],
    })
    path = tmp_path / "training_group_subsets.tsv"
    audit.write_csv(path, separator="\t")
    sampled = _training(tmp_path, manifest, [scope]).sort("species")
    assert sampled["species"].to_list() == ["a", "b"]
    assert sampled["label"].to_list() == [0, 1]
    if scope != "final_refit":
        audit.head(1).with_columns(pl.lit('["a","held"]').alias("sampled_species_json")).write_csv(
            path, separator="\t")
        with pytest.raises(EvidenceError, match="split manifest"):
            _training(tmp_path, manifest, [scope])


@pytest.mark.parametrize("weighted", [True, False])
def test_callable_zero_and_unknown_are_distinct(tmp_path: Path, weighted: bool):
    path = tmp_path / "map.tsv"
    coord = {"scope": ["S"] * 4, "sample_set_id": [0] * 4, "species": ["a", "a", "b", "c"],
             "orthogroup": ["OG"] * 4, "alignment_pos_1based": [7] * 4}
    pl.DataFrame({**coord, "is_canonical": [True, True, True, False],
                  "site_tpm_fraction": [.25, .75, 1., 0.], "residue": ["A", "V", "V", "-"]
                  }).write_csv(path, separator="\t")
    wanted = pl.DataFrame(coord).unique().with_columns(pl.lit("A").alias("residue"))
    raw = _frequencies(path, wanted.select("scope").unique(), weighted)
    observed = _observations(raw, wanted).sort("species")
    assert observed["species"].to_list() == ["a", "b"]
    assert observed["frequency"].to_list() == [.25 if weighted else .5, 0.]


def test_ensemble_averages_probabilities_and_counts_absent_effects_as_zero(tmp_path):
    # One model uses this site. The other model is intercept-only. Half the
    # target's residue mass is novel and must contribute exactly zero.
    models = pl.DataFrame({"scope": ["S", "S"], "sample_set_id": [0, 1], "candidate_index": [0, 1],
                           "intercept": [0., -2.], "model_id": [7, 8]})
    effects = pl.DataFrame({"scope": ["S"], "sample_set_id": [0], "candidate_index": [0],
                            "orthogroup": ["OG"], "alignment_pos_1based": [5], "residue": ["A"],
                            "coefficient": [4.], "training_mean": [.5]})
    raw = effects.drop("candidate_index", "coefficient", "training_mean").with_columns(
        pl.lit("a").alias("species"), pl.lit(.5).alias("frequency"))
    expected = (expit(1.) + expit(-2.)) / 2
    targets = pl.DataFrame({"species": ["a"], "scope": ["S"], "prob": [expected]})
    summary, features, members = _score(targets, models, effects, raw, 1)
    assert summary["reconstructed_prob"][0] == pytest.approx(expected)
    assert summary["linear_score_intercept"][0] == -1.
    assert features["contribution_mean"][0] == .5
    assert features["n_selected"][0] == 1
    np.testing.assert_allclose(members["prob"], [expit(1.), expit(-2.)])
    with pytest.raises(EvidenceError, match="reproduce"):
        _score(targets.with_columns(pl.lit(.9).alias("prob")), models, effects, raw, 1)
    empty = _frequencies(tmp_path / "absent", targets, False)
    constant = targets.with_columns(pl.lit(.5).alias("prob"))
    _, features, _ = _score(constant, models.head(1), _effects(tmp_path), empty, 2)
    assert features.is_empty()


def test_full_report_and_standalone_replay_use_only_training_references(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = fixture_config(tmp_path, "tpm_weighted_frequency")
    raw = yaml.safe_load(path.read_text())
    raw["report"]["figures"] = {"formats": ["svg"], "top_features": 1}
    path.write_text(yaml.safe_dump(raw))
    # Reverse one held-out pair, the external label and the unknown profile.
    metadata = tmp_path / "metadata.tsv"
    metadata.write_text(metadata.read_text().replace("s0\t0", "s0\t1").replace("s1\t1", "s1\t0")
                        .replace("external\t1", "external\t0"))
    fasta = tmp_path / "alignments/OG1.faa"
    fasta.write_text(fasta.read_text().replace("unknown_gene\n-XAA", "unknown_gene\n-XVV")
                     .replace("unknown_other\n-XVV", "unknown_other\n-XAA"))
    config = load_and_resolve_config([path])
    run = run_amino_acid(config, tmp_path / "run")
    reference = _read(run / "cv/tables/cv_species_reference_residue_frequency.tsv")
    training = _read(run / "split/tables/split_manifest.tsv").filter(pl.col("pool") == "train")
    training = training.with_columns(("outer_fold_" + pl.col("fold_id")).alias("scope"))
    assert reference.height and not reference.join(
        training, on=["scope", "species"], how="anti").height
    assert _read(run / "external_test/tables/species_evidence.tsv")["species"].to_list() == [
        "external"]
    candidates = _read(run / "inference/tables/candidate_evidence_candidates.tsv")
    assert candidates["species"].to_list() == ["unknown"]
    manifest = run / "cv/figures/species_evidence/species_manifest.tsv"
    checked_sites = False
    for row in _read(manifest).iter_rows(named=True):
        relative = row["figure_path"]
        assert (manifest.parent / relative).is_file() and relative.endswith(".svg")
        svg = ElementTree.parse(manifest.parent / relative)
        text = " ".join(t.text or "" for t in svg.iter("{http://www.w3.org/2000/svg}text"))
        assert "Held-out fold" in text and "probability" in text
        if not row["n_features"]:
            assert "probability" in text and "residue frequency" not in text
            continue
        checked_sites = True
        assert "TPM-weighted f" in text and "Site contribution to " in text
        assert "OG1:" in text and "OOF" in text
        assert all(label in text for label in ("Species (%)", "f=0", "0<f<1", "f=1"))
        for heading in ("coverage", "Decision threshold", "False negative",
                        "intercept", "Expression ("):
            assert heading not in text
    assert checked_sites
    recovered = recover_fold_predictions(run, config)
    for stage, name in FOLD_TABLES.items():
        frame = _read(run / stage / "tables" / name)
        assert set(frame["fold_id"]) == {"1", "2", "3", "4"}
        assert frame.height == 4
        np.testing.assert_allclose(frame["prob"], recovered[stage]["prob"], atol=1e-12, rtol=0)
        diagram = next((run / stage / "figures").rglob("*evidence/**/*.svg"))
        text = diagram.read_text()
        assert "Outer CV fold" in text and "Final refit" in text
        assert "Species (%)" in text and "TPM-weighted f" in text
    assert (run / "external_test/tables/species_refit_model_probabilities.tsv").exists()
    fasta.unlink()
    metadata.unlink()
    Path(config.dataset.amino_acid.sequence_tpm_path).unlink()
    output = tmp_path / "replay"
    config.report.figures.trait_state_labels = {0: "C₃", 1: "C₄"}
    initial_font = list(figures.plt.rcParams["font.family"])
    write_amino_acid_evidence(run, output, config)
    assert figures.plt.rcParams["font.family"] == initial_font
    svg = next((output / "inference/figures").rglob("*.svg")).read_text()
    assert "C₃ mean" in svg and "C₄ mean" in svg and "DejaVu Sans" in svg
    for stage, name in FOLD_TABLES.items():
        path = Path(stage) / "tables" / name
        assert _read(output / path).equals(_read(run / path))
    for stage in ["cv", "external_test", "inference"]:
        assert (output / stage / "tables/abstention_summary.tsv").is_file()
        for file in (output / stage / "tables").glob("*reference_residue_frequency.tsv"):
            assert _read(file).equals(_read(run / stage / "tables" / file.name))
        for file in (output / stage / "tables").glob("*feature_evidence.tsv"):
            data = _read(file)
            assert data["local_rank"].max() == 1
            assert data.equals(_read(run / stage / "tables" / file.name))


@pytest.mark.parametrize("members", [[("0", .7)], [("0", .6), ("1", .8)]])
def test_site_figure_aligns_og_labels_effects_and_frequencies(members):
    # Same OG, two sites, one unobserved target. A zero must still have a diamond.
    a, b = '["OG1",37,"A"]', '["OG1",108,"V"]'
    features = pl.DataFrame({"feature": [a, b], "contribution_mean": [-.5, .25],
                             "target_frequency": [0., None]})
    training = pl.DataFrame({"label": [0, 0, 1, 1, 1], "feature": [a, b, a, b, b],
                             "scope": ["S"] * 5,
                             "frequency": [.3, .6, .5, None, 1.]})
    annotations = pl.DataFrame({"feature": ["OG1"], "orthogroup_annotation": ["Enzyme"]})
    fig = figures._evidence_panels(
        candidate={"species": "Genus_species_SRR123", "prob": .7, "linear_score_kind": "log_odds",
                   "n_models": len(members), "linear_score_intercept": -.8,
                   "linear_score_feature_sum": -.25},
        ordered=features, reference=_frequency_summary(training), target_column="target_frequency",
        model_rows=members, model_label="Outer CV fold", orthogroup_annotations=annotations,
        trait_name="C4", evidence_context="external_test", frequency_label="Residue frequency",
    )
    try:
        probability, effects, composition, frequency = fig.axes
        assert probability.axison and probability.get_ylabel() == "Outer CV fold"
        np.testing.assert_allclose([p.get_width() for p in probability.patches],
                                   [p for _, p in members])
        refit = next(line for line in probability.lines if line.get_label() == "Final refit")
        np.testing.assert_allclose(refit.get_xdata(), [.7, .7])
        assert effects.get_ylim() == composition.get_ylim() == frequency.get_ylim()
        assert composition.get_xlabel() == "Species (%)"
        assert not effects.get_legend()
        assert [tick.get_text() for tick in effects.get_yticklabels()] == [
            "Enzyme\nOG1:37 A", "Enzyme\nOG1:108 V"]
        np.testing.assert_allclose([p.get_width() for p in effects.patches], [-.5, .25])
        assert frequency.get_xlabel() == "Residue frequency"
        assert frequency.get_xlim()[0] < 0 and frequency.get_xlim()[1] > 1
        c0, c1, focal = frequency.collections
        np.testing.assert_allclose(c0.get_offsets()[:, 0], [.3, .6])
        np.testing.assert_allclose(c1.get_offsets()[:, 0], [.5, 1.])
        assert focal.get_offsets().shape == (1, 2)
        assert focal.get_offsets()[0, 0] == 0.
        assert 0 < focal.get_offsets()[0, 1] < .5
    finally:
        figures.plt.close(fig)


def test_frequency_composition_uses_observed_species_and_continuous_means():
    training = pl.DataFrame({
        "scope": ["S"] * 10 + ["T"], "feature": ["a"] * 8 + ["b", "b", "a"],
        "label": [0] * 6 + [1, 1, 0, 1, 0],
        "frequency": [0., .1, 1., 1., None, np.nan, 0., 1., None, None, 0.],
    })
    summary = _frequency_summary(training)
    assert summary.height == 3
    rows = summary.filter(pl.col("scope") == "S").sort("label")
    np.testing.assert_allclose(rows.select("zero", "intermediate", "one", "mean").to_numpy(),
                               [[.25, .25, .50, .525], [.5, 0., .5, .5]])
    fig, ax = figures.plt.subplots(figsize=(3., 2.))
    try:
        with use_trait_state_labels({0: "Control", 1: "Case"}):
            freq = draw_residue_frequencies(
                ax, ["a", "b"], rows, np.array([1., np.nan]),
                "Trait", "candidate", "TPM-weighted f",
            )
        assert [t.get_text() for t in freq.get_legend().get_texts()] == [
            "Control mean", "Case mean", "Focal"]
        np.testing.assert_allclose([p.get_width() for p in ax.patches], [.25, .25, .5, .5, .5])
        np.testing.assert_allclose([p.get_x() for p in ax.patches], [0., .25, .5, 0., .5])
        c0, c1, focal = [c.get_offsets() for c in freq.collections]
        assert len(c0) == len(c1) == len(focal) == 1
        np.testing.assert_allclose([c0[0, 0], c1[0, 0], focal[0, 0]], [.525, .5, 1.])
        assert c0[0, 1] < c1[0, 1] < focal[0, 1]
    finally:
        figures.plt.close(fig)


def test_fold_probabilities_use_all_discovery_samples_and_external_members():
    class Input:
        def matrix(self, store, species):
            return np.array([[float(s)] for s in species])

    def model(intercept, sample):
        return _Predictor(Input(), np.array([1.]), intercept, sample, 10 + sample)

    folds = {"10": [model(0., 0), model(-3., 1)], "2": [model(-1., 0)]}
    data = _score_folds(None, folds, ["1", "2"], ["3"])
    discovery = data["inference"]
    assert discovery.height == 4
    rows = discovery.filter(pl.col("fold_id") == "10").sort("species")
    x = np.array([1., 2.])
    np.testing.assert_allclose(rows["prob"], (expit(x) + expit(x - 3)) / 2)
    external = data["external_test"]
    assert external["model_index"].to_list() == [0, 1, 0]
    assert external["sample_set_id"].to_list() == [0, 1, 0]
    label, bars = figures._evidence_model_rows(external, "external_test")
    assert label == "Outer CV fold / member"
    assert [k for k, _ in bars] == ["2/0", "10/0", "10/1"]
    np.testing.assert_allclose([p for _, p in bars], expit([2., 3., 0.]))
    expected = pl.DataFrame({"species": ["1", "2"]})
    _check_folds(discovery, expected, ["10", "2"], external=False)
    for bad in [discovery.head(3), pl.concat([discovery, discovery.head(1)]),
                discovery.with_columns(pl.lit(float("nan")).alias("prob"))]:
        with pytest.raises(EvidenceError):
            _check_folds(bad, expected, ["10", "2"], external=False)
