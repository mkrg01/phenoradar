from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import yaml
from typer.testing import CliRunner

from phenoradar.amino_acid import AlignmentError, AlignmentStore, fit_amino_acid
from phenoradar.amino_acid_run import predict_amino_acid, run_amino_acid
from phenoradar.cli import app
from phenoradar.config import load_and_resolve_config
from phenoradar.config.schema import AminoAcidConfig, AppConfig


def alignment(path: Path, records: list[tuple[str, str]]) -> Path:
    path.mkdir(exist_ok=True, parents=True)
    (path / "OG1.faa").write_text("".join(f">{name}\n{seq}\n" for name, seq in records))
    return path


def settings(aggregation: str = "aa_frequency", **extra: object) -> AminoAcidConfig:
    return AminoAcidConfig.model_validate(
        {
            "aggregation": aggregation,
            "site_filter": {"min_sample_fraction": 0.5},
            **extra,
        }
    )


def test_site_score_exports_preserve_nonzero_model_scores_and_ranks(tmp_path: Path) -> None:
    from phenoradar.amino_acid import AASite, AATransform
    from phenoradar.amino_acid_outputs import write_site_scores
    from phenoradar.amino_acid_run import AAMember
    from phenoradar.glmnet import GlmnetLogisticRegression
    from phenoradar.model_selection import Candidate

    sites = []
    for column, states in enumerate([4, 2, 2, 2]):
        known = np.arange(20) < states
        sites.append(
            AASite("OG1", column, 1.0, 0, 0, 0.0, known=known, active=known.copy())
        )
    transform = AATransform(settings(), sites, [])
    coefficients = np.array([-1, -1, 1, 1, 3, 0, 0, 0, 2, 1], dtype=float)
    members = []
    for index, beta in enumerate([coefficients, -coefficients, np.zeros_like(coefficients)]):
        model = GlmnetLogisticRegression()
        model.coef_ = beta
        members.append(AAMember(transform, model, f"outer_fold_{index + 1}", 0, Candidate(0, {})))
    write_site_scores(tmp_path, members)
    expected = [4, 3, 3]
    table = pl.read_csv(tmp_path / "amino_acid_site_scores.tsv", separator="\t")
    assert table.height == 6
    first = table.filter(pl.col("scope") == "outer_fold_1").sort("alignment_pos_1based")
    assert first["pss"].to_list() == expected
    assert first["pss_rank"].to_list() == [1, 2, 2]
    assert first["n_known_residue_states"].to_list() == [4, 2, 2]
    np.testing.assert_allclose(first["normalized_pss"], np.array(expected) / sum(expected))
    # Opposite-signed models must not cancel before absolute values.
    second = table.filter(pl.col("scope") == "outer_fold_2").sort("alignment_pos_1based")
    assert first.drop("model_id", "scope").equals(second.drop("model_id", "scope"))
    assert table.filter(pl.col("scope") == "outer_fold_3").is_empty()


def test_default_coverage_uses_ceiling_and_allows_singleton_residues(tmp_path: Path) -> None:
    path = alignment(
        tmp_path / "aa",
        [
            ("s0_g", "AAA"),
            ("s1_g", "AAA"),
            ("s2_g", "AAA"),
            ("s3_g", "VAA"),
            ("s4_g", "-VA"),
            ("s5_g", "--V"),
        ],
    )
    species = [f"s{i}" for i in range(6)]
    with AlignmentStore(path, species) as store:
        fitted = fit_amino_acid(
            store,
            species,
            AminoAcidConfig(aggregation="aa_frequency"),
            y=np.array([0, 1, 0, 1, 0, 1]),
            groups=np.array(["g0", "g0", "g1", "g1", "g2", "g2"]),
        )
    assert [site.column for site in fitted.sites] == [1, 2]
    assert [site.minor_samples for site in fitted.sites] == [1, 1]
    assert [site.sample_fraction for site in fitted.sites] == [5 / 6, 1.0]


@pytest.mark.parametrize("retired", ["min_minor_sample_count", "min_minor_group_count"])
def test_retired_minor_filters_are_rejected(retired: str) -> None:
    with pytest.raises(ValueError, match="Extra inputs are not permitted"):
        AminoAcidConfig.model_validate({"site_filter": {retired: 100}})


@pytest.mark.parametrize("aggregation", ["best_covered", "aa_frequency", "tpm_weighted_frequency"])
def test_major_phenotype_residue_is_not_filtered_by_minor_group_support(
    tmp_path: Path, aggregation: str
) -> None:
    # A occurs in every trait-positive species across three groups and is major.
    # V occurs only in trait-negative species; its group count must not select sites.
    species = [f"s{i}" for i in range(6)]
    records = [(f"{sample}_g", residue) for sample, residue in zip(species, "VAVAAA", strict=True)]
    path = alignment(tmp_path / "aa", records)
    tpm = tpm_table(tmp_path / "tpm.tsv", [(sample, f"{sample}_g", 1) for sample in species])
    config = settings(aggregation)
    schemas, matrices, minor_groups = [], [], []
    with AlignmentStore(
        path,
        species,
        sequence_tpm_path=str(tpm) if aggregation == "tpm_weighted_frequency" else None,
    ) as store:
        for groups in [
            ["g0", "g0", "g1", "g1", "g2", "g2"],
            ["g0", "g0", "g0", "g1", "g2", "g2"],
        ]:
            fitted = fit_amino_acid(
                store,
                species,
                config,
                y=np.array([0, 1, 0, 1, 0, 1]),
                groups=np.array(groups),
            )
            assert [site.column for site in fitted.sites] == [0]
            assert fitted.sites[0].mean[0] == pytest.approx(4 / 6)
            schemas.append(fitted.schema().to_dicts())
            matrices.append(fitted.transform(store, species)[0])
            minor_groups.append(fitted.sites[0].minor_groups)
    assert minor_groups == [2, 1]
    assert schemas[0] == schemas[1]
    np.testing.assert_array_equal(matrices[0], matrices[1])


def test_gap_screen_precedes_frequency_and_counts_species(tmp_path: Path, monkeypatch) -> None:
    path = alignment(
        tmp_path / "aa",
        [
            ("s1_a", "-A-"),
            ("s1_b", "-V-"),
            ("s1_c", "-A-"),
            ("s2_a", "-V-"),
            ("s3_a", "---"),
            ("s4_a", "---"),
        ],
    )
    with AlignmentStore(path, ["s1", "s2", "s3", "s4"]) as store:
        assert store.call_counts(store.ogs["OG1"], ["s1", "s2", "s3", "s4"]).tolist() == [0, 2, 0]
        original = store.frequencies
        checked = []

        def narrow(og, species, columns, **kwargs):
            checked.extend(columns.tolist())
            assert set(columns) <= {1}
            return original(og, species, columns, **kwargs)

        monkeypatch.setattr(store, "frequencies", narrow)
        fitted = fit_amino_acid(
            store,
            ["s1", "s2", "s3", "s4"],
            settings(),
            y=np.array([0, 1, 0, 1]),
            groups=np.array(["a", "a", "b", "b"]),
        )
        assert checked
        assert fitted.sites[0].sample_fraction == 0.5
        raw, coverage, _ = fitted.raw(store, ["s1", "s2", "s3"])
        assert raw[0, 0, 0] == pytest.approx(2 / 3)
        assert raw[0, 0, 17] == pytest.approx(1 / 3)
        assert coverage[:, 0].tolist() == [1.0, 1.0, 0.0]
        assert np.isnan(raw[2]).all()


@pytest.mark.parametrize("cache_frequencies", [False, True])
def test_training_state_and_values_ignore_held_out_changes(
    tmp_path: Path, cache_frequencies: bool,
) -> None:
    path = alignment(tmp_path / "aa", [("s1_g", "A--"), ("s2_g", "V--"), ("held_g", "WWW")])
    signatures = []
    matrices = []
    for held in ["WWW", "---"]:
        alignment(path, [("s1_g", "A--"), ("s2_g", "V--"), ("held_g", held)])
        with AlignmentStore(
            path, ["s1", "s2", "held"], cache_frequencies=cache_frequencies,
        ) as store:
            state = fit_amino_acid(
                store, ["s1", "s2"], settings(), y=np.array([0, 1]), groups=np.array(["a", "b"])
            )
            signatures.append(state.schema().to_dicts())
            matrices.append(state.transform(store, ["s1", "s2"])[0])
            unknown = state.transform(store, ["held"])[0]
            assert np.all(unknown == 0)
    assert signatures[0] == signatures[1]
    np.testing.assert_array_equal(*matrices)


def test_novel_fraction_is_neutral_without_losing_known_fraction(tmp_path: Path) -> None:
    path = alignment(
        tmp_path / "aa", [("s1_g", "A"), ("s2_g", "V"), ("held_a", "A"), ("held_w", "W")]
    )
    with AlignmentStore(path, ["s1", "s2", "held"]) as store:
        state = fit_amino_acid(
            store, ["s1", "s2"], settings(), y=np.array([0, 1]), groups=np.array(["a", "b"])
        )
        x, coverage, _ = state.transform(store, ["s1", "held"])
        np.testing.assert_allclose(x[1], 0.5 * x[0])
        assert coverage[1, 0] == 0.5


def test_representative_uses_filtered_sites_and_stable_id_tie(tmp_path: Path) -> None:
    path = alignment(
        tmp_path / "aa",
        [
            ("s1_z", "--AV"),
            ("s1_a", "AA--"),
            ("s2_g", "VV--"),
            ("held_z", "VVWW"),
            ("held_a", "AA--"),
        ],
    )
    with AlignmentStore(path, ["s1", "s2", "held"]) as store:
        state = fit_amino_acid(
            store,
            ["s1", "s2"],
            settings("best_covered"),
            y=np.array([0, 1]),
            groups=np.array(["a", "b"]),
        )
        assert [site.column for site in state.sites] == [0, 1]
        raw, _, representatives = state.raw(store, ["s1", "held"])
        assert [row["sequence_id"] for row in representatives] == ["s1_a", "held_a"]
        assert np.all(raw[:, :, 0] == 1)


def test_representatives_are_frozen_before_ranking_and_ignore_held_out(tmp_path: Path) -> None:
    species = [f"s{i}" for i in range(4)]
    records = [
        record
        for i, sample in enumerate(species)
        for record in [
            (f"{sample}_a", "V--" if i % 2 == 0 else "A--"),
            (f"{sample}_z", "AAA" if i % 2 == 0 else "VVV"),
        ]
    ]
    signatures = []
    for held in ["AAA", "VVV"]:
        path = alignment(tmp_path / "aa", records + [("held_a", "V--"), ("held_z", held)])
        with AlignmentStore(path, [*species, "held"]) as store:
            state = fit_amino_acid(
                store,
                species,
                settings(
                    "best_covered",
                    ranked_site_filter={
                        "method": "within_contrast_group",
                        "max_sites": 1,
                        "min_contrast_groups": 2,
                    },
                ),
                y=np.array([0, 1, 0, 1]),
                groups=np.array(["g0", "g0", "g1", "g1"]),
                contrast_groups=np.array(["g0", "g0", "g1", "g1"]),
            )
            # All-gene frequencies cancel the signal at column 0. Frozen representatives
            # make all three columns equally predictive, so column 0 wins the stable tie.
            assert [site.column for site in state.sites] == [0]
            np.testing.assert_array_equal(state.scoring_columns("OG1"), [0, 1, 2])
            signatures.append(state.schema().to_dicts())
            raw, _, chosen = state.raw(store, ["s0", "held"])
            assert [row["sequence_id"] for row in chosen] == ["s0_z", "held_z"]
            assert [row["n_valid_scoring_sites"] for row in chosen] == [3, 3]
            assert [row["n_valid_model_sites"] for row in chosen] == [1, 1]
            assert raw[1, 0, 0 if held == "AAA" else 17] == 1
    assert signatures[0] == signatures[1]


def test_constant_composition_is_retained_for_intercept_only_fitting(tmp_path: Path) -> None:
    from phenoradar.glmnet import GlmnetLogisticRegression

    path = alignment(tmp_path / "aa", [
        ("s1_a", "A"), ("s1_v", "V"), ("s2_a", "A"), ("s2_v", "V"),
        ("held_a", "A"),
    ])
    with AlignmentStore(path, ["s1", "s2", "held"]) as store:
        fitted = fit_amino_acid(
            store, ["s1", "s2"], settings(), y=np.array([0, 1]),
            groups=np.array(["a", "b"]),
        )
        matrix = fitted.matrix(store, ["s1", "s2"])
        assert matrix.shape == (2, 2)
        np.testing.assert_array_equal(matrix, 0)
        model = GlmnetLogisticRegression().fit(matrix, np.array([0, 1]))
        np.testing.assert_array_equal(model.coef_, 0)
        np.testing.assert_allclose(model.predict_proba(fitted.matrix(store, ["held"])), .5)


@pytest.mark.parametrize(
    "records,message",
    [
        ([("s1_g", "AA"), ("s2_g", "A")], "Unequal"),
        ([("s1_g", "AA"), ("s1_g", "VV")], "Duplicate"),
        ([("s1_g", "A1")], "Invalid sequence character"),
        ([("unknown_g", "A")], "Cannot uniquely map"),
    ],
)
def test_input_validation(tmp_path: Path, records, message: str) -> None:
    path = alignment(tmp_path / "aa", records)
    with pytest.raises(AlignmentError, match=message):
        AlignmentStore(path, ["s1", "s2"])


def fixture_config(tmp_path: Path, aggregation: str, *, full: bool = True) -> Path:
    metadata = tmp_path / "metadata.tsv"
    lines = ["species\tC4\tcontrast_pair_id\tfamily"]
    records = []
    for i in range(8):
        lines.append(f"s{i}\t{i % 2}\tg{i // 2}\tF{i // 2}")
        records.append((f"s{i}_gene", "-X" + ("AA" if i % 2 == 0 else "VV") + "*--"))
    lines.extend(["external\t1\t\tF", "unknown\t\t\tF"])
    records.extend([("external_gene", "-XVV*--"), ("unknown_gene", "-XAA*--")])
    if aggregation == "tpm_weighted_frequency":
        records += [
            (name.replace("_gene", "_other"), seq.translate(str.maketrans("AV", "VA")))
            for name, seq in list(records)
        ]
    metadata.write_text("\n".join(lines) + "\n")
    aa = alignment(tmp_path / "alignments", records)
    config = {
        "feature_mode": "amino_acid",
        "dataset": {
            "metadata": {"split_group_col": "contrast_pair_id", "path": str(metadata)},
            "amino_acid": {"alignment_dir": str(aa)},
        },
        "preprocess": {
            "amino_acid": {
                "aggregation": aggregation,
                "site_filter": {"min_sample_fraction": 0.5},
                "ranked_site_filter": {
                        "method": "within_contrast_group",
                        "max_sites": 10,
                        "min_contrast_groups": 1,
                    },
            },
        },
        "sampling": {
                "strategy": "all_samples",
                "max_samples_per_trait_state_per_group": None,
            },
        "model_selection": {
                "selected_candidate_count": 1,
                "inner_cv_strategy": "logo",
                "search_space": {"lambda": [0.01, 0.1], "alpha": [0.95]},
            },
        "runtime": {
            "execution_stage": "full_run" if full else "cv_only",
            "n_jobs": 1,
        },
        "report": {},
    }
    if aggregation == "tpm_weighted_frequency":
        tpm = tmp_path / "sequence_tpm.tsv.gz"
        with gzip.open(tpm, "wt") as handle:
            handle.write("species\tsequence_id\ttpm\n")
            for name, _ in records:
                handle.write(
                    f"{name.rsplit('_', 1)[0]}\t{name}\t{9 if name.endswith('_gene') else 1}\n"
                )
        config["dataset"]["amino_acid"]["sequence_tpm_path"] = str(tpm)
    path = tmp_path / "config.yml"
    path.write_text(yaml.safe_dump(config))
    return path


@pytest.mark.parametrize("aggregation", ["aa_frequency", "best_covered", "tpm_weighted_frequency"])
def test_nested_cv_refit_bundle_and_coordinates(
    tmp_path: Path, aggregation: str,
) -> None:
    config_path = fixture_config(tmp_path, aggregation)
    if aggregation == "tpm_weighted_frequency":
        payload = yaml.safe_load(config_path.read_text())
        del payload["preprocess"]["amino_acid"]["aggregation"]
        config_path.write_text(yaml.safe_dump(payload))
    config = load_and_resolve_config([config_path])
    destination = run_amino_acid(config, tmp_path / "run")
    oof = pl.read_csv(destination / "cv/tables/prediction_cv.tsv", separator="\t")
    assert oof.height == 8
    assert oof["prob"].is_finite().all()
    assert (destination / "cv/tables/model_selection_trials.tsv").exists()
    assert (destination / "cv/tables/amino_acid_site_stability.tsv").exists()
    assert not (destination / "cv/figures/amino_acid_frequency_heatmap.svg").exists()
    assert (destination / "cv/tables/top_amino_acid_frequencies.tsv").exists()
    coordinates = pl.read_csv(
        destination / "cv/tables/selected_site_sequence_map.tsv", separator="\t"
    )
    assert set(coordinates["alignment_pos_1based"]) == {3, 4}
    assert set(coordinates["sequence_pos_1based"]) == {2, 3}
    assert set(coordinates["residue"]) == {"A", "V"}
    if aggregation == "tpm_weighted_frequency":
        assert set(coordinates["sequence_tpm"]) == {1, 9}
        np.testing.assert_allclose(sorted(set(coordinates["site_tpm_fraction"])), [0.1, 0.9])
        assert (destination / "model/tables/sequence_tpm_input.tsv").exists()
        # A portable bundle needs only selected OGs' weights, not the original input.
        Path(config.dataset.amino_acid.sequence_tpm_path).unlink()
    subset = tmp_path / "subset.tsv"
    subset.write_text("species\nunknown\n")
    predicted = predict_amino_acid(
        destination / "model_bundle", tmp_path / "predict", metadata_path=subset
    )
    after = pl.read_csv(predicted / "inference/tables/prediction_inference.tsv", separator="\t")
    before = pl.read_csv(destination / "inference/tables/prediction_inference.tsv", separator="\t")
    np.testing.assert_array_equal(after["prob"].to_numpy(), before["prob"].to_numpy())
    name = "amino_acid_site_scores.tsv"
    for stage in ["cv", "model"]:
        scores = pl.read_csv(destination / stage / "tables" / name, separator="\t")
        assert set(scores["alignment_pos_1based"]) == {3, 4}
        assert scores["pss"].is_finite().all()
        assert (scores["pss"] > 0).all()
        assert not any("effect_range" in column for column in scores.columns)
        assert not (destination / stage / "tables/amino_acid_site_effect_range.tsv").exists()
    fitted_scores = pl.read_csv(destination / "model/tables" / name, separator="\t")
    predicted_scores = pl.read_csv(predicted / "inference/tables" / name, separator="\t")
    # Model interpretation must not depend on the requested prediction species.
    assert fitted_scores.equals(predicted_scores)
    state_path = destination / "model_bundle/model_state.joblib"
    state_path.write_bytes(state_path.read_bytes() + b"tampered")
    with pytest.raises(AlignmentError, match="checksum"):
        predict_amino_acid(destination / "model_bundle", tmp_path / "bad")


def test_representative_bundle_and_coordinates_keep_pre_rank_gene_choices(tmp_path: Path) -> None:
    config_path = fixture_config(tmp_path, "best_covered")
    payload = yaml.safe_load(config_path.read_text())
    fasta = Path(payload["dataset"]["amino_acid"]["alignment_dir"]) / "OG1.faa"
    lines = fasta.read_text().splitlines()
    for name, sequence in zip(lines[::2], lines[1::2], strict=True):
        other = name.removesuffix("_gene") + "_a"
        residue = "V" if sequence[2] == "A" else "A"
        with fasta.open("a") as handle:
            handle.write(f"{other}\n-X{residue}-*--\n")
    payload["preprocess"]["amino_acid"]["ranked_site_filter"]["max_sites"] = 1
    config_path.write_text(yaml.safe_dump(payload))
    destination = run_amino_acid(load_and_resolve_config([config_path]), tmp_path / "run")
    manifest = json.loads((destination / "model_bundle/bundle_manifest.json").read_text())
    assert manifest["bundle_format_version"] == "aa-5"
    assert manifest["representative_selection"] == "quality_filtered_sites"
    subset = tmp_path / "subset.tsv"
    subset.write_text("species\nunknown\n")
    predicted = predict_amino_acid(
        destination / "model_bundle", tmp_path / "prediction", metadata_path=subset
    )
    coordinates = pl.read_csv(
        predicted / "inference/tables/selected_site_sequence_map.tsv", separator="\t"
    )
    assert coordinates["sequence_id"].to_list() == ["unknown_gene"]
    assert coordinates["alignment_pos_1based"].to_list() == [3]
    before = pl.read_csv(destination / "inference/tables/prediction_inference.tsv", separator="\t")
    after = pl.read_csv(predicted / "inference/tables/prediction_inference.tsv", separator="\t")
    np.testing.assert_array_equal(after["prob"].to_numpy(), before["prob"].to_numpy())


def test_cli_run_and_predict_need_no_tpm(tmp_path: Path, monkeypatch) -> None:
    config = fixture_config(tmp_path, "aa_frequency")
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    result = runner.invoke(app, ["run", "-c", str(config), "--quiet"])
    assert result.exit_code == 0, result.output + repr(result.exception)
    runs = list((tmp_path / "runs").glob("*run*"))
    assert len(runs) == 1
    result = runner.invoke(
        app, ["predict", "--model-bundle", str(runs[0] / "model_bundle"), "--quiet"]
    )
    assert result.exit_code == 0, result.output + repr(result.exception)
    predict_config = yaml.safe_load(config.read_text())
    predict_config["report"]["figures"] = {"formats": ["svg"]}
    config.write_text(yaml.safe_dump(predict_config))
    result = runner.invoke(
        app,
        ["predict", "--model-bundle", str(runs[0] / "model_bundle"), "-c", str(config), "--quiet"],
    )
    assert result.exit_code == 0, result.output + repr(result.exception)
    for extension in ("svg", "pdf"):
        assert len(list((tmp_path / "runs").glob(
            f"*_predict_*/inference/figures/probability_distribution.{extension}",
        ))) == 1
    metadata = json.loads((runs[0] / "run_metadata.json").read_text())
    assert metadata["feature_mode"] == "amino_acid"


def tpm_table(path: Path, rows: list[tuple[str, str, object]]) -> Path:
    path.write_text("species\tsequence_id\ttpm\n" + "".join(f"{s}\t{g}\t{v}\n" for s, g, v in rows))
    return path


@pytest.mark.parametrize("cached", [False, True])
def test_weighted_frequencies_gaps_zero_and_scale(tmp_path: Path, cached: bool) -> None:
    path = alignment(
        tmp_path / "aa",
        [
            ("s1_a", "AAA-"),
            ("s1_v", "V-XX"),
            ("s1_z", "WWWW"),
            ("s2_a", "AAAA"),
            ("s2_v", "VVVV"),
        ],
    )
    for scale in [1, 1e300]:
        tpm = tpm_table(
            tmp_path / "tpm.tsv",
            [
                ("s1", "s1_a", scale),
                ("s1", "s1_v", 3 * scale),
                ("s1", "s1_z", 0),
                ("s2", "s2_a", 0),
                ("s2", "s2_v", 0),
                ("unrelated", "other", "not-a-number"),
            ],
        )
        with AlignmentStore(
            path,
            ["s1", "s2"],
            sequence_tpm_path=str(tpm),
            sequence_tpm_cache_dir=tmp_path / "cache" if cached else None,
        ) as store:
            og = store.ogs["OG1"]
            q, c, _ = store.frequencies(og, ["s1", "s2"], np.arange(4), weighted=True)
            np.testing.assert_allclose(q[0, 0, [0, 17, 18]], [0.25, 0.75, 0])
            np.testing.assert_allclose(q[0, 1:3, 0], [1, 1])
            np.testing.assert_allclose(c[0], [1, 0.25, 0.25, 0])
            assert np.isnan(q[0, 3]).all()
            assert np.isnan(q[1]).all()
            assert store.call_counts(og, ["s1", "s2"], weighted=True).tolist() == [1, 1, 1, 0]
            # Unweighted mode continues to count zero-TPM genes.
            unweighted, _, _ = store.frequencies(og, ["s1"], np.arange(4))
            assert unweighted[0, 3, 18] == 1


@pytest.mark.parametrize(
    "values,message",
    [
        ([], "Missing sequence TPM"),
        ([1, 2], "Duplicate sequence TPM"),
        ([-1], "finite and nonnegative"),
        (["nan"], "finite and nonnegative"),
        (["inf"], "finite and nonnegative"),
        (["NA"], "Invalid sequence TPM"),
    ],
)
@pytest.mark.parametrize("cached", [False, True])
def test_weighted_tpm_validation(tmp_path: Path, values, message: str, cached: bool) -> None:
    path = alignment(tmp_path / "aa", [("s1_a", "A")])
    tpm = tpm_table(tmp_path / "tpm.tsv", [("s1", "s1_a", v) for v in values])
    for _ in range(2):
        with pytest.raises(AlignmentError, match=message):
            AlignmentStore(
                path,
                ["s1"],
                sequence_tpm_path=str(tpm),
                sequence_tpm_cache_dir=tmp_path / "cache" if cached else None,
            )


@pytest.mark.parametrize("cache_frequencies", [False, True])
def test_weighted_selection_uses_weights_and_training_only(
    tmp_path: Path, cache_frequencies: bool,
) -> None:
    path = alignment(
        tmp_path / "aa",
        [
            ("s1_a", "AA"),
            ("s1_v", "V-"),
            ("s2_a", "AA"),
            ("s2_v", "V-"),
            ("held_a", "WW"),
            ("held_v", "V-"),
        ],
    )
    schemas = []
    xs = []
    for held_weights in [(100, 0), (0, 100)]:
        tpm = tpm_table(
            tmp_path / "tpm.tsv",
            [
                ("s1", "s1_a", 3),
                ("s1", "s1_v", 1),
                ("s2", "s2_a", 0),
                ("s2", "s2_v", 10),
                ("held", "held_a", held_weights[0]),
                ("held", "held_v", held_weights[1]),
            ],
        )
        with AlignmentStore(
            path, ["s1", "s2", "held"], sequence_tpm_path=str(tpm),
            cache_frequencies=cache_frequencies,
        ) as store:
            state = fit_amino_acid(
                store,
                ["s1", "s2"],
                settings(
                    "tpm_weighted_frequency",
                    site_filter={
                        "min_sample_fraction": 1.0,
                    },
                ),
                y=np.array([0, 1]),
                groups=np.array(["a", "b"]),
            )
            assert [s.column for s in state.sites] == [0]
            schemas.append(state.schema().to_dicts())
            xs.append(state.transform(store, ["s1", "s2"])[0])
            raw, coverage, _ = state.raw(store, ["held"])
            x, information, _ = state.transform(store, ["held"])
            assert coverage[0, 0] == 1
            if held_weights[1] == 0:
                assert information[0, 0] == 0
                assert np.all(x == 0)  # Previously unseen W has neutral effect.
            else:
                assert raw[0, 0, 17] == 1
    assert schemas[0] == schemas[1]
    np.testing.assert_array_equal(*xs)


def test_weighted_bundle_override_and_checksums(tmp_path: Path, monkeypatch) -> None:
    config_path = fixture_config(tmp_path, "tpm_weighted_frequency")
    config = load_and_resolve_config([config_path])
    destination = run_amino_acid(config, tmp_path / "run")
    subset = tmp_path / "subset.tsv"
    subset.write_text("species\nunknown\n")
    override = tpm_table(
        tmp_path / "new_tpm.tsv",
        [
            ("unknown", "unknown_gene", 1),
            ("unknown", "unknown_other", 9),
        ],
    )
    predicted = predict_amino_acid(
        destination / "model_bundle",
        tmp_path / "override",
        metadata_path=subset,
        sequence_tpm_path=override,
    )
    probability = pl.read_csv(
        predicted / "inference/tables/prediction_inference.tsv", separator="\t",
    )["prob"][0]
    original = pl.read_csv(
        destination / "inference/tables/prediction_inference.tsv", separator="\t",
    )["prob"][0]
    external = pl.read_csv(
        destination / "external_test/tables/prediction_external_test.tsv", separator="\t"
    )["prob"][0]
    assert probability > original
    assert probability == pytest.approx(external)
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(
        app,
        [
            "predict",
            "--model-bundle",
            str(destination / "model_bundle"),
            "--metadata-path",
            str(subset),
            "--sequence-tpm-path",
            str(override),
            "--quiet",
        ],
    )
    assert result.exit_code == 0, result.output + repr(result.exception)
    payload = destination / "model_bundle/sequence_tpm.tsv.gz"
    payload.write_bytes(payload.read_bytes() + b"tampered")
    with pytest.raises(AlignmentError, match="checksum"):
        predict_amino_acid(destination / "model_bundle", tmp_path / "bad")


def test_tpm_cache_is_automatic_without_a_config_key(tmp_path: Path, monkeypatch) -> None:
    config_path = fixture_config(tmp_path, "tpm_weighted_frequency")
    monkeypatch.chdir(tmp_path)
    config = load_and_resolve_config([config_path])
    first = run_amino_acid(config, tmp_path / "first")
    second = run_amino_acid(config, tmp_path / "second")
    cache = tmp_path / "runs/.phenoradar_cache/sequence_tpm"
    assert list(cache.glob("*/part-*.parquet"))
    first_input = pl.read_csv(first / "model/tables/sequence_tpm_input.tsv", separator="\t")
    second_input = pl.read_csv(second / "model/tables/sequence_tpm_input.tsv", separator="\t")
    assert first_input.filter(pl.col("scope") == "training_pool")["cache_hit"].to_list() == [False]
    assert second_input["cache_hit"].all()
    first_oof = pl.read_csv(
        first / "cv/tables/prediction_cv.tsv", separator="\t",
    ).sort("sample_id")
    second_oof = pl.read_csv(
        second / "cv/tables/prediction_cv.tsv", separator="\t",
    ).sort("sample_id")
    np.testing.assert_array_equal(first_oof["prob"].to_numpy(), second_oof["prob"].to_numpy())


def test_weighted_config_requires_tpm() -> None:
    with pytest.raises(ValueError, match="sequence_tpm_path"):
        AppConfig.model_validate(
            {
                "feature_mode": "amino_acid",
                "dataset": {"amino_acid": {"alignment_dir": "aa"}},
                "preprocess": {"amino_acid": {"aggregation": "tpm_weighted_frequency"}},
            }
        )


def test_sequence_config_preserves_expression_defaults() -> None:
    assert AppConfig().feature_mode == "expression"
    with pytest.raises(ValueError, match="alignment_dir"):
        AppConfig.model_validate({"feature_mode": "amino_acid"})


@pytest.mark.parametrize("mode", ["expression", "amino_acid", "combined"])
def test_default_weighted_aggregation_requires_tpm_only_when_active(mode: str) -> None:
    raw = {
        "feature_mode": mode,
        "dataset": {"amino_acid": {"alignment_dir": "aa"}},
        "preprocess": {
            "expression": {
                    "absent_feature_fill": "nan", "missing_expression": {"method": "neutral"},
                },
        },
    }
    if mode != "expression":
        with pytest.raises(ValueError, match="sequence_tpm_path"):
            AppConfig.model_validate(raw)
        raw["dataset"]["amino_acid"]["sequence_tpm_path"] = "sequence_tpm.tsv.gz"
    config = AppConfig.model_validate(raw)
    assert config.preprocess.amino_acid.aggregation == "tpm_weighted_frequency"


@pytest.mark.parametrize("strategy", ["grid", "random"])
def test_shared_search_strategies(tmp_path: Path, strategy: str) -> None:
    config_path = fixture_config(tmp_path, "aa_frequency", full=False)
    payload = yaml.safe_load(config_path.read_text())
    payload["model_selection"].update(
        search_strategy=strategy, trial_count=None if strategy == "grid" else 2,
        selection_rule="one_se",
    )
    config_path.write_text(yaml.safe_dump(payload))
    run_amino_acid(load_and_resolve_config([config_path]), tmp_path / "run")
    selected = pl.read_csv(tmp_path / "run/cv/tables/model_selection_selected.tsv", separator="\t")
    assert selected.height == 4
    assert selected["score"].is_finite().all()
    assert set(selected["selection_rule"]) == {"one_se"}


def test_condition_comparison_uses_shared_split(tmp_path: Path, monkeypatch) -> None:
    config_path = fixture_config(tmp_path, "aa_frequency", full=False)
    payload = yaml.safe_load(config_path.read_text())
    payload["preprocess"]["amino_acid"]["aggregation"] = [
        "best_covered",
        "aa_frequency",
        "tpm_weighted_frequency",
    ]
    records = [
        line[1:]
        for line in (
            Path(payload["dataset"]["amino_acid"]["alignment_dir"]) / "OG1.faa"
        ).read_text().splitlines()
        if line.startswith(">")
    ]
    tpm = tpm_table(tmp_path / "tpm.tsv", [(r.rsplit("_", 1)[0], r, 1) for r in records])
    payload["dataset"]["amino_acid"]["sequence_tpm_path"] = str(tpm)
    config_path.write_text(yaml.safe_dump(payload))
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(app, ["run", "-c", str(config_path), "--quiet"])
    assert result.exit_code == 0, result.output + repr(result.exception)
    studies = list((tmp_path / "runs").glob("*study*"))
    assert len(studies) == 1
    fingerprints = [
        json.loads(p.read_text())["split_fingerprint"]
        for p in studies[0].glob("conditions/*/run_metadata.json")
    ]
    assert len(fingerprints) == 3
    assert len(set(fingerprints)) == 1
    metadata = [
        json.loads(p.read_text()) for p in studies[0].glob("conditions/*/run_metadata.json")
    ]
    assert len({m["dataset_fingerprint"] for m in metadata}) == 2
    assert (studies[0] / "tables/condition_metrics.tsv").exists()


def test_frozen_coordinate_hash_is_required(tmp_path: Path) -> None:
    config_path = fixture_config(tmp_path, "aa_frequency")
    config = load_and_resolve_config([config_path])
    run_amino_acid(config, tmp_path / "run")
    aa = Path(config.dataset.amino_acid.alignment_dir) / "OG1.faa"
    aa.write_text(aa.read_text().replace("-XAA*--", "-XAW*--", 1))
    with pytest.raises(AlignmentError, match="coordinate identity"):
        predict_amino_acid(tmp_path / "run/model_bundle", tmp_path / "bad")


def test_empty_site_after_representative_choice_is_filtered(tmp_path: Path) -> None:
    # First two sites win gene selection; the third site remains in the fixed
    # scoring mask but has no observation in any chosen representative.
    path = alignment(
        tmp_path / "aa", [("s1_a", "AA-"), ("s1_b", "--A"), ("s2_a", "VV-"), ("s2_b", "--V")]
    )
    with AlignmentStore(path, ["s1", "s2"]) as store:
        state = fit_amino_acid(
            store,
            ["s1", "s2"],
            settings("best_covered"),
            y=np.array([0, 1]),
            groups=np.array(["a", "b"]),
        )
        assert [site.column for site in state.sites] == [0, 1]
        np.testing.assert_array_equal(state.scoring_columns("OG1"), [0, 1, 2])
        from phenoradar.amino_acid_run import AAMember, predict_members
        from phenoradar.glmnet import GlmnetLogisticRegression
        from phenoradar.model_selection import Candidate

        x, _, _ = state.transform(store, ["s1", "s2"])
        model = GlmnetLogisticRegression(lambda_=0.1).fit(x, np.array([0, 1]))
        config = AppConfig.model_validate(
            {
                "feature_mode": "amino_acid",
                "dataset": {"amino_acid": {"alignment_dir": str(path)}},
                "preprocess": {"amino_acid": {"aggregation": "best_covered"}},
                "abstention": {"enabled": True},
            }
        )
        result = predict_members(
            config, store, ["s1", "s2"], [AAMember(state, model, "test", 0, Candidate(0, {}))]
        )
        assert result["prob"].is_finite().all()
        assert result["information_coverage"].min() == pytest.approx(1)


def test_automatic_species_assignment_supports_exact_ids_and_gene_suffixes(tmp_path: Path) -> None:
    path = alignment(
        tmp_path / "aa",
        [("Genus_species", "A"), ("Genus_species_gene_isoform_1", "V"), ("Other_taxon_g", "A")],
    )
    with AlignmentStore(path, ["Genus_species", "Other_taxon"]) as store:
        assert store.ogs["OG1"].species_rows == {"Genus_species": [0, 1], "Other_taxon": [2]}


def test_automatic_species_assignment_rejects_ambiguous_metadata_prefixes(tmp_path: Path) -> None:
    path = alignment(tmp_path / "aa", [("s1_sub_gene", "A")])
    with pytest.raises(AlignmentError, match="Cannot uniquely map.*ambiguous IDs"):
        AlignmentStore(path, ["s1", "s1_sub"])


@pytest.mark.parametrize("aggregation", ["best_covered", "aa_frequency", "tpm_weighted_frequency"])
def test_none_ignores_site_limit_but_keeps_quality_filters(
    tmp_path: Path, aggregation: str
) -> None:
    species = ["s1", "s2"]
    records = [("s1_g", "AA-A"), ("s2_g", "VVVA")]
    path = alignment(tmp_path / "aa", records)
    tpm = tpm_table(tmp_path / "tpm.tsv", [(s, f"{s}_g", 1) for s in species])
    with AlignmentStore(
        path, species,
        sequence_tpm_path=str(tpm) if aggregation == "tpm_weighted_frequency" else None,
    ) as store:
        states = [
            fit_amino_acid(
                store, species,
                settings(
                    aggregation,
                    site_filter={"min_sample_fraction": 1},
                    ranked_site_filter={"method": "none", "max_sites": limit},
                ),
                y=np.array([0, 1]), groups=np.array(["a", "b"]),
            )
            for limit in [1, 100]
        ]
        assert [site.column for site in states[0].sites] == [0, 1]
        assert states[0].schema().equals(states[1].schema())
        np.testing.assert_array_equal(
            states[0].transform(store, species)[0], states[1].transform(store, species)[0]
        )


@pytest.mark.parametrize("aggregation", ["best_covered", "aa_frequency", "tpm_weighted_frequency"])
def test_blocked_disk_backed_matrices_preserve_features_and_representatives(
    tmp_path: Path, monkeypatch, aggregation: str,
) -> None:
    import phenoradar.amino_acid as aa

    records = [
        ("s1_a", "AA-AV"), ("s1_b", "-VAVA"),
        ("s2_a", "VVVVA"), ("s2_b", "A-AVV"),
        ("held_a", "WX-VA"), ("held_b", "AAVVV"),
    ]
    path = alignment(tmp_path / "aa", records)
    tpm = tpm_table(
        tmp_path / "tpm.tsv",
        [(name.split("_")[0], name, 0 if name == "held_b" else i + 1)
         for i, (name, _) in enumerate(records)],
    )
    train, targets = ["s1", "s2"], ["s1", "s2", "held", "absent"]
    with AlignmentStore(
        path, targets,
        sequence_tpm_path=str(tpm) if aggregation == "tpm_weighted_frequency" else None,
    ) as store:
        def fit():
            return fit_amino_acid(
                store, train, settings(aggregation),
                y=np.array([0, 1]), groups=np.array(["a", "b"]),
            )

        baseline = fit()
        raw, coverage, reps = baseline.raw(store, targets)
        x, information, transform_reps = baseline.transform(store, targets)
        # One site per block and both result matrices spilled to temporary disk.
        monkeypatch.setattr(aa, "MAX_MATRIX_CELLS", 3)
        blocked = fit()
        actual_raw, actual_coverage, actual_reps = blocked.raw(store, targets)
        actual_x, actual_information, actual_transform_reps = blocked.transform(store, targets)
        assert blocked.schema().equals(baseline.schema())
        for site, expected in zip(blocked.sites, baseline.sites, strict=True):
            np.testing.assert_array_equal(site.mean, expected.mean)
            np.testing.assert_array_equal(site.known, expected.known)
            np.testing.assert_array_equal(site.active, expected.active)
        np.testing.assert_array_equal(actual_raw, raw)
        np.testing.assert_array_equal(actual_coverage, coverage)
        np.testing.assert_array_equal(actual_x, x)
        np.testing.assert_array_equal(actual_information, information)
        assert actual_reps == reps
        assert actual_transform_reps == transform_reps == reps
        assert isinstance(actual_raw, np.memmap)
        assert isinstance(actual_x, np.memmap)
        assert isinstance(actual_information, np.memmap)


@pytest.mark.parametrize("weighted", [False, True])
def test_frequency_cache_reuses_columns_across_species_subsets_and_cleans_up(
    tmp_path: Path, monkeypatch, weighted: bool,
) -> None:
    path = alignment(tmp_path / "aa", [
        ("s1_a", "AA-VX"), ("s1_b", "VVA-*"),
        ("s2_a", "VVVAA"), ("held_g", "WWWWW"), ("zero_g", "AAAAA"),
    ])
    species = ["s1", "s2", "held", "zero", "absent"]
    tpm = tpm_table(tmp_path / "tpm.tsv", [
        ("s1", "s1_a", 3), ("s1", "s1_b", 1), ("s2", "s2_a", 5),
        ("held", "held_g", 2), ("zero", "zero_g", 0),
    ])
    with AlignmentStore(
        path, species, sequence_tpm_path=str(tpm), cache_frequencies=True,
    ) as store:
        og = store.ogs["OG1"]
        compute = store._compute_frequencies
        calls = []

        def tracked(og, samples, columns, **kwargs):
            calls.append((list(samples), columns.tolist(), kwargs["weighted"]))
            return compute(og, samples, columns, **kwargs)

        monkeypatch.setattr(store, "_compute_frequencies", tracked)
        for samples, columns in [
            (["s2", "s1"], [2, 0, 2]),
            (["held", "s1", "absent", "s1", "zero"], [0, 1]),
            (["s1", "s2"], [2, 1, 0]),
        ]:
            columns = np.array(columns)
            expected = compute(og, samples, columns, weighted=weighted)
            actual = store.frequencies(og, samples, columns, weighted=weighted)
            np.testing.assert_array_equal(actual[0], expected[0])
            np.testing.assert_array_equal(actual[1], expected[1])
            assert actual[2] == expected[2]
            actual[0][:] = 99  # Returned arrays cannot modify cached compositions.
            actual[1][:] = 99
        assert [c[1] for c in calls] == [[0, 2], [1]]
        assert all(set(c[0]) == {"s1", "s2", "held", "zero"} for c in calls)
        cache = store._frequency_caches[("OG1", weighted)]
        cache_path = cache.path
        assert 0 < cache_path.stat().st_size < 3 * 4 * 21 * 4
        other = store.frequencies(og, ["s1"], np.array([0]), weighted=not weighted)[0]
        assert other[0, 0, 0] == pytest.approx(0.5 if weighted else 0.75)
        assert len(store._frequency_caches) == 2
    assert not cache_path.exists()


def test_prediction_store_computes_only_requested_species_without_frequency_cache(
    tmp_path: Path, monkeypatch,
) -> None:
    path = alignment(tmp_path / "aa", [("s1_a", "AAA"), ("held_a", "VVV")])
    with AlignmentStore(path, ["s1", "held"]) as store:
        compute = store._compute_frequencies
        calls = []

        def tracked(og, samples, columns, **kwargs):
            calls.append(samples)
            return compute(og, samples, columns, **kwargs)

        monkeypatch.setattr(store, "_compute_frequencies", tracked)
        q, _, _ = store.frequencies(store.ogs["OG1"], ["s1"], np.array([0, 1]))
        assert calls == [["s1"]]
        assert not store._frequency_caches
        np.testing.assert_array_equal(q[0, :, 0], [1, 1])


def test_block_statistics_keep_observed_states_and_training_means() -> None:
    from phenoradar.amino_acid import _site_statistics

    rng = np.random.default_rng(271)
    raw = rng.dirichlet(np.ones(20), size=(113, 37)).astype(np.float32)
    raw[rng.random(raw.shape[:2]) < 0.3] = np.nan
    raw[:, 0] = np.nan
    raw[:, 1] = np.eye(20, dtype=np.float32)[0]
    raw[:, 2] = np.nan
    raw[0, 2] = np.eye(20, dtype=np.float32)[1]
    # Include tiny variation that must remain in the encoded features.
    raw[:, 3] = np.eye(20, dtype=np.float32)[0]
    raw[::2, 3, 0] -= np.float32(2e-6)
    raw[::2, 3, 1] = np.float32(2e-6)
    fractions, means, known, active = _site_statistics(raw)
    for j in range(raw.shape[1]):
        observed = np.isfinite(raw[:, j, 0])
        expected_mean = (raw[observed, j].mean(axis=0, dtype=np.float64)
                         if observed.any() else np.zeros(20))
        expected_active = np.any(np.nan_to_num(raw[:, j]) > 0, axis=0)
        assert fractions[j] == np.mean(observed)
        np.testing.assert_array_equal(means[j], expected_mean)
        np.testing.assert_array_equal(known[j], np.any(np.nan_to_num(raw[:, j]) > 0, axis=0))
        np.testing.assert_array_equal(active[j], expected_active)


@pytest.mark.parametrize("aggregation", ["best_covered", "aa_frequency", "tpm_weighted_frequency"])
def test_vectorized_centering_matches_per_site_reference_and_matrix_only(
    tmp_path: Path, aggregation: str,
) -> None:
    records = [
        ("s1_a", "AAA-V"), ("s1_b", "VV-VA"), ("s2_a", "VVVAA"),
        ("held_a", "WX-VA"), ("held_b", "AAVVV"),
    ]
    path = alignment(tmp_path / "aa", records)
    (path / "OG2.faa").write_text("".join(f">{name}\n{seq[::-1]}\n" for name, seq in records))
    tpm = tpm_table(tmp_path / "tpm.tsv", [
        (name.split("_")[0], name, i + 1) for i, (name, _) in enumerate(records)
    ])
    targets = ["held", "s2", "absent", "s1"]
    with AlignmentStore(
        path, targets,
        sequence_tpm_path=str(tpm) if aggregation == "tpm_weighted_frequency" else None,
    ) as store:
        fitted = fit_amino_acid(
            store, ["s1", "s2"], settings(aggregation),
            y=np.array([0, 1]), groups=np.array(["a", "b"]),
        )
        # A manually reordered transform also preserves its exact feature order.
        fitted.sites = fitted.sites[::2] + fitted.sites[1::2]
        raw, coverage, reps = fitted.raw(store, targets)
        expected, expected_information = [], []
        for j, site in enumerate(fitted.sites):
            q = np.nan_to_num(raw[:, j], nan=0.0).astype(float)
            mass = q[:, site.known].sum(axis=1)
            mass = np.where(np.isclose(mass, 1, rtol=0, atol=1e-7), 1, mass)
            expected.append((q - mass[:, None] * site.mean)[:, site.active])
            expected_information.append(coverage[:, j] * mass)
        actual, information, actual_reps = fitted.transform(store, targets)
        np.testing.assert_allclose(actual, np.concatenate(expected, axis=1), rtol=0, atol=5e-16)
        np.testing.assert_allclose(
            information, np.column_stack(expected_information), rtol=0, atol=5e-16
        )
        assert actual_reps == reps
        np.testing.assert_array_equal(fitted.matrix(store, targets), actual)


def test_amino_acid_training_subset_preserves_held_out_runs(tmp_path: Path) -> None:
    config = load_and_resolve_config([fixture_config(tmp_path, "aa_frequency", full=False)])
    metadata = Path(config.dataset.metadata.path)
    frame = pl.read_csv(metadata, separator="\t").with_columns(
        pl.col("contrast_pair_id").alias("pair_membership")
    )
    duplicates = frame.filter(pl.col("C4").is_not_null() & pl.col("contrast_pair_id").is_not_null())
    duplicates = duplicates.with_columns(
        (pl.lit("copy_") + pl.col("species")).alias("species"),
        pl.lit(None, dtype=pl.String).alias("pair_membership"),
    )
    pl.concat([frame, duplicates]).write_csv(metadata, separator="\t")
    fasta = Path(config.dataset.amino_acid.alignment_dir or "") / "OG1.faa"
    with fasta.open("a") as handle:
        for i in range(8):
            sequence = "-X" + ("AA" if i % 2 == 0 else "VV") + "*--"
            handle.write(f">copy_s{i}_gene\n{sequence}\n")
    config.sampling.training_subset_col = "pair_membership"
    config.sampling.strategy = "group_balanced"
    config.sampling.max_samples_per_trait_state_per_group = 1
    config.runtime.n_jobs = 4
    result = run_amino_acid(config, tmp_path / "subset")
    predictions = pl.read_csv(result / "cv/tables/prediction_cv.tsv", separator="\t")
    assert predictions.height == 16
    assert {f"copy_s{i}" for i in range(8)} <= set(predictions["sample_id"])
    audit = pl.read_csv(result / "cv/tables/training_group_subsets.tsv", separator="\t")
    selected = audit.filter(pl.col("selected"))
    assert (selected["n_sampled_species"] == 2).all()
    assert all("copy_" not in members for members in selected["sampled_species_json"])
