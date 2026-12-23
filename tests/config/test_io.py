from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from phenoradar.config import (
    AppConfig,
    ConfigError,
    load_and_resolve_config,
    load_predict_config,
    serialize_resolved_config,
)
from phenoradar.config.schema import FigureColorsConfig


def _write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def test_annotated_config_round_trips_all_fields_and_quoted_values() -> None:
    config = AppConfig.model_validate(
        {
            "dataset": {
                "metadata": {"path": "data/種: # metadata.tsv", "sample_id_col": "null"},
                "tree_path": "data/first line\nsecond line.nwk",
                "orthogroup_tpm": {"sample_id_col": "null"},
            },
            "sampling": {"training_group_count": 5, "group_subsample_repeat_index": 3},
        }
    )

    rendered = serialize_resolved_config(config)

    assert yaml.safe_load(rendered) == config.model_dump(mode="python")
    assert AppConfig.model_validate(yaml.safe_load(rendered)) == config
    assert serialize_resolved_config(config) == rendered
    assert "require_both_trait_states_per_group: false  # choices: true, false" in rendered
    assert "logistic_solver" not in rendered
    assert "logistic_warm_start_path" not in rendered
    assert "higher_in_trait: null  # choices: 0, 1, null" in rendered
    assert (
        "inner_cv_strategy: null  # choices: logo, group_kfold, stratified_group_kfold, null"
    ) in rendered
    assert "tree_path:" in rendered and "# type: string or null" in rendered
    assert "group_subsample_repeat_index: 3" in rendered


@pytest.mark.parametrize(
    "report",
    [
        "  amino_acid_tables: full\n",
        "  structure:\n    render: false\n",
    ],
)
def test_removed_report_options_are_rejected(tmp_path: Path, report: str) -> None:
    path = _write(tmp_path / "config.yml", f"report:\n{report}")

    with pytest.raises(ConfigError, match="Extra inputs are not permitted"):
        load_and_resolve_config([path])


def test_cell_type_report_switch_requires_atlas_only_when_enabled(tmp_path: Path) -> None:
    inputs = _write(
        tmp_path / "inputs.yml",
        "report:\n  cell_type_expression:\n    atlas:\n"
        "      h5ad_path: atlas.h5ad\n      gene_to_orthogroup_path: mapping.tsv\n",
    )
    enabled = _write(
        tmp_path / "enabled.yml",
        "report:\n  cell_type_expression:\n    enabled: true\n    cell_types: [A, B]\n",
    )

    assert not load_and_resolve_config([inputs]).report.cell_type_expression.enabled
    with pytest.raises(ConfigError, match="requires report.cell_type_expression.atlas"):
        load_and_resolve_config([enabled])
    config = load_and_resolve_config([inputs, enabled])
    assert config.report.cell_type_expression.enabled
    assert config.report.cell_type_expression.cell_types == ["A", "B"]
    assert config.report.cell_type_expression.atlas is not None
    assert config.report.cell_type_expression.atlas.counts_layer is None


@pytest.mark.parametrize("section", [
    "cell_type_expression", "go_enrichment", "kegg_enrichment", "mapman_enrichment",
])
def test_enrichment_coefficient_groups_config(section: str, tmp_path: Path) -> None:
    path = tmp_path / "config.yml"
    for groups in (["all"], ["negative", "all", "positive"]):
        path.write_text(yaml.safe_dump({"report": {section: {"coefficient_groups": groups}}}))
        config = load_and_resolve_config([path])
        assert getattr(config.report, section).coefficient_groups == groups
        assert yaml.safe_load(serialize_resolved_config(config))["report"][section][
            "coefficient_groups"
        ] == groups
    for groups in ([], ["all", "all"], ["unknown"]):
        path.write_text(yaml.safe_dump({"report": {section: {"coefficient_groups": groups}}}))
        with pytest.raises(ConfigError, match="coefficient_groups"):
            load_and_resolve_config([path])


def test_amino_acid_cell_type_coefficient_groups_default_to_all() -> None:
    raw = {
        "feature_mode": "amino_acid",
        "dataset": {"amino_acid": {"alignment_dir": "alignments"}},
        "preprocess": {"amino_acid": {"aggregation": "best_covered"}},
    }
    assert AppConfig.model_validate(raw).report.cell_type_expression.coefficient_groups == ["all"]
    raw["report"] = {"cell_type_expression": {"coefficient_groups": ["positive", "negative"]}}
    config = AppConfig.model_validate(raw)
    assert config.report.cell_type_expression.coefficient_groups == ["positive", "negative"]
    assert AppConfig.model_validate(config.model_dump(mode="python")) == config


@pytest.mark.parametrize(
    "spec",
    [
        {"type": "range", "start": 0.1, "end": 1.0, "step": 0.1},
        {"type": "int_range", "start": 1, "end": 3, "step": 1},
        {"type": "log_range", "base": 10, "start_exp": -2, "end_exp": 2, "step_exp": 1},
        {"type": "continuous_range", "start": 0.1, "end": 1.0},
        {"type": "continuous_log_range", "base": 10, "start_exp": -2, "end_exp": 2},
    ],
)
def test_annotated_search_space_preserves_values_and_lists_range_types(
    spec: dict[str, object],
) -> None:
    config = AppConfig.model_validate(
        {
            "model_selection": {
                "search_strategy": "tpe",
                "trial_count": 3,
                "search_space": {"lambda": spec, "alpha": [0.0, 1.0]},
            }
        }
    )

    rendered = serialize_resolved_config(config)

    assert yaml.safe_load(rendered) == config.model_dump(mode="python")
    assert (
        f"type: {spec['type']}  # choices: range, int_range, log_range, "
        "continuous_range, continuous_log_range"
    ) in rendered
    if not str(spec["type"]).startswith("continuous"):
        assert "inclusive_end: false  # choices: true, false" in rendered


def test_checked_in_expression_config_contains_only_its_user_fields() -> None:
    path = Path(__file__).resolve().parents[2] / "config_expression.yml"
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert payload["feature_mode"] == "expression"
    assert list(payload)[:2] == ["feature_mode", "runtime"]
    config = load_and_resolve_config([path], require_split_group_col=True)
    assert payload == yaml.safe_load(serialize_resolved_config(config, include_internal=False))
    assert "amino_acid" not in payload["preprocess"]
    assert "amino_acid" not in payload["dataset"]


def test_checked_in_amino_acid_config_contains_only_its_user_fields() -> None:
    path = Path(__file__).resolve().parents[2] / "config_amino_acid.yml"
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    config = load_and_resolve_config([path], require_split_group_col=True)
    assert config.feature_mode == "amino_acid"
    assert list(payload)[:2] == ["feature_mode", "runtime"]
    assert config.preprocess.amino_acid.aggregation == "tpm_weighted_frequency"
    assert config.dataset.metadata.contrast_group_col == config.dataset.metadata.split_group_col
    assert not config.report.phylogenetic_imputation.enabled
    assert payload == yaml.safe_load(serialize_resolved_config(config, include_internal=False))
    assert "expression" not in payload["preprocess"]
    assert "phylogenetic_imputation" not in payload["report"]
    assert "go_enrichment" not in payload["report"]


@pytest.mark.parametrize("mode", ["expression", "amino_acid", "combined"])
def test_one_user_config_groups_preprocessing_by_modality(mode: str) -> None:
    config = AppConfig.model_validate({
        "feature_mode": mode,
        "dataset": {"amino_acid": {"alignment_dir": "alignments"}},
        "preprocess": {
            "amino_acid": {"aggregation": "best_covered"},
            "expression": {
                "absent_feature_fill": "nan", "missing_expression": {"method": "neutral"},
            },
        },
    })
    rendered = serialize_resolved_config(config, include_internal=False)
    payload = yaml.safe_load(rendered)
    assert list(payload)[:2] == ["feature_mode", "runtime"]
    assert "seed" not in payload["runtime"]
    modalities = ["expression", "amino_acid"] if mode == "combined" else [mode]
    assert list(payload["preprocess"]) == modalities
    assert "max_pivot_cells" not in rendered
    assert "tree_axis: default  # choices: default, age" in rendered
    assert "age requires a dated tree in Ma." in rendered
    assert "Match the OrthoDB release used to assign the input OG IDs." in rendered
    assert "Required for group K-fold strategies; null for logo." in rendered
    assert "Optional display names, e.g." in rendered
    go_release_note = "GO releases at https://github.com/geneontology/go-ontology/releases/"
    assert (go_release_note in rendered) == (mode == "expression")
    assert ("phenoradar_prep Mercator annotation directory" in rendered) == (mode == "expression")
    sequence_note = "Required for tpm_weighted_frequency aggregation."
    assert (sequence_note in rendered) == (mode != "expression")
    assert "formats: [pdf]  # choices: svg, pdf" in rendered
    groups = ", ".join(config.report.cell_type_expression.coefficient_groups)
    assert f"coefficient_groups: [{groups}]  # choices: positive, negative, all" in rendered
    restored = AppConfig.model_validate(payload)
    for modality in modalities:
        assert getattr(restored.preprocess, modality) == getattr(config.preprocess, modality)
    if mode != "expression":
        assert "name: logistic_elasticnet  # choices: logistic_elasticnet\n" in rendered
    assert ("structure" in payload["report"]) == (mode != "expression")
    assert ("phylogenetic_imputation" in payload["report"]) == (mode == "expression")
    assert yaml.safe_load(serialize_resolved_config(config)) == config.model_dump(mode="python")


def test_config_lists_are_compact_and_roundtrip() -> None:
    lambdas = [10.0 ** (-value / 2) for value in range(12)]
    config = AppConfig.model_validate({
        "model_selection": {"search_space": {
            "alpha": [1], "maxit": [2000000], "thresh": [1.0e-07], "lambda": lambdas,
        }},
    })
    rendered = serialize_resolved_config(config, include_internal=False)
    assert "alpha: [1]" in rendered
    assert "maxit: [2000000]" in rendered
    assert "thresh: [1.0e-07]" in rendered
    line = next(line for line in rendered.splitlines() if line.strip().startswith("lambda: ["))
    assert yaml.safe_load(line.strip())["lambda"] == lambdas
    assert AppConfig.model_validate(yaml.safe_load(rendered)) == config


@pytest.mark.parametrize("raw", [
    {"split": {"group_col": "family"}},
    {"split": {"exclude_col": "exclude"}},
    {"report": {"summary": {"group_col": "family"}}},
    {"dataset": {"metadata": {"species_col": "species"}}},
    {"dataset": {"metadata": {"trait_col": "C4"}}},
    {"report": {"figures": {"trait_labels": {0: "C3", 1: "C4"}}}},
    {"report": {"figures": {"group_label": "Block"}}},
    {"report": {"figures": {"group_short_label": "Block"}}},
    {"split": {"require_both_labels_per_group": True}},
    {"sampling": {"max_samples_per_label_per_group": 1}},
    {"amino_acid": {}},
    {"features": {"mode": "expression"}},
    {"sampling": {"weighting": "split_group_trait_state_equal"}},
    {"ensemble": {"probability_aggregation": "mean"}},
    {"runtime": {"seed": 42}},
    {"runtime": {"seed": 99}},
    {"runtime": {"sequence_tpm_cache_dir": "cache"}},
    {"report": {"structure": {"cache_dir": "cache"}}},
    *[{section: {}} for section in ("evaluation", "figures", "summary", "phylogenetic_imputation")],
    {"preprocess": {"absent_feature_fill": 0}},
    {"preprocess": {"max_pivot_cells": 7}},
    {"preprocess": {"expression": {"max_pivot_cells": 7}}},
    {"dataset": {"amino_acid": {"sequence_map_path": None}}},
    {"dataset": {"amino_acid": {"sequence_map_path": "ids.tsv"}}},
    *[{"dataset": {"amino_acid": {key: value}}} for key, value in [
        ("centering", "observed_mean"), ("site_block_size", 512),
        ("prediction_batch_size", 128), ("max_matrix_cells", 1000),
    ]],
    *[{"preprocess": {"amino_acid": {"site_filter": {key: 1}}}}
      for key in ["min_minor_sample_count", "min_minor_group_count"]],
])
def test_old_and_removed_config_fields_are_rejected(
    tmp_path: Path, raw: dict[str, object]
) -> None:
    with pytest.raises(ValueError, match="Extra inputs are not permitted"):
        AppConfig.model_validate(raw)
    path = _write(tmp_path / "old.yml", yaml.safe_dump(raw))
    with pytest.raises(ConfigError, match="Unknown"):
        load_predict_config([path], require_tpm=False)


@pytest.mark.parametrize("raw", [
    {"model": {"weighting": "group_label_inverse"}},
    {"preprocess": {"expression": {"sparse_feature_filter": {"weighting": "block_equal"}}}},
    {"preprocess": {"expression": {"ranked_feature_filter": {"method": "pair_aware"}}}},
    {"preprocess": {"amino_acid": {"ranked_site_filter": {"method": "pair_aware"}}}},
])
def test_retired_setting_values_are_rejected(raw: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="Input should be"):
        AppConfig.model_validate(raw)


def test_deep_merge(tmp_path: Path) -> None:
    base = _write(
        tmp_path / "base.yml",
        """
runtime:
  n_jobs: 4
model:
  weighting: none
model_selection:
  search_space:
    lambda: [0.1, 1.0]
""".strip()
        + "\n",
    )
    override = _write(
        tmp_path / "override.yml",
        """
model:
  weighting: split_group_trait_state_equal
model_selection:
  search_space:
    lambda: [10.0]
""".strip()
        + "\n",
    )

    resolved = load_and_resolve_config([base, override])

    assert resolved.runtime.n_jobs == 4
    assert resolved.model.weighting == "split_group_trait_state_equal"
    assert resolved.model_selection.search_space["lambda"] == [10.0]


def test_coefficient_constraint_accepts_legacy_config_layers(tmp_path: Path) -> None:
    old = _write(tmp_path / "old.yml", "model:\n  nonnegative_coefficients: true\n")
    new = _write(tmp_path / "new.yml", "model:\n  coefficient_constraint: nonpositive\n")

    assert load_and_resolve_config([old, new]).model.coefficient_constraint == "nonpositive"
    resolved = load_and_resolve_config([new, old])
    assert resolved.model.coefficient_constraint == "nonnegative"
    assert "nonnegative_coefficients" not in resolved.model.model_dump()

    conflict = _write(
        tmp_path / "conflict.yml", old.read_text() + "  coefficient_constraint: none\n"
    )
    with pytest.raises(ConfigError, match="conflicts with model.nonnegative_coefficients"):
        load_and_resolve_config([conflict])


def test_missing_config_file_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="Config file not found"):
        load_and_resolve_config([tmp_path / "missing.yml"])


def test_empty_config_file_resolves_to_defaults(tmp_path: Path) -> None:
    cfg = _write(tmp_path / "empty.yml", "")
    resolved = load_and_resolve_config([cfg])

    assert "seed" not in resolved.runtime.model_dump()
    assert resolved.dataset.metadata.sample_id_col == "species"
    assert "orthogroup_annotation_path" not in resolved.dataset.model_dump()
    assert resolved.split.require_both_trait_states_per_group is False
    assert resolved.sampling.strategy == "all_samples"
    assert resolved.sampling.max_samples_per_trait_state_per_group is None
    assert resolved.sampling.sampled_set_count == 1
    assert resolved.sampling.training_group_count is None
    assert resolved.sampling.group_subsample_repeats == 1
    assert resolved.sampling.group_subsample_repeat_index == 1
    assert resolved.model.weighting == "none"
    assert resolved.model_selection.selection_metric == "log_loss"
    assert resolved.model_selection.selection_rule == "best"
    assert resolved.model_selection.candidate_source_policy == "per_sample_set"
    assert resolved.preprocess.expression.absent_feature_fill == 0
    assert resolved.preprocess.expression.expression_transform.method == "log1p"
    assert resolved.preprocess.expression.sparse_feature_filter.enabled is True
    assert (
        resolved.preprocess.expression.sparse_feature_filter.min_nonzero_fraction
        == 0.8
    )
    assert resolved.preprocess.expression.sparse_feature_filter.scope == "any_trait"
    assert resolved.preprocess.expression.ranked_feature_filter.higher_in_trait is None
    assert resolved.preprocess.expression.feature_scaling.method == "standard"
    assert resolved.report.group_bootstrap.enabled is False
    assert resolved.report.group_bootstrap.n_resamples == 2000
    assert resolved.report.group_bootstrap.confidence_level == 0.95
    assert resolved.dataset.metadata.summary_group_col == "family"
    assert resolved.report.figures.top_features == 20
    assert resolved.report.figures.formats == ["pdf"]
    assert resolved.abstention.enabled is False


def test_allow_empty_config_paths_resolves_to_defaults() -> None:
    resolved = load_and_resolve_config([], allow_empty=True)

    assert "seed" not in resolved.runtime.model_dump()
    assert resolved.dataset.metadata.sample_id_col == "species"
    assert "orthogroup_annotation_path" not in resolved.dataset.model_dump()
    assert resolved.split.require_both_trait_states_per_group is False
    assert resolved.sampling.strategy == "all_samples"
    assert resolved.sampling.max_samples_per_trait_state_per_group is None
    assert resolved.sampling.sampled_set_count == 1
    assert resolved.sampling.training_group_count is None
    assert resolved.sampling.group_subsample_repeats == 1
    assert resolved.sampling.group_subsample_repeat_index == 1
    assert resolved.model.weighting == "none"
    assert resolved.model_selection.selection_metric == "log_loss"
    assert resolved.model_selection.selection_rule == "best"
    assert resolved.model_selection.candidate_source_policy == "per_sample_set"
    assert resolved.preprocess.expression.absent_feature_fill == 0
    assert resolved.preprocess.expression.expression_transform.method == "log1p"
    assert resolved.preprocess.expression.sparse_feature_filter.enabled is True
    assert (
        resolved.preprocess.expression.sparse_feature_filter.min_nonzero_fraction
        == 0.8
    )
    assert resolved.preprocess.expression.sparse_feature_filter.scope == "any_trait"
    assert resolved.preprocess.expression.ranked_feature_filter.higher_in_trait is None
    assert resolved.preprocess.expression.feature_scaling.method == "standard"
    assert resolved.report.group_bootstrap.enabled is False
    assert resolved.report.group_bootstrap.n_resamples == 2000
    assert resolved.report.group_bootstrap.confidence_level == 0.95
    assert resolved.dataset.metadata.summary_group_col == "family"
    assert resolved.report.figures.top_features == 20
    assert resolved.report.figures.formats == ["pdf"]
    assert resolved.abstention.enabled is False


def test_summary_group_column_is_configurable(tmp_path: Path) -> None:
    cfg = _write(
        tmp_path / "config.yml",
        """
dataset:
  metadata:
    summary_group_col: order
""".strip()
        + "\n",
    )

    resolved = load_and_resolve_config([cfg])

    assert resolved.dataset.metadata.summary_group_col == "order"


def test_group_bootstrap_is_configurable(tmp_path: Path) -> None:
    cfg = _write(
        tmp_path / "config.yml",
        """
report:
  group_bootstrap:
    enabled: true
    n_resamples: 123
    confidence_level: 0.9
""".strip()
        + "\n",
    )

    resolved = load_and_resolve_config([cfg])

    assert resolved.report.group_bootstrap.enabled is True
    assert resolved.report.group_bootstrap.n_resamples == 123
    assert resolved.report.group_bootstrap.confidence_level == 0.9


@pytest.mark.parametrize("confidence_level", [0.0, 1.0, -0.1, 1.1])
def test_group_bootstrap_rejects_invalid_confidence_level(
    tmp_path: Path, confidence_level: float
) -> None:
    cfg = _write(
        tmp_path / "invalid.yml",
        f"""
report:
  group_bootstrap:
    confidence_level: {confidence_level}
""".strip()
        + "\n",
    )

    with pytest.raises(ConfigError):
        load_and_resolve_config([cfg])


def test_unknown_key_is_rejected(tmp_path: Path) -> None:
    cfg = _write(
        tmp_path / "invalid.yml",
        """
unknown_section:
  foo: 1
""".strip()
        + "\n",
    )

    with pytest.raises(ConfigError):
        load_and_resolve_config([cfg])


def test_legacy_data_group_col_is_rejected(tmp_path: Path) -> None:
    cfg = _write(
        tmp_path / "invalid.yml",
        """
dataset:
  group_col: contrast_pair_id
""".strip()
        + "\n",
    )

    with pytest.raises(ConfigError, match="group_col"):
        load_and_resolve_config([cfg])


def test_group_kfold_requires_n_splits(tmp_path: Path) -> None:
    cfg = _write(
        tmp_path / "invalid.yml",
        """
split:
  outer_cv_strategy: group_kfold
""".strip()
        + "\n",
    )

    with pytest.raises(ConfigError):
        load_and_resolve_config([cfg])


def test_stratified_group_kfold_requires_n_splits(tmp_path: Path) -> None:
    cfg = _write(
        tmp_path / "invalid.yml",
        """
split:
  outer_cv_strategy: stratified_group_kfold
""".strip()
        + "\n",
    )

    with pytest.raises(ConfigError):
        load_and_resolve_config([cfg])


def test_stratified_group_kfold_accepts_valid_n_splits(tmp_path: Path) -> None:
    cfg = _write(
        tmp_path / "config.yml",
        """
split:
  outer_cv_strategy: stratified_group_kfold
  outer_cv_n_splits: 5
""".strip()
        + "\n",
    )

    resolved = load_and_resolve_config([cfg])

    assert resolved.split.outer_cv_strategy == "stratified_group_kfold"
    assert resolved.split.outer_cv_n_splits == 5


@pytest.mark.parametrize(
    ("overrides", "expected_cap", "expected_count"),
    [
        ("", 1, 10),
        ("  max_samples_per_trait_state_per_group: null\n  sampled_set_count: 3\n", None, 3),
    ],
)
def test_group_balanced_sampling_defaults_and_overrides(
    tmp_path: Path,
    overrides: str,
    expected_cap: int | None,
    expected_count: int,
) -> None:
    config_path = _write(
        tmp_path / "sampling.yml",
        "sampling:\n  strategy: group_balanced\n" + overrides,
    )

    sampling = load_and_resolve_config([config_path]).sampling

    assert sampling.max_samples_per_trait_state_per_group == expected_cap
    assert sampling.sampled_set_count == expected_count


def test_all_samples_rejects_group_balancing_fields(tmp_path: Path) -> None:
    cfg = _write(
        tmp_path / "invalid.yml",
        """
sampling:
  strategy: all_samples
  max_samples_per_trait_state_per_group: 2
""".strip()
        + "\n",
    )

    with pytest.raises(ConfigError):
        load_and_resolve_config([cfg])


def test_random_strategy_requires_trial_count(tmp_path: Path) -> None:
    cfg = _write(
        tmp_path / "invalid.yml",
        """
model_selection:
  search_strategy: random
""".strip()
        + "\n",
    )

    with pytest.raises(ConfigError):
        load_and_resolve_config([cfg])


def test_grid_rejects_continuous_search_space(tmp_path: Path) -> None:
    cfg = _write(
        tmp_path / "invalid.yml",
        """
model_selection:
  search_strategy: grid
  search_space:
    lambda:
      type: continuous_range
      start: 0.1
      end: 1.0
""".strip()
        + "\n",
    )

    with pytest.raises(ConfigError):
        load_and_resolve_config([cfg])


def test_search_space_legacy_stop_keys_are_rejected(tmp_path: Path) -> None:
    cfg = _write(
        tmp_path / "legacy_alias.yml",
        """
model_selection:
  search_strategy: random
  trial_count: 2
  search_space:
    lambda:
      type: log_range
      base: 10
      start_exp: -1
      stop_exp: 1
      step_exp: 1
      inclusive_stop: true
    alpha:
      type: continuous_range
      start: 0.0
      stop: 1.0
""".strip()
        + "\n",
    )

    with pytest.raises(ConfigError):
        load_and_resolve_config([cfg])


def test_selected_candidate_count_requires_inner_cv_strategy(tmp_path: Path) -> None:
    cfg = _write(
        tmp_path / "invalid.yml",
        """
model_selection:
  selected_candidate_count: 2
""".strip()
        + "\n",
    )

    with pytest.raises(ConfigError):
        load_and_resolve_config([cfg])


def test_selected_candidate_percent_requires_inner_cv_strategy(tmp_path: Path) -> None:
    cfg = _write(
        tmp_path / "invalid.yml",
        """
model_selection:
  selected_candidate_percent: 25
""".strip()
        + "\n",
    )

    with pytest.raises(ConfigError):
        load_and_resolve_config([cfg])


def test_selected_candidate_count_and_percent_are_mutually_exclusive(tmp_path: Path) -> None:
    cfg = _write(
        tmp_path / "invalid.yml",
        """
model_selection:
  selected_candidate_count: 2
  selected_candidate_percent: 25
  inner_cv_strategy: logo
""".strip()
        + "\n",
    )

    with pytest.raises(ConfigError):
        load_and_resolve_config([cfg])


def test_selected_candidate_percent_must_be_lte_100(tmp_path: Path) -> None:
    cfg = _write(
        tmp_path / "invalid.yml",
        """
model_selection:
  selected_candidate_percent: 120
  inner_cv_strategy: logo
""".strip()
        + "\n",
    )

    with pytest.raises(ConfigError):
        load_and_resolve_config([cfg])


def test_group_kfold_requires_n_splits_of_at_least_two(tmp_path: Path) -> None:
    cfg = _write(
        tmp_path / "invalid.yml",
        """
split:
  outer_cv_strategy: group_kfold
  outer_cv_n_splits: 1
""".strip()
        + "\n",
    )

    with pytest.raises(ConfigError):
        load_and_resolve_config([cfg])


def test_logo_rejects_outer_cv_n_splits(tmp_path: Path) -> None:
    cfg = _write(
        tmp_path / "invalid.yml",
        """
split:
  outer_cv_strategy: logo
  outer_cv_n_splits: 3
""".strip()
        + "\n",
    )

    with pytest.raises(ConfigError):
        load_and_resolve_config([cfg])


def test_all_samples_requires_sampled_set_count_one(tmp_path: Path) -> None:
    cfg = _write(
        tmp_path / "invalid.yml",
        """
sampling:
  strategy: all_samples
  sampled_set_count: 2
""".strip()
        + "\n",
    )

    with pytest.raises(ConfigError):
        load_and_resolve_config([cfg])


def test_training_group_count_must_support_model_selection_inner_cv(
    tmp_path: Path,
) -> None:
    cfg = _write(
        tmp_path / "invalid.yml",
        """
sampling:
  training_group_count: 4
model_selection:
  selected_candidate_count: 1
  inner_cv_strategy: group_kfold
  inner_cv_n_splits: 5
""".strip()
        + "\n",
    )

    with pytest.raises(ConfigError, match="training_group_count"):
        load_and_resolve_config([cfg])


def test_preprocess_sparse_feature_rejects_null_fraction_when_enabled(tmp_path: Path) -> None:
    cfg = _write(
        tmp_path / "invalid.yml",
        """
preprocess:
  expression:
    sparse_feature_filter:
      enabled: true
      min_nonzero_fraction: null
""".strip()
        + "\n",
    )

    with pytest.raises(ConfigError):
        load_and_resolve_config([cfg])


def test_preprocess_nan_absent_feature_fill_accepts_random_forest(tmp_path: Path) -> None:
    cfg = _write(
        tmp_path / "valid.yml",
        """
preprocess:
  expression:
    absent_feature_fill: nan
model:
  name: random_forest
""".strip()
        + "\n",
    )

    resolved = load_and_resolve_config([cfg])

    assert resolved.preprocess.expression.absent_feature_fill == "nan"


@pytest.mark.parametrize("value", ["zero", "false", "1"])
def test_preprocess_absent_feature_fill_rejects_values_other_than_numeric_zero_or_nan(
    tmp_path: Path,
    value: str,
) -> None:
    cfg = _write(
        tmp_path / "invalid.yml",
        f"""
preprocess:
  expression:
    absent_feature_fill: {value}
""".strip()
        + "\n",
    )

    with pytest.raises(ConfigError, match="absent_feature_fill"):
        load_and_resolve_config([cfg])


def test_preprocess_nan_absent_feature_fill_rejects_non_random_forest(
    tmp_path: Path,
) -> None:
    cfg = _write(
        tmp_path / "invalid.yml",
        """
preprocess:
  expression:
    absent_feature_fill: nan
model:
  name: logistic_elasticnet
""".strip()
        + "\n",
    )

    with pytest.raises(ConfigError, match="only supported.*random_forest"):
        load_and_resolve_config([cfg])


def test_preprocess_sparse_feature_accepts_trait_scope(tmp_path: Path) -> None:
    cfg = _write(
        tmp_path / "valid.yml",
        """
preprocess:
  expression:
    sparse_feature_filter:
      scope: trait_1
""".strip()
        + "\n",
    )

    resolved = load_and_resolve_config([cfg])

    assert resolved.preprocess.expression.sparse_feature_filter.scope == "trait_1"


def test_preprocess_low_variance_requires_min_variance_when_enabled(tmp_path: Path) -> None:
    cfg = _write(
        tmp_path / "invalid.yml",
        """
preprocess:
  expression:
    low_variance_filter:
      enabled: true
""".strip()
        + "\n",
    )

    with pytest.raises(ConfigError):
        load_and_resolve_config([cfg])


def test_correlation_filter_requires_threshold_when_enabled(tmp_path: Path) -> None:
    cfg = _write(
        tmp_path / "invalid.yml",
        """
preprocess:
  expression:
    correlation_filter:
      enabled: true
""".strip()
        + "\n",
    )

    with pytest.raises(ConfigError):
        load_and_resolve_config([cfg])


def test_correlation_filter_rejects_threshold_out_of_bounds(tmp_path: Path) -> None:
    cfg = _write(
        tmp_path / "invalid.yml",
        """
preprocess:
  expression:
    correlation_filter:
      enabled: true
      max_abs_correlation: 1.5
""".strip()
        + "\n",
    )

    with pytest.raises(ConfigError):
        load_and_resolve_config([cfg])


@pytest.mark.parametrize("method", ["within_contrast_group", "unpaired", "variance"])
@pytest.mark.parametrize("max_features_line", ["", "      max_features: null\n"])
def test_ranked_feature_filter_null_or_omitted_limit_disables_filter(
    tmp_path: Path,
    method: str,
    max_features_line: str,
) -> None:
    cfg = _write(
        tmp_path / "valid.yml",
        f"""dataset:
  metadata:
    contrast_group_col: null
preprocess:
  expression:
    ranked_feature_filter:
      method: {method}
{max_features_line}""",
    )

    resolved = load_and_resolve_config([cfg])

    assert resolved.preprocess.expression.ranked_feature_filter.method == "none"
    assert resolved.preprocess.expression.ranked_feature_filter.max_features is None
    assert AppConfig.model_validate(yaml.safe_load(serialize_resolved_config(resolved))) == resolved


@pytest.mark.parametrize("max_features", [0, -1])
def test_ranked_feature_filter_rejects_nonpositive_limit(
    tmp_path: Path, max_features: int,
) -> None:
    cfg = _write(
        tmp_path / "invalid.yml",
        f"""preprocess:
  expression:
    ranked_feature_filter:
      method: within_contrast_group
      max_features: {max_features}
""",
    )

    with pytest.raises(ConfigError, match="max_features"):
        load_and_resolve_config([cfg])


def test_ranked_feature_filter_accepts_supervised_higher_in_trait(tmp_path: Path) -> None:
    cfg = _write(
        tmp_path / "valid.yml",
        """
preprocess:
  expression:
    ranked_feature_filter:
      method: unpaired
      max_features: 10
      higher_in_trait: 1
""".strip()
        + "\n",
    )

    resolved = load_and_resolve_config([cfg])

    assert resolved.preprocess.expression.ranked_feature_filter.higher_in_trait == 1


@pytest.mark.parametrize("method", ["none", "variance"])
def test_ranked_feature_filter_rejects_higher_in_trait_for_unsupervised_method(
    tmp_path: Path,
    method: str,
) -> None:
    max_features = "" if method == "none" else "    max_features: 10\n"
    cfg = _write(
        tmp_path / "invalid.yml",
        (
            f"""preprocess:
  expression:
    ranked_feature_filter:
      method: {method}
{max_features}    higher_in_trait: 1
"""
        ),
    )

    with pytest.raises(ConfigError, match="higher_in_trait"):
        load_and_resolve_config([cfg])


def test_removed_within_contrast_group_filter_key_is_rejected(tmp_path: Path) -> None:
    cfg = _write(
        tmp_path / "invalid.yml",
        """
preprocess:
  expression:
    within_contrast_group_filter:
      enabled: true
      max_features: 10
""".strip()
        + "\n",
    )

    with pytest.raises(ConfigError, match="within_contrast_group_filter"):
        load_and_resolve_config([cfg])


def test_unpaired_ranked_filter_does_not_require_contrast_group_col(tmp_path: Path) -> None:
    cfg = _write(
        tmp_path / "valid.yml",
        """
dataset:
  metadata:
    contrast_group_col: null
preprocess:
  expression:
    ranked_feature_filter:
      method: unpaired
      max_features: 10
""".strip()
        + "\n",
    )

    resolved = load_and_resolve_config([cfg])

    assert resolved.preprocess.expression.ranked_feature_filter.method == "unpaired"


def test_generic_group_options_allow_null_contrast_group_col(tmp_path: Path) -> None:
    cfg = _write(
        tmp_path / "valid.yml",
        """
dataset:
  metadata:
    split_group_col: family
    contrast_group_col: null
model:
  weighting: split_group_trait_state_equal
""".strip()
        + "\n",
    )

    resolved = load_and_resolve_config([cfg])

    assert resolved.dataset.metadata.contrast_group_col is None
    assert resolved.dataset.metadata.split_group_col == "family"
    assert resolved.model.weighting == "split_group_trait_state_equal"


def test_within_contrast_group_filter_requires_contrast_group_col(tmp_path: Path) -> None:
    cfg = _write(
        tmp_path / "invalid.yml",
        """
dataset:
  metadata:
    contrast_group_col: null
preprocess:
  expression:
    ranked_feature_filter:
      method: within_contrast_group
      max_features: 10
""".strip()
        + "\n",
    )

    with pytest.raises(ConfigError, match="contrast_group_col"):
        load_and_resolve_config([cfg])


def test_within_contrast_group_group_balanced_allows_split_group_to_differ_from_contrast_pair(
    tmp_path: Path,
) -> None:
    cfg = _write(
        tmp_path / "valid.yml",
        """
dataset:
  metadata:
    split_group_col: family
    contrast_group_col: contrast_pair_id
sampling:
  strategy: group_balanced
preprocess:
  expression:
    ranked_feature_filter:
      method: within_contrast_group
      max_features: 10
""".strip()
        + "\n",
    )

    resolved = load_and_resolve_config([cfg])

    assert resolved.dataset.metadata.contrast_group_col == "contrast_pair_id"
    assert resolved.dataset.metadata.split_group_col == "family"
    assert resolved.preprocess.expression.ranked_feature_filter.min_contrast_groups == 1


def test_within_contrast_group_filter_rejects_zero_min_contrast_groups(tmp_path: Path) -> None:
    cfg = _write(
        tmp_path / "invalid.yml",
        """
preprocess:
  expression:
    ranked_feature_filter:
      method: within_contrast_group
      max_features: 10
      min_contrast_groups: 0
""".strip()
        + "\n",
    )

    with pytest.raises(ConfigError, match="min_contrast_groups"):
        load_and_resolve_config([cfg])


def test_report_fixed_probability_threshold_is_no_longer_configurable(tmp_path: Path) -> None:
    cfg = _write(
        tmp_path / "invalid.yml",
        """
report:
  fixed_probability_threshold: -0.1
""".strip()
        + "\n",
    )

    with pytest.raises(ConfigError):
        load_and_resolve_config([cfg])


def test_figures_top_features_must_be_between_one_and_one_hundred(tmp_path: Path) -> None:
    cfg_zero = _write(
        tmp_path / "zero.yml",
        """
report:
  figures:
    top_features: 0
""".strip()
        + "\n",
    )
    cfg_too_many = _write(
        tmp_path / "too-many.yml",
        """
report:
  figures:
    top_features: 101
""".strip()
        + "\n",
    )

    with pytest.raises(ConfigError):
        load_and_resolve_config([cfg_zero])
    with pytest.raises(ConfigError):
        load_and_resolve_config([cfg_too_many])


@pytest.mark.parametrize("formats", [None, [], ["pdf", "pdf"], ["png"]])
def test_figure_formats_reject_invalid_selections(tmp_path: Path, formats: object) -> None:
    raw = {"report": {"figures": {"formats": formats}}}
    config = _write(tmp_path / "invalid.yml", yaml.safe_dump(raw))
    with pytest.raises(ConfigError, match=r"report\.figures\.formats"):
        load_and_resolve_config([config])
    with pytest.raises(ConfigError, match=r"report\.figures\.formats"):
        load_predict_config([config], require_tpm=False)


def test_runtime_n_jobs_must_be_at_least_one(tmp_path: Path) -> None:
    cfg = _write(
        tmp_path / "invalid.yml",
        """
runtime:
  n_jobs: 0
""".strip()
        + "\n",
    )

    with pytest.raises(ConfigError, match="runtime.n_jobs must be >= 1"):
        load_and_resolve_config([cfg])


def test_inner_group_kfold_requires_inner_n_splits(tmp_path: Path) -> None:
    cfg = _write(
        tmp_path / "invalid.yml",
        """
model_selection:
  selected_candidate_count: 1
  inner_cv_strategy: group_kfold
""".strip()
        + "\n",
    )

    with pytest.raises(ConfigError):
        load_and_resolve_config([cfg])


def test_inner_stratified_group_kfold_requires_inner_n_splits(tmp_path: Path) -> None:
    cfg = _write(
        tmp_path / "invalid.yml",
        """
model_selection:
  selected_candidate_count: 1
  inner_cv_strategy: stratified_group_kfold
""".strip()
        + "\n",
    )

    with pytest.raises(ConfigError):
        load_and_resolve_config([cfg])


def test_inner_logo_rejects_inner_n_splits(tmp_path: Path) -> None:
    cfg = _write(
        tmp_path / "invalid.yml",
        """
model_selection:
  selected_candidate_count: 1
  inner_cv_strategy: logo
  inner_cv_n_splits: 3
""".strip()
        + "\n",
    )

    with pytest.raises(ConfigError):
        load_and_resolve_config([cfg])


def test_inner_group_kfold_requires_inner_n_splits_of_at_least_two(tmp_path: Path) -> None:
    cfg = _write(
        tmp_path / "invalid.yml",
        """
model_selection:
  selected_candidate_count: 1
  inner_cv_strategy: group_kfold
  inner_cv_n_splits: 1
""".strip()
        + "\n",
    )

    with pytest.raises(ConfigError):
        load_and_resolve_config([cfg])


def test_log_range_rejects_end_exp_less_than_start_exp(tmp_path: Path) -> None:
    cfg = _write(
        tmp_path / "invalid.yml",
        """
model_selection:
  search_space:
    lambda:
      type: log_range
      base: 10
      start_exp: 1.0
      end_exp: 0.0
      step_exp: 0.5
""".strip()
        + "\n",
    )

    with pytest.raises(ConfigError):
        load_and_resolve_config([cfg])


def test_continuous_log_range_rejects_end_exp_less_than_start_exp(tmp_path: Path) -> None:
    cfg = _write(
        tmp_path / "invalid.yml",
        """
model_selection:
  search_strategy: random
  trial_count: 10
  search_space:
    lambda:
      type: continuous_log_range
      base: 10
      start_exp: 1.0
      end_exp: 0.0
""".strip()
        + "\n",
    )

    with pytest.raises(ConfigError):
        load_and_resolve_config([cfg])


def test_model_selection_search_space_rejects_empty_list(tmp_path: Path) -> None:
    cfg = _write(
        tmp_path / "invalid.yml",
        """
model_selection:
  search_space:
    lambda: []
""".strip()
        + "\n",
    )

    with pytest.raises(ConfigError):
        load_and_resolve_config([cfg])


def test_unknown_nested_model_key_is_rejected(tmp_path: Path) -> None:
    cfg = _write(
        tmp_path / "invalid.yml",
        """
model:
  name: logistic_elasticnet
  calibration: sigmoid
""".strip()
        + "\n",
    )

    with pytest.raises(ConfigError):
        load_and_resolve_config([cfg])


@pytest.mark.parametrize("solver", ["saga", "liblinear"])
def test_legacy_logistic_solver_is_rejected(tmp_path: Path, solver: str) -> None:
    cfg = _write(tmp_path / "legacy.yml", f"model:\n  logistic_solver: {solver}\n")

    with pytest.raises(ConfigError, match="logistic_solver"):
        load_and_resolve_config([cfg])


def test_glmnet_search_space_accepts_full_elastic_net_range(
    tmp_path: Path
) -> None:
    cfg = _write(
        tmp_path / "glmnet.yml",
        """
model:
  name: logistic_elasticnet
model_selection:
  search_space:
    lambda: [0.0001, 0.01, 0.1]
    alpha: [0, 0.5, 1]
    maxit: [100]
    thresh: [1.0e-14]
""".lstrip(),
    )

    resolved = load_and_resolve_config([cfg])

    assert resolved.model_selection.search_space == {
        "lambda": [0.0001, 0.01, 0.1],
        "alpha": [0, 0.5, 1],
        "maxit": [100],
        "thresh": [1.0e-14],
    }


@pytest.mark.parametrize(
    "parameter", ["C", "tol", "penalty", "l1_ratio", "max_iter", "gradient_tol"]
)
def test_logistic_search_space_rejects_removed_parameters(
    tmp_path: Path, parameter: str
) -> None:
    cfg = _write(
        tmp_path / "legacy.yml",
        f"model_selection:\n  search_space:\n    {parameter}: [1.0]\n",
    )

    with pytest.raises(ConfigError, match="Use glmnet parameters lambda"):
        load_and_resolve_config([cfg])


def test_linear_svm_retains_c_search_parameter(tmp_path: Path) -> None:
    cfg = _write(
        tmp_path / "svm.yml",
        "model:\n  name: linear_svm\n"
        "model_selection:\n  search_space:\n    C: [0.1, 1.0]\n",
    )

    assert load_and_resolve_config([cfg]).model_selection.search_space == {
        "C": [0.1, 1.0]
    }


@pytest.mark.parametrize(
    "model_name, strategy",
    [
        ("random_forest", "grid"),
        ("linear_svm", "grid"),
        ("logistic_elasticnet", "random"),
        ("logistic_elasticnet", "tpe"),
    ],
)
def test_other_models_and_search_strategies_resolve(
    tmp_path: Path,
    model_name: str,
    strategy: str,
) -> None:
    cfg = _write(
        tmp_path / "model_strategy.yml",
        f"model:\n  name: {model_name}\n"
        f"model_selection:\n  search_strategy: {strategy}\n"
        + ("  trial_count: 2\n" if strategy != "grid" else ""),
    )

    assert load_and_resolve_config([cfg]).model.name == model_name


def test_tpe_strategy_requires_trial_count(tmp_path: Path) -> None:
    cfg = _write(
        tmp_path / "invalid.yml",
        """
model_selection:
  search_strategy: tpe
""".strip()
        + "\n",
    )

    with pytest.raises(ConfigError):
        load_and_resolve_config([cfg])


def test_range_requires_stop_greater_or_equal_start(tmp_path: Path) -> None:
    cfg = _write(
        tmp_path / "invalid.yml",
        """
model_selection:
  search_space:
    lambda:
      type: range
      start: 1.0
      end: 0.1
      step: 0.1
""".strip()
        + "\n",
    )

    with pytest.raises(ConfigError):
        load_and_resolve_config([cfg])


def test_int_range_requires_stop_greater_or_equal_start(tmp_path: Path) -> None:
    cfg = _write(
        tmp_path / "invalid.yml",
        """
model_selection:
  search_space:
    maxit:
      type: int_range
      start: 10
      end: 1
      step: 1
""".strip()
        + "\n",
    )

    with pytest.raises(ConfigError):
        load_and_resolve_config([cfg])


def test_log_range_requires_valid_base(tmp_path: Path) -> None:
    cfg = _write(
        tmp_path / "invalid.yml",
        """
model_selection:
  search_space:
    lambda:
      type: log_range
      base: 1
      start_exp: -1
      end_exp: 1
      step_exp: 1
""".strip()
        + "\n",
    )

    with pytest.raises(ConfigError):
        load_and_resolve_config([cfg])


def test_continuous_log_range_requires_valid_base(tmp_path: Path) -> None:
    cfg = _write(
        tmp_path / "invalid.yml",
        """
model_selection:
  search_strategy: random
  trial_count: 2
  search_space:
    lambda:
      type: continuous_log_range
      base: 1
      start_exp: -1
      end_exp: 1
""".strip()
        + "\n",
    )

    with pytest.raises(ConfigError):
        load_and_resolve_config([cfg])


def test_continuous_range_requires_stop_greater_or_equal_start(tmp_path: Path) -> None:
    cfg = _write(
        tmp_path / "invalid.yml",
        """
model_selection:
  search_strategy: random
  trial_count: 2
  search_space:
    alpha:
      type: continuous_range
      start: 1.0
      end: 0.0
""".strip()
        + "\n",
    )

    with pytest.raises(ConfigError):
        load_and_resolve_config([cfg])


def test_top_level_yaml_must_be_mapping(tmp_path: Path) -> None:
    cfg = _write(
        tmp_path / "invalid.yml",
        """
- runtime:
    n_jobs: 1
""".strip()
        + "\n",
    )

    with pytest.raises(ConfigError, match="Top-level YAML must be a mapping"):
        load_and_resolve_config([cfg])


def test_invalid_yaml_is_rejected(tmp_path: Path) -> None:
    cfg = _write(
        tmp_path / "invalid.yml",
        "runtime: [1, 2\n",
    )

    with pytest.raises(ConfigError, match="Invalid YAML in config file"):
        load_and_resolve_config([cfg])


def test_at_least_one_config_file_is_required() -> None:
    with pytest.raises(ConfigError, match="At least one config file must be provided"):
        load_and_resolve_config([])


def test_execution_stage_override_is_applied(tmp_path: Path) -> None:
    cfg = _write(
        tmp_path / "base.yml",
        """
runtime:
  execution_stage: cv_only
""".strip()
        + "\n",
    )

    resolved = load_and_resolve_config([cfg], execution_stage_override="full_run")

    assert resolved.runtime.execution_stage == "full_run"


def test_removed_warm_start_switch_is_rejected(tmp_path: Path) -> None:
    cfg = _write(tmp_path / "removed.yml", "model:\n  logistic_warm_start_path: true\n")
    with pytest.raises(ConfigError, match="logistic_warm_start_path"):
        load_and_resolve_config([cfg])


def test_figure_trait_state_labels_roundtrip(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "config.yml",
        'report:\n  figures:\n    trait_state_labels: {0: "C₃", 1: "C₄"}\n',
    )
    config = load_and_resolve_config([path])
    assert config.report.figures.trait_state_labels == {0: "C₃", 1: "C₄"}
    assert yaml.safe_load(serialize_resolved_config(config))["report"]["figures"][
        "trait_state_labels"
    ] == {0: "C₃", 1: "C₄"}


def test_figure_group_labels_roundtrip(tmp_path: Path) -> None:
    path = _write(tmp_path / "config.yml", yaml.safe_dump({"report": {"figures": {
        "group_display_name": "Phylogenetic block",
        "group_short_display_name": "Block", "tree_axis": "age",
    }}}))
    config = load_and_resolve_config([path])
    assert config.report.figures.group_display_name == "Phylogenetic block"
    assert config.report.figures.group_short_display_name == "Block"
    figures = yaml.safe_load(serialize_resolved_config(config))["report"]["figures"]
    assert figures["group_display_name"] == "Phylogenetic block"
    assert figures["group_short_display_name"] == "Block"
    assert figures["tree_axis"] == "age"


@pytest.mark.parametrize("labels", [{0: "A"}, {0: "A", 1: "A"}, {0: "", 1: "B"}, {0: "A", 2: "B"}])
def test_figure_trait_state_labels_reject_invalid_mappings(
    tmp_path: Path, labels: dict[int, str],
) -> None:
    path = _write(tmp_path / "config.yml", yaml.safe_dump({"report": {"figures": {
        "trait_state_labels": labels,
    }}}))
    with pytest.raises(ConfigError, match="trait_state_labels"):
        load_and_resolve_config([path])


@pytest.mark.parametrize("colors", [
    {"trait_0": "red"}, {"trait_1": "#abc"}, {"base": "#12345"},
])
def test_figure_colors_reject_invalid_values(tmp_path: Path, colors: dict[str, Any]) -> None:
    path = _write(tmp_path / "config.yml", yaml.safe_dump({"report": {"figures": {
        "colors": colors,
    }}}))
    with pytest.raises(ConfigError, match="colors"):
        load_and_resolve_config([path])


def test_figure_colors_roundtrip(tmp_path: Path) -> None:
    colors = {"trait_0": "#AA0088", "base": "#123456"}
    path = _write(tmp_path / "config.yml", yaml.safe_dump({"report": {"figures": {
        "colors": colors,
    }}}))
    config = load_and_resolve_config([path])
    rendered = serialize_resolved_config(config)
    resolved = yaml.safe_load(rendered)["report"]["figures"]["colors"]
    assert rendered.count("quoted RGB hex color") == 1
    assert resolved["trait_0"] == colors["trait_0"]
    assert resolved["trait_1"] == "#00865F"
    assert resolved["base"] == colors["base"]
    assert set(resolved) == {
        "trait_0", "trait_1", "unclassified", "base",
        "false_negative", "false_positive",
    }


def test_legacy_figure_colors_are_migrated_before_merging(tmp_path: Path) -> None:
    base = _write(
        tmp_path / "base.yml", "report:\n  figures:\n    colors:\n      base: '#666666'\n",
    )
    legacy = _write(tmp_path / "legacy.yml", """report:
  figures:
    colors:
      neutral: '#444444'
      accent_blue: '#0072B2'
      accent_sky: '#56B4E9'
      study_point: '#1f77b4'
      study_sensitivity: '#4C72B0'
      foreground: '#123456'
      block_boundary: '#123456'
      expression_scale: ['#ffffff', '#222222']
""")
    config = load_and_resolve_config([base, legacy])
    assert config.report.figures.colors.base == "#444444"
    assert config.report.figures.colors.foreground == "#222222"
    assert config.report.figures.colors.block_boundary == "#B3261E"
    resolved = yaml.safe_load(serialize_resolved_config(config))["report"]["figures"]["colors"]
    assert resolved["base"] == "#444444"
    retired = {"neutral", "accent_blue", "accent_sky", "study_point", "study_sensitivity"}
    assert not retired & resolved.keys()
    assert len(resolved) == 6
    assert "block_boundary" not in resolved


def test_legacy_pickled_color_config_restores_base() -> None:
    state = FigureColorsConfig(base="#444444").__getstate__()
    state["__dict__"]["neutral"] = state["__dict__"].pop("base")
    state["__dict__"]["study_point"] = "#1f77b4"
    state["__dict__"]["foreground"] = "#123456"
    state["__dict__"]["block_boundary"] = "#123456"
    state["__pydantic_fields_set__"] = {"neutral", "study_point", "foreground", "block_boundary"}
    restored = FigureColorsConfig.__new__(FigureColorsConfig)
    restored.__setstate__(state)
    assert restored.base == "#444444"
    assert restored.foreground == "#222222"
    assert restored.block_boundary == "#B3261E"
    assert restored.model_fields_set == {"base"}
    assert "study_point" not in restored.model_dump()
    assert "block_boundary" not in restored.model_dump()
