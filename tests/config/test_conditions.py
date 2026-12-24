from __future__ import annotations

from pathlib import Path

import pytest

from phenoradar.config import ConfigError, has_condition_dimensions, load_config_conditions


def _write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def test_single_varying_list_preserves_order_with_fixed_singleton_lists(tmp_path: Path) -> None:
    config_path = _write(
        tmp_path / "config.yml",
        """
preprocess:
  expression:
    ranked_feature_filter:
      method: [within_contrast_group]
      max_features: [100, 50]
    feature_scaling:
      method: [standard]
""".lstrip(),
    )

    condition_set = load_config_conditions([config_path])

    assert [condition.values for condition in condition_set.conditions] == [
        (
            ("preprocess.expression.ranked_feature_filter.method", "within_contrast_group"),
            ("preprocess.expression.ranked_feature_filter.max_features", count),
            ("preprocess.expression.feature_scaling.method", "standard"),
        )
        for count in (100, 50)
    ]
    assert [condition.index for condition in condition_set.conditions] == [1, 2]
    assert len({condition.condition_id for condition in condition_set.conditions}) == 2


@pytest.mark.parametrize(
    "settings, expected_paths",
    [
        (
            """preprocess:
  expression:
    ranked_feature_filter:
      method: within_contrast_group
      max_features: [100, 50]
    feature_scaling:
      method: [standard, none]
""",
            [
                "preprocess.expression.ranked_feature_filter.max_features",
                "preprocess.expression.feature_scaling.method",
            ],
        ),
        (
            """preprocess:
  expression:
    ranked_feature_filter:
      method: [none, within_contrast_group]
      max_features: [100, 50]
""",
            [
                "preprocess.expression.ranked_feature_filter.method",
                "preprocess.expression.ranked_feature_filter.max_features",
            ],
        ),
        (
            """sampling:
  training_group_count: [5, 10]
  subsample_repeats: 2
preprocess:
  expression:
    feature_scaling:
      method: [standard, none]
""",
            ["sampling.training_group_count", "preprocess.expression.feature_scaling.method"],
        ),
        (
            "sampling:\n  training_group_count: [5, 10]\n  subsample_repeat_index: [1, 2]\n",
            ["sampling.training_group_count", "sampling.subsample_repeat_index"],
        ),
    ],
)
def test_multiple_varying_condition_fields_are_rejected(
    tmp_path: Path, settings: str, expected_paths: list[str]
) -> None:
    config_path = _write(tmp_path / "config.yml", settings)

    with pytest.raises(ConfigError, match="Only one condition variable") as error:
        load_config_conditions([config_path])

    assert all(path in str(error.value) for path in expected_paths)
    assert "Use separate studies" in str(error.value)


def test_directional_filter_values_expand_with_fixed_supervised_method(tmp_path: Path) -> None:
    config_path = _write(
        tmp_path / "config.yml",
        """
preprocess:
  expression:
    sparse_feature_filter:
      scope: any_trait
    ranked_feature_filter:
      method: within_contrast_group
      max_features: 100
      higher_in_trait: [null, 1]
""".lstrip(),
    )

    condition_set = load_config_conditions([config_path])
    assert [
        condition.config.preprocess.expression.ranked_feature_filter.higher_in_trait
        for condition in condition_set.conditions
    ] == [None, 1]


def test_none_method_normalizes_fixed_max_features(tmp_path: Path) -> None:
    config_path = _write(
        tmp_path / "config.yml",
        """
preprocess:
  expression:
    ranked_feature_filter:
      method: [none, within_contrast_group]
      max_features: [100]
""".lstrip(),
    )

    condition_set = load_config_conditions([config_path])
    assert [
        condition.config.preprocess.expression.ranked_feature_filter.max_features
        for condition in condition_set.conditions
    ] == [None, 100]
    assert condition_set.conditions[0].values == (
        ("preprocess.expression.ranked_feature_filter.method", "none"),
        ("preprocess.expression.ranked_feature_filter.max_features", None),
    )


@pytest.mark.parametrize("method", ["within_contrast_group", "unpaired", "variance"])
@pytest.mark.parametrize("singleton_method", [False, True])
def test_null_ranked_limit_adds_disabled_condition_in_order(
    tmp_path: Path, method: str, singleton_method: bool,
) -> None:
    method_value = f"[{method}]" if singleton_method else method
    config_path = _write(
        tmp_path / "config.yml",
        f"""preprocess:
  expression:
    ranked_feature_filter:
      method: {method_value}
      max_features: [null, 1000, 100]
""",
    )

    condition_set = load_config_conditions([config_path])
    conditions = condition_set.conditions

    assert [condition.index for condition in conditions] == [1, 2, 3]
    assert len({condition.condition_id for condition in conditions}) == 3
    assert [
        (
            condition.config.preprocess.expression.ranked_feature_filter.method,
            condition.config.preprocess.expression.ranked_feature_filter.max_features,
        )
        for condition in conditions
    ] == [("none", None), (method, 1000), (method, 100)]
    assert [
        dict(condition.values)["preprocess.expression.ranked_feature_filter.max_features"]
        for condition in conditions
    ] == [None, 1000, 100]
    assert conditions[0].label.endswith("max_features=null")


@pytest.mark.parametrize("method", ["within_contrast_group", "unpaired"])
@pytest.mark.parametrize("direction", [0, 1])
def test_null_ranked_limit_disables_direction_only_for_null_condition(
    tmp_path: Path, method: str, direction: int,
) -> None:
    config_path = _write(
        tmp_path / "config.yml",
        f"""preprocess:
  expression:
    ranked_feature_filter:
      method: {method}
      max_features: [null, 1000, 100]
      higher_in_trait: {direction}
""",
    )

    conditions = load_config_conditions([config_path]).conditions

    assert [
        condition.config.preprocess.expression.ranked_feature_filter.higher_in_trait
        for condition in conditions
    ] == [None, direction, direction]


def test_existing_search_space_lists_remain_one_config_value(tmp_path: Path) -> None:
    config_path = _write(
        tmp_path / "config.yml",
        """
model_selection:
  search_space:
    lambda: [0.1, 1.0, 10.0]
    alpha: [0.0, 1.0]
""".lstrip(),
    )

    assert has_condition_dimensions([config_path]) is False
    condition_set = load_config_conditions([config_path])
    assert condition_set.dimensions == ()
    assert len(condition_set.conditions) == 1
    assert condition_set.conditions[0].config.model_selection.search_space["lambda"] == [
        0.1,
        1.0,
        10.0,
    ]


def test_search_space_lists_do_not_count_as_condition_variables(tmp_path: Path) -> None:
    config_path = _write(
        tmp_path / "config.yml",
        """
preprocess:
  expression:
    sparse_feature_filter:
      min_nonzero_fraction: [0.9, 1]
model_selection:
  search_space:
    lambda: [0.1, 1.0]
    alpha: [0.0, 1.0]
""".lstrip(),
    )
    conditions = load_config_conditions([config_path])
    assert len(conditions.conditions) == 2
    assert len(conditions.dimensions) == 1
    assert all(
        condition.config.model_selection.search_space["alpha"] == [0.0, 1.0]
        for condition in conditions.conditions
    )


def test_invalid_generated_combination_is_rejected(tmp_path: Path) -> None:
    config_path = _write(
        tmp_path / "config.yml",
        """
sampling:
  strategy: [all_samples, group_balanced]
  max_samples_per_trait_state_per_group: 1
""".lstrip(),
    )

    with pytest.raises(ConfigError, match="Invalid generated condition 1"):
        load_config_conditions([config_path])


def test_split_and_runtime_condition_lists_are_rejected(tmp_path: Path) -> None:
    config_path = _write(
        tmp_path / "config.yml",
        """
dataset:
  metadata:
    split_group_col: [contrast_pair_id, family]
runtime:
  n_jobs: [1, 2]
""".lstrip(),
    )

    with pytest.raises(ConfigError, match="dataset.metadata.split_group_col, runtime.n_jobs"):
        load_config_conditions([config_path])


def test_absent_feature_fill_condition_list_is_rejected(tmp_path: Path) -> None:
    config_path = _write(
        tmp_path / "config.yml",
        """
preprocess:
  expression:
    absent_feature_fill: [0, nan]
""".lstrip(),
    )

    with pytest.raises(ConfigError, match="preprocess.expression.absent_feature_fill"):
        load_config_conditions([config_path])


def test_duplicate_condition_values_are_rejected(tmp_path: Path) -> None:
    config_path = _write(
        tmp_path / "config.yml",
        """
preprocess:
  expression:
    ranked_feature_filter:
      method: within_contrast_group
      max_features: [100, 100]
""".lstrip(),
    )

    with pytest.raises(ConfigError, match="duplicates condition 1"):
        load_config_conditions([config_path])


def test_training_group_count_and_repeats_expand_with_full_set_deduplicated(
    tmp_path: Path,
) -> None:
    config_path = _write(
        tmp_path / "config.yml",
        """
sampling:
  training_group_count: [5, null]
  subsample_repeats: 2
""".lstrip(),
    )

    assert has_condition_dimensions([config_path]) is True
    condition_set = load_config_conditions([config_path])

    assert [
        (
            condition.config.sampling.training_group_count,
            condition.config.sampling.subsample_repeats,
            condition.config.sampling.subsample_repeat_index,
        )
        for condition in condition_set.conditions
    ] == [(5, 1, 1), (5, 1, 2), (None, 1, 1)]
    assert [condition.index for condition in condition_set.conditions] == [1, 2, 3]
    assert condition_set.conditions[-1].values == (
        ("sampling.training_group_count", None),
        ("sampling.subsample_repeat_index", 1),
    )


def test_scalar_group_subsample_repeat_count_creates_repeat_conditions(
    tmp_path: Path,
) -> None:
    config_path = _write(
        tmp_path / "config.yml",
        """
sampling:
  training_group_count: 5
  subsample_repeats: 3
""".lstrip(),
    )

    condition_set = load_config_conditions([config_path])

    assert [
        condition.config.sampling.subsample_repeat_index
        for condition in condition_set.conditions
    ] == [1, 2, 3]
    assert all(
        condition.config.sampling.subsample_repeats == 1
        for condition in condition_set.conditions
    )
    assert all(
        condition.values[0] == ("sampling.training_group_count", 5)
        for condition in condition_set.conditions
    )


def test_subsample_repeats_rejects_condition_list(tmp_path: Path) -> None:
    config_path = _write(
        tmp_path / "config.yml",
        """
sampling:
  training_group_count: 5
  subsample_repeats: [1, 2]
""".lstrip(),
    )

    with pytest.raises(ConfigError, match="must be one integer repeat count"):
        load_config_conditions([config_path])


def test_named_sampling_conditions_share_group_count_and_repeat_axes(tmp_path: Path) -> None:
    path = _write(tmp_path / "study.yml", """
sampling:
  training_group_count: [5, 10, 15, null]
  subsample_repeats: 3
study:
  conditions:
    - name: Block all
      sampling: {training_subset_col: null, strategy: all_samples}
    - name: Pair all
      sampling: {training_subset_col: contrast_pair_id, strategy: all_samples}
    - name: Pair one
      sampling:
        training_subset_col: contrast_pair_id
        strategy: group_balanced
        max_samples_per_trait_state_per_group: 1
""".lstrip())
    study = load_config_conditions([path])
    assert len(study.conditions) == 32
    assert [d.dotted_path for d in study.dimensions] == [
        "study.condition", "sampling.training_group_count", "sampling.subsample_repeat_index",
    ]
    pairs = [c for c in study.conditions if dict(c.values)["study.condition"] == "Pair one"]
    assert len(pairs) == 12
    assert all(c.config.sampling.training_subset_col == "contrast_pair_id" for c in pairs)
    assert all(c.config.sampling.max_samples_per_trait_state_per_group == 1 for c in pairs)
    all_groups = [c for c in pairs if c.config.sampling.training_group_count is None]
    assert {c.config.sampling.subsample_repeat_index for c in all_groups} == {1, 2, 3}


def test_named_conditions_cannot_change_validation_split(tmp_path: Path) -> None:
    path = _write(tmp_path / "study.yml", """
study:
  conditions:
    - name: Changed split
      dataset:
        metadata:
          split_group_col: family
""".lstrip())
    with pytest.raises(ConfigError, match="cannot override shared setting dataset"):
        load_config_conditions([path])
