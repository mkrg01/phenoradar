"""Ordered multi-condition expansion for scalar sweeps and named settings."""

from __future__ import annotations

import json
from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
from itertools import product
from pathlib import Path
from typing import Any, get_args

from pydantic import BaseModel, TypeAdapter, ValidationError

from .io import ConfigError, _deep_merge_dicts, _load_yaml_mapping, _require_split_group_col
from .schema import AppConfig, ExecutionStage


@dataclass(frozen=True)
class ConditionDimension:
    """One ordered config path whose scalar value varies across conditions."""

    path: tuple[str, ...]
    values: tuple[Any, ...]

    @property
    def dotted_path(self) -> str:
        return ".".join(self.path)


@dataclass(frozen=True)
class ConfigCondition:
    """One fully validated condition generated from a source config."""

    index: int
    condition_id: str
    label: str
    values: tuple[tuple[str, Any], ...]
    config: AppConfig


@dataclass(frozen=True)
class ConfigConditionSet:
    """Ordered conditions and the dimensions used to generate them."""

    dimensions: tuple[ConditionDimension, ...]
    conditions: tuple[ConfigCondition, ...]


_FORBIDDEN_DIMENSION_PREFIXES = (
    ("dataset",),
    ("feature_mode",),
    ("split",),
    ("runtime",),
    ("report",),
    ("model_selection", "inner_cv_strategy"),
    ("model_selection", "inner_cv_n_splits"),
    ("preprocess", "expression", "absent_feature_fill"),
)

_RANKED_MAX_FEATURES_PATH = (
    "preprocess",
    "expression",
    "ranked_feature_filter",
    "max_features",
)
_RANKED_MAX_FEATURES_DOTTED_PATH = ".".join(_RANKED_MAX_FEATURES_PATH)
_TRAINING_GROUP_COUNT_PATH = ("sampling", "training_group_count")
_SUBSAMPLE_REPEAT_INDEX_PATH = (
    "sampling",
    "subsample_repeat_index",
)
_SUBSAMPLE_REPEAT_INDEX_DOTTED_PATH = ".".join(
    _SUBSAMPLE_REPEAT_INDEX_PATH
)


def _merged_raw_config(
    config_paths: list[Path],
    execution_stage_override: ExecutionStage | None,
) -> dict[str, Any]:
    if not config_paths:
        raise ConfigError("At least one config file must be provided")
    merged: dict[str, Any] = {}
    for config_path in config_paths:
        merged = _deep_merge_dicts(merged, _load_yaml_mapping(config_path))
    if execution_stage_override is not None:
        runtime_raw = merged.get("runtime")
        runtime = dict(runtime_raw) if isinstance(runtime_raw, dict) else {}
        runtime["execution_stage"] = execution_stage_override
        merged["runtime"] = runtime
    return merged


def _nested_model_type(annotation: Any) -> type[BaseModel] | None:
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return annotation
    for member in get_args(annotation):
        if isinstance(member, type) and issubclass(member, BaseModel):
            return member
    return None


def _valid_as_whole(annotation: Any, value: Any) -> bool:
    try:
        TypeAdapter(annotation).validate_python(value)
    except (TypeError, ValueError, ValidationError):
        return False
    return True


def _collect_dimensions(
    raw: dict[str, Any],
    model_type: type[BaseModel],
    *,
    prefix: tuple[str, ...] = (),
) -> list[ConditionDimension]:
    dimensions: list[ConditionDimension] = []
    for key, value in raw.items():
        field = model_type.model_fields.get(key)
        if field is None:
            continue
        path = (*prefix, key)
        nested_model = _nested_model_type(field.annotation)
        if nested_model is not None and isinstance(value, dict):
            dimensions.extend(
                _collect_dimensions(value, nested_model, prefix=path)
            )
            continue
        if not isinstance(value, list):
            continue
        if _valid_as_whole(field.annotation, value):
            continue
        if nested_model is not None:
            raise ConfigError(
                f"Condition values must target scalar fields, not {'.'.join(path)}"
            )
        if not value:
            raise ConfigError(f"Condition value list cannot be empty: {'.'.join(path)}")
        adapter: TypeAdapter[Any] = TypeAdapter(field.annotation)
        validated_values: list[Any] = []
        for position, item in enumerate(value, start=1):
            try:
                validated_values.append(adapter.validate_python(item))
            except (TypeError, ValueError, ValidationError) as exc:
                raise ConfigError(
                    f"Invalid condition value at {'.'.join(path)}[{position}]: {exc}"
                ) from exc
        dimensions.append(ConditionDimension(path=path, values=tuple(validated_values)))
    return dimensions


def _condition_dimensions(raw: dict[str, Any]) -> list[ConditionDimension]:
    """Collect explicit list axes and the generated subsampling repeat axis."""
    sampling = raw.get("sampling")
    if isinstance(sampling, dict):
        repeat_count = sampling.get("subsample_repeats", 1)
        if isinstance(repeat_count, list):
            raise ConfigError(
                "sampling.subsample_repeats must be one integer repeat count, "
                "not a condition list"
            )
        if "subsample_repeat_index" in sampling and repeat_count != 1:
            raise ConfigError(
                "sampling.subsample_repeat_index is generated internally and "
                "cannot be combined with subsample_repeats greater than 1"
            )
    else:
        repeat_count = 1

    dimensions = _collect_dimensions(raw, AppConfig)
    if (
        isinstance(repeat_count, int)
        and not isinstance(repeat_count, bool)
        and repeat_count > 1
    ):
        if not any(dimension.path == _TRAINING_GROUP_COUNT_PATH for dimension in dimensions):
            configured_count = (
                sampling.get("training_group_count")
                if isinstance(sampling, dict)
                else None
            )
            dimensions.append(
                ConditionDimension(
                    path=_TRAINING_GROUP_COUNT_PATH,
                    values=(configured_count,),
                )
            )
        dimensions.append(
            ConditionDimension(
                path=_SUBSAMPLE_REPEAT_INDEX_PATH,
                values=tuple(range(1, repeat_count + 1)),
            )
        )
    return dimensions


def _is_forbidden_dimension(path: tuple[str, ...]) -> bool:
    return any(path[: len(prefix)] == prefix for prefix in _FORBIDDEN_DIMENSION_PREFIXES)


def _set_path(raw: dict[str, Any], path: tuple[str, ...], value: Any) -> None:
    target = raw
    for key in path[:-1]:
        child = target.get(key)
        if not isinstance(child, dict):
            raise ConfigError(f"Condition path is not a mapping: {'.'.join(path)}")
        target = child
    target[path[-1]] = value


def _normalize_inactive_condition_fields(
    raw: dict[str, Any],
    values: list[tuple[str, Any]],
) -> None:
    """Canonicalize fields that are inactive for the selected condition."""
    preprocessing = raw.get("preprocess")
    expression = preprocessing.get("expression") if isinstance(preprocessing, dict) else None
    ranked_filter = (
        expression.get("ranked_feature_filter")
        if isinstance(expression, dict)
        else None
    )
    if isinstance(ranked_filter, dict) and ranked_filter.get("method", "none") == "none":
        ranked_filter["max_features"] = None
        for position, (path, _value) in enumerate(values):
            if path == _RANKED_MAX_FEATURES_DOTTED_PATH:
                values[position] = (path, None)

    sampling = raw.get("sampling")
    if isinstance(sampling, dict):
        if "subsample_repeat_index" in sampling:
            # The source repeat count is orchestration-only. Each resolved
            # condition executes one generated repeat index.
            sampling["subsample_repeats"] = 1
        if (
            sampling.get("training_group_count") is None
            and sampling.get("strategy", "all_samples") == "all_samples"
        ):
            sampling["subsample_repeat_index"] = 1
            for position, (path, _value) in enumerate(values):
                if path == _SUBSAMPLE_REPEAT_INDEX_DOTTED_PATH:
                    values[position] = (path, 1)


def _differs_only_by_inactive_fields(
    previous_values: tuple[tuple[str, Any], ...],
    current_values: tuple[tuple[str, Any], ...],
    resolved: AppConfig,
) -> bool:
    inactive_paths: set[str] = set()
    if resolved.preprocess.expression.ranked_feature_filter.method == "none":
        inactive_paths.add(_RANKED_MAX_FEATURES_DOTTED_PATH)
    if (
        resolved.sampling.training_group_count is None
        and resolved.sampling.strategy == "all_samples"
    ):
        inactive_paths.add(_SUBSAMPLE_REPEAT_INDEX_DOTTED_PATH)
    differing_paths = {
        previous_path
        for (previous_path, previous_value), (current_path, current_value) in zip(
            previous_values,
            current_values,
            strict=True,
        )
        if previous_path != current_path or previous_value != current_value
    }
    return bool(differing_paths) and differing_paths <= inactive_paths


def _config_sha256(config: AppConfig) -> str:
    canonical = json.dumps(
        config.model_dump(mode="json"),
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    )
    return sha256(canonical.encode("utf-8")).hexdigest()


def _display_value(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _named_study_conditions(
    raw: dict[str, Any], dimensions: Sequence[ConditionDimension],
) -> list[tuple[str | None, dict[str, Any]]]:
    """Expand named overrides without allowing changes to the shared split or sweep axes."""
    study = raw.pop("study", None)
    if study is None:
        return [(None, raw)]
    if not isinstance(study, dict) or set(study) != {"conditions"}:
        raise ConfigError("study must contain a conditions list")
    entries = study["conditions"]
    if not isinstance(entries, list) or not entries:
        raise ConfigError("study.conditions must be a nonempty list")
    reserved = {dimension.path for dimension in dimensions}
    reserved.update({("sampling", "subsample_repeats"), _SUBSAMPLE_REPEAT_INDEX_PATH})

    def validate_overrides(mapping: dict[str, Any], prefix: tuple[str, ...] = ()) -> None:
        for key, value in mapping.items():
            path = (*prefix, key)
            if _is_forbidden_dimension(path) or path in reserved:
                raise ConfigError(
                    f"Study conditions cannot override shared setting {'.'.join(path)}"
                )
            if isinstance(value, dict):
                validate_overrides(value, path)

    scenarios: list[tuple[str | None, dict[str, Any]]] = []
    names: set[str] = set()
    for entry in entries:
        if not isinstance(entry, dict):
            raise ConfigError("Each study condition must be a mapping with a name")
        name = entry.get("name")
        if not isinstance(name, str) or not name.strip() or name.strip() in names:
            raise ConfigError("Study condition names must be unique nonempty strings")
        name = name.strip()
        names.add(name)
        overrides = {key: value for key, value in entry.items() if key != "name"}
        validate_overrides(overrides)
        if _collect_dimensions(overrides, AppConfig):
            raise ConfigError("Condition lists belong in the shared config, not named overrides")
        scenarios.append((name, _deep_merge_dicts(raw, overrides)))
    return scenarios


def has_condition_dimensions(
    config_paths: list[Path],
    execution_stage_override: ExecutionStage | None = None,
) -> bool:
    """Return whether a config expands into multiple study conditions."""
    raw = _merged_raw_config(config_paths, execution_stage_override)
    return "study" in raw or bool(_condition_dimensions(raw))


def load_config_conditions(
    config_paths: list[Path],
    execution_stage_override: ExecutionStage | None = None,
    *,
    require_split_group_col: bool = False,
) -> ConfigConditionSet:
    """Expand and validate all ordered study conditions in a config."""
    raw = _merged_raw_config(config_paths, execution_stage_override)
    dimensions = tuple(_condition_dimensions(raw))
    scenarios = _named_study_conditions(raw, dimensions)
    forbidden = [
        dimension.dotted_path
        for dimension in dimensions
        if _is_forbidden_dimension(dimension.path)
    ]
    if forbidden:
        raise ConfigError(
            "Condition lists are not supported for split/runtime/report-control fields: "
            + ", ".join(forbidden)
        )

    sampling = raw.get("sampling")
    generated_repeats = (
        isinstance(sampling, dict) and sampling.get("subsample_repeats", 1) != 1
    )
    varying_paths = [
        dimension.dotted_path
        for dimension in dimensions
        if any(value != dimension.values[0] for value in dimension.values[1:])
        and not (generated_repeats and dimension.path == _SUBSAMPLE_REPEAT_INDEX_PATH)
    ]
    if len(varying_paths) > 1:
        raise ConfigError(
            "Only one condition variable may vary per study; found: "
            + ", ".join(varying_paths)
            + ". Use separate studies to vary different variables."
        )

    conditions: list[ConfigCondition] = []
    seen_hashes: dict[str, tuple[int, tuple[tuple[str, Any], ...]]] = {}
    for name, scenario_raw in scenarios:
        for combination in product(*(dimension.values for dimension in dimensions)):
            condition_raw = deepcopy(scenario_raw)
            values: list[tuple[str, Any]] = (
                [] if name is None else [("study.condition", name)]
            )
            for dimension, value in zip(dimensions, combination, strict=True):
                _set_path(condition_raw, dimension.path, value)
                values.append((dimension.dotted_path, value))
            source_values = tuple(values)
            _normalize_inactive_condition_fields(condition_raw, values)
            index = len(conditions) + 1
            try:
                resolved = AppConfig.model_validate(condition_raw)
            except ValidationError as exc:
                details = ", ".join(f"{path}={_display_value(value)}" for path, value in values)
                raise ConfigError(
                    f"Invalid generated condition {index} ({details}): {exc}"
                ) from exc
            if require_split_group_col:
                _require_split_group_col(resolved)
            digest = _config_sha256(resolved)
            duplicate = seen_hashes.get(digest)
            if duplicate is not None:
                duplicate_index, duplicate_source_values = duplicate
                if _differs_only_by_inactive_fields(
                    duplicate_source_values,
                    source_values,
                    resolved,
                ):
                    continue
                raise ConfigError(
                    f"Generated condition {index} duplicates condition {duplicate_index}; "
                    "remove repeated or inactive condition values"
                )
            seen_hashes[digest] = (index, source_values)
            label = "; ".join(f"{path}={_display_value(value)}" for path, value in values)
            conditions.append(
                ConfigCondition(
                    index=index,
                    condition_id=f"cond_{digest[:12]}",
                    label=label,
                    values=tuple(values),
                    config=resolved,
                )
            )
    if scenarios[0][0] is not None:
        dimensions = (
            ConditionDimension(("study", "condition"), tuple(name for name, _ in scenarios)),
            *dimensions,
        )
    return ConfigConditionSet(dimensions=dimensions, conditions=tuple(conditions))
