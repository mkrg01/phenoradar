"""Config file loading, deep merge, and serialization."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml
from pydantic import ValidationError
from yaml.nodes import MappingNode, ScalarNode, SequenceNode

from phenoradar.contrast_metadata import canonical_config_fields, canonical_config_tree

from .schema import AppConfig, ExecutionStage, FigureColorsConfig, canonical_model_config

if TYPE_CHECKING:
    from .predict import PredictConfig


class ConfigError(ValueError):
    """Raised when configuration loading or validation fails."""


class _ConfigDumper(yaml.SafeDumper):
    """Keep YAML mappings expanded and lists compact."""


def _represent_config_list(dumper: yaml.SafeDumper, values: list[Any]) -> SequenceNode:
    return dumper.represent_sequence("tag:yaml.org,2002:seq", values, flow_style=True)


_ConfigDumper.add_representer(list, _represent_config_list)


def _deep_merge_dicts(base: dict[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    try:
        base = canonical_config_fields(base)
        override = canonical_config_fields(override)
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc
    merged: dict[str, Any] = dict(base)
    for key, override_value in override.items():
        base_value = merged.get(key)
        if isinstance(base_value, Mapping) and isinstance(override_value, Mapping):
            merged[key] = _deep_merge_dicts(dict(base_value), override_value)
            continue
        merged[key] = override_value
    return merged


def _load_yaml_mapping(path: Path) -> dict[str, Any]:
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ConfigError(f"Config file not found: {path}") from exc
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML in config file: {path}") from exc

    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise ConfigError(f"Top-level YAML must be a mapping: {path}")
    try:
        resolved = dict(canonical_config_tree(raw))
        if "model" in resolved:
            resolved["model"] = canonical_model_config(resolved["model"])
        report = resolved.get("report")
        figures = report.get("figures") if isinstance(report, dict) else None
        if isinstance(figures, dict) and "colors" in figures:
            figures["colors"] = FigureColorsConfig.migrate_legacy_colors(figures["colors"])
        return resolved
    except ValueError as exc:
        raise ConfigError(f"{path}: {exc}") from exc


def load_and_resolve_config(
    config_paths: Sequence[Path],
    execution_stage_override: ExecutionStage | None = None,
    *,
    allow_empty: bool = False,
    require_group_col: bool = False,
) -> AppConfig:
    """Load one or more YAML files, deep merge them, and validate with Pydantic."""
    if not config_paths and not allow_empty:
        raise ConfigError("At least one config file must be provided")

    merged: dict[str, Any] = {}
    for config_path in config_paths:
        merged = _deep_merge_dicts(merged, _load_yaml_mapping(config_path))

    if execution_stage_override is not None:
        runtime: dict[str, Any] = {}
        runtime_raw = merged.get("runtime")
        if isinstance(runtime_raw, Mapping):
            runtime = dict(runtime_raw)
        runtime["execution_stage"] = execution_stage_override
        merged["runtime"] = runtime

    try:
        resolved = AppConfig.model_validate(merged)
    except ValidationError as exc:
        raise ConfigError(str(exc)) from exc
    if require_group_col:
        _require_group_col(resolved)
    return resolved


def _require_group_col(config: AppConfig) -> None:
    if "group_col" not in config.split.model_fields_set:
        raise ConfigError(
            "Specify split.group_col explicitly in the run configuration "
            "(for example, phylogenetic_block_id or contrast_pair_id)."
        )


def _schema_variants(
    schema: dict[str, Any], definitions: dict[str, Any]
) -> list[dict[str, Any]]:
    if "$ref" in schema:
        return _schema_variants(definitions[schema["$ref"].rsplit("/", 1)[-1]], definitions)
    if "anyOf" in schema:
        return [
            variant
            for member in schema["anyOf"]
            for variant in _schema_variants(member, definitions)
        ]
    return [schema]


def _schema_value_comment(variants: list[dict[str, Any]]) -> str | None:
    if any(variant.get("pattern") == r"^#[0-9a-fA-F]{6}$" for variant in variants):
        return "quoted RGB hex color (#RRGGBB)"
    choices: list[str] = []
    types: list[str] = []
    for variant in variants:
        if "enum" in variant:
            values = variant["enum"]
        elif "const" in variant:
            values = [variant["const"]]
        elif variant.get("type") == "boolean":
            values = [True, False]
        elif variant.get("type") == "null":
            values = [None]
        else:
            types.append(variant.get("type", "any"))
            continue
        for value in values:
            if value is None:
                choices.append("null")
            elif isinstance(value, bool):
                choices.append(str(value).lower())
            else:
                choices.append(str(value))
    if types and choices == ["null"]:
        comment = "type: " + " or ".join(dict.fromkeys([*types, "null"]))
        fields = dict.fromkeys(
            name for variant in variants for name in variant.get("properties", {})
        )
        if fields:
            comment += "; fields: " + ", ".join(fields)
        return comment
    if choices:
        return "choices: " + ", ".join(dict.fromkeys([*types, *choices]))
    return None


def serialize_resolved_config(
    config: AppConfig | PredictConfig, *, include_internal: bool = True
) -> str:
    """Serialize effective settings or a mode-specific editable config with choices."""
    payload = config.model_dump(mode="python")
    if not include_internal and isinstance(config, AppConfig):
        mode = config.feature_mode
        payload["sampling"].pop("group_subsample_repeat_index", None)
        if mode == "expression":
            payload["dataset"].pop("amino_acid")
            payload["preprocess"].pop("amino_acid")
            payload["report"].pop("structure")
            payload["report"]["figures"]["colors"].pop("model_input")
            payload["runtime"].pop("amino_acid_matrix")
        else:
            payload["model"].pop("coefficient_constraint")
            for name in ("phylogenetic_imputation", "go_enrichment", "kegg_enrichment",
                         "mapman_enrichment"):
                payload["report"].pop(name)
            for name in ("enrichment_significant", "enrichment_pvalue_scale"):
                payload["report"]["figures"]["colors"].pop(name)
        if mode == "amino_acid":
            payload["preprocess"].pop("expression")
        if mode != "combined":
            payload["model_selection"]["search_space"].pop("amino_acid_penalty_ratio", None)
    serialized = yaml.dump(
        payload,
        Dumper=_ConfigDumper,
        sort_keys=False,
        default_flow_style=False,
        allow_unicode=not include_internal,
        width=2**31 - 1,
    )
    schema = type(config).model_json_schema()
    definitions = schema.get("$defs", {})
    inline_comments: dict[int, str] = {}
    preceding_comments: dict[int, str] = {}

    def annotate(
        node: MappingNode, variants: list[dict[str, Any]], prefix: tuple[str, ...] = (),
    ) -> None:
        for key, value in node.value:
            field_path = (*prefix, key.value)
            field_variants = [
                expanded
                for variant in variants
                if isinstance(
                    field_schema := variant.get("properties", {}).get(
                        key.value, variant.get("additionalProperties")
                    ),
                    dict,
                )
                for expanded in _schema_variants(field_schema, definitions)
            ]
            if isinstance(value, MappingNode):
                annotate(value, field_variants, field_path)
            elif isinstance(value, SequenceNode):
                item_variants = [
                    item for variant in field_variants
                    if variant.get("type") == "array" and isinstance(variant.get("items"), dict)
                    for item in _schema_variants(variant["items"], definitions)
                ]
                comment = _schema_value_comment(item_variants)
                if comment is not None:
                    inline_comments[key.start_mark.line] = comment
            elif isinstance(value, ScalarNode):
                comment = _schema_value_comment(field_variants)
                if (
                    not include_internal and isinstance(config, AppConfig)
                    and config.feature_mode != "expression" and field_path == ("model", "name")
                ):
                    comment = "choices: logistic_elasticnet"
                if field_path == ("report", "figures", "colors", "expression_scale"):
                    comment = "null: viridis; or a list of two or more RGB hex colors"
                elif field_path == ("report", "figures", "colors", "zscore_scale"):
                    comment = "null: coolwarm; or a list of two or more RGB hex colors"
                if comment is not None:
                    if key.start_mark.line == value.end_mark.line:
                        inline_comments[key.start_mark.line] = comment
                    else:
                        preceding_comments[key.start_mark.line] = comment

    root = yaml.compose(serialized, Loader=yaml.SafeLoader)
    if isinstance(root, MappingNode):
        annotate(root, [schema])
    lines: list[str] = []
    for index, line in enumerate(serialized.splitlines()):
        if index in preceding_comments:
            indent = len(line) - len(line.lstrip())
            lines.append(" " * indent + "# " + preceding_comments[index])
        if index in inline_comments:
            line += "  # " + inline_comments[index]
        lines.append(line)
    return "\n".join(lines) + "\n"


def write_resolved_config(
    config: AppConfig | PredictConfig, output_path: Path, *, include_internal: bool = True
) -> None:
    """Write resolved YAML config to disk."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        serialize_resolved_config(config, include_internal=include_internal), encoding="utf-8"
    )
