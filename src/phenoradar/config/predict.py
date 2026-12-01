"""Prediction inputs; learned preprocessing comes from the model bundle."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from pydantic import Field, PositiveInt, ValidationError

from .io import ConfigError, _deep_merge_dicts, _load_yaml_mapping
from .schema import (
    DEFAULT_SEQUENCE_TPM_CACHE_DIR,
    AminoAcidInputsConfig,
    AppConfig,
    FiguresConfig,
    MetadataColumns,
    OrthogroupTPMConfig,
    PhylogeneticImputationConfig,
    StrictModel,
    SummaryConfig,
)


class PredictMetadataConfig(MetadataColumns):
    path: str | None = None


class PredictOrthogroupTPMConfig(OrthogroupTPMConfig):
    path: str = ""


class PredictDatasetConfig(StrictModel):
    metadata: PredictMetadataConfig = Field(default_factory=PredictMetadataConfig)
    orthogroup_tpm: PredictOrthogroupTPMConfig = Field(default_factory=PredictOrthogroupTPMConfig)
    amino_acid: AminoAcidInputsConfig = Field(default_factory=AminoAcidInputsConfig)
    tree_path: str | None = None
    orthogroup_annotation_path: str | None = None


class PredictRuntimeConfig(StrictModel):
    n_jobs: PositiveInt = 1
    sequence_tpm_cache_dir: str | None = DEFAULT_SEQUENCE_TPM_CACHE_DIR


class PredictConfig(StrictModel):
    """Inputs and execution settings; learned state comes only from the bundle."""

    dataset: PredictDatasetConfig = Field(default_factory=PredictDatasetConfig)
    runtime: PredictRuntimeConfig = Field(default_factory=PredictRuntimeConfig)
    summary: SummaryConfig = Field(default_factory=SummaryConfig)
    figures: FiguresConfig = Field(default_factory=FiguresConfig)
    phylogenetic_imputation: PhylogeneticImputationConfig = Field(
        default_factory=PhylogeneticImputationConfig
    )


def _check_config_keys(
    value: Mapping[str, Any], model: type[StrictModel], prefix: str = ""
) -> None:
    unknown = set(value) - model.model_fields.keys()
    if unknown:
        context = f"{prefix} " if prefix else "config "
        raise ConfigError(f"Unknown {context}field(s): {', '.join(sorted(unknown))}")
    for key, item in value.items():
        nested = model.model_fields[key].annotation
        if (
            isinstance(item, Mapping)
            and isinstance(nested, type)
            and issubclass(nested, StrictModel)
        ):
            _check_config_keys(item, nested, f"{prefix}.{key}" if prefix else key)


def load_predict_config(
    config_paths: Sequence[Path],
    *,
    overrides: Mapping[str, Any] | None = None,
    require_tpm: bool = True,
) -> PredictConfig:
    """Resolve CLI > config > defaults, ignoring recognized training-only keys."""
    if len(config_paths) > 1:
        raise ConfigError("`--config` / `-c` can be specified at most once.")
    raw = _load_yaml_mapping(config_paths[0]) if config_paths else {}
    _check_config_keys(raw, AppConfig)

    selected: dict[str, Any] = {}
    for section, field in PredictConfig.model_fields.items():
        if section not in raw:
            continue
        value = raw[section]
        if not isinstance(value, Mapping):
            raise ConfigError(f"{section} must be a mapping")
        predict_type = field.annotation
        assert isinstance(predict_type, type) and issubclass(predict_type, StrictModel)
        selected[section] = {
            key: item for key, item in value.items() if key in predict_type.model_fields
        }
    if overrides:
        selected = _deep_merge_dicts(selected, overrides)
    try:
        config = PredictConfig.model_validate(selected)
    except ValidationError as exc:
        raise ConfigError(str(exc)) from exc
    if require_tpm and not config.dataset.orthogroup_tpm.path.strip():
        raise ConfigError("Provide --tpm-path or dataset.orthogroup_tpm.path in --config.")
    return config
