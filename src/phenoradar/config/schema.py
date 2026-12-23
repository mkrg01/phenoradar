"""Pydantic schema for configuration validation."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from datetime import date
from math import isfinite
from pathlib import Path
from typing import Annotated, Any, ClassVar, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeFloat,
    PositiveFloat,
    PositiveInt,
    PrivateAttr,
    TypeAdapter,
    field_validator,
    model_validator,
)

from phenoradar.contrast_metadata import canonical_column, canonical_config_fields
from phenoradar.orthodb import ORTHODB_RELEASE_PATTERN, fetch_orthodb_annotations

ExecutionStage = Literal["cv_only", "full_run"]
FigureFormat = Literal["svg", "pdf"]
TreeAxis = Literal["default", "age"]
OuterCvStrategy = Literal["logo", "group_kfold", "stratified_group_kfold"]
SamplingStrategy = Literal["all_samples", "group_balanced"]
WeightingMode = Literal["none", "split_group_trait_state_equal"]
ModelName = Literal["logistic_elasticnet", "linear_svm", "random_forest"]
CoefficientConstraint = Literal["none", "nonnegative", "nonpositive"]
CoefficientGroup = Literal["positive", "negative", "all"]
ProbabilityAggregation = Literal["mean", "median"]
SearchStrategy = Literal["grid", "random", "tpe"]
CandidateSourcePolicy = Literal["per_sample_set", "reuse_first_sample_set"]
SelectionMetricName = Literal["mcc", "balanced_accuracy", "log_loss"]
SelectionRule = Literal["best", "one_se"]
CorrelationMethod = Literal["pearson", "spearman"]
ExpressionTransformMethod = Literal["none", "log1p", "sample_rank", "sample_percentile_rank"]
ExpressionPseudocount = Annotated[float, Field(strict=True, gt=0, allow_inf_nan=False)] | Literal[
    "auto"
]
FeatureScalingMethod = Literal["none", "standard"]
RankedFeatureFilterMethod = Literal["none", "within_contrast_group", "unpaired", "variance"]
AbsentFeatureFill = Literal[0, "nan"]
SparseFeatureScope = Literal["all_samples", "any_trait", "trait_0", "trait_1"]
SparseFeatureWeighting = Literal["species", "split_group_equal"]

DEFAULT_TOP_FEATURES = 20
DEFAULT_FIGURE_FORMATS: tuple[FigureFormat, ...] = ("pdf",)
COEFFICIENT_GROUPS: tuple[CoefficientGroup, ...] = ("positive", "negative", "all")
_DEFAULT_COEFFICIENT_GROUPS: tuple[CoefficientGroup, ...] = ("positive", "negative")
_PHYLOGENETIC_BLOCK_COL = "phylogenetic_block_id"


class StrictModel(BaseModel):
    """Base model that rejects unknown configuration keys."""

    model_config = ConfigDict(extra="forbid")

    def __setstate__(self, state: dict[Any, Any]) -> None:
        """Keep configuration objects in earlier model bundles readable."""
        state = dict(state)
        values = canonical_config_fields(state["__dict__"])
        for key in ("contrast_group_col", "split_group_col", "summary_group_col"):
            if isinstance(values.get(key), str):
                values[key] = canonical_column(values[key])
        state["__dict__"] = values
        fields = {key: True for key in state.get("__pydantic_fields_set__", set())}
        state["__pydantic_fields_set__"] = set(canonical_config_fields(fields))
        super().__setstate__(state)


class DiscreteRangeSpec(StrictModel):
    """Discrete floating-point range generator."""

    type: Literal["range"]
    start: float
    end: float
    step: float = Field(gt=0)
    inclusive_end: bool = False

    @model_validator(mode="after")
    def validate_bounds(self) -> DiscreteRangeSpec:
        if self.end < self.start:
            raise ValueError("range requires end >= start")
        return self


class IntRangeSpec(StrictModel):
    """Discrete integer range generator."""

    type: Literal["int_range"]
    start: int
    end: int
    step: int = Field(gt=0)
    inclusive_end: bool = False

    @model_validator(mode="after")
    def validate_bounds(self) -> IntRangeSpec:
        if self.end < self.start:
            raise ValueError("int_range requires end >= start")
        return self


class LogRangeSpec(StrictModel):
    """Discrete logarithmic range generator."""

    type: Literal["log_range"]
    base: float
    start_exp: float
    end_exp: float
    step_exp: float = Field(gt=0)
    inclusive_end: bool = False

    @model_validator(mode="after")
    def validate_bounds(self) -> LogRangeSpec:
        if self.base <= 0 or self.base == 1:
            raise ValueError("log_range requires base > 0 and base != 1")
        if self.end_exp < self.start_exp:
            raise ValueError("log_range requires end_exp >= start_exp")
        return self


class ContinuousRangeSpec(StrictModel):
    """Continuous uniform range generator."""

    type: Literal["continuous_range"]
    start: float
    end: float

    @model_validator(mode="after")
    def validate_bounds(self) -> ContinuousRangeSpec:
        if self.end < self.start:
            raise ValueError("continuous_range requires end >= start")
        return self


class ContinuousLogRangeSpec(StrictModel):
    """Continuous log-uniform range generator."""

    type: Literal["continuous_log_range"]
    base: float
    start_exp: float
    end_exp: float

    @model_validator(mode="after")
    def validate_bounds(self) -> ContinuousLogRangeSpec:
        if self.base <= 0 or self.base == 1:
            raise ValueError("continuous_log_range requires base > 0 and base != 1")
        if self.end_exp < self.start_exp:
            raise ValueError("continuous_log_range requires end_exp >= start_exp")
        return self


SearchSpaceValue = (
    list[Any]
    | DiscreteRangeSpec
    | IntRangeSpec
    | LogRangeSpec
    | ContinuousRangeSpec
    | ContinuousLogRangeSpec
)


class CellTypeAtlasConfig(StrictModel):
    """An annotated count atlas and its gene-to-orthogroup mapping."""

    h5ad_path: str = Field(min_length=1)
    gene_to_orthogroup_path: str = Field(min_length=1)
    cell_type_col: str = Field(default="cell_type", min_length=1)
    counts_layer: str | None = Field(default=None, min_length=1, description="Null uses X.")


class MetadataColumns(StrictModel):
    """Column names in the species metadata table."""

    sample_id_col: str = Field(default="species", min_length=1)
    trait_state_col: str = Field(default="C4", min_length=1)
    split_group_col: str = Field(
        default="contrast_pair_id", min_length=1,
        description="Required for runs; CV, sampling and model weighting.",
    )
    contrast_group_col: str | None = Field(
        default="contrast_pair_id", description="Within-group trait-state contrasts."
    )
    summary_group_col: str = Field(
        default="family", min_length=1, description="Grouping for summary figures."
    )
    exclude_col: str | None = None

    @model_validator(mode="before")
    @classmethod
    def accept_legacy_names(cls, value: Any) -> Any:
        return canonical_config_fields(value)

    @field_validator("split_group_col", "contrast_group_col", "summary_group_col")
    @classmethod
    def normalize_group_column(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not value.strip():
            raise ValueError("Group column names must be nonempty")
        return canonical_column(value)


class MetadataConfig(MetadataColumns):
    path: str = "testdata/c4_tiny/species_metadata.tsv"


class OrthogroupTPMConfig(StrictModel):
    """Long-form expression input and its column names."""

    path: str = "testdata/c4_tiny/tpm.tsv"
    sample_id_col: str = Field(default="species", min_length=1)
    orthogroup_col: str = Field(default="orthogroup", min_length=1)
    value_col: str = Field(default="tpm", min_length=1)


class AminoAcidInputsConfig(StrictModel):
    """Sequence inputs for amino-acid and combined runs."""

    alignment_dir: str | None = None
    sequence_tpm_path: str | None = Field(
        default=None, description="Required for tpm_weighted_frequency aggregation."
    )


class OrthogroupAnnotationConfig(StrictModel):
    orthodb_release: Annotated[str, Field(pattern=rf"^{ORTHODB_RELEASE_PATTERN}$")] | None = Field(
        default=None, description="Match the OrthoDB release used to assign the input OG IDs."
    )

    def resolve_annotation_path(
        self, *, progress: Callable[[str], None] | None = None,
    ) -> Path | None:
        release: str | None = getattr(self, "orthodb_release", None)
        if release is None:
            return None
        return fetch_orthodb_annotations(release, progress=progress)


class DatasetConfig(OrthogroupAnnotationConfig):
    """Shared inputs for fitting, evaluation, and reporting."""

    metadata: MetadataConfig = Field(default_factory=MetadataConfig)
    orthogroup_tpm: OrthogroupTPMConfig = Field(default_factory=OrthogroupTPMConfig)
    amino_acid: AminoAcidInputsConfig = Field(default_factory=AminoAcidInputsConfig)
    tree_path: str | None = None


class SplitConfig(StrictModel):
    """Data split and CV controls."""

    require_both_trait_states_per_group: bool = Field(
        default=False, description="True reserves single-state groups for external testing."
    )
    outer_cv_strategy: OuterCvStrategy = "logo"
    outer_cv_n_splits: PositiveInt | None = Field(
        default=None, description="Required for group K-fold strategies; null for logo."
    )

    @model_validator(mode="after")
    def validate_group_kfold_args(self) -> SplitConfig:
        split_count_strategies = {"group_kfold", "stratified_group_kfold"}
        if self.outer_cv_strategy in split_count_strategies:
            if self.outer_cv_n_splits is None:
                raise ValueError(
                    "split.outer_cv_n_splits is required "
                    "when outer_cv_strategy=group_kfold|stratified_group_kfold"
                )
            if self.outer_cv_n_splits < 2:
                raise ValueError(
                    "split.outer_cv_n_splits must be >= 2 for "
                    "group_kfold|stratified_group_kfold"
                )
        elif self.outer_cv_n_splits is not None:
            raise ValueError(
                "split.outer_cv_n_splits is only valid "
                "when outer_cv_strategy=group_kfold|stratified_group_kfold"
            )
        return self


class SparseFeatureFilterConfig(StrictModel):
    """Sparse feature filter settings."""

    enabled: bool = True
    min_nonzero_fraction: float | None = Field(
        default=0.8,
        ge=0.0,
        le=1.0,
    )
    scope: SparseFeatureScope = "any_trait"
    weighting: SparseFeatureWeighting = "species"

    @model_validator(mode="after")
    def validate_enabled_args(self) -> SparseFeatureFilterConfig:
        if self.enabled and self.min_nonzero_fraction is None:
            raise ValueError(
                "preprocess.expression.sparse_feature_filter."
                "min_nonzero_fraction "
                "is required when enabled=true"
            )
        return self

    def __setstate__(self, state: dict[Any, Any]) -> None:
        super().__setstate__(state)
        self.__dict__.setdefault("weighting", "species")


class LowVarianceFilterConfig(StrictModel):
    """Low variance feature filter settings."""

    enabled: bool = False
    min_variance: NonNegativeFloat | None = None

    @model_validator(mode="after")
    def validate_enabled_args(self) -> LowVarianceFilterConfig:
        if self.enabled and self.min_variance is None:
            raise ValueError(
                "preprocess.expression.low_variance_filter.min_variance "
                "is required when enabled=true"
            )
        return self


class CorrelationFilterConfig(StrictModel):
    """Feature correlation filter settings."""

    enabled: bool = False
    method: CorrelationMethod = "pearson"
    max_abs_correlation: float | None = None

    @model_validator(mode="after")
    def validate_enabled_args(self) -> CorrelationFilterConfig:
        if self.enabled and self.max_abs_correlation is None:
            raise ValueError(
                "preprocess.expression.correlation_filter.max_abs_correlation "
                "is required when enabled=true"
            )
        if self.max_abs_correlation is not None and not (0 < self.max_abs_correlation <= 1):
            raise ValueError(
                "preprocess.expression.correlation_filter.max_abs_correlation must be in (0, 1]"
            )
        return self


class RankedFeatureFilterConfig(StrictModel):
    """Train-only ranked feature filter settings."""

    method: RankedFeatureFilterMethod = "none"
    max_features: PositiveInt | None = None
    min_contrast_groups: PositiveInt = 1
    higher_in_trait: Literal[0, 1] | None = Field(
        default=None,
        description="Restrict ranked contrasts by direction; null keeps either direction.",
    )

    @model_validator(mode="before")
    @classmethod
    def accept_legacy_names(cls, value: Any) -> Any:
        return canonical_config_fields(value)

    @field_validator("higher_in_trait", mode="before")
    @classmethod
    def reject_boolean_higher_in_trait(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError(
                "preprocess.expression.ranked_feature_filter.higher_in_trait must be 0, 1, or null"
            )
        return value

    @model_validator(mode="after")
    def validate_method_args(self) -> RankedFeatureFilterConfig:
        if (
            self.higher_in_trait is not None
            and self.method not in {"within_contrast_group", "unpaired"}
        ):
            raise ValueError(
                "preprocess.expression.ranked_feature_filter.higher_in_trait is only configurable "
                "for method=within_contrast_group|unpaired"
            )
        if self.max_features is None:
            # Resolve a null limit to the existing disabled path, including
            # directional filtering and pair-dependent neutral preprocessing.
            self.method = "none"
            self.higher_in_trait = None
        return self


class ExpressionTransformConfig(StrictModel):
    """Sample x feature expression value transform settings."""

    method: ExpressionTransformMethod = "log1p"
    pseudocount: ExpressionPseudocount = Field(
        default=1.0,
        description="Scale q for log(1 + TPM/q); auto uses median training 1e6 / OG count.",
    )

    @model_validator(mode="after")
    def validate_pseudocount_method(self) -> ExpressionTransformConfig:
        if self.pseudocount != 1.0 and self.method != "log1p":
            raise ValueError("A non-default expression pseudocount requires method=log1p")
        return self

    def __setstate__(self, state: dict[Any, Any]) -> None:
        super().__setstate__(state)
        self.__dict__.setdefault("pseudocount", 1.0)


class FeatureScalingConfig(StrictModel):
    """Train-fitted feature scaling settings."""

    method: FeatureScalingMethod = "standard"
    clip_to_training_range: bool = Field(
        default=True, description="Clip each feature to its fitted training minimum and maximum."
    )

    def __setstate__(self, state: dict[Any, Any]) -> None:
        super().__setstate__(state)
        self.__dict__.setdefault("clip_to_training_range", False)


class MissingExpressionConfig(StrictModel):
    """Optional observed-only standardization and neutral missing inputs."""

    method: Literal["none", "neutral"] = Field(
        default="none",
        description="Neutral requires logistic_elasticnet, log1p, standard scaling and nan fill.",
    )
    zero_as_missing: bool = Field(
        default=False, description="True treats explicit TPM=0 as unknown in neutral mode."
    )


class AbstentionConfig(StrictModel):
    """Fixed information-coverage gate; no threshold fitting."""

    enabled: bool = False
    threshold: float = Field(
        default=0.8, gt=0.0, le=1.0, allow_inf_nan=False,
        description="Minimum information coverage.",
    )

    @field_validator("threshold", mode="before")
    @classmethod
    def reject_boolean_threshold(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("abstention.threshold must be a number in (0, 1]")
        return value


class ExpressionPreprocessConfig(StrictModel):
    """Train-fitted expression preprocessing."""

    absent_feature_fill: AbsentFeatureFill = Field(
        default=0, description="nan supports random_forest or neutral logistic regression."
    )
    missing_expression: MissingExpressionConfig = Field(default_factory=MissingExpressionConfig)
    expression_transform: ExpressionTransformConfig = Field(
        default_factory=ExpressionTransformConfig
    )
    sparse_feature_filter: SparseFeatureFilterConfig = Field(
        default_factory=SparseFeatureFilterConfig
    )
    low_variance_filter: LowVarianceFilterConfig = Field(default_factory=LowVarianceFilterConfig)
    ranked_feature_filter: RankedFeatureFilterConfig = Field(
        default_factory=RankedFeatureFilterConfig
    )
    correlation_filter: CorrelationFilterConfig = Field(default_factory=CorrelationFilterConfig)
    feature_scaling: FeatureScalingConfig = Field(default_factory=FeatureScalingConfig)

    @field_validator("absent_feature_fill", mode="before")
    @classmethod
    def reject_boolean_absent_feature_fill(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("preprocess.expression.absent_feature_fill must be 0 or nan")
        return value


_BOOLEAN_CONFIG: TypeAdapter[bool] = TypeAdapter(bool)


def canonical_model_config(value: Any) -> Any:
    """Translate the former coefficient flag, including a study condition list."""
    if not isinstance(value, Mapping) or "nonnegative_coefficients" not in value:
        return value
    result = dict(value)
    legacy = result.pop("nonnegative_coefficients")
    flags = legacy if isinstance(legacy, list) else [legacy]
    constraints = [
        "nonnegative" if _BOOLEAN_CONFIG.validate_python(flag) else "none" for flag in flags
    ]
    constraint = constraints if isinstance(legacy, list) else constraints[0]
    if result.setdefault("coefficient_constraint", constraint) != constraint:
        raise ValueError(
            "model.coefficient_constraint conflicts with model.nonnegative_coefficients"
        )
    return result


class ModelConfig(StrictModel):
    """Model family, training weights, and probability aggregation."""

    name: ModelName = "logistic_elasticnet"
    weighting: WeightingMode = "none"
    probability_aggregation: ProbabilityAggregation = "mean"
    coefficient_constraint: CoefficientConstraint = "none"

    @model_validator(mode="before")
    @classmethod
    def resolve_coefficient_constraint(cls, value: Any) -> Any:
        return canonical_model_config(value)


class SamplingConfig(StrictModel):
    """Sample-set construction."""

    strategy: SamplingStrategy = "all_samples"
    max_samples_per_trait_state_per_group: PositiveInt | None = Field(
        default=None, description="Per-state cap for group_balanced; null for all_samples."
    )
    sampled_set_count: PositiveInt = 1
    training_group_count: PositiveInt | None = Field(
        default=None, description="Number of training groups per scope; null keeps all."
    )
    group_subsample_repeats: PositiveInt = 1
    group_subsample_repeat_index: PositiveInt = 1

    @model_validator(mode="before")
    @classmethod
    def apply_group_balanced_defaults(cls, value: Any) -> Any:
        if isinstance(value, Mapping) and value.get("strategy") == "group_balanced":
            return {"max_samples_per_trait_state_per_group": 1, "sampled_set_count": 10, **value}
        return value

    @model_validator(mode="after")
    def validate_sampling_compatibility(self) -> SamplingConfig:
        if self.strategy == "all_samples":
            if self.max_samples_per_trait_state_per_group is not None:
                raise ValueError(
                    "sampling.max_samples_per_trait_state_per_group must be null "
                    "when sampling.strategy=all_samples"
                )
            if self.sampled_set_count != 1:
                raise ValueError(
                    "sampling.sampled_set_count must be 1 "
                    "when sampling.strategy=all_samples"
                )
        return self


class ModelSelectionConfig(StrictModel):
    """Hyperparameter candidate generation and selection settings."""

    selected_candidate_count: PositiveInt | None = None
    selected_candidate_percent: PositiveFloat | None = Field(
        default=None, description="Alternative to selected_candidate_count (percent, up to 100)."
    )
    candidate_source_policy: CandidateSourcePolicy = "per_sample_set"
    search_strategy: SearchStrategy = "grid"
    trial_count: PositiveInt | None = Field(
        default=None, description="Required for random or tpe search."
    )
    search_space: dict[str, SearchSpaceValue] = Field(default_factory=dict)
    inner_cv_strategy: OuterCvStrategy | None = None
    inner_cv_n_splits: PositiveInt | None = Field(
        default=None,
        description="Required for group K-fold strategies; null for logo or no inner CV.",
    )
    selection_metric: SelectionMetricName = "log_loss"
    selection_rule: SelectionRule = Field(
        default="best", description="one_se prefers simpler models within one SE of the best score."
    )

    @property
    def has_continuous_search_space(self) -> bool:
        """Whether search space contains at least one continuous parameter."""
        return any(
            isinstance(value, (ContinuousRangeSpec, ContinuousLogRangeSpec))
            for value in self.search_space.values()
        )

    @model_validator(mode="after")
    def validate_search_and_selection(self) -> ModelSelectionConfig:
        for param_name, param_value in self.search_space.items():
            if isinstance(param_value, list) and not param_value:
                raise ValueError(
                    f"model_selection.search_space.{param_name} cannot be an empty list"
                )

        if (
            self.selected_candidate_count is not None
            and self.selected_candidate_percent is not None
        ):
            raise ValueError(
                "model_selection.selected_candidate_count and "
                "model_selection.selected_candidate_percent are mutually exclusive"
            )
        if (
            self.selected_candidate_percent is not None
            and float(self.selected_candidate_percent) > 100.0
        ):
            raise ValueError("model_selection.selected_candidate_percent must be <= 100")

        if self.search_strategy in {"random", "tpe"} and self.trial_count is None:
            raise ValueError(
                "model_selection.trial_count is required when "
                "search_strategy=random|tpe"
            )

        # The ratio is mode-specific; AppConfig checks it when combined is active.
        continuous_shared = any(
            isinstance(value, (ContinuousRangeSpec, ContinuousLogRangeSpec))
            for name, value in self.search_space.items() if name != "amino_acid_penalty_ratio"
        )
        if self.search_strategy == "grid" and continuous_shared:
            raise ValueError(
                "model_selection.search_strategy=grid does not support "
                "continuous_range/continuous_log_range"
            )

        split_count_strategies = {"group_kfold", "stratified_group_kfold"}
        if self.inner_cv_strategy in split_count_strategies:
            if self.inner_cv_n_splits is None:
                raise ValueError(
                    "model_selection.inner_cv_n_splits is required "
                    "when inner_cv_strategy=group_kfold|stratified_group_kfold"
                )
            if self.inner_cv_n_splits < 2:
                raise ValueError(
                    "model_selection.inner_cv_n_splits must be >= 2 for "
                    "group_kfold|stratified_group_kfold"
                )
        elif self.inner_cv_n_splits is not None:
            raise ValueError(
                "model_selection.inner_cv_n_splits is only valid when "
                "inner_cv_strategy=group_kfold|stratified_group_kfold"
            )

        if (
            self.selected_candidate_count is not None
            or self.selected_candidate_percent is not None
        ) and self.inner_cv_strategy is None:
            raise ValueError(
                "model_selection.inner_cv_strategy is required when "
                "selected_candidate_count/selected_candidate_percent is set"
            )

        return self


class StructureReportConfig(StrictModel):
    """Optional structure annotation of selected amino-acid orthogroups."""

    enabled: bool = False
    top_orthogroups: PositiveInt = DEFAULT_TOP_FEATURES


class CoefficientGroupConfig(StrictModel):
    coefficient_groups: list[CoefficientGroup] = Field(
        default_factory=lambda: list(_DEFAULT_COEFFICIENT_GROUPS), min_length=1,
    )

    @field_validator("coefficient_groups")
    @classmethod
    def distinct_coefficient_groups(cls, values: list[CoefficientGroup]) -> list[CoefficientGroup]:
        if len(values) != len(set(values)):
            raise ValueError("coefficient_groups must not contain duplicates")
        return values


class CellTypeExpressionConfig(CoefficientGroupConfig):
    """Controls for cell-type expression reports."""

    enabled: bool = False
    atlas: CellTypeAtlasConfig | None = Field(
        default=None,
        description="Required when enabled.",
    )
    cell_types: list[str] | None = Field(
        default=None, description="Null uses the atlas order and omits blank and unknown labels."
    )

    @field_validator("cell_types")
    @classmethod
    def validate_cell_types(cls, values: list[str] | None) -> list[str] | None:
        if values is None:
            return None
        labels = [value.strip() for value in values]
        if not labels or not all(labels) or len(set(labels)) != len(labels):
            raise ValueError("cell_types must contain unique, nonempty labels")
        return labels


class GroupBootstrapConfig(StrictModel):
    """OOF group-bootstrap confidence interval controls."""

    enabled: bool = False
    n_resamples: PositiveInt = 2000
    confidence_level: float = Field(default=0.95, gt=0.0, lt=1.0)


HexColor = Annotated[str, Field(pattern=r"^#[0-9a-fA-F]{6}$")]


def canonical_figure_colors(value: Any) -> Any:
    """Migrate palettes saved before single-series colors were consolidated."""
    if not isinstance(value, Mapping):
        return value
    colors = dict(value)
    if "neutral" in colors:
        legacy = colors.pop("neutral")
        if "base" in colors and colors["base"] != legacy:
            raise ValueError("conflicting figure colors: neutral and base")
        colors["base"] = legacy
    # Historical palettes used configurable shades and heatmap stops for these
    # styles. They now use their standard colors.
    retired = (
        "unclassified_edge", "foreground", "grid", "threshold", "block_boundary", "fold_boundary",
        "all_coefficients", "accent_green", "accent_orange", "accent_purple", "accent_red",
        "probability_midpoint", "fold_point", "fold_curve", "curve_baseline",
        "distribution_fill", "histogram", "tree_branch", "candidate_contribution",
        "candidate_probability", "summary_marker", "null_distribution", "model_input",
        "enrichment_significant", "missing_expression", "sequential_heatmap",
        "enrichment_pvalue_scale", "cell_type_zscore_scale", "expression_scale",
        "zscore_scale", "accent_blue", "accent_sky", "study_point", "study_sensitivity",
    )
    for name in retired:
        colors.pop(name, None)
    return colors


class FigureColorsConfig(StrictModel):
    """Editable semantic colors and standard rendering colors."""

    trait_0: HexColor = "#293449"
    trait_1: HexColor = "#00865F"
    unclassified: HexColor = "#CBD0D6"
    base: HexColor = "#666666"
    false_negative: HexColor = "#AE4980"
    false_positive: HexColor = "#BE5A27"

    # Class variables are fixed rendering styles, excluded from editable YAML.
    unclassified_edge: ClassVar[str] = "#737D89"
    foreground: ClassVar[str] = "#222222"
    grid: ClassVar[str] = "#e6e6e6"
    threshold: ClassVar[str] = "#999999"
    block_boundary: ClassVar[str] = "#B3261E"
    fold_boundary: ClassVar[str] = "#555555"
    all_coefficients: ClassVar[str] = "#11678D"
    accent_green: ClassVar[str] = "#009E73"
    accent_orange: ClassVar[str] = "#E69F00"
    selected_candidate: ClassVar[str] = "#D55E00"
    accent_purple: ClassVar[str] = "#CC79A7"
    accent_red: ClassVar[str] = "#B3261E"
    probability_midpoint: ClassVar[str] = "#ffffff"
    fold_point: ClassVar[str] = "#888888"
    fold_curve: ClassVar[str] = "#a7a7a7"
    curve_baseline: ClassVar[str] = "#878787"
    distribution_fill: ClassVar[str] = "#eeeeee"
    histogram: ClassVar[str] = "#777777"
    tree_branch: ClassVar[str] = "#777777"
    candidate_contribution: ClassVar[str] = "#4d4d4d"
    candidate_probability: ClassVar[str] = "#737373"
    summary_marker: ClassVar[str] = "#111111"
    null_distribution: ClassVar[str] = "#CFD6DC"
    model_input: ClassVar[str] = "#dddddd"
    enrichment_significant: ClassVar[str] = "#A5293A"
    missing_expression: ClassVar[str] = "#dddddd"
    sequential_heatmap: ClassVar[tuple[str, ...]] = (
        "#ffffff", "#deebf7", "#9ecae1", "#3182bd", "#08519c",
    )
    enrichment_pvalue_scale: ClassVar[tuple[str, ...]] = (
        "#C4DCEB", "#73A8CB", "#3676A3", "#163F62",
    )
    cell_type_zscore_scale: ClassVar[tuple[str, ...]] = ("#3565A5", "#F7F7F7", "#C06727")

    @model_validator(mode="before")
    @classmethod
    def migrate_legacy_colors(cls, value: Any) -> Any:
        return canonical_figure_colors(value)

    def __setstate__(self, state: dict[Any, Any]) -> None:
        state = dict(state)
        state["__dict__"] = canonical_figure_colors(state["__dict__"])
        fields = dict.fromkeys(state.get("__pydantic_fields_set__", set()))
        state["__pydantic_fields_set__"] = set(canonical_figure_colors(fields))
        super().__setstate__(state)


class FiguresConfig(StrictModel):
    """Figure output controls."""

    top_features: PositiveInt = Field(default=DEFAULT_TOP_FEATURES, le=100)
    formats: list[FigureFormat] = Field(
        default_factory=lambda: list(DEFAULT_FIGURE_FORMATS), min_length=1,
    )

    trait_state_labels: dict[int, str] | None = Field(
        default=None, description='Optional display names, e.g. {0: "C₃", 1: "C₄"}.'
    )
    group_display_name: str | None = Field(
        default=None,
        description="Null derives the display name from dataset.metadata.split_group_col.",
    )
    group_short_display_name: str | None = Field(
        default=None, description="Optional short display name for panel titles and tree columns."
    )
    tree_axis: TreeAxis = Field(
        default="default", description="age requires a dated tree in Ma."
    )
    colors: FigureColorsConfig = Field(default_factory=FigureColorsConfig)

    @field_validator("group_display_name", "group_short_display_name")
    @classmethod
    def validate_group_label(cls, label: str | None) -> str | None:
        if label is not None:
            label = label.strip()
            if not label:
                raise ValueError("figure group labels must be nonempty")
        return label

    @field_validator("trait_state_labels")
    @classmethod
    def validate_trait_state_labels(cls, labels: dict[int, str] | None) -> dict[int, str] | None:
        if labels is None:
            return None
        labels = {state: label.strip() for state, label in labels.items()}
        if set(labels) != {0, 1} or not all(labels.values()) or len(set(labels.values())) != 2:
            raise ValueError(
                "trait_state_labels must provide distinct, nonempty labels for states 0 and 1"
            )
        return labels

    @field_validator("formats")
    @classmethod
    def distinct_formats(cls, formats: list[FigureFormat]) -> list[FigureFormat]:
        if len(formats) != len(set(formats)):
            raise ValueError("report.figures.formats must not contain duplicate formats")
        return formats


class RuntimeConfig(StrictModel):
    """Runtime execution controls."""

    n_jobs: int = 1
    execution_stage: ExecutionStage = "cv_only"
    amino_acid_matrix: Literal["auto", "csc", "packed"] = Field(
        default="auto",
        description="auto uses packed matrices when supported; csc supports disk-backed matrices.",
    )

    @model_validator(mode="after")
    def validate_runtime(self) -> RuntimeConfig:
        if self.n_jobs < 1:
            raise ValueError("runtime.n_jobs must be >= 1")
        return self


class PhylogeneticImputationConfig(StrictModel):
    """Optional interpretation of unknown-species predictions using observed traits."""

    enabled: bool = True
    branch_length_mode: Literal["input", "unit"] = "input"
    model: Literal["ER", "ARD"] = "ER"
    root_prior: Literal["equal", "empirical"] = "equal"


class PredictReportConfig(StrictModel):
    """Reports available from saved-model prediction."""

    figures: FiguresConfig = Field(default_factory=FiguresConfig)
    phylogenetic_imputation: PhylogeneticImputationConfig = Field(
        default_factory=PhylogeneticImputationConfig
    )


GOAspect = Literal["BP", "MF", "CC"]
_DEFAULT_GO_ASPECTS: tuple[GOAspect, ...] = ("BP", "MF", "CC")


class GOEnrichmentConfig(CoefficientGroupConfig):
    """Optional over-representation analysis of signed expression coefficients."""

    enabled: bool = False
    ontology_release: Annotated[str, Field(pattern=r"^\d{4}-\d{2}-\d{2}$")] = Field(
        default="2026-12-14",
        description="GO releases at https://github.com/geneontology/go-ontology/releases/",
    )
    fdr: float = Field(
        default=0.05, gt=0, lt=1, description="BH-adjusted p-value cutoff."
    )
    aspects: list[GOAspect] = Field(
        default_factory=lambda: list(_DEFAULT_GO_ASPECTS), min_length=1,
        description="BP: biological process, MF: molecular function, CC: cellular component.",
    )

    @field_validator("aspects")
    @classmethod
    def distinct_aspects(cls, values: list[GOAspect]) -> list[GOAspect]:
        if len(values) != len(set(values)):
            raise ValueError("report.go_enrichment.aspects must not contain duplicates")
        return values

    @field_validator("ontology_release")
    @classmethod
    def validate_release_date(cls, value: str) -> str:
        date.fromisoformat(value)
        return value


class KEGGEnrichmentConfig(CoefficientGroupConfig):
    """Optional pathway and module enrichment from prepared OG-to-KO annotations."""

    enabled: bool = False
    annotation_dir: str | None = Field(
        default=None,
        description="phenoradar_prep KEGG output: og_kos.tsv, ko_modules.tsv, ko_pathways.tsv.",
    )
    fdr: float = Field(
        default=0.05, gt=0, lt=1, description="BH-adjusted p-value cutoff."
    )


class MapManEnrichmentConfig(CoefficientGroupConfig):
    """Optional enrichment from OG-to-MapMan functional annotations."""

    enabled: bool = False
    annotation_dir: str | None = Field(
        default=None,
        description="phenoradar_prep Mercator annotation directory containing og_mapman.tsv.",
    )
    bin_depth: PositiveInt = Field(default=2, description="MapMan hierarchy depth to test.")
    fdr: float = Field(
        default=0.05, gt=0, lt=1, description="BH-adjusted p-value cutoff."
    )


class ReportConfig(PredictReportConfig):
    """Evaluation and interpretation outputs from model runs."""

    group_bootstrap: GroupBootstrapConfig = Field(default_factory=GroupBootstrapConfig)
    structure: StructureReportConfig = Field(default_factory=StructureReportConfig)
    cell_type_expression: CellTypeExpressionConfig = Field(default_factory=CellTypeExpressionConfig)
    go_enrichment: GOEnrichmentConfig = Field(default_factory=GOEnrichmentConfig)
    kegg_enrichment: KEGGEnrichmentConfig = Field(default_factory=KEGGEnrichmentConfig)
    mapman_enrichment: MapManEnrichmentConfig = Field(default_factory=MapManEnrichmentConfig)


class AminoAcidSiteFilter(StrictModel):
    min_sample_fraction: float = Field(default=0.8, gt=0, le=1, allow_inf_nan=False)
    min_residue_states: int = Field(default=2, ge=2, le=20)


class AminoAcidRankedFilter(StrictModel):
    method: Literal["none", "within_contrast_group", "unpaired"] = "none"
    max_sites: PositiveInt = 2000
    min_contrast_groups: PositiveInt = 2

    @model_validator(mode="before")
    @classmethod
    def accept_legacy_names(cls, value: Any) -> Any:
        return canonical_config_fields(value)


class AminoAcidConfig(StrictModel):
    aggregation: Literal["best_covered", "aa_frequency", "tpm_weighted_frequency"] = (
        "tpm_weighted_frequency"
    )
    site_filter: AminoAcidSiteFilter = Field(default_factory=AminoAcidSiteFilter)
    ranked_site_filter: AminoAcidRankedFilter = Field(default_factory=AminoAcidRankedFilter)


class PreprocessConfig(StrictModel):
    """Preprocessing settings for expression and amino-acid features."""

    expression: ExpressionPreprocessConfig = Field(default_factory=ExpressionPreprocessConfig)
    amino_acid: AminoAcidConfig = Field(default_factory=AminoAcidConfig)


class AppConfig(StrictModel):
    """Top-level application configuration."""

    # Internal only: display-ID changes must not change random sampling or fitting.
    _fold_seed_ids: dict[str, str] = PrivateAttr(default_factory=dict)
    _worker_limit: int | None = PrivateAttr(default=None)

    feature_mode: Literal["expression", "amino_acid", "combined"] = "expression"
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)
    dataset: DatasetConfig = Field(default_factory=DatasetConfig)
    split: SplitConfig = Field(default_factory=SplitConfig)
    sampling: SamplingConfig = Field(default_factory=SamplingConfig)
    preprocess: PreprocessConfig = Field(default_factory=PreprocessConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    abstention: AbstentionConfig = Field(default_factory=AbstentionConfig)
    model_selection: ModelSelectionConfig = Field(default_factory=ModelSelectionConfig)
    report: ReportConfig = Field(default_factory=ReportConfig)

    @model_validator(mode="after")
    def resolve_phylogenetic_block_column(self) -> AppConfig:
        if (
            self.dataset.metadata.split_group_col == _PHYLOGENETIC_BLOCK_COL
            and "contrast_group_col" not in self.dataset.metadata.model_fields_set
        ):
            self.dataset.metadata.contrast_group_col = _PHYLOGENETIC_BLOCK_COL
        return self

    @model_validator(mode="after")
    def validate_contrast_pair_dependencies(self) -> AppConfig:
        if self.model.coefficient_constraint != "none" and (
            self.feature_mode != "expression" or self.model.name != "logistic_elasticnet"
        ):
            raise ValueError(
                "model.coefficient_constraint requires "
                "feature_mode=expression and model.name=logistic_elasticnet"
            )
        cell_type_expression = self.report.cell_type_expression
        if self.feature_mode == "amino_acid" and (
            "coefficient_groups" not in cell_type_expression.model_fields_set
        ):
            cell_type_expression = cell_type_expression.model_copy(
                update={"coefficient_groups": ["all"]},
            )
            self.report.cell_type_expression = cell_type_expression
        if cell_type_expression.enabled and cell_type_expression.atlas is None:
            raise ValueError(
                "report.cell_type_expression.enabled requires report.cell_type_expression.atlas"
            )
        if self.report.go_enrichment.enabled:
            if self.feature_mode != "expression" or self.model.name == "random_forest":
                raise ValueError("report.go_enrichment requires a signed linear expression model")
            if self.dataset.orthodb_release is None:
                raise ValueError("report.go_enrichment requires dataset.orthodb_release")
        if self.report.kegg_enrichment.enabled:
            if self.feature_mode != "expression" or self.model.name == "random_forest":
                raise ValueError("report.kegg_enrichment requires a signed linear expression model")
            if not self.report.kegg_enrichment.annotation_dir:
                raise ValueError("report.kegg_enrichment requires an annotation_dir")
        if self.report.mapman_enrichment.enabled:
            if self.feature_mode != "expression" or self.model.name == "random_forest":
                raise ValueError(
                    "report.mapman_enrichment requires a signed linear expression model"
                )
            if not self.report.mapman_enrichment.annotation_dir:
                raise ValueError("report.mapman_enrichment requires an annotation_dir")
        if self.report.structure.enabled and self.feature_mode == "expression":
            raise ValueError("report.structure requires amino_acid or combined mode")
        if self.runtime.amino_acid_matrix == "packed" and (
            self.feature_mode not in {"amino_acid", "combined"}
            or self.preprocess.amino_acid.ranked_site_filter.method != "none"
        ):
            raise ValueError(
                "runtime.amino_acid_matrix=packed requires amino_acid or combined mode "
                "with ranked_site_filter.method=none"
            )
        if self.feature_mode in {"amino_acid", "combined"}:
            imputation = self.report.phylogenetic_imputation
            if "enabled" not in imputation.model_fields_set:
                self.report.phylogenetic_imputation = imputation.model_copy(
                    update={"enabled": False}
                )
            if not self.dataset.amino_acid.alignment_dir:
                raise ValueError("amino_acid mode requires dataset.amino_acid.alignment_dir")
            if (
                self.preprocess.amino_acid.aggregation == "tpm_weighted_frequency"
                and not self.dataset.amino_acid.sequence_tpm_path
            ):
                raise ValueError(
                    "tpm_weighted_frequency requires dataset.amino_acid.sequence_tpm_path"
                )
            if self.model.name != "logistic_elasticnet":
                raise ValueError("amino_acid mode requires model.name=logistic_elasticnet")
            if (
                self.preprocess.amino_acid.ranked_site_filter.method == "within_contrast_group"
                and self.dataset.metadata.contrast_group_col is None
            ):
                raise ValueError(
                    "amino_acid within_contrast_group ranking requires "
                    "dataset.metadata.contrast_group_col"
                )
        missing = self.preprocess.expression.missing_expression
        if self.feature_mode == "amino_acid":
            pass  # Expression preprocessing settings are inactive in sequence mode.
        elif missing.method == "neutral":
            if (
                self.model.name != "logistic_elasticnet"
                or self.preprocess.expression.expression_transform.method != "log1p"
                or self.preprocess.expression.feature_scaling.method != "standard"
                or self.preprocess.expression.absent_feature_fill != "nan"
            ):
                raise ValueError(
                    "preprocess.expression.missing_expression.method=neutral requires "
                    "logistic_elasticnet, log1p, standard scaling, and absent_feature_fill=nan"
                )
        elif missing.zero_as_missing or self.abstention.enabled:
            raise ValueError(
                "zero_as_missing and abstention require "
                "preprocess.expression.missing_expression.method=neutral"
            )
        if (
            self.preprocess.expression.absent_feature_fill == "nan"
            and self.feature_mode != "amino_acid"
            and self.model.name != "random_forest"
            and missing.method != "neutral"
        ):
            raise ValueError(
                "preprocess.expression.absent_feature_fill=nan is only supported when "
                "model.name=random_forest"
            )
        if (
            self.preprocess.expression.ranked_feature_filter.method == "within_contrast_group"
            and self.feature_mode != "amino_acid"
            and self.dataset.metadata.contrast_group_col is None
        ):
            raise ValueError(
                "preprocess.expression.ranked_feature_filter.method=within_contrast_group requires "
                "dataset.metadata.contrast_group_col"
            )
        selection_active = (
            self.model_selection.selected_candidate_count is not None
            or self.model_selection.selected_candidate_percent is not None
        )
        training_group_count = self.sampling.training_group_count
        if selection_active and training_group_count is not None:
            inner_strategy = self.model_selection.inner_cv_strategy
            required_groups = (
                2
                if inner_strategy == "logo"
                else self.model_selection.inner_cv_n_splits
            )
            if required_groups is not None and training_group_count < required_groups:
                raise ValueError(
                    "sampling.training_group_count must be at least the number of "
                    "groups required by model-selection inner CV; "
                    f"required={required_groups}"
                )
        if self.model.name == "logistic_elasticnet":
            supported = {"lambda", "alpha", "maxit", "thresh", "amino_acid_penalty_ratio"}
            if self.feature_mode == "combined":
                if self.preprocess.expression.missing_expression.method != "neutral":
                    raise ValueError("combined mode requires missing_expression.method=neutral")
                alpha = self.model_selection.search_space.get("alpha", [1.0])
                if not isinstance(alpha, list) or any(a != 1.0 for a in alpha):
                    raise ValueError("combined mode requires fixed LASSO alpha: [1]")
                ratio = self.model_selection.search_space.get("amino_acid_penalty_ratio", [1.0])
                if self.model_selection.search_strategy == "grid" and isinstance(
                    ratio, (ContinuousRangeSpec, ContinuousLogRangeSpec)
                ):
                    raise ValueError(
                        "model_selection.search_strategy=grid does not support continuous "
                        "amino_acid_penalty_ratio ranges"
                    )
                if isinstance(ratio, list):
                    bounds = ratio
                elif isinstance(ratio, (LogRangeSpec, ContinuousLogRangeSpec)):
                    try:
                        bounds = [ratio.base ** ratio.start_exp, ratio.base ** ratio.end_exp]
                    except OverflowError as exc:
                        raise ValueError("amino_acid_penalty_ratio must be finite") from exc
                else:
                    bounds = [ratio.start, ratio.end]
                if any(isinstance(v, bool) or not isinstance(v, (int, float))
                       or not isfinite(v) or v <= 0 for v in bounds):
                    raise ValueError("amino_acid_penalty_ratio must be finite and > 0")
                if self.report.phylogenetic_imputation.enabled:
                    raise ValueError("combined mode does not support phylogenetic imputation")
            unsupported = sorted(set(self.model_selection.search_space) - supported)
            if unsupported:
                raise ValueError(
                    "Unsupported model_selection.search_space parameter(s) for "
                    f"logistic_elasticnet: {', '.join(unsupported)}. "
                    "Use glmnet parameters lambda, alpha, maxit, thresh; "
                    "lambda controls regularization directly (larger means stronger)."
                )
        return self
