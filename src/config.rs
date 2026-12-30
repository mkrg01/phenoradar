use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, Debug, Default, Deserialize, serde::Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum OutputCompression {
    None,
    #[default]
    Zstd,
}

#[derive(Clone, Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub dataset: Dataset,
    #[serde(default = "logo")]
    pub split: Split,
    pub conditions: Vec<Condition>,
    #[serde(default)]
    pub preprocess: Preprocess,
    #[serde(default)]
    pub study: Study,
    pub cv_importance: Option<bool>,
    pub cv_contribution: Option<bool>,
    pub contribution_top_k: Option<usize>,
    #[serde(default)]
    pub model_selection: Selection,
    #[serde(default)]
    pub sparse_solver: SparseOptions,
    #[serde(default)]
    pub ridge_solver: RidgeOptions,
    #[serde(default)]
    pub cache: Cache,
    #[serde(default)]
    pub final_fit: FinalFit,
    #[serde(default = "log_cache_mib")]
    pub log_cache_mib: usize,
    #[serde(default = "default_threads")]
    pub threads: usize,
    #[serde(default)]
    pub output_compression: OutputCompression,
}

#[derive(Clone, Deserialize, serde::Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct Cache {
    pub enabled: bool,
    pub directory: PathBuf,
}

impl Default for Cache {
    fn default() -> Self {
        Self {
            enabled: true,
            directory: ".phenoradar-cache".into(),
        }
    }
}

#[derive(Clone, Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct Dataset {
    pub metadata: Metadata,
    pub orthogroup_tpm: Tpm,
}

#[derive(Clone, Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct Metadata {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub summary_group_col: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub exclude_col: Option<String>,
    pub path: PathBuf,
    pub sample_id_col: String,
    pub trait_state_col: String,
    pub split_group_col: String,
}

#[derive(Clone, Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct Tpm {
    pub path: PathBuf,
    pub sample_id_col: String,
    pub orthogroup_col: String,
    pub value_col: String,
}

#[derive(Clone, Deserialize, serde::Serialize)]
#[serde(tag = "strategy", rename_all = "snake_case", deny_unknown_fields)]
pub enum Split {
    Logo {},
    GroupKfold {
        n_splits: usize,
    },
    StratifiedGroupKfold {
        n_splits: usize,
        #[serde(default = "seed")]
        seed: u32,
    },
    FixedHoldout {
        training_group_ids: Vec<String>,
        validation_group_ids: Vec<String>,
    },
    Plan {
        path: PathBuf,
    },
}

#[derive(
    Deserialize, serde::Serialize, Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord,
)]
#[serde(rename_all = "snake_case")]
pub enum ExpressionWeighting {
    #[default]
    Cross,
    None,
}
impl ExpressionWeighting {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Cross => "cross",
            Self::None => "none",
        }
    }
}
#[derive(Deserialize, serde::Serialize, Clone, Copy, Debug, Default, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum LambdaScale {
    #[default]
    Absolute,
    Ratio,
}
impl LambdaScale {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Absolute => "absolute",
            Self::Ratio => "ratio",
        }
    }
}

pub(crate) trait DefaultPenalty {
    fn default_regularization() -> Regularization;
}

impl DefaultPenalty for ExpressionWeighting {
    fn default_regularization() -> Regularization {
        Regularization::Ridge
    }
}

#[derive(Clone, Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct Condition<W = ExpressionWeighting> {
    pub name: String,
    #[serde(default)]
    pub feature_weighting: W,
    #[serde(default)]
    pub lambda_scale: LambdaScale,
    pub training_subset_col: Option<String>,
    pub lambda: Lambda,
    #[serde(
        default = "W::default_regularization",
        bound(deserialize = "W: DefaultPenalty")
    )]
    pub regularization: Regularization,
    pub alpha: Option<Alpha>,
    #[serde(default)]
    pub coefficient_constraint: Constraint,
}

#[derive(Deserialize, serde::Serialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Regularization {
    Ridge,
    Lasso,
    ElasticNet,
}

#[derive(Deserialize, serde::Serialize, Clone, Copy, Default, Debug, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Constraint {
    #[default]
    None,
    Nonnegative,
    Nonpositive,
}

impl Constraint {
    pub fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Nonnegative => "nonnegative",
            Self::Nonpositive => "nonpositive",
        }
    }
}

#[derive(Deserialize, serde::Serialize, Clone, Copy, Debug, Default, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum RidgeMethod {
    #[default]
    Auto,
    Cholesky,
    ProjectedCg,
}

#[derive(Deserialize, serde::Serialize, Clone, Copy, Debug, Default)]
#[serde(default, deny_unknown_fields)]
pub struct RidgeOptions {
    pub method: RidgeMethod,
}

#[derive(Clone, Copy, Default)]
pub(crate) struct SolverOptions {
    pub ridge: RidgeMethod,
    pub sparse: SparseOptions,
}

impl Config {
    pub(crate) fn solvers(&self) -> SolverOptions {
        SolverOptions {
            ridge: self.ridge_solver.method,
            sparse: self.sparse_solver,
        }
    }
}

#[derive(Deserialize, serde::Serialize, Clone, Copy, Debug, Default, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ElasticNetMethod {
    ProxNewton,
    #[default]
    DualNewton,
}

#[derive(Deserialize, serde::Serialize, Clone, Copy, Debug)]
#[serde(default, deny_unknown_fields)]
pub struct SparseOptions {
    pub elastic_net: ElasticNetMethod,
    pub thresh: f64,
    pub relative_thresh: f64,
    pub maxit: usize,
}
impl Default for SparseOptions {
    fn default() -> Self {
        Self {
            elastic_net: ElasticNetMethod::default(),
            thresh: crate::duality::ABSOLUTE_GAP,
            relative_thresh: crate::duality::RELATIVE_GAP,
            maxit: 2_000_000,
        }
    }
}

impl SparseOptions {
    pub(crate) fn validate(self) -> Result<()> {
        ensure!(
            self.thresh.is_finite() && self.thresh > 0.,
            "sparse_solver.thresh must be finite and positive"
        );
        ensure!(
            self.relative_thresh.is_finite() && self.relative_thresh > 0.,
            "sparse_solver.relative_thresh must be finite and positive"
        );
        ensure!(self.maxit > 0, "sparse_solver.maxit must be positive");
        Ok(())
    }

    // The primal objective and the gap are both per unit of training weight.
    pub(crate) fn gap_limit(self, primal: f64) -> f64 {
        self.thresh.min(self.relative_thresh * primal)
    }
}

#[derive(Clone, Deserialize, serde::Serialize)]
#[serde(untagged)]
pub enum Alpha {
    Fixed(f64),
    Grid(Vec<f64>),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Penalty {
    // Keep ratios relative until the training design is known.
    pub lambda: f64,
    pub scale: LambdaScale,
    pub alpha: f64,
    pub constraint: Constraint,
}

impl Regularization {
    pub(crate) fn for_alpha(alpha: f64) -> Self {
        if alpha == 0. {
            Self::Ridge
        } else if alpha == 1. {
            Self::Lasso
        } else {
            Self::ElasticNet
        }
    }
}
impl Penalty {
    pub(crate) fn validate_kind(self) -> Result<()> {
        ensure!(
            self.alpha > 0. || self.constraint == Constraint::None,
            "coefficient constraints require alpha > 0. Remove alpha=0 or use coefficient_constraint: none"
        );
        if self.scale == LambdaScale::Ratio {
            ensure!(
                self.alpha > 0.,
                "lambda_scale: ratio requires alpha > 0. Use lambda_scale: absolute for grids containing Ridge (alpha=0)"
            );
            ensure!(self.lambda <= 1., "lambda ratio must be in (0, 1]");
        }
        Ok(())
    }
    pub(crate) fn actual(self, maximum: Option<f64>) -> Result<f64> {
        debug_assert_eq!(maximum.is_some(), self.scale == LambdaScale::Ratio);
        ensure!(
            maximum.is_none_or(|m| m.is_finite() && m > 0.),
            "lambda_max is zero or nonfinite for this training design, use an absolute lambda"
        );
        let lambda = self.lambda * maximum.unwrap_or(1.);
        ensure!(lambda.is_finite() && lambda > 0., "invalid scaled lambda");
        Ok(lambda)
    }

    pub fn name(self) -> &'static str {
        match Regularization::for_alpha(self.alpha) {
            Regularization::Ridge => "ridge",
            Regularization::Lasso => "lasso",
            Regularization::ElasticNet => "elastic_net",
        }
    }
}

pub(crate) fn validate_conditions<W>(
    conditions: &[Condition<W>],
    options: SparseOptions,
) -> Result<()> {
    ensure!(!conditions.is_empty(), "missing conditions");
    let valid = |v: f64| v.is_finite() && v > 0.;
    let alpha_ok = |v: f64| (0.0..=1.).contains(&v);
    options.validate()?;
    let mut names = std::collections::HashSet::new();
    for arm in conditions {
        if arm.regularization == Regularization::ElasticNet {
            let mut unique = std::collections::HashSet::new();
            ensure!(
                arm.alpha.is_some()
                    && !arm.alphas().is_empty()
                    && arm
                        .alphas()
                        .iter()
                        .all(|&a| alpha_ok(a) && unique.insert(a.abs().to_bits())),
                "elastic_net needs distinct alpha values in [0, 1]"
            );
        } else {
            ensure!(
                arm.alpha.is_none(),
                "alpha is only available for elastic_net"
            );
        }
        for &alpha in arm.alphas() {
            for &value in arm.lambdas() {
                arm.penalty(alpha, value).validate_kind()?;
            }
        }
        match &arm.lambda {
            Lambda::Fixed(v) => ensure!(valid(*v), "lambda must be finite and positive"),
            Lambda::Grid(grid) | Lambda::Log { values: grid, .. } => {
                let mut seen = std::collections::HashSet::new();
                ensure!(
                    grid.len() >= 2 && grid.iter().all(|&v| valid(v) && seen.insert(v.to_bits())),
                    "lambda grid needs at least two distinct finite positive values"
                );
            }
        }
        ensure!(
            !arm.name.trim().is_empty() && names.insert(&arm.name),
            "invalid or duplicate condition name"
        );
    }
    Ok(())
}

impl<W> Condition<W> {
    pub fn alphas(&self) -> &[f64] {
        match &self.alpha {
            Some(Alpha::Fixed(v)) => std::slice::from_ref(v),
            Some(Alpha::Grid(v)) => v,
            None if self.regularization == Regularization::Lasso => &[1.],
            None => &[0.],
        }
    }

    pub(crate) fn kind(&self, ai: usize) -> Regularization {
        Regularization::for_alpha(self.alphas()[ai])
    }

    pub(crate) fn has_ridge(&self) -> bool {
        self.alphas().contains(&0.)
    }

    pub(crate) fn has_sparse(&self) -> bool {
        self.alphas().iter().any(|&a| a > 0.)
    }

    pub fn lambdas(&self) -> &[f64] {
        match &self.lambda {
            Lambda::Fixed(v) => std::slice::from_ref(v),
            Lambda::Grid(v) | Lambda::Log { values: v, .. } => v,
        }
    }

    pub(crate) fn lambda_order(&self) -> Vec<usize> {
        let lambdas = self.lambdas();
        let mut order: Vec<_> = (0..lambdas.len()).collect();
        order.sort_by(|&i, &j| lambdas[j].total_cmp(&lambdas[i]));
        order
    }

    pub fn tunes(&self) -> bool {
        self.lambdas().len() > 1 || self.alphas().len() > 1
    }

    pub fn penalty(&self, alpha: f64, lambda: f64) -> Penalty {
        Penalty {
            lambda,
            scale: self.lambda_scale,
            alpha,
            constraint: self.coefficient_constraint,
        }
    }
}

#[derive(Clone, Deserialize, serde::Serialize, PartialEq)]
#[serde(untagged, try_from = "LambdaInput")]
pub enum Lambda {
    Fixed(f64),
    Grid(Vec<f64>),
    Log {
        min: f64,
        max: f64,
        intervals_per_decade: u16,
        // Materialize once, but retain the range and density for config replay.
        #[serde(skip)]
        values: Vec<f64>,
    },
}

#[derive(Deserialize)]
#[serde(untagged, deny_unknown_fields)]
enum LambdaInput {
    Fixed(f64),
    Grid(Vec<f64>),
    Log {
        min: f64,
        max: f64,
        intervals_per_decade: u16,
    },
}

impl TryFrom<LambdaInput> for Lambda {
    type Error = anyhow::Error;
    fn try_from(input: LambdaInput) -> Result<Self> {
        let (min, max, intervals_per_decade) = match input {
            LambdaInput::Fixed(x) => return Ok(Self::Fixed(x)),
            LambdaInput::Grid(xs) => return Ok(Self::Grid(xs)),
            LambdaInput::Log {
                min,
                max,
                intervals_per_decade,
            } => (min, max, intervals_per_decade),
        };
        ensure!(
            min > 0. && min < max && max.is_finite(),
            "lambda needs finite bounds 0 < min < max"
        );
        ensure!(
            intervals_per_decade > 0,
            "lambda.intervals_per_decade must be positive"
        );
        let span = (max.log10() - min.log10()) * f64::from(intervals_per_decade);
        let n = span.round();
        ensure!(
            n >= 1. && (n - span).abs() <= 1e-10 * span.max(1.),
            "lambda range must contain a whole number of log intervals. Try min: 0.01 and max: 1"
        );
        let mut values = Vec::with_capacity(n as usize + 1);
        values.push(max);
        for i in 1..n as i32 {
            values.push(Self::point(max, -i, intervals_per_decade));
        }
        values.push(min);
        Ok(Self::Log {
            min,
            max,
            intervals_per_decade,
            values,
        })
    }
}

impl Lambda {
    pub(crate) fn intervals_per_decade(&self) -> u16 {
        match self {
            Self::Log {
                intervals_per_decade,
                ..
            } => *intervals_per_decade,
            Self::Fixed(_) | Self::Grid(_) => 3,
        }
    }

    // Address each value by its integer offset, including extensions and retries.
    pub(crate) fn point(anchor: f64, offset: i32, intervals: u16) -> f64 {
        10f64.powf(anchor.log10() + f64::from(offset) / f64::from(intervals))
    }
}

fn logo() -> Split {
    Split::Logo {}
}

fn log_cache_mib() -> usize {
    256
}

fn seed() -> u32 {
    42
}

#[derive(Clone, Deserialize, serde::Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct Study {
    pub training_group_counts: Vec<usize>,
    pub repeats: usize,
    pub seed: u32,
}

impl Study {
    pub(crate) fn validate(&self) -> Result<()> {
        ensure!(
            self.repeats > 0 && (self.repeats == 1 || !self.training_group_counts.is_empty()),
            "study needs positive repeats and explicit training_group_counts for repeats"
        );
        let mut seen = std::collections::HashSet::new();
        ensure!(
            self.training_group_counts
                .iter()
                .all(|&k| k > 0 && seen.insert(k)),
            "training_group_counts must be distinct positive integers"
        );
        Ok(())
    }
}

impl Default for Study {
    fn default() -> Self {
        Self {
            training_group_counts: vec![],
            repeats: 1,
            seed: seed(),
        }
    }
}

#[derive(Deserialize, serde::Serialize, Default, Clone, Copy, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum Strategy {
    #[default]
    Logo,
    GroupKfold,
    StratifiedGroupKfold,
}

#[derive(Deserialize, serde::Serialize, Default, Clone, Copy, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum Rule {
    #[default]
    Best,
    OneSe,
}

#[derive(Deserialize, serde::Serialize, Default, Clone, Copy)]
#[serde(rename_all = "snake_case")]
pub enum Metric {
    #[default]
    LogLoss,
    BalancedAccuracy,
    Mcc,
}

#[derive(Deserialize, serde::Serialize, Default, Debug, PartialEq, Eq, Clone, Copy)]
#[serde(rename_all = "snake_case")]
pub enum LambdaSearch {
    Auto,
    #[default]
    Fixed,
}

#[derive(Clone, Deserialize, serde::Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct Selection {
    pub inner_cv_strategy: Strategy,
    pub inner_cv_n_splits: usize,
    pub seed: u32,
    pub selection_rule: Rule,
    pub selection_metric: Metric,
    pub lambda_search: LambdaSearch,
    pub max_lambda_extensions: usize,
    pub cache_mib: Option<usize>,
    pub insufficient_groups_lambda: Option<f64>,
    pub insufficient_groups_alpha: Option<f64>,
}

impl Default for Selection {
    fn default() -> Self {
        Self {
            inner_cv_strategy: Strategy::Logo,
            inner_cv_n_splits: 5,
            seed: seed(),
            selection_rule: Rule::Best,
            selection_metric: Metric::LogLoss,
            lambda_search: LambdaSearch::default(),
            max_lambda_extensions: 3,
            cache_mib: None,
            insufficient_groups_lambda: None,
            insufficient_groups_alpha: None,
        }
    }
}

#[derive(Clone, Deserialize, serde::Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct Preprocess {
    pub min_nonzero_fraction: f64,
    pub pseudocount: Pseudocount,
    pub clip_to_training_range: bool,
}

#[derive(Clone, Deserialize, serde::Serialize)]
#[serde(untagged)]
pub enum Pseudocount {
    Fixed(f64),
    Auto(Auto),
}

#[derive(Clone, Deserialize, serde::Serialize)]
pub enum Auto {
    #[serde(rename = "auto")]
    Auto,
}

impl Default for Preprocess {
    fn default() -> Self {
        Self {
            min_nonzero_fraction: 0.8,
            pseudocount: Pseudocount::Auto(Auto::Auto),
            clip_to_training_range: false,
        }
    }
}

pub(crate) fn default_threads() -> usize {
    2
}

impl Cache {
    fn resolve(&mut self, base: &Path) -> Result<()> {
        ensure!(
            !self.directory.as_os_str().is_empty(),
            "cache directory is empty"
        );
        self.directory = base.join(&self.directory);
        Ok(())
    }
}

impl Config {
    pub fn load(file: &Path) -> Result<Self> {
        let c: Self = crate::prep::load(file, crate::workflow::Mode::Expression, false)
            .with_context(|| format!("invalid config {}", file.display()))?;
        c.resolve(file.parent().unwrap_or(Path::new(".")))
    }

    pub(crate) fn resolve(self, base: &Path) -> Result<Self> {
        let mut c = self;
        c.cache.resolve(base)?;
        if let Some(opts) = &mut c.final_fit.enrichment {
            opts.resolve(base)?;
        }
        let data = &mut c.dataset;
        data.metadata.path = base.join(&data.metadata.path);
        data.orthogroup_tpm.path = base.join(&data.orthogroup_tpm.path);
        if let Split::Plan { path } = &mut c.split {
            *path = base.join(&*path);
        }
        ensure!(c.threads > 0, "threads must be positive");
        c.study.validate()?;
        c.model_selection.validate()?;
        validate_conditions(&c.conditions, c.sparse_solver)?;
        ensure!(
            (0.0..=1.0).contains(&c.preprocess.min_nonzero_fraction),
            "invalid prevalence threshold"
        );
        if let Pseudocount::Fixed(q) = c.preprocess.pseudocount {
            ensure!(q.is_finite() && q > 0., "invalid pseudocount");
        }
        Ok(c)
    }
}

#[derive(Clone, Deserialize, serde::Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct FinalFit {
    pub predict: bool,
    pub block_robustness: bool,
    pub(crate) enrichment: Option<crate::enrichment::Options>,
}

impl Default for FinalFit {
    fn default() -> Self {
        Self {
            predict: true,
            block_robustness: true,
            enrichment: None,
        }
    }
}

/// Applying a saved model requires no training configuration or labels.
#[derive(Clone, Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct PredictConfig {
    pub contribution_top_k: Option<usize>,
    pub orthogroup_tpm: Tpm,
    pub metadata: Option<TargetMetadata>,
    #[serde(default)]
    pub cache: Cache,
    #[serde(default = "default_threads")]
    pub threads: usize,
    #[serde(default)]
    pub output_compression: OutputCompression,
}

#[derive(Clone, Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct TargetMetadata {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub summary_group_col: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub exclude_col: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub trait_state_col: Option<String>,
    pub path: PathBuf,
    pub sample_id_col: String,
}

impl PredictConfig {
    pub fn load(file: &Path) -> Result<Self> {
        let c: Self = crate::prep::load(file, crate::workflow::Mode::Expression, true)
            .with_context(|| format!("invalid prediction config {}", file.display()))?;
        c.resolve(file.parent().unwrap_or(Path::new(".")))
    }

    pub(crate) fn resolve(self, base: &Path) -> Result<Self> {
        let mut c = self;
        ensure!(c.threads > 0, "threads must be positive");
        c.cache.resolve(base)?;
        c.orthogroup_tpm.path = base.join(&c.orthogroup_tpm.path);
        if let Some(meta) = &mut c.metadata {
            meta.path = base.join(&meta.path);
        }
        Ok(c)
    }
}

impl Selection {
    pub(crate) fn validate(&self) -> Result<()> {
        let valid = |v: f64| v.is_finite() && v > 0.;
        ensure!(
            self.cache_mib
                .is_none_or(|mib| mib.checked_mul(1 << 20).is_some()),
            "model_selection.cache_mib is too large"
        );
        ensure!(
            self.max_lambda_extensions > 0,
            "max_lambda_extensions must be positive"
        );
        ensure!(
            self.inner_cv_n_splits >= 2,
            "inner_cv_n_splits must be at least two"
        );
        ensure!(
            self.insufficient_groups_lambda.is_none_or(valid),
            "invalid insufficient_groups_lambda"
        );
        let alpha_ok = |v: f64| (0.0..=1.).contains(&v);
        ensure!(
            self.insufficient_groups_alpha.is_none_or(alpha_ok),
            "insufficient_groups_alpha must be in [0, 1]"
        );
        Ok(())
    }
}
