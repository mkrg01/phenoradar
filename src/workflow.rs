//! The analysis stage selects the sample population. The native fitting
//! paths own all preprocessing, selection, refitting and prediction.
mod combine;
mod enrich;
pub(crate) mod figures;
pub(crate) mod phylogeny;
pub(crate) mod profiles;
pub(crate) mod progress;
mod record;
mod structure;
mod summary;
pub(crate) mod validate;
use crate::enrichment::replay;
use crate::{
    amino::workflow::Analysis,
    config::{Config, PredictConfig, Split},
    final_fit,
    pipeline::Inputs,
};
use anyhow::{Context, Result, ensure};
pub use combine::Combine;
pub use enrich::Enrich;
pub use figures::plot;
pub use phylogeny::Asr;
pub use record::{inspect, inspect_summary};
use serde::{Deserialize, Serialize};
use std::{
    fs,
    path::{Path, PathBuf},
};
pub use structure::AnnotateSites;

#[derive(Clone, Copy, Serialize, Deserialize, PartialEq, Eq, clap::ValueEnum)]
#[serde(rename_all = "snake_case")]
#[value(rename_all = "snake_case")]
pub enum Mode {
    Expression,
    AminoAcid,
}

#[derive(Clone, Copy, Serialize, Deserialize, PartialEq, Eq, clap::ValueEnum)]
#[serde(rename_all = "snake_case")]
#[value(rename_all = "snake_case")]
pub enum Stage {
    CvOnly,
    FullRun,
    FinalFit,
    Predict,
}

impl Stage {
    pub(crate) fn refit(self) -> bool {
        matches!(self, Self::FullRun | Self::FinalFit)
    }
    fn steps(self) -> &'static [Self] {
        match self {
            Self::FullRun => &[Self::CvOnly, Self::FinalFit],
            Self::CvOnly => &[Self::CvOnly],
            Self::FinalFit => &[Self::FinalFit],
            Self::Predict => &[Self::Predict],
        }
    }
    fn directory(self) -> &'static str {
        match self {
            Self::CvOnly => "cv",
            Self::FinalFit => "model",
            Self::Predict => "prediction",
            Self::FullRun => unreachable!(),
        }
    }
}

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Runtime {
    pub(crate) threads: Option<usize>,
    execution_stage: Option<Stage>,
    #[serde(default)]
    hash_inputs: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Request<T> {
    #[serde(rename = "feature_mode")]
    _mode: Option<Mode>,
    #[serde(default)]
    pub(crate) runtime: Runtime,
    #[serde(default)]
    figures: figures::Settings,
    orthogroup_names: Option<PathBuf>,
    enrichment: Option<replay::Settings>,
    phylogeny: Option<phylogeny::Settings>,
    structure: Option<structure::Settings>,
    #[serde(flatten)]
    pub(crate) settings: T,
}

pub(crate) struct ReportsConfig {
    presentation: figures::Presentation,
    pub(crate) enrichment: Option<replay::Settings>,
    phylogeny: Option<phylogeny::Settings>,
    structure: Option<structure::Settings>,
}

impl<T> Request<T> {
    pub(crate) fn unpack(self, base: &Path) -> Result<(T, Option<usize>, ReportsConfig)> {
        self.figures.validate()?;
        let mut enrichment = self.enrichment;
        if let Some(e) = &mut enrichment {
            e.options.resolve(base)?;
        }
        let path = self.orthogroup_names.map(|p| base.join(p));
        Ok((
            self.settings,
            self.runtime.threads,
            ReportsConfig {
                enrichment,
                structure: self.structure.map(|s| s.resolve(base)).transpose()?,
                phylogeny: self.phylogeny.map(|s| s.resolve(base)),
                presentation: figures::Presentation {
                    figures: self.figures,
                    orthogroup_names: path,
                },
            },
        ))
    }
}

// Read the dispatch fields before choosing an executable or decoding the
// mode-specific settings. The second, typed pass rejects unknown keys.
#[derive(Deserialize)]
struct Header {
    prep_run: Option<PathBuf>,
    feature_mode: Option<Mode>,
    runtime: Option<Runtime>,
    threads: Option<usize>,
    dataset: Option<DatasetHint>,
}
#[derive(Deserialize)]
struct DatasetHint {
    amino_acid: Option<serde::de::IgnoredAny>,
}

pub struct Source {
    prep_run: Option<PathBuf>,
    text: String,
    base: PathBuf,
    pub mode: Mode,
    runtime: Runtime,
}

impl Source {
    pub fn open(path: &Path) -> Result<Self> {
        let (text, h) = Self::read_header(path)?;
        Self::from_header(path, text, h)
    }

    fn read_header(path: &Path) -> Result<(String, Header)> {
        let text = fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
        let h = serde_saphyr::from_str(&text)
            .with_context(|| format!("read configuration {}", path.display()))?;
        Ok((text, h))
    }

    // Dedicated prepare-aa files have no workflow header and may request
    // additional per-fold diagnostics with their own, smaller condition schema.
    pub(crate) fn preparation(path: &Path) -> Result<Option<Analysis>> {
        let (text, h) = Self::read_header(path)?;
        if h.feature_mode.is_none() && h.runtime.is_none() {
            return Ok(None);
        }
        let source = Self::from_header(path, text, h)?;
        ensure!(
            source.mode == Mode::AminoAcid,
            "prepare-aa requires feature_mode: amino_acid"
        );
        let plan = source.resolve(None)?;
        match plan.analysis {
            AnalysisKind::Amino(a) => Ok(Some(a)),
            _ => unreachable!(),
        }
    }

    fn from_header(path: &Path, text: String, h: Header) -> Result<Self> {
        let runtime = h.runtime.unwrap_or_default();
        ensure!(
            runtime.threads.is_none() || h.threads.is_none(),
            "specify threads only once"
        );
        let mode = h.feature_mode.unwrap_or_else(|| {
            if h.dataset.is_some_and(|d| d.amino_acid.is_some()) {
                Mode::AminoAcid
            } else {
                Mode::Expression
            }
        });
        let base = std::path::absolute(path)?
            .parent()
            .context("configuration needs a parent directory")?
            .to_owned();
        Ok(Self {
            prep_run: h.prep_run.map(|p| crate::prep::manifest(&base, &p)),
            text,
            base,
            mode,
            runtime,
        })
    }

    pub fn resolve(self, override_stage: Option<Stage>) -> Result<Plan> {
        let stage = override_stage
            .or(self.runtime.execution_stage)
            .unwrap_or(Stage::FullRun);
        let base = &self.base;
        let expanded = self
            .prep_run
            .as_ref()
            .map(|path| crate::prep::expand(&self.text, path, self.mode, stage == Stage::Predict))
            .transpose()?;
        let text = expanded.as_deref().unwrap_or(&self.text);
        let (analysis, reports) = match (self.mode, stage) {
            (Mode::Expression, Stage::Predict) => {
                let req: Request<PredictConfig> = serde_saphyr::from_str(text)
                    .context("expected a target YAML for expression prediction. Generate one with phenoradar config --feature-mode expression --execution-stage predict")?;
                let (mut c, threads, p) = req.unpack(base)?;
                c.threads = threads.unwrap_or(c.threads);
                c.contribution_top_k
                    .get_or_insert(crate::contribution::DEFAULT_K);
                (AnalysisKind::Targets(c.resolve(base)?), p)
            }
            (Mode::Expression, _) => {
                let req: Request<Config> = serde_saphyr::from_str(text)?;
                let (mut c, threads, p) = req.unpack(base)?;
                c.threads = threads.unwrap_or(c.threads);
                let mut c = c.resolve(base)?;
                let study = !c.study.training_group_counts.is_empty();
                ensure!(
                    !study || !stage.refit(),
                    "study is only available with cv_only"
                );
                if let Some(e) = &p.enrichment {
                    let stages = e.scope.select(stage)?;
                    ensure!(
                        c.final_fit.enrichment.is_none(),
                        "choose either enrichment or final_fit.enrichment"
                    );
                    ensure!(
                        !study,
                        "enrichment is unavailable for training-size studies"
                    );
                    ensure!(
                        !stages.cv || c.cv_importance != Some(false),
                        "outer enrichment requires cv_importance"
                    );
                }
                c.cv_importance.get_or_insert(!study);
                c.cv_contribution.get_or_insert(!study);
                c.contribution_top_k.get_or_insert(if study {
                    0
                } else {
                    crate::contribution::DEFAULT_K
                });
                c.model_selection.cache_mib.get_or_insert(512);
                (AnalysisKind::Expression(c), p)
            }
            (Mode::AminoAcid, _) => {
                let (a, p) = Analysis::read(text, base, stage)?;
                (AnalysisKind::Amino(a), p)
            }
        };
        ensure!(
            stage != Stage::Predict || reports.enrichment.is_none(),
            "enrichment requires fitted models"
        );
        ensure!(
            reports.structure.is_none() || (self.mode == Mode::AminoAcid && stage.refit()),
            "structure requires amino_acid full_run or final_fit"
        );
        Ok(Plan {
            source: self,
            stage,
            analysis,
            reports,
        })
    }
}

enum AnalysisKind {
    Expression(Config),
    Targets(PredictConfig),
    Amino(Analysis),
}

pub struct Plan {
    source: Source,
    stage: Stage,
    analysis: AnalysisKind,
    reports: ReportsConfig,
}

pub(crate) struct Input {
    role: &'static str,
    path: PathBuf,
}
impl Input {
    pub(crate) fn new(role: &'static str, path: &Path) -> Self {
        Self {
            role,
            path: path.to_owned(),
        }
    }
}

impl Plan {
    fn check_model(&self, model: Option<&Path>) -> Result<()> {
        match (self.stage, model) {
            (Stage::Predict, None) => anyhow::bail!("predict requires --model RUN/model/model.prm"),
            (Stage::Predict, Some(path)) => {
                ensure!(path.is_file(), "missing model file {}", path.display())
            }
            (_, Some(_)) => anyhow::bail!(
                "--model is only available for predict. Use the target YAML with runtime.execution_stage: predict"
            ),
            (_, None) => {}
        }
        Ok(())
    }

    pub fn yaml(&self) -> Result<String> {
        let mut map = match &self.analysis {
            AnalysisKind::Expression(c) => serde_json::to_value(c)?,
            AnalysisKind::Targets(c) => serde_json::to_value(c)?,
            AnalysisKind::Amino(c) => serde_json::to_value(c)?,
        };
        let m = map
            .as_object_mut()
            .context("expected a configuration mapping")?;
        m.insert(
            "figures".into(),
            serde_json::to_value(&self.reports.presentation.figures)?,
        );
        if let Some(p) = &self.reports.presentation.orthogroup_names {
            m.insert("orthogroup_names".into(), serde_json::to_value(p)?);
        }
        if let Some(e) = &self.reports.enrichment {
            m.insert("enrichment".into(), serde_json::to_value(e)?);
        }
        if let Some(opts) = &self.reports.structure {
            m.insert("structure".into(), serde_json::to_value(opts)?);
        }
        if let Some(opts) = &self.reports.phylogeny {
            m.insert("phylogeny".into(), serde_json::to_value(opts)?);
        }
        m.retain(|_, v| !v.is_null());
        let threads = m.remove("threads").context("missing thread count")?;
        m.insert(
            "feature_mode".into(),
            serde_json::to_value(self.source.mode)?,
        );
        m.insert(
            "runtime".into(),
            serde_json::json!({
                "threads": threads,
                "execution_stage": self.stage,
                "hash_inputs": self.source.runtime.hash_inputs,
            }),
        );
        Ok(serde_saphyr::to_string(&map)?)
    }

    fn conditions(&self) -> Vec<String> {
        match &self.analysis {
            AnalysisKind::Expression(c) => c.conditions.iter().map(|a| a.name.clone()).collect(),
            AnalysisKind::Targets(_) => vec![],
            AnalysisKind::Amino(c) => c.names(),
        }
    }

    fn inputs(&self) -> Result<Vec<Input>> {
        let mut files = match &self.analysis {
            AnalysisKind::Expression(c) => {
                let mut files = vec![
                    Input::new("metadata", &c.dataset.metadata.path),
                    Input::new("orthogroup_tpm", &c.dataset.orthogroup_tpm.path),
                ];
                if self.stage.refit()
                    && let Some(opts) = &c.final_fit.enrichment
                {
                    opts.inputs(&mut files)?;
                }
                if let Split::Plan { path } = &c.split {
                    files.push(Input::new("plan", path));
                }
                files
            }
            AnalysisKind::Targets(c) => {
                let mut files = vec![Input::new("orthogroup_tpm", &c.orthogroup_tpm.path)];
                if let Some(m) = &c.metadata {
                    files.push(Input::new("metadata", &m.path));
                }
                files
            }
            AnalysisKind::Amino(c) => c.inputs(self.stage)?,
        };
        if let Some(path) = &self.source.prep_run {
            files.push(Input::new("prep_run", path));
        }
        if let Some(s) = &self.reports.structure {
            s.inputs(&mut files);
        }
        if let Some(e) = &self.reports.enrichment {
            e.options.inputs(&mut files)?;
        }
        Ok(files)
    }

    fn tree_top(&self, stage: Stage) -> usize {
        if self.reports.phylogeny.is_some()
            && stage != Stage::CvOnly
            && self.reports.presentation.figures.tree.enabled
        {
            self.reports.presentation.figures.tree.top_features
        } else {
            0
        }
    }

    fn step(&self, stage: Stage, out: &Path, model: Option<&Path>) -> Result<()> {
        let top = self.tree_top(stage);
        let profiles = self.reports.presentation.figures.profile_top_features;
        match &self.analysis {
            AnalysisKind::Expression(c) if stage == Stage::CvOnly => {
                let (inputs, targets) = Inputs::prepare(c.clone(), false)?;
                eprintln!("TPM cache: {:?}", inputs.cache_status);
                inputs.run_cv(
                    out,
                    if self.stage == Stage::FullRun {
                        &targets
                    } else {
                        &[]
                    },
                )?;
                profiles::expression(&inputs, out, false, profiles)
            }
            AnalysisKind::Expression(c) => Inputs::fit_config(c.clone(), out, top, profiles),
            AnalysisKind::Targets(c) => {
                final_fit::predict_config(c.clone(), model.context("missing --model")?, out, top)
            }
            AnalysisKind::Amino(c) => c.execute(
                stage,
                out,
                model,
                top,
                profiles,
                self.stage == Stage::FullRun,
            ),
        }
    }
}

// A CLI process runs one analysis. Library users keep stderr-only warnings
// unless the application explicitly enables process-wide collection.
static WARNINGS: std::sync::OnceLock<std::sync::Mutex<Vec<String>>> = std::sync::OnceLock::new();
pub fn capture_warnings() {
    WARNINGS.get_or_init(Default::default);
}
pub(crate) fn warn(message: String) {
    eprintln!("{message}");
    if let Some(w) = WARNINGS.get() {
        w.lock().unwrap().push(message);
    }
}
fn warnings() -> Vec<String> {
    WARNINGS
        .get()
        .map(|w| w.lock().unwrap().clone())
        .unwrap_or_default()
}
macro_rules! warning {
    ($($arg:tt)*) => { $crate::workflow::warn(format!($($arg)*)) };
}
pub(crate) use warning;
