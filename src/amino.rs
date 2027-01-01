//! Disk-backed amino-acid preparation and training.
mod cache;
mod contrast;
pub mod design;
mod external_tpm;
mod folds;
mod training;
pub(crate) mod workflow;
pub use design::bundle::predict;
pub use training::fit;
pub mod transform;
use transform::SiteFilter;
mod input;
pub(crate) use input::{alignment_name, sample_index};
mod packed;
mod profile;
mod support;
mod views;

use crate::{
    config::{Cache, TargetMetadata},
    data::prediction_ids,
    output::Reports,
};
use anyhow::{Context, Result, ensure};
use cache::{Entry, Weights, axis_key, source};
use input::Axis;
pub use packed::Compositions;
pub use profile::Profile;
use rayon::prelude::*;
use serde::Deserialize;
use std::{
    fs,
    path::{Path, PathBuf},
    time::Instant,
};
use tempfile::TempDir;

pub const ALPHABET: &[u8; 20] = b"ACDEFGHIKLMNPQRSTVWY";

#[derive(Clone, Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
struct Config<C = folds::Condition> {
    dataset: Dataset,
    #[serde(skip_serializing_if = "Option::is_none")]
    output: Option<Output>,
    #[serde(default)]
    cache: Cache,
    input_cache_mib: Option<usize>,
    write_feature_reports: Option<bool>,
    cv_importance: Option<bool>,
    cv_contribution: Option<bool>,
    contribution_top_k: Option<usize>,
    site_contribution_top_k: Option<usize>,
    #[serde(default = "default_map_sites")]
    sequence_map_top_sites: usize,
    save_model: Option<bool>,
    final_fit: Option<crate::config::FinalFit>,
    #[serde(default = "crate::config::default_threads")]
    threads: usize,
    #[serde(default)]
    output_compression: crate::config::OutputCompression,
    profile_samples: Option<PathBuf>,
    split: Option<crate::config::Split>,
    #[serde(default)]
    study: crate::config::Study,
    conditions: Option<Vec<C>>,
    sparse_solver: Option<crate::config::SparseOptions>,
    ridge_solver: Option<crate::config::RidgeOptions>,
    model_selection: Option<crate::config::Selection>,
    #[serde(default)]
    preprocess: Preprocess,
    #[serde(default)]
    write_site_means: bool,
}
#[derive(Clone, Copy, Default, Deserialize, serde::Serialize)]
#[serde(default, deny_unknown_fields)]
struct Output {
    residue_tables: ResidueTables,
}

#[derive(Clone, Copy, Default, PartialEq, Deserialize, serde::Serialize)]
#[serde(rename_all = "snake_case")]
enum ResidueTables {
    None,
    #[default]
    Final,
    All,
}
impl ResidueTables {
    fn enabled(self, final_model: bool) -> bool {
        self == Self::All || (self == Self::Final && final_model)
    }
}

fn default_map_sites() -> usize {
    10
}

#[derive(Clone, Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
struct Dataset {
    metadata: InputMetadata,
    amino_acid: Source,
}

#[derive(Clone, Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
struct InputMetadata {
    #[serde(skip_serializing_if = "Option::is_none")]
    summary_group_col: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    exclude_col: Option<String>,
    path: PathBuf,
    sample_id_col: String,
    trait_state_col: Option<String>,
    split_group_col: Option<String>,
}

#[derive(Default, Clone, Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
struct Preprocess {
    #[serde(default)]
    site_filter: SiteFilter,
}

#[derive(Clone, Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
struct Source {
    alignment_dir: PathBuf,
    #[serde(default)]
    aggregation: Aggregation,
    #[serde(skip_serializing_if = "Option::is_none")]
    sequence_tpm_path: Option<PathBuf>,
}

impl Source {
    fn external_table(&self) -> Option<&Path> {
        match self.aggregation {
            Aggregation::AaFrequency => None,
            Aggregation::TpmWeightedFrequency => self.sequence_tpm_path.as_deref(),
        }
    }

    fn weight_key(&self) -> Result<Weights<cache::Key>> {
        Ok(match self.aggregation {
            Aggregation::AaFrequency => Weights::Uniform,
            Aggregation::TpmWeightedFrequency => match &self.sequence_tpm_path {
                Some(path) => Weights::Table(source(path)?),
                None => Weights::Header,
            },
        })
    }
}

#[derive(Clone, Copy, Deserialize, serde::Serialize, Default)]
#[serde(rename_all = "snake_case")]
enum Aggregation {
    #[default]
    TpmWeightedFrequency,
    AaFrequency,
}

/// Use one immutable sample order across folds. Each OG can be loaded
/// independently. Temporary files live as long as this handle when caching
/// is disabled.
pub struct Store {
    excluded: std::collections::HashSet<String>,
    pub samples: Vec<String>,
    pub profiles: Vec<Profile>,
    entries: Vec<Entry>,
    views: views::Views,
    _temporary: Option<TempDir>,
}

impl InputMetadata {
    fn labeled(&self) -> Result<crate::config::Metadata> {
        let m = self;
        Ok(crate::config::Metadata {
            summary_group_col: m.summary_group_col.clone(),
            exclude_col: m.exclude_col.clone(),
            path: m.path.clone(),
            sample_id_col: m.sample_id_col.clone(),
            trait_state_col: m
                .trait_state_col
                .clone()
                .context("training requires trait_state_col")?,
            split_group_col: m
                .split_group_col
                .clone()
                .context("training requires split_group_col")?,
        })
    }
}

impl<C: serde::de::DeserializeOwned> Config<C> {
    fn load(file: &Path) -> Result<Self> {
        let c: Self = crate::prep::load(file, crate::workflow::Mode::AminoAcid, false)
            .with_context(|| format!("invalid amino-acid config {}", file.display()))?;
        c.resolve(file.parent().unwrap_or(Path::new(".")))
    }
}
impl<C> Config<C> {
    fn resolve(self, base: &Path) -> Result<Self> {
        let mut c = self;
        ensure!(c.threads > 0, "threads must be positive");
        ensure!(
            !c.cache.directory.as_os_str().is_empty(),
            "empty cache directory"
        );
        if let Some(opts) = c.final_fit.as_mut().and_then(|f| f.enrichment.as_mut()) {
            opts.resolve(base)?;
            opts.check_mode(true)?;
        }
        let data = &mut c.dataset;
        data.metadata.path = base.join(&data.metadata.path);
        data.amino_acid.alignment_dir = base.join(&data.amino_acid.alignment_dir);
        if let Some(path) = &mut data.amino_acid.sequence_tpm_path {
            *path = base.join(&*path);
        }
        if let Some(path) = &mut c.profile_samples {
            *path = base.join(&*path);
        }
        if let Some(crate::config::Split::Plan { path }) = &mut c.split {
            *path = base.join(&*path);
        }
        c.cache.directory = base.join(&c.cache.directory);
        c.study.validate()?;
        c.preprocess.site_filter.validate()?;
        Ok(c)
    }
}

impl<C> Config<C> {
    fn contributions(&self, cv: bool) -> crate::contribution::Options {
        crate::contribution::Options {
            og: self.contribution_top_k.unwrap_or(0),
            site: self.site_contribution_top_k.unwrap_or(0),
            cv: cv && self.cv_contribution.unwrap_or(false),
        }
    }
}

impl Config {
    fn preparation(file: &Path) -> Result<Self> {
        let c = Self::load(file)?;
        ensure!(
            c.output.is_none()
                && c.write_feature_reports.is_none()
                && c.cv_importance.is_none()
                && c.cv_contribution.is_none()
                && c.save_model.is_none()
                && c.final_fit.is_none(),
            "feature reports and model options require training"
        );
        ensure!(
            c.input_cache_mib.is_none(),
            "input_cache_mib requires training"
        );
        ensure!(
            c.model_selection.is_none(),
            "model_selection requires training"
        );
        ensure!(
            c.ridge_solver.is_none(),
            "ridge_solver is only available in training"
        );
        ensure!(
            c.sparse_solver.is_none(),
            "sparse_solver is only available in training"
        );
        ensure!(
            c.split.is_some()
                || (c.conditions.is_none()
                    && !c.write_site_means
                    && c.study.training_group_counts.is_empty()),
            "split is required for conditions, study or write_site_means"
        );
        Ok(c)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum InputUse {
    Profile,
    Training,
    Scoring,
}

impl Store {
    pub fn read(&self, index: usize) -> Result<Compositions> {
        self.entries
            .get(index)
            .context("unknown OG index")?
            .read(self.samples.len())
    }
    pub fn open(file: &Path) -> Result<Self> {
        Self::from_config(&Config::preparation(file)?)
    }

    fn map_samples(&self, samples: &[crate::data::Sample]) -> Result<Vec<usize>> {
        use std::collections::HashMap;
        let axis: HashMap<_, _> = self
            .samples
            .iter()
            .enumerate()
            .map(|(i, s)| (s, i))
            .collect();
        samples
            .iter()
            .map(|s| {
                axis.get(&s.id)
                    .copied()
                    .context("metadata changed during import")
            })
            .collect()
    }

    fn from_config<C: Sync>(c: &Config<C>) -> Result<Self> {
        Self::load_inputs(c, views::Requests::new(), InputUse::Profile)
    }

    fn load_inputs<C: Sync>(
        c: &Config<C>,
        requested: views::Requests<'_>,
        usage: InputUse,
    ) -> Result<Self> {
        let budget = c
            .input_cache_mib
            .unwrap_or(6144)
            .checked_mul(1 << 20)
            .context("input_cache_mib is too large")?;
        let meta = &c.dataset.metadata;
        let excluded =
            crate::data::exclusions(&meta.path, &meta.sample_id_col, meta.exclude_col.as_deref())?;
        // Keep the complete axis for unambiguous FASTA ID resolution.
        let samples = prediction_ids(&TargetMetadata {
            summary_group_col: None,
            exclude_col: None,
            trait_state_col: None,
            path: meta.path.clone(),
            sample_id_col: meta.sample_id_col.clone(),
        })?;
        ensure!(u32::try_from(samples.len()).is_ok(), "too many samples");
        let axis: Axis = samples
            .iter()
            .enumerate()
            .map(|(i, s)| (s.as_str(), i as u32))
            .collect();
        let mut include = vec![c.profile_samples.is_none(); samples.len()];
        if let Some(path) = &c.profile_samples {
            for id in prediction_ids(&TargetMetadata {
                summary_group_col: None,
                exclude_col: None,
                trait_state_col: None,
                path: path.clone(),
                sample_id_col: meta.sample_id_col.clone(),
            })? {
                let &i = axis
                    .get(id.as_str())
                    .with_context(|| format!("unknown profile sample {id}"))?;
                include[i as usize] = true;
            }
        }
        for (keep, id) in include.iter_mut().zip(&samples) {
            *keep &= !excluded.contains(id);
        }
        ensure!(include.iter().any(|v| *v), "no included amino-acid samples");
        let aa = &c.dataset.amino_acid;
        let tpm = aa.external_table();
        let tpm_id = aa.weight_key()?;
        let temporary = if c.cache.enabled {
            None
        } else {
            Some(tempfile::tempdir()?)
        };
        let dir = temporary.as_ref().map_or_else(
            || c.cache.directory.join("amino-acid"),
            |t| t.path().to_owned(),
        );
        let files = input::files(&aa.alignment_dir)?;
        let key = axis_key(&samples);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(c.threads)
            .build()?;
        let entries = pool.install(|| {
            files
                .into_iter()
                .collect::<Vec<_>>()
                .into_par_iter()
                .map(|(og, path)| Entry::new(&dir, og, path, key, tpm_id))
                .collect::<Result<Vec<_>>>()
        })?;
        let (views, profiles) = pool.install(|| {
            if requested.is_empty() {
                let profiles = load(
                    &entries.iter().collect::<Vec<_>>(),
                    &axis,
                    tpm,
                    c.threads,
                    |e, x, hit| {
                        if usage == InputUse::Profile {
                            Profile::new(&e.og, x, &include, hit, c.preprocess.site_filter)
                        } else {
                            Ok(Profile {
                                orthogroup: e.og.clone(),
                                sites: x.width as u64,
                                ..Default::default()
                            })
                        }
                    },
                )?;
                Ok((views::Views::default(), profiles))
            } else {
                // A cached projection can outlive its raw calls. Outer target
                // scores use the original sample axis, never a training view.
                if usage == InputUse::Scoring && c.cache.enabled {
                    load(
                        &entries.iter().collect::<Vec<_>>(),
                        &axis,
                        tpm,
                        c.threads,
                        |_, _, _| Ok(()),
                    )?;
                }
                views::Views::load(&axis, requested, &entries, &dir, budget, |part| {
                    load(part, &axis, tpm, c.threads, |_, _, _| Ok(())).map(drop)
                })
            }
        })?;
        ensure!(
            aa.weight_key()? == tpm_id,
            "sequence TPM changed while loading"
        );
        pool.install(|| entries.par_iter().try_for_each(Entry::verify))?;
        Ok(Self {
            excluded,
            samples,
            entries,
            profiles,
            views,
            _temporary: temporary,
        })
    }
}

fn load<T: Send>(
    entries: &[&Entry],
    axis: &Axis<'_>,
    tpm: Option<&Path>,
    threads: usize,
    inspect: impl Fn(&Entry, &Compositions, bool) -> Result<T> + Sync,
) -> Result<Vec<T>> {
    let rows = axis.len();
    let hits: Vec<_> = entries
        .par_iter()
        .map(|e| inspect(e, &e.read(rows).ok()?, true).ok())
        .collect();
    let requests = external_tpm::prepare(
        entries
            .iter()
            .zip(&hits)
            .filter_map(|(e, hit)| hit.is_none().then_some(*e)),
        axis,
        tpm,
        threads,
    )?;
    entries
        .par_iter()
        .zip(hits)
        .map(|(entry, hit)| {
            if let Some(stats) = hit {
                return Ok(stats);
            }
            let mut a = entry.alignment(axis)?;
            external_tpm::apply(entry, &mut a, &requests)?;
            let x = Compositions::build(&a, rows, a.tpm.as_deref())?;
            entry.save(&x)?;
            inspect(entry, &x, false)
        })
        .collect()
}

pub fn prepare(config: &Path, out: &Path) -> Result<()> {
    if let Some(analysis) = crate::workflow::Source::preparation(config)? {
        return analysis.prepare(out);
    }
    let config = Config::preparation(config)?;
    prepare_inputs(&config, out, |store| folds::Plans::new(&config, store))
}

fn prepare_inputs<C: Sync>(
    config: &Config<C>,
    out: &Path,
    plans: impl FnOnce(&Store) -> Result<Option<folds::Plans>>,
) -> Result<()> {
    let start = Instant::now();
    let store = Store::from_config(config)?;
    let plans = plans(&store)?;
    let n = store.profiles.len();
    let hits = store.profiles.iter().filter(|p| p.cache_hit).count();
    let size = store.profiles.iter().map(|p| p.packed_bytes).sum::<u64>();
    if let Some(parent) = out.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::create_dir(out)?;
    let out = Reports {
        path: out,
        compression: config.output_compression,
    };
    let mut report = out.writer("amino_acid_inputs.tsv")?;
    for row in &store.profiles {
        report.serialize(row)?;
    }
    report.flush()?;
    let mut histogram = out.writer("amino_acid_state_counts.tsv")?;
    histogram.write_record(["residue_states", "sites", "passed_sites"])?;
    for k in 0..=ALPHABET.len() {
        let sites = store
            .profiles
            .iter()
            .map(|p| p.state_histogram[k])
            .sum::<u64>();
        let passed = store
            .profiles
            .iter()
            .map(|p| p.passed_histogram[k])
            .sum::<u64>();
        histogram.serialize((k, sites, passed))?;
    }
    histogram.flush()?;
    if let Some(plans) = plans {
        plans.run(&store, config, out)?;
    }
    let mut time = out.writer("timing.tsv")?;
    time.write_record(["seconds", "orthogroups", "cache_hits", "packed_bytes"])?;
    time.serialize((start.elapsed().as_secs_f64(), n, hits, size))?;
    time.flush()?;
    println!("{n} OGs, {hits} composition cache hits, {size} packed bytes");
    Ok(())
}
