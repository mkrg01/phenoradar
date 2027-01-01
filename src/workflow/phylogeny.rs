//! A separate tree-only analysis. No ancestral estimates enter the molecular
//! training set, CV, model selection or evaluation of labeled test samples.
pub(crate) mod features;
mod ml;
mod report;
mod tracks;
mod tree;
pub(crate) use tracks::Tip;

use super::{AnalysisKind, Input, Plan, Stage, warning};
use crate::{
    config::OutputCompression,
    data::{col, metadata_reader},
};
use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, HashSet},
    fs,
    path::{Path, PathBuf},
};

#[derive(Clone, Copy, Default, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "UPPERCASE")]
#[value(rename_all = "UPPER")]
enum Model {
    #[default]
    Er,
    Ard,
}
#[derive(Clone, Copy, Default, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "snake_case")]
enum Prior {
    #[default]
    Equal,
    Empirical,
}
#[derive(Clone, Copy, Default, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "snake_case")]
enum Lengths {
    #[default]
    Input,
    Unit,
}

#[derive(Serialize, Deserialize, clap::Args)]
#[serde(deny_unknown_fields)]
pub(super) struct Settings {
    /// One rooted Newick tree. Tip names must match sample IDs.
    #[arg(long = "tree")]
    tree_path: PathBuf,
    /// Reference TSV with leaf_name and state (0, 1, blank or NA).
    #[arg(long = "traits", required = true)]
    #[serde(skip_serializing_if = "Option::is_none")]
    reference_traits: Option<PathBuf>,
    #[arg(long, value_enum, default_value = "ER")]
    #[serde(default)]
    model: Model,
    #[arg(long, value_enum, default_value = "equal")]
    #[serde(default)]
    root_prior: Prior,
    #[arg(long, value_enum, default_value = "input")]
    #[serde(default)]
    branch_length_mode: Lengths,
}
impl Settings {
    pub(super) fn resolve(mut self, base: &Path) -> Self {
        self.tree_path = base.join(self.tree_path);
        self.reference_traits = self.reference_traits.map(|p| base.join(p));
        self
    }
}

#[derive(clap::Args)]
pub struct Asr {
    #[command(flatten)]
    settings: Settings,
    /// Include comparisons for predictions from this completed run.
    #[arg(long)]
    run: Option<PathBuf>,
    /// Create a new output directory with plain TSV files.
    #[arg(long)]
    out: PathBuf,
}
impl Asr {
    pub fn execute(&self) -> Result<()> {
        ensure!(!self.out.try_exists()?, "choose a new ASR directory");
        if let Some(run) = &self.run {
            let record: serde_json::Value = serde_json::from_reader(
                fs::File::open(run.join("run_metadata.json"))
                    .context("--run needs a completed workflow directory")?,
            )?;
            ensure!(
                record["status"] == "complete",
                "--run needs a completed run"
            );
        }
        let mut refs = References::new();
        let mut names = BTreeMap::new();
        add_traits(
            &mut refs,
            &mut names,
            self.settings
                .reference_traits
                .as_deref()
                .context("missing --traits")?,
            "leaf_name",
            Some("state"),
            None,
        )?;
        let a = self
            .settings
            .reconstruct(refs, names, OutputCompression::None)?;
        if let Some(parent) = self.out.parent() {
            fs::create_dir_all(parent)?
        }
        fs::create_dir(&self.out)?;
        a.write(&self.out, self.run.as_deref(), false)?;
        // Keep the small display snapshots with this standalone tree so a
        // later plot does not need the original molecular run or inputs.
        let dir = self.out.join("phylogeny");
        if let Some(root) = &self.run {
            if !dir.join("species_names.tsv").exists() {
                for file in ["species_names.tsv", "species_names.tsv.zst"] {
                    let source = root.join("phylogeny").join(file);
                    if source.try_exists()? {
                        fs::copy(&source, dir.join(file))?;
                        break;
                    }
                }
            }
            for file in [
                "tree_features.tsv",
                "tree_features.tsv.zst",
                "orthogroup_names.tsv",
            ] {
                for stage in ["model", "prediction", "cv"] {
                    let p = root.join(stage).join(file);
                    if p.try_exists()? {
                        fs::copy(&p, dir.join(file))?;
                        break;
                    }
                }
            }
        }
        let path = dir.join("orthogroup_names.tsv");
        let names = super::figures::Names::load(path.exists().then_some(path.as_path()))?;
        super::figures::Presentation::default().finish(&self.out, names, Stage::Predict)?;
        fs::write(
            self.out.join("asr_metadata.json"),
            b"{\"status\":\"complete\"}\n",
        )?;
        Ok(())
    }
}

type References = BTreeMap<String, u8>;
const SAVED: &str = "phylogenetic_references.tsv";
fn add_traits(
    refs: &mut References,
    names: &mut BTreeMap<String, String>,
    path: &Path,
    id: &str,
    state: Option<&str>,
    flag: Option<&str>,
) -> Result<()> {
    let excluded = crate::data::exclusions(path, id, flag)?;
    let mut reader = metadata_reader(path)?;
    let id = col(reader.headers()?, id)?;
    let header = reader.headers()?;
    let state = state.map(|key| col(header, key)).transpose()?;
    ensure!(Some(id) != state, "sample ID and state columns must differ");
    let display = ["scientific_name", "species_id"].map(|key| header.iter().position(|h| h == key));
    if state.is_none() && display.iter().all(Option::is_none) {
        return Ok(());
    }
    let mut seen = HashSet::new();
    for record in reader.records() {
        let row = record?;
        let name = &row[id];
        ensure!(
            !name.trim().is_empty() && seen.insert(name.to_owned()),
            "empty or duplicate reference ID {name} in {}",
            path.display()
        );
        if excluded.contains(name) {
            continue;
        }
        if let Some(label) = display
            .into_iter()
            .flatten()
            .map(|i| row[i].trim())
            .find(|&s| !matches!(s, "" | "NA") && s != name)
        {
            names
                .entry(name.to_owned())
                .or_insert_with(|| label.to_owned());
        }
        let Some(state) = state else { continue };
        let value = match row[state].trim() {
            "" | "NA" => continue,
            "0" => 0,
            "1" => 1,
            _ => bail!("expected binary state for {name} in {}", path.display()),
        };
        ensure!(
            refs.insert(name.to_owned(), value)
                .is_none_or(|v| v == value),
            "conflicting reference states for {name}"
        );
    }
    Ok(())
}

impl Plan {
    pub(super) fn ancestry(
        &self,
        model: Option<&Path>,
        inputs: &mut Vec<Input>,
    ) -> Result<Option<Reconstruction<'_>>> {
        let Some(opts) = &self.reports.phylogeny else {
            return Ok(None);
        };
        if self.stage == Stage::CvOnly {
            return Ok(None);
        }
        let (source, compression) = match &self.analysis {
            AnalysisKind::Expression(c) => {
                let m = &c.dataset.metadata;
                (
                    Some((
                        m.path.as_path(),
                        m.sample_id_col.as_str(),
                        Some(m.trait_state_col.as_str()),
                        m.exclude_col.as_deref(),
                    )),
                    c.output_compression,
                )
            }
            AnalysisKind::Targets(c) => (
                c.metadata.as_ref().map(|m| {
                    (
                        m.path.as_path(),
                        m.sample_id_col.as_str(),
                        m.trait_state_col.as_deref(),
                        m.exclude_col.as_deref(),
                    )
                }),
                c.output_compression,
            ),
            AnalysisKind::Amino(c) => (Some(c.trait_source()), c.compression()),
        };
        let mut refs = References::new();
        let mut names = BTreeMap::new();
        if let Some((path, id, state, flag)) = source {
            add_traits(&mut refs, &mut names, path, id, state, flag)?;
        }
        let mut sources = vec![];
        if let Some(p) = model
            && p.file_name().is_some_and(|n| n == "model.prm")
        {
            let saved = std::path::absolute(p.with_file_name(SAVED))?;
            if saved.try_exists()? {
                sources.push(saved)
            }
        }
        if let Some(p) = &opts.reference_traits {
            sources.push(p.clone())
        }
        for p in sources {
            add_traits(&mut refs, &mut names, &p, "leaf_name", Some("state"), None)?;
            inputs.push(Input::new("reference_traits", &p));
        }
        inputs.push(Input::new("tree", &opts.tree_path));
        Ok(Some(opts.reconstruct(refs, names, compression)?))
    }
}

pub(super) struct Reconstruction<'a> {
    options: &'a Settings,
    text: String,
    tree: Vec<tree::Node>,
    refs: References,
    names: BTreeMap<String, String>,
    obs: Vec<Option<u8>>,
    counts: [usize; 2],
    prior: [f64; 2],
    fit: ml::Fit,
    compression: OutputCompression,
}
impl Settings {
    fn reconstruct(
        &self,
        refs: References,
        names: BTreeMap<String, String>,
        compression: OutputCompression,
    ) -> Result<Reconstruction<'_>> {
        let text = fs::read_to_string(&self.tree_path)
            .with_context(|| format!("read {}", self.tree_path.display()))?;
        let tree = tree::parse(&text, self.branch_length_mode)?;
        let obs: Vec<_> = tree
            .iter()
            .map(|n| {
                if n.children.is_empty() {
                    refs.get(&n.name).copied()
                } else {
                    None
                }
            })
            .collect();
        let mut counts = [0; 2];
        for &k in obs.iter().flatten() {
            counts[k as usize] += 1
        }
        ensure!(
            counts.iter().all(|&n| n > 0),
            "phylogeny needs both observed states on matching tips. Check IDs, metadata or reference_traits"
        );
        let total = counts[0] + counts[1];
        if total < refs.len() {
            warning!(
                "{} known references absent from the tree",
                refs.len() - total
            )
        }
        let prior = match self.root_prior {
            Prior::Equal => [0.5; 2],
            Prior::Empirical => counts.map(|n| n as f64 / total as f64),
        };
        let fit = ml::fit(&tree, &obs, prior, self.model)?;
        if fit.at_bound {
            warning!("phylogenetic rate at search bound, interpret estimates with caution")
        }
        Ok(Reconstruction {
            options: self,
            text,
            tree,
            refs,
            names,
            obs,
            counts,
            prior,
            fit,
            compression,
        })
    }
}
