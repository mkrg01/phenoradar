//! Post-fit structural annotation. Selection never changes a fitted model.
mod align;
mod coordinates;
mod functional;
mod membership;
mod render;
mod resources;
mod selection;
use super::{Input, Mode, record};
use crate::output;
use anyhow::{Context, Result, ensure};
use resources::{Reference, Resources, Structure};
use selection::{Score, Site};
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    fs, io,
    path::{Path, PathBuf},
    time::Instant,
};

#[derive(clap::Args)]
pub struct AnnotateSites {
    /// Completed amino-acid full_run or final_fit.
    run: PathBuf,
    /// YAML containing only the structure section.
    #[arg(short, long)]
    config: PathBuf,
    /// A new directory, separate from the original run.
    #[arg(long)]
    out: PathBuf,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    structure: Settings,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Settings {
    orthodb_release: String,
    #[serde(default)]
    mafft_backbone: align::Backbone,
    #[serde(default = "default_representative_col")]
    representative_pair_col: String,
    catalog: Option<PathBuf>,
    orthodb_tables: Option<membership::Tables>,
    #[serde(default = "default_cache")]
    cache_dir: PathBuf,
    #[serde(default)]
    offline: bool,
    #[serde(default = "top_ogs")]
    top_orthogroups: usize,
    #[serde(default = "top_sites")]
    top_sites_per_orthogroup: usize,
    #[serde(default = "default_focus_min_plddt")]
    focus_min_plddt: f64,
    #[serde(default = "annotate_by_default")]
    functional_annotation: bool,
    #[serde(default)]
    render: bool,
}
fn annotate_by_default() -> bool {
    true
}
fn default_representative_col() -> String {
    "representative_pair_id".into()
}
fn top_ogs() -> usize {
    20
}
fn top_sites() -> usize {
    10
}
fn default_focus_min_plddt() -> f64 {
    50.
}
fn default_cache() -> PathBuf {
    "structure_cache".into()
}

impl super::ReportsConfig {
    pub(crate) fn check_backbone(&self, metadata: &Path) -> Result<()> {
        if let Some(s) = &self.structure
            && s.mafft_backbone == align::Backbone::Representatives
        {
            align::check_column(metadata, &s.representative_pair_col)?;
        }
        Ok(())
    }
}

impl Settings {
    pub(super) fn resolve(mut self, base: &Path) -> Result<Self> {
        let (major, minor) = self
            .orthodb_release
            .strip_prefix('v')
            .and_then(|s| s.split_once('.'))
            .context("structure requires an exact orthodb_release, e.g. v12.2")?;
        ensure!(
            major.parse::<u32>()? > 0
                && format!("v{}.{}", major.parse::<u32>()?, minor.parse::<u32>()?)
                    == self.orthodb_release,
            "invalid orthodb_release"
        );
        ensure!(
            self.top_orthogroups > 0 && self.top_sites_per_orthogroup > 0,
            "structure limits must be positive"
        );
        ensure!(
            (0.0..=100.0).contains(&self.focus_min_plddt),
            "structure.focus_min_plddt must be between 0 and 100"
        );
        self.cache_dir = base.join(self.cache_dir);
        if let Some(tables) = &mut self.orthodb_tables {
            ensure!(
                self.catalog.is_none(),
                "choose either structure.catalog or structure.orthodb_tables"
            );
            tables.resolve(base, &self.orthodb_release)?;
        }
        if let Some(c) = self.catalog.as_mut() {
            *c = base.join(&*c);
            ensure!(c.is_file(), "missing structure catalog {}", c.display());
        }
        Ok(self)
    }
    pub(super) fn inputs(&self, files: &mut Vec<Input>) {
        if let Some(p) = &self.catalog {
            files.push(Input::new("structure_catalog", p));
        }
        if let Some(t) = &self.orthodb_tables {
            t.inputs(files);
        }
    }
}

impl AnnotateSites {
    pub fn execute(&self) -> Result<()> {
        super::capture_warnings();
        let start = Instant::now();
        let source = self.run.canonicalize()?;
        let text = fs::read_to_string(&self.config)?;
        let c: Config = serde_saphyr::from_str(&text)?;
        let config = std::path::absolute(&self.config)?;
        let req = Config {
            structure: c
                .structure
                .resolve(config.parent().context("missing config directory")?)?,
        };
        let out = &self.out;
        ensure!(
            !out.try_exists()? && !std::path::absolute(out)?.starts_with(&source),
            "choose a new output directory outside the source run"
        );
        record::inspect(&source, false, None, io::sink())?;
        let metadata = source.join("run_metadata.json");
        let old: record::Record = serde_json::from_reader(fs::File::open(&metadata)?)?;
        ensure!(
            old.feature_mode == Mode::AminoAcid && old.execution_stage.refit(),
            "annotate-sites requires an amino_acid full_run or final_fit"
        );
        let mut files = vec![
            Input::new("source_metadata", &metadata),
            Input::new("source_index", &source.join("artifacts.tsv")),
        ];
        record::verified_inputs(
            &source,
            &[
                "inputs",
                "resolved_config.yml",
                "model/orthogroup_names",
                "model/amino_acid_models",
                "model/training_samples",
                "model/feature_importance",
                "model/site_importance",
                "model/site_scores",
            ],
            &mut files,
        )?;
        req.structure.inputs(&mut files);
        let mut rec =
            record::Record::create(out, old.feature_mode, "annotate_sites", old.conditions)?;
        let result = (|| {
            fs::write(out.join("config.yml"), text)?;
            fs::write(
                out.join("resolved_config.yml"),
                serde_saphyr::to_string(&req)?,
            )?;
            record::inventory(out, &files, false)?;
            rec.begin(out, start, "structures")?;
            run(&source, out, &req.structure)?;
            rec.begin(out, start, "index")?;
            rec.index_sha256 = Some(record::index(out)?);
            Ok(())
        })();
        rec.finish(out, start, result)
    }
}

#[derive(Serialize, Deserialize, Clone, Copy, PartialEq, Eq, Debug)]
#[serde(rename_all = "snake_case")]
enum Source {
    Experimental,
    Predicted,
}
impl Source {
    fn name(self) -> &'static str {
        match self {
            Self::Experimental => "experimental",
            Self::Predicted => "predicted",
        }
    }
}

struct Task {
    condition: String,
    model_id: usize,
    number: usize,
    training_samples: usize,
    rank: usize,
    sites: Vec<Site>,
}
fn tasks(run: &Path, settings: &Settings) -> Result<BTreeMap<String, Vec<Task>>> {
    #[derive(Deserialize)]
    struct Model {
        training_samples: usize,
        model_id: usize,
        condition: String,
    }
    #[derive(Deserialize)]
    struct Og {
        condition: String,
        rank: usize,
        feature: String,
        importance: f64,
    }
    #[derive(Deserialize)]
    struct Row {
        model_id: usize,
        orthogroup: String,
        position_1based: usize,
        raw_importance: f64,
    }
    #[derive(Deserialize)]
    struct Name {
        orthogroup: String,
        orthodb_release: String,
    }
    let model = run.join("model");
    let mut ids = BTreeMap::new();
    ensure!(
        output::read(&model, "amino_acid_models", |m: Model| {
            let number = ids.len() + 1;
            ensure!(
                ids.insert(m.condition, (number, m.model_id, m.training_samples))
                    .is_none(),
                "duplicate final model"
            );
            Ok(())
        })?,
        "missing amino-acid final models"
    );
    let mut groups = BTreeMap::<String, Vec<Task>>::new();
    ensure!(
        output::read(&model, "feature_importance", |o: Og| {
            if o.rank <= settings.top_orthogroups && o.importance > 0. {
                let &(number, model_id, training_samples) =
                    ids.get(&o.condition).context("unknown final model")?;
                ensure!(valid_id(&o.feature), "invalid orthogroup ID {}", o.feature);
                groups.entry(o.feature).or_default().push(Task {
                    condition: o.condition,
                    model_id,
                    number,
                    training_samples,
                    rank: o.rank,
                    sites: vec![],
                });
            }
            Ok(())
        })?,
        "missing feature importance"
    );
    output::read(&model, "orthogroup_names", |n: Name| {
        let release = n.orthodb_release.trim();
        if groups.contains_key(&n.orthogroup) && !release.is_empty() {
            ensure!(
                release == settings.orthodb_release
                    || settings.orthodb_release.split_once('.').map(|x| x.0) == Some(release),
                "OrthoDB release mismatch for {}",
                n.orthogroup
            );
        }
        Ok(())
    })?;
    let mut add = |r: Row| -> Result<()> {
        if let Some(t) = groups
            .get_mut(&r.orthogroup)
            .and_then(|g| g.iter_mut().find(|t| t.model_id == r.model_id))
        {
            ensure!(
                r.position_1based > 0 && r.raw_importance.is_finite() && r.raw_importance >= 0.,
                "invalid site score"
            );
            t.sites.push(Site {
                position: r.position_1based,
                weight: r.raw_importance,
            });
        }
        Ok(())
    };
    ensure!(
        output::read(&model, "site_scores", &mut add)?
            || output::read(&model, "site_importance", add)?,
        "missing site scores"
    );
    for (og, group) in &mut groups {
        for task in group {
            task.sites.sort_by_key(|s| s.position);
            ensure!(
                !task.sites.is_empty()
                    && task.sites.windows(2).all(|s| s[0].position < s[1].position),
                "missing or duplicate sites for {og}"
            );
        }
    }
    Ok(groups)
}

fn valid_id(id: &str) -> bool {
    !id.is_empty()
        && id != "."
        && id != ".."
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"_-.".contains(&b))
}

fn table(p: &Path) -> Result<csv::Writer<fs::File>> {
    Ok(csv::WriterBuilder::new().delimiter(b'\t').from_path(p)?)
}

struct Candidate {
    reference: usize,
    structure: Structure,
    sha: String,
    sifts_sha: Option<String>,
    scores: Vec<Score>,
    coordinates: BTreeMap<usize, (String, [f64; 3])>,
}

pub(super) fn run(source: &Path, out: &Path, settings: &Settings) -> Result<()> {
    let jobs = tasks(source, settings)?;
    let alignments = align::sources(source)?;
    let mut all = None;
    let training = if settings.mafft_backbone == align::Backbone::All {
        all = align::all_samples(source)?;
        None
    } else {
        let mut sets = align::training_samples(source)?;
        for task in jobs.values().flatten() {
            ensure!(
                sets.get(&task.condition)
                    .is_some_and(|m| m.len() == task.training_samples),
                "inconsistent training sample count for {}",
                task.condition
            );
        }
        if settings.mafft_backbone == align::Backbone::Representatives {
            align::representatives(source, &mut sets, &settings.representative_pair_col)?;
        }
        Some(sets)
    };
    let root = out.join("structures");
    fs::create_dir(&root)?;
    let mut resources = Resources::new(settings, &root, jobs.keys().cloned())?;
    let mut annotations = settings
        .functional_annotation
        .then(|| functional::report(&root))
        .transpose()?;
    let mut summary = table(&root.join("summary.tsv"))?;
    summary.write_record([
        "condition",
        "model_id",
        "og_rank",
        "orthogroup",
        "source",
        "status",
        "accession",
        "structure_id",
        "chain",
        "weighted_coverage",
        "resolution_angstrom",
        "weighted_plddt",
        "selection_basis",
        "render",
    ])?;
    let mut backbones = table(&root.join("mafft_backbones.tsv"))?;
    backbones.write_record([
        "condition",
        "model_id",
        "orthogroup",
        "mafft_backbone",
        "selected_samples",
        "sequences",
        "alignment_columns",
        "backbone_sha256",
    ])?;
    let mut failures = table(&root.join("issues.tsv"))?;
    failures.write_record(["orthogroup", "conditions", "detail"])?;
    if jobs.is_empty() {
        super::warn("structure: no positive-importance OG".into());
    }
    for (og, tasks) in jobs {
        eprintln!("Mapping amino-acid sites: {og}");
        let mut lookup_issues = vec![];
        let refs = resources
            .references(&og, &mut lookup_issues)
            .unwrap_or_else(|e| {
                lookup_issues.push(format!("{e:#}"));
                vec![]
            });
        let mut entries = BTreeMap::new();
        let structures: Vec<_> = refs
            .iter()
            .map(|r| resources.structures(r, &mut lookup_issues))
            .collect();
        // Fetch reference data once per OG and align once per distinct training set.
        let mut groups = BTreeMap::<Option<&align::Members>, Vec<&Task>>::new();
        for task in &tasks {
            let members = training
                .as_ref()
                .map(|sets| &sets[&task.condition])
                .or(all.as_ref());
            groups.entry(members).or_default().push(task);
        }
        for (members, tasks) in groups {
            let mut issues = lookup_issues.clone();
            let mut candidates = vec![];
            let result = (|| -> Result<()> {
                if refs.is_empty() {
                    return Ok(());
                }
                let alignment = align::Alignment::open(
                    alignments.get(&og).context("missing alignment input")?,
                    members,
                )?;
                for t in &tasks {
                    backbones.serialize((
                        &t.condition,
                        t.model_id,
                        &og,
                        settings.mafft_backbone,
                        members.map(|s| s.len()),
                        alignment.rows,
                        alignment.width,
                        &alignment.sha,
                    ))?;
                }
                for (idx, r) in refs.iter().enumerate() {
                    let structures = &structures[idx];
                    if structures.is_empty() {
                        continue;
                    }
                    let map = match alignment.positions(&r.sequence, settings) {
                        Ok(map) => map,
                        Err(e) => {
                            issues.push(format!("{}: {e:#}", r.accession));
                            continue;
                        }
                    };
                    for st in structures {
                        let evaluate = || -> Result<Candidate> {
                            let residues = coordinates::read(r, st)?;
                            let scores = tasks
                                .iter()
                                .map(|t| selection::evaluate(&t.sites, &map, &residues, r))
                                .collect();
                            // Anchors can be outside the columns retained for fitting.
                            let mut coordinates = BTreeMap::new();
                            if settings.functional_annotation {
                                for (pos, residue) in residues {
                                    if let Some(ca) = residue.ca
                                        && residue.matches(r.sequence.as_bytes()[pos - 1] as char)
                                    {
                                        coordinates.insert(pos, (residue.auth, ca));
                                    }
                                }
                            }
                            Ok(Candidate {
                                coordinates,
                                reference: idx,
                                sha: record::digest(&st.path)?,
                                sifts_sha: st.sifts.as_deref().map(record::digest).transpose()?,
                                scores,
                                structure: st.clone(),
                            })
                        };
                        match evaluate() {
                            Ok(c) => candidates.push(c),
                            Err(e) => issues.push(format!(
                                "{} {} {}: {e:#}",
                                r.accession, st.structure_id, st.chain
                            )),
                        }
                    }
                }
                Ok(())
            })();
            if let Err(e) = result {
                issues.push(format!("{e:#}"));
            }
            for issue in &issues {
                let names = tasks
                    .iter()
                    .map(|t| t.condition.as_str())
                    .collect::<Vec<_>>()
                    .join("; ");
                failures.write_record([&og, &names, issue])?;
            }
            if !issues.is_empty() {
                super::warn(format!(
                    "structure {og}: {} issue(s), see structures/issues.tsv",
                    issues.len()
                ));
            }
            for (i, task) in tasks.iter().enumerate() {
                let dir = root.join(format!("condition_{:02}", task.number)).join(&og);
                fs::create_dir_all(&dir)?;
                let mut rows = table(&dir.join("structure_candidates.tsv"))?;
                rows.write_record([
                    "source",
                    "accession",
                    "gene_ids",
                    "structure_id",
                    "chain",
                    "weighted_coverage",
                    "method",
                    "resolution_angstrom",
                    "weighted_plddt",
                    "selected",
                    "structure_sha256",
                    "sifts_sha256",
                ])?;
                for kind in [Source::Experimental, Source::Predicted] {
                    let (winner, basis) = selection::choose(kind, &refs, &candidates, i);
                    for (idx, c) in candidates
                        .iter()
                        .enumerate()
                        .filter(|(_, c)| c.structure.source == kind)
                    {
                        let st = &c.structure;
                        let r = &refs[c.reference];
                        rows.serialize((
                            kind,
                            &r.accession,
                            r.orthodb_gene_ids.join(","),
                            &st.structure_id,
                            &st.chain,
                            c.scores[i].coverage,
                            &st.method,
                            st.resolution,
                            c.scores[i].plddt,
                            Some(idx) == winner,
                            &c.sha,
                            &c.sifts_sha,
                        ))?;
                    }
                    let prefix = (&task.condition, task.model_id, task.rank, &og, kind);
                    if let Some(k) = winner {
                        let c = &candidates[k];
                        let r = &refs[c.reference];
                        let st = &c.structure;
                        let selected = dir.join(kind.name());
                        fs::create_dir(&selected)?;
                        let anchors = if let Some(report) = &mut annotations {
                            let entry = entries.entry(c.reference).or_insert_with(|| {
                                functional::Entry::read(&mut resources, r).map_err(|e| {
                                    super::warn(format!("structure {og} {}: {e:#}", r.accession));
                                    format!("{e:#}")
                                })
                            });
                            functional::write(report, &selected, task, r, c, i, entry)?
                        } else {
                            Vec::new()
                        };
                        let rendered = render::write(&selected, r, c, i, settings, &anchors)?;
                        let status = if issues.is_empty() {
                            "selected"
                        } else {
                            "selected_with_issues"
                        };
                        summary.serialize((
                            prefix,
                            status,
                            &r.accession,
                            &st.structure_id,
                            &st.chain,
                            c.scores[i].coverage,
                            st.resolution,
                            c.scores[i].plddt,
                            basis,
                            rendered,
                        ))?;
                    } else {
                        let status = if !issues.is_empty() {
                            "incomplete"
                        } else if candidates.iter().any(|c| c.structure.source == kind) {
                            "no_mapped_importance"
                        } else {
                            "no_candidate"
                        };
                        summary.serialize((prefix, status, "", "", "", "", "", "", "", ""))?;
                    }
                }
                rows.flush()?;
            }
        }
    }
    if let Some(report) = &mut annotations {
        report.flush()?;
    }
    backbones.flush()?;
    resources.finish()?;
    failures.flush()?;
    summary.flush()?;
    Ok(())
}
