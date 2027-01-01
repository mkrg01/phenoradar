//! A completed run is self-describing. Paths in the artifact index are
//! relative, so inspecting or exporting a table never needs the original data.
mod resume;
use super::{Input, Mode, Plan, Stage};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::{self, Write},
    path::{Component, Path, PathBuf},
    time::{Instant, SystemTime, UNIX_EPOCH},
};

pub(super) fn digest(path: &Path) -> Result<String> {
    let mut h = Sha256::new();
    io::copy(&mut File::open(path)?, &mut h)?;
    Ok(format!("{:x}", h.finalize()))
}

#[derive(Serialize, Deserialize)]
pub(super) struct Record<T = Stage, M = Mode> {
    schema_version: u32,
    status: String,
    pub(super) feature_mode: M,
    pub(super) execution_stage: T,
    pub(super) conditions: Vec<String>,
    version: String,
    revision: Option<String>,
    os: String,
    arch: String,
    binary_sha256: String,
    started_unix_seconds: u64,
    elapsed_seconds: f64,
    completed_steps: Vec<String>,
    #[serde(default)]
    current_step: Option<String>,
    #[serde(default)]
    step_seconds: BTreeMap<String, f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    checkpoint: Option<resume::Checkpoint>,
    warnings: Vec<String>,
    error: Option<String>,
    pub(super) index_sha256: Option<String>,
}

impl<T: Serialize, M: Serialize> Record<T, M> {
    pub(super) fn create(out: &Path, mode: M, stage: T, conditions: Vec<String>) -> Result<Self> {
        let record = Record {
            schema_version: 1,
            status: "running".into(),
            feature_mode: mode,
            execution_stage: stage,
            conditions,
            version: env!("CARGO_PKG_VERSION").into(),
            revision: option_env!("PHENORADAR_BUILD_REVISION").map(String::from),
            os: std::env::consts::OS.into(),
            arch: std::env::consts::ARCH.into(),
            binary_sha256: digest(&std::env::current_exe()?)?,
            started_unix_seconds: SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs(),
            elapsed_seconds: 0.,
            completed_steps: vec![],
            current_step: Some("inputs".into()),
            step_seconds: BTreeMap::new(),
            checkpoint: None,
            warnings: vec![],
            error: None,
            index_sha256: None,
        };
        if let Some(parent) = out.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::create_dir(out).context("choose a new run directory")?;
        record.save(out)?;
        eprintln!("[phenoradar] {}  inputs", out.display());
        Ok(record)
    }

    // Record a boundary only after the preceding work succeeds. A failure
    // keeps the last active step, even when the artifact index is incomplete.
    pub(super) fn begin(&mut self, out: &Path, start: Instant, name: &str) -> Result<()> {
        self.complete_step(out, start);
        self.current_step = Some(name.to_owned());
        self.warnings = super::warnings();
        self.save(out)?;
        eprintln!("[phenoradar] {:.1}s  {name}", self.elapsed_seconds);
        Ok(())
    }

    fn complete_step(&mut self, out: &Path, start: Instant) {
        let Some(name) = self.current_step.take() else {
            return;
        };
        let elapsed = start.elapsed().as_secs_f64();
        self.step_seconds
            .insert(name.clone(), elapsed - self.elapsed_seconds);
        self.elapsed_seconds = elapsed;
        // A training command also scores its targets inside the final fit.
        let scored = name == "model" && out.join("prediction").is_dir();
        self.completed_steps.push(name);
        if scored {
            self.completed_steps.push("prediction".into());
        }
    }

    pub(super) fn finish(mut self, out: &Path, start: Instant, result: Result<()>) -> Result<()> {
        if result.is_ok() {
            self.complete_step(out, start);
            self.checkpoint = None;
        }
        self.status = if result.is_ok() { "complete" } else { "failed" }.into();
        self.error = result.as_ref().err().map(|e| format!("{e:#}"));
        self.elapsed_seconds = start.elapsed().as_secs_f64();
        self.warnings = super::warnings();
        self.save(out)?;
        result
    }

    fn save(&self, out: &Path) -> Result<()> {
        let mut file = tempfile::NamedTempFile::new_in(out)?;
        serde_json::to_writer_pretty(&mut file, self)?;
        writeln!(file)?;
        file.persist(out.join("run_metadata.json"))?;
        Ok(())
    }
}

pub(super) fn inventory(out: &Path, files: &[Input], hash: bool) -> Result<()> {
    let mut temp = tempfile::NamedTempFile::new_in(out)?;
    write_inventory(&mut temp, files, hash)?;
    temp.persist(out.join("inputs.tsv"))?;
    Ok(())
}

fn write_inventory(dest: impl Write, files: &[Input], hash: bool) -> Result<()> {
    let mut w = csv::WriterBuilder::new().delimiter(b'\t').from_writer(dest);
    w.write_record(["role", "path", "bytes", "modified_unix_ns", "sha256"])?;
    for input in files {
        let p = &input.path;
        let info = p
            .metadata()
            .with_context(|| format!("read input {}", p.display()))?;
        ensure!(info.is_file(), "input {} is not a file", p.display());
        let time = info
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|t| t.as_nanos());
        let sha = if hash
            || matches!(
                input.role,
                "source_metadata"
                    | "prep_run"
                    | "source_index"
                    | "structure_catalog"
                    | "structure_members"
                    | "structure_genes"
                    | "structure_proteins"
                    | "tree"
                    | "tree_features"
                    | "reference_traits"
                    | "metadata"
                    | "plan"
                    | "model"
                    | "go_ontology"
                    | "orthodb_xrefs"
                    | "kegg"
                    | "mapman"
                    | "annotations"
                    | "cell_type_cpm"
            ) {
            digest(p)?
        } else {
            String::new()
        };
        w.serialize((input.role, p, info.len(), time, sha))?;
    }
    w.flush()?;
    Ok(())
}

#[derive(Serialize, Deserialize, Clone)]
struct Artifact {
    key: String,
    path: PathBuf,
    bytes: u64,
    sha256: String,
}

const DIRECTORIES: [&str; 6] = [
    "cv",
    "model",
    "prediction",
    "phylogeny",
    "figures",
    "structures",
];

fn paths(out: &Path) -> Result<Vec<PathBuf>> {
    let mut paths = vec![
        "config.yml".into(),
        "resolved_config.yml".into(),
        PathBuf::from("inputs.tsv"),
    ];
    fn gather(root: &Path, dir: &Path, paths: &mut Vec<PathBuf>) -> Result<()> {
        for entry in fs::read_dir(root.join(dir))? {
            let entry = entry?;
            let path = dir.join(entry.file_name());
            let kind = entry.file_type()?;
            if kind.is_file() {
                paths.push(path);
            } else if kind.is_dir() {
                gather(root, &path, paths)?;
            }
        }
        Ok(())
    }
    for stage in DIRECTORIES {
        if out.join(stage).is_dir() {
            gather(out, Path::new(stage), &mut paths)?;
        }
    }
    paths.sort();
    Ok(paths)
}

impl Artifact {
    fn read(out: &Path, path: PathBuf) -> Result<Self> {
        let p = out.join(&path);
        let key = path
            .to_str()
            .context("invalid file name")?
            .trim_end_matches(".zst")
            .trim_end_matches(".tsv")
            .to_owned();
        Ok(Self {
            key,
            path,
            bytes: p.metadata()?.len(),
            sha256: digest(&p)?,
        })
    }
}

pub(super) fn index(out: &Path) -> Result<String> {
    write_index(
        out,
        &paths(out)?
            .into_iter()
            .map(|path| Artifact::read(out, path))
            .collect::<Result<Vec<_>>>()?,
    )
}

fn write_index(out: &Path, files: &[Artifact]) -> Result<String> {
    let file = out.join("artifacts.tsv");
    let mut w = csv::WriterBuilder::new()
        .delimiter(b'\t')
        .from_path(&file)?;
    for a in files {
        w.serialize(a)?;
    }
    w.flush()?;
    digest(&file)
}

fn separate_predictions(out: &Path) -> Result<()> {
    for name in [
        "targets.tsv",
        "prediction.tsv",
        "prediction_robustness.tsv",
        "prediction_robustness_by_block.tsv",
        "coverage.tsv",
        "prediction_contribution_summary.tsv",
        "prediction_og_contribution.tsv",
        "prediction_og_expression.tsv",
        "prediction_reference_summary.tsv",
        "prediction_reference_og.tsv",
        "prediction_reference_sites.tsv",
        "prediction_site_contribution.tsv",
    ] {
        for suffix in ["", ".zst"] {
            let file = format!("{name}{suffix}");
            let src = out.join("model").join(&file);
            if src.try_exists()? {
                let dir = out.join("prediction");
                fs::create_dir_all(&dir)?;
                fs::rename(src, dir.join(file))?;
            }
        }
    }
    Ok(())
}

impl Plan {
    /// A workflow owns a fresh directory. Only the final atomic metadata
    /// update marks its complete artifact index safe for downstream readers.
    pub fn execute(&self, out: &Path, model: Option<&Path>) -> Result<()> {
        self.run(out, model, false)
    }

    /// Continue a failed or interrupted run after checking its inputs and outputs.
    pub fn resume(&self, out: &Path, model: Option<&Path>) -> Result<()> {
        self.run(out, model, true)
    }

    fn run(&self, out: &Path, model: Option<&Path>, resume: bool) -> Result<()> {
        self.check_model(model)?;
        let yaml = self.yaml()?;
        let _lock;
        let mut record = if resume {
            _lock = resume::lock(out, true)?;
            Record::reopen(out, self.stage, &yaml, &self.source.text)?
        } else {
            let mut new = Record::create(out, self.source.mode, self.stage, self.conditions())?;
            _lock = resume::lock(out, false)?;
            new.checkpoint = Some(Default::default());
            new
        };
        let start = Instant::now()
            .checked_sub(std::time::Duration::try_from_secs_f64(
                record.elapsed_seconds,
            )?)
            .context("invalid run duration")?;
        let mut ready = !resume;
        let result = (|| -> Result<()> {
            if !resume {
                fs::write(out.join("config.yml"), &self.source.text)?;
                fs::write(out.join("resolved_config.yml"), yaml)?;
                record.save(out)?;
            }
            let mut files = self.inputs()?;
            if let Some(p) = model {
                files.push(Input::new("model", &std::path::absolute(p)?));
                if self.tree_top(self.stage) > 0 && p.file_name().is_some_and(|n| n == "model.prm")
                {
                    let key =
                        std::path::absolute(p.with_file_name(super::phylogeny::features::KEYS))?;
                    if key.try_exists()? {
                        files.push(Input::new("tree_features", &key));
                    }
                }
            }
            let names = self.reports.presentation.source(model)?;
            if let Some(p) = &names {
                files.push(Input::new("annotations", p));
            }
            let ancestry = self.ancestry(model, &mut files)?;
            if resume {
                let mut current = vec![];
                write_inventory(&mut current, &files, self.source.runtime.hash_inputs)?;
                record.restore(out, &current)?;
                ready = true;
            }
            if record.completed_steps.is_empty() {
                record.current_step = Some("inputs".into());
                inventory(out, &files, self.source.runtime.hash_inputs)?;
            }
            let summary = super::summary::Groups::load(self)?;
            let names = super::figures::Names::load(names.as_deref())?;
            for &step in self.stage.steps() {
                let name = step.directory();
                if !record.enter(out, start, name)? {
                    continue;
                }
                self.step(step, &out.join(name), model)
                    .with_context(|| format!("run {name}"))?;
                if step == Stage::FinalFit {
                    separate_predictions(out)?;
                }
            }
            if let Some(groups) = summary
                && record.enter(out, start, "group_summary")?
            {
                groups.write(out)?;
            }
            if let Some(e) = &self.reports.enrichment
                && record.enter(out, start, "enrichment")?
            {
                self.enrich(out, e)?;
            }
            if let Some(ancestry) = ancestry
                && record.enter(out, start, "phylogeny")?
            {
                ancestry.write(out, Some(out), self.stage.refit())?;
            }
            let step = if self.reports.presentation.figures.enabled {
                "figures"
            } else {
                "names"
            };
            if record.enter(out, start, step)? {
                self.reports.presentation.finish(out, names, self.stage)?;
            }
            if let Some(s) = &self.reports.structure
                && record.enter(out, start, "structures")?
            {
                super::structure::run(out, out, s)?;
            }
            record.enter(out, start, "index")?;
            let files = &record
                .checkpoint
                .as_ref()
                .context("missing checkpoint")?
                .files;
            record.index_sha256 = Some(write_index(out, files)?);
            Ok(())
        })();
        if !ready {
            return result;
        }
        record.finish(out, start, result)?;
        super::progress::cleanup(out);
        Ok(())
    }
}

fn read_record(root: &Path) -> Result<Record<String, String>> {
    let path = root.join("run_metadata.json");
    let record: Record<String, String> = serde_json::from_reader(
        File::open(&path).with_context(|| format!("read {}", path.display()))?,
    )?;
    ensure!(record.schema_version == 1, "unsupported run schema");
    ensure!(
        matches!(record.feature_mode.as_str(), "expression" | "amino_acid")
            || (record.feature_mode == "combined" && record.execution_stage == "combine"),
        "unknown report mode"
    );
    Ok(record)
}

fn visit_artifacts(
    root: &Path,
    record: &Record<String, String>,
    verify: bool,
    key: Option<&str>,
    mut visit: impl FnMut(Artifact) -> Result<()>,
) -> Result<()> {
    ensure!(
        record.status == "complete",
        "run is {}. {}",
        record.status,
        record.error.as_deref().unwrap_or_default()
    );
    let file = root.join("artifacts.tsv");
    ensure!(
        record.index_sha256
            == Some(
                digest(&file).with_context(|| format!("read artifact index {}", file.display()))?
            ),
        "artifact index checksum mismatch"
    );
    let mut r = csv::ReaderBuilder::new().delimiter(b'\t').from_path(file)?;
    let root = root.canonicalize()?;
    for row in r.deserialize::<Artifact>() {
        let a = row?;
        ensure!(
            a.path
                .components()
                .all(|c| matches!(c, Component::Normal(_))),
            "invalid artifact path"
        );
        let p = root.join(&a.path);
        if verify || key == Some(&a.key) {
            ensure!(
                p.canonicalize()
                    .with_context(|| format!("cannot verify indexed file {}", p.display()))?
                    .starts_with(&root)
                    && p.is_file()
                    && p.metadata()?.len() == a.bytes
                    && digest(&p)? == a.sha256,
                "invalid artifact {}",
                a.key
            );
        }
        visit(a)?;
    }
    Ok(())
}

/// Show saved status without reading any original inputs. An unfinished run
/// has no trusted index. A summary never exports those partial artifacts.
pub fn inspect_summary(root: &Path, verify: bool, mut out: impl Write) -> Result<()> {
    let record = read_record(root)?;
    let mut files = BTreeMap::<String, (usize, u64)>::new();
    let mut highlights = Vec::new();
    if record.status == "complete" || verify {
        visit_artifacts(root, &record, verify, None, |a| {
            let group = a.key.split_once('/').map_or("root", |(g, _)| g);
            let entry = files.entry(group.to_owned()).or_default();
            entry.0 += 1;
            entry.1 += a.bytes;
            if matches!(
                a.key.as_str(),
                "cv/condition_metrics"
                    | "cv/selection"
                    | "cv/feature_stability"
                    | "cv/prediction_cv"
                    | "cv/enrichment_stability"
                    | "model/selection"
                    | "model/model.prm"
                    | "model/feature_importance"
                    | "model/site_importance"
                    | "model/selected_site_sequence_map"
                    | "model/metrics_final"
                    | "model/enrichment"
                    | "prediction/prediction"
                    | "prediction/prediction_robustness"
                    | "figures/index"
                    | "phylogeny/model"
                    | "structures/summary"
            ) {
                highlights.push(a.path);
            }
            Ok(())
        })?;
    }
    let mode = &record.feature_mode;
    // A killed process cannot update its metadata, but the OS releases
    // the writer lock. Older runs have no lock and keep the recorded status.
    let interrupted = record.status == "running"
        && record.checkpoint.is_some()
        && File::open(root.join(".phenoradar/lock"))
            .is_ok_and(|file| file.try_lock_shared().is_ok());
    let status = if interrupted {
        "interrupted"
    } else {
        &record.status
    };
    writeln!(out, "{status}  {mode}  {}", record.execution_stage)?;
    write!(out, "PhenoRadar  {}", record.version)?;
    if let Some(rev) = &record.revision {
        write!(out, " ({rev})")?;
    }
    writeln!(out, "  {}-{}", record.os, record.arch)?;
    if !record.conditions.is_empty() {
        writeln!(out, "Conditions  {}", record.conditions.join(", "))?;
    }
    if let Some(step) = record.current_step {
        let label = if interrupted {
            "Interrupted at"
        } else if record.status == "failed" {
            "Failed at"
        } else {
            "Current step"
        };
        writeln!(out, "{label}  {step}")?;
        if record.status == "running"
            && let Some(msg) = super::progress::read(root, &step)
        {
            writeln!(out, "Progress  {msg}")?;
        }
    }
    if record.status == "running"
        && !interrupted
        && let Ok(now) = SystemTime::now().duration_since(UNIX_EPOCH)
        && let Some(elapsed) = now.as_secs().checked_sub(record.started_unix_seconds)
    {
        writeln!(out, "Since first launch (including pauses)  {elapsed} s")?;
    }
    let label = if record.status == "running" {
        "Elapsed in completed steps"
    } else {
        "Elapsed"
    };
    writeln!(out, "{label}  {:.2} s", record.elapsed_seconds)?;
    if !record.completed_steps.is_empty() {
        let steps: Vec<_> = record
            .completed_steps
            .iter()
            .map(|s| {
                record
                    .step_seconds
                    .get(s)
                    .map_or_else(|| s.clone(), |t| format!("{s} ({t:.2} s)"))
            })
            .collect();
        writeln!(out, "Completed  {}", steps.join(", "))?;
    }
    const WARNING_LIMIT: usize = 5;
    for warning in record.warnings.iter().take(WARNING_LIMIT) {
        writeln!(out, "{warning}")?;
    }
    if record.warnings.len() > WARNING_LIMIT {
        writeln!(
            out,
            "{} more warnings. See run_metadata.json for the full list.",
            record.warnings.len() - WARNING_LIMIT
        )?;
    }
    if let Some(err) = record.error {
        writeln!(out, "Error  {err}")?;
    }
    if !files.is_empty() {
        writeln!(out, "\nIndexed outputs")?;
        writeln!(out, "Directory      Files          MiB")?;
        for (group, (count, bytes)) in files {
            writeln!(
                out,
                "{group:<14} {count:>5} {mb:>12.2}",
                mb = bytes as f64 / 1048576.
            )?;
        }
    }
    if !highlights.is_empty() {
        writeln!(out, "\nKey outputs")?;
        for path in highlights {
            writeln!(out, "  {}", path.display())?;
        }
    }
    if verify {
        writeln!(out, "\nAll indexed files verified.")?;
    }
    Ok(())
}

/// Verify the index before resolving any table. A named export streams
/// plain TSV even when the stored reports use multiple Zstandard frames.
pub fn inspect(root: &Path, verify: bool, key: Option<&str>, mut out: impl Write) -> Result<()> {
    let record = read_record(root)?;
    // Accept the paths shown by --summary as well as portable table keys.
    // Resolve either spelling only through the verified index.
    let key = key.map(|k| {
        k.strip_suffix(".tsv.zst")
            .or_else(|| k.strip_suffix(".tsv"))
            .unwrap_or(k)
    });
    let mut found = None;
    let mut header = false;
    visit_artifacts(root, &record, verify, key, |a| {
        if let Some(k) = key {
            if a.key == k {
                found = Some(root.join(a.path));
            }
        } else {
            if !header {
                writeln!(out, "key\tpath\tbytes")?;
                header = true;
            }
            writeln!(out, "{}\t{}\t{}", a.key, a.path.display(), a.bytes)?;
        }
        Ok(())
    })?;
    if let Some(k) = key {
        let path = found.with_context(|| {
            format!(
                "no table named {k}. Run phenoradar inspect {} to list available keys",
                root.display()
            )
        })?;
        let f = File::open(&path)?;
        if path.extension().is_some_and(|e| e == "tsv") {
            io::copy(&mut &f, &mut out)?;
        } else {
            ensure!(
                path.to_string_lossy().ends_with(".tsv.zst"),
                "requested artifact is not a table"
            );
            io::copy(&mut zstd::stream::read::Decoder::new(f)?, &mut out)?;
        }
    }
    Ok(())
}

/// Load the trusted index once and verify only tables used by the caller.
/// Inputs for an in-progress run (or a standalone ASR) have no run index.
pub(super) struct Reports {
    root: PathBuf,
    index: Option<BTreeMap<String, Artifact>>,
}

impl Reports {
    pub(super) fn current(root: &Path) -> Self {
        Self {
            root: root.to_owned(),
            index: None,
        }
    }

    pub(super) fn saved(root: &Path) -> Result<Self> {
        let root = root.canonicalize()?;
        let mut index = BTreeMap::new();
        visit_artifacts(&root, &read_record(&root)?, false, None, |a| {
            ensure!(
                index.insert(a.key.clone(), a).is_none(),
                "duplicate artifact key"
            );
            Ok(())
        })?;
        Ok(Self {
            root,
            index: Some(index),
        })
    }

    pub(super) fn has_stage(&self, stage: &str) -> bool {
        self.root.join(stage).is_dir()
    }

    pub(super) fn path(&self, key: &str) -> Result<Option<PathBuf>> {
        let paths = if key.ends_with(".yml") {
            vec![self.root.join(key)]
        } else {
            vec![
                self.root.join(format!("{key}.tsv")),
                self.root.join(format!("{key}.tsv.zst")),
            ]
        };
        let mut found = None;
        for path in paths {
            if path.try_exists()? {
                ensure!(
                    found.is_none(),
                    "ambiguous report {key}: keep only the indexed TSV in the run directory"
                );
                found = Some(path);
            }
        }
        if let Some(index) = &self.index {
            match (index.get(key), &found) {
                (Some(a), Some(p)) => ensure!(
                    self.root.join(&a.path) == *p
                        && p.canonicalize()?.starts_with(&self.root)
                        && p.is_file()
                        && p.metadata()?.len() == a.bytes
                        && digest(p)? == a.sha256,
                    "invalid artifact {key}"
                ),
                (Some(a), None) => anyhow::bail!("missing indexed file {}", a.path.display()),
                (None, Some(_)) => anyhow::bail!("unindexed artifact {key}"),
                (None, None) => {}
            }
        }
        Ok(found)
    }

    pub(super) fn read<T: serde::de::DeserializeOwned>(
        &self,
        key: &str,
        mut visit: impl FnMut(T) -> Result<()>,
    ) -> Result<bool> {
        let Some(path) = self.path(key)? else {
            return Ok(false);
        };
        for row in crate::output::open_table(&path)?.deserialize() {
            visit(row.with_context(|| format!("read {key}"))?)?;
        }
        Ok(true)
    }
}

pub(super) fn verified_inputs(root: &Path, keys: &[&str], files: &mut Vec<Input>) -> Result<()> {
    let reports = Reports::saved(root)?;
    for &k in keys {
        if let Some(p) = reports.path(k)? {
            files.push(Input::new("source_table", &p));
        }
    }
    Ok(())
}
