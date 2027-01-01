//! Commit the artifact list at the same atomic boundary as completed_steps.
//! Later stages add files to earlier directories (e.g. CV enrichment).
use super::{Artifact, DIRECTORIES, Record, Stage, digest, paths};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    fs::{self, File},
    path::{Path, PathBuf},
    time::Instant,
};

#[derive(Serialize, Deserialize, Default)]
pub(super) struct Checkpoint {
    pub files: Vec<Artifact>,
    warnings: usize,
}

pub(super) fn lock(out: &Path, resume: bool) -> Result<File> {
    let dir = out.join(".phenoradar");
    if !resume {
        fs::create_dir(&dir)?;
    }
    ensure!(
        dir.symlink_metadata()?.is_dir(),
        "invalid run checkpoint directory"
    );
    let file = File::options()
        .read(true)
        .write(true)
        .create_new(!resume)
        .open(dir.join("lock"))
        .context("missing run lock or incompatible run")?;
    file.try_lock()
        .context("run is active or cannot be locked")?;
    Ok(file)
}

impl Record<Stage> {
    pub(super) fn reopen(out: &Path, stage: Stage, yaml: &str, text: &str) -> Result<Self> {
        let record: Self = serde_json::from_reader(File::open(out.join("run_metadata.json"))?)?;
        ensure!(
            record.schema_version == 1 && matches!(record.status.as_str(), "failed" | "running"),
            "only incomplete runs can be resumed"
        );
        ensure!(
            record.checkpoint.is_some(),
            "this run has no restart checkpoint"
        );
        ensure!(
            record.binary_sha256 == digest(&std::env::current_exe()?)?,
            "executable changed since the run started"
        );
        ensure!(
            record.execution_stage == stage
                && fs::read_to_string(out.join("config.yml"))? == text
                && fs::read_to_string(out.join("resolved_config.yml"))? == yaml,
            "configuration changed since the run started"
        );
        Ok(record)
    }

    pub(super) fn restore(&mut self, out: &Path, inventory: &[u8]) -> Result<()> {
        let cp = self.checkpoint.as_ref().context("missing checkpoint")?;
        ensure!(
            self.completed_steps.is_empty() == cp.files.is_empty()
                && !self.completed_steps.iter().any(|s| s == "index"),
            "inconsistent run checkpoint"
        );
        if !cp.files.is_empty() {
            ensure!(
                fs::read(out.join("inputs.tsv"))? == inventory,
                "input inventory changed since the run started"
            );
        }
        let root = out.canonicalize()?;
        for a in &cp.files {
            let path = out.join(&a.path);
            ensure!(
                path.canonicalize()?.starts_with(&root)
                    && path.symlink_metadata()?.is_file()
                    && path.metadata()?.len() == a.bytes
                    && digest(&path)? == a.sha256,
                "invalid checkpoint artifact {}",
                a.path.display()
            );
        }
        // Keep any incomplete outputs for inspection. Never append to them.
        let saved: std::collections::BTreeSet<_> =
            cp.files.iter().map(|a| a.path.as_path()).collect();
        let mut pending = vec![];
        for dir in DIRECTORIES {
            let dir = Path::new(dir);
            if !out.join(dir).try_exists()? {
                continue;
            }
            ensure!(
                out.join(dir).symlink_metadata()?.is_dir(),
                "unexpected run path {}",
                dir.display()
            );
            if saved.iter().any(|p| p.starts_with(dir)) {
                unfinished(out, dir, &saved, &mut pending)?;
            } else {
                pending.push(dir.to_owned());
            }
        }
        if out.join("artifacts.tsv").try_exists()? {
            pending.push("artifacts.tsv".into());
        }
        if !pending.is_empty() {
            let dest = tempfile::Builder::new()
                .prefix("interrupted-")
                .tempdir_in(out)?
                .keep();
            eprintln!("[phenoradar] partial outputs moved to {}", dest.display());
            for path in pending {
                let target = dest.join(&path);
                fs::create_dir_all(target.parent().unwrap())?;
                fs::rename(out.join(path), target)?;
            }
        }
        let _ = fs::remove_file(out.join(".phenoradar/progress"));
        self.warnings.truncate(cp.warnings);
        if let Some(w) = super::super::WARNINGS.get() {
            w.lock().unwrap().clone_from(&self.warnings);
        }
        self.error = None;
        self.current_step = None;
        self.status = "running".into();
        Ok(())
    }

    pub(super) fn enter(&mut self, out: &Path, start: Instant, name: &str) -> Result<bool> {
        if self.completed_steps.iter().any(|s| s == name) {
            eprintln!("[phenoradar] verified, reusing {name}");
            return Ok(false);
        }
        if self.current_step.is_some() {
            // A stage owns new files. Hash each output once, including large
            // site tables, and reuse those hashes for the final index.
            let checkpoint = self.checkpoint.as_ref().context("missing checkpoint")?;
            let mut known: BTreeMap<_, _> = checkpoint.files.iter().map(|a| (&a.path, a)).collect();
            let mut files = Vec::new();
            for path in paths(out)? {
                if let Some(a) = known.remove(&path) {
                    files.push(a.clone());
                } else {
                    files.push(Artifact::read(out, path)?);
                }
            }
            ensure!(known.is_empty(), "a completed artifact disappeared");
            self.checkpoint = Some(Checkpoint {
                files,
                warnings: super::super::warnings().len(),
            });
        }
        self.begin(out, start, name)?;
        Ok(true)
    }
}

fn unfinished(
    out: &Path,
    dir: &Path,
    saved: &std::collections::BTreeSet<&Path>,
    pending: &mut Vec<PathBuf>,
) -> Result<()> {
    for entry in fs::read_dir(out.join(dir))? {
        let entry = entry?;
        let p = dir.join(entry.file_name());
        if saved.contains(p.as_path()) {
            continue;
        }
        if entry.file_type()?.is_dir() && saved.iter().any(|s| s.starts_with(&p)) {
            unfinished(out, &p, saved, pending)?;
        } else {
            pending.push(p);
        }
    }
    Ok(())
}
