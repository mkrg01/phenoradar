//! Only completed validation batches are durable. Solver endpoints may be
//! much larger than the scores. Rebuild them on demand for a new extension.
use super::{Entry, Groups, Key, Scores};
use crate::selection::search::{Batch, Request};
use anyhow::{Result, ensure};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    io::Write,
    path::{Path, PathBuf},
};

pub(super) type Rows = BTreeMap<Groups, Scores>;
type Payload = Vec<(Groups, Vec<(Request, Vec<Entry>)>)>;

pub(super) struct Journal {
    pub stage: PathBuf,
    directory: Option<PathBuf>,
}
impl Journal {
    pub fn new(stage: &Path) -> Result<Self> {
        let directory = crate::workflow::progress::control(stage).map(|d| {
            d.join(format!(
                "{}-scores",
                stage.file_name().unwrap().to_string_lossy()
            ))
        });
        if let Some(d) = &directory {
            if !d.try_exists()? {
                fs::create_dir(d)?;
            }
            ensure!(
                d.symlink_metadata()?.is_dir(),
                "invalid score checkpoint directory"
            );
        }
        Ok(Self {
            stage: stage.to_owned(),
            directory,
        })
    }

    pub fn file(
        &self,
        key: &Key,
        groups: &BTreeSet<Groups>,
        batch: &Batch,
    ) -> Result<Option<PathBuf>> {
        let Some(dir) = &self.directory else {
            return Ok(None);
        };
        let bytes = serde_json::to_vec(&(key, groups, batch.iter().collect::<Vec<_>>()))?;
        Ok(Some(dir.join(format!("{:x}", Sha256::digest(bytes)))))
    }
}

fn checksum(path: &Path, data: &[u8]) -> [u8; 32] {
    Sha256::new()
        .chain_update(path.file_name().unwrap().as_encoded_bytes())
        .chain_update(data)
        .finalize()
        .into()
}

pub(super) fn read(path: &Path) -> Result<Rows> {
    ensure!(
        path.symlink_metadata()?.is_file(),
        "invalid inner CV checkpoint"
    );
    let data = fs::read(path)?;
    ensure!(
        data.len() >= 32 && data[..32] == checksum(path, &data[32..]),
        "corrupt inner CV checkpoint {}",
        path.display()
    );
    let rows: Payload = serde_json::from_slice(&data[32..])?;
    Ok(rows
        .into_iter()
        .map(|(groups, scores)| (groups, scores.into_iter().collect()))
        .collect())
}

pub(super) fn save(path: &Path, rows: &Rows) -> Result<()> {
    let payload: Vec<_> = rows
        .iter()
        .map(|(groups, scores)| (groups, scores.iter().collect::<Vec<_>>()))
        .collect();
    let bytes = serde_json::to_vec(&payload)?;
    let mut file = tempfile::NamedTempFile::new_in(path.parent().unwrap())?;
    file.write_all(&checksum(path, &bytes))?;
    file.write_all(&bytes)?;
    file.persist_noclobber(path)?;
    Ok(())
}

#[test]
fn scores_round_trip_exactly_and_reject_other_paths_or_damage() -> Result<()> {
    let d = tempfile::tempdir()?;
    let file = d.path().join("one");
    let req = Request {
        arm: 1,
        step: -2,
        ai: 3,
    };
    let groups = vec!["A".into()];
    let entry = Entry {
        sparse_null: false,
        nonzero: Some(13),
        lambda: 1.23e-5,
        quality: crate::solver::FitQuality {
            dual_gap: 4.2e-10,
            objective: 0.172,
            weight_sum: 2.,
        },
        kkt: None,
        bound: None,
        score: Some(f64::from_bits(0.56_f64.to_bits() + 1)),
    };
    save(
        &file,
        &BTreeMap::from([(groups.clone(), BTreeMap::from([(req, vec![entry])]))]),
    )?;
    let copy = read(&file)?[&groups][&req][0];
    assert_eq!(copy.score, entry.score);
    assert_eq!(copy.lambda, entry.lambda);
    assert_eq!(copy.quality.relative_gap(), entry.quality.relative_gap());
    let other = d.path().join("other");
    fs::copy(&file, &other)?;
    assert!(read(&other).is_err());
    fs::write(&file, "incomplete")?;
    assert!(read(&file).is_err());
    Ok(())
}
