mod cache;
mod manifest;
mod packed;
pub(crate) mod stream;
pub(crate) use cache::signature;
pub(crate) use manifest::write_manifest;

use crate::{
    config::{Config, Metadata, TargetMetadata, Tpm},
    split::Fold,
};
use anyhow::{Context, Result, ensure};
pub use cache::CacheStatus;
pub(crate) use cache::{load, load_targets};
pub use packed::Column;
use packed::Pending;
use std::{
    collections::{HashMap, HashSet},
    io::Read,
    path::Path,
};

pub struct Sample {
    pub id: String,
    pub group: String,
    pub positive: bool,
    pub eligible: Vec<bool>,
}

pub struct Expression {
    pub names: Vec<String>,
    pub columns: Vec<Column>,
    pub recorded: Vec<usize>,
}

/// Keep the training OG order for every outer transform. A missing target
/// column has no observations and enters the transform as zero before clipping.
pub(crate) fn cv_targets(c: &Config, targets: &[Target], names: &[String]) -> Result<Expression> {
    let mut ids = targets.iter().map(|t| t.id.clone()).collect();
    let wanted = names.iter().map(String::as_bytes).collect();
    let (data, _) = load_targets(
        &c.dataset.orthogroup_tpm,
        &c.cache,
        c.threads,
        &mut ids,
        &wanted,
    )?;
    let mut by_name: HashMap<_, _> = data.names.into_iter().zip(data.columns).collect();
    let n = targets.len();
    let columns = names
        .iter()
        .map(|name| {
            by_name
                .remove(name)
                .unwrap_or_else(|| Column::new(n, vec![0; n.div_ceil(64)], vec![], vec![]))
        })
        .collect();
    Ok(Expression {
        names: names.to_vec(),
        columns,
        recorded: data.recorded,
    })
}

pub(crate) fn metadata_reader(path: &Path) -> Result<csv::Reader<Box<dyn Read>>> {
    let stream: Box<dyn Read> = stream::open(path)?;
    Ok(csv::ReaderBuilder::new()
        .delimiter(b'\t')
        .buffer_capacity(128 * 1024)
        .from_reader(stream))
}
pub(crate) fn col(h: &csv::StringRecord, name: &str) -> Result<usize> {
    let mut matches = h.iter().enumerate().filter(|(_, token)| *token == name);
    let (i, _) = matches
        .next()
        .with_context(|| format!("missing column {name}"))?;
    ensure!(matches.next().is_none(), "duplicate column {name}");
    Ok(i)
}

fn configured_col(h: &csv::StringRecord, path: &Path, key: &str, name: &str) -> Result<usize> {
    col(h, name).with_context(|| format!("read {} (check {key})", path.display()))
}

pub(crate) struct Target {
    pub id: String,
    pub label: Option<bool>,
    pub pool: &'static str,
}

// Resolve identifiers before filtering. Aligned FASTA and TPM files may
// still contain excluded samples, including IDs with shared prefixes.
pub(crate) fn exclusions(path: &Path, id_col: &str, flag: Option<&str>) -> Result<HashSet<String>> {
    let mut excluded = HashSet::new();
    let Some(flag) = flag else {
        return Ok(excluded);
    };
    let mut reader = metadata_reader(path)?;
    let id = configured_col(reader.headers()?, path, "sample_id_col", id_col)?;
    let column = configured_col(reader.headers()?, path, "exclude_col", flag)?;
    ensure!(
        id != column,
        "exclude_col must differ from the sample ID column"
    );
    for row in reader.records() {
        let row = row?;
        match row[column].trim().to_ascii_lowercase().as_str() {
            "yes" | "true" | "1" => {
                excluded.insert(row[id].to_owned());
            }
            "no" | "false" | "0" | "" | "na" => {}
            _ => anyhow::bail!(
                "invalid exclude_col {flag} for sample {}: expected yes/no, true/false, 1/0, NA or blank",
                &row[id]
            ),
        }
    }
    Ok(excluded)
}

pub(crate) fn prediction_ids(metadata: &TargetMetadata) -> Result<Vec<String>> {
    let excluded = exclusions(
        &metadata.path,
        &metadata.sample_id_col,
        metadata.exclude_col.as_deref(),
    )?;
    let mut reader = metadata_reader(&metadata.path)?;
    let id = configured_col(
        reader.headers()?,
        &metadata.path,
        "sample_id_col",
        &metadata.sample_id_col,
    )?;
    let mut ids = vec![];
    let mut seen = HashSet::new();
    for row in reader.records() {
        let row = row?;
        ensure!(
            !row[id].trim().is_empty() && seen.insert(row[id].to_string()),
            "empty or duplicate target ID"
        );
        if !excluded.contains(&row[id]) {
            ids.push(row[id].to_string());
        }
    }
    ensure!(!ids.is_empty(), "empty prediction metadata");
    Ok(ids)
}

pub fn samples(c: &Config, folds: &[Fold]) -> Result<Vec<Sample>> {
    Ok(metadata(c, folds, false)?.0)
}

pub(crate) fn metadata(
    c: &Config,
    folds: &[Fold],
    predict: bool,
) -> Result<(Vec<Sample>, Vec<Target>)> {
    labeled_rows(
        &c.dataset.metadata,
        c.conditions
            .iter()
            .map(|a| a.training_subset_col.as_deref()),
        folds,
        predict,
    )
}

pub(crate) fn labeled_rows<'a>(
    meta: &Metadata,
    subset_names: impl Iterator<Item = Option<&'a str>>,
    folds: &[Fold],
    predict: bool,
) -> Result<(Vec<Sample>, Vec<Target>)> {
    let mut targets = vec![];
    let groups: HashSet<_> = folds
        .iter()
        .flat_map(|f| f.training.iter().chain(&f.validation))
        .map(String::as_str)
        .collect();
    let excluded = exclusions(&meta.path, &meta.sample_id_col, meta.exclude_col.as_deref())?;
    ensure!(
        meta.exclude_col
            .as_ref()
            .is_none_or(|c| c != &meta.trait_state_col && c != &meta.split_group_col),
        "exclude_col cannot be the trait or group column"
    );
    let mut r = metadata_reader(&meta.path)?;
    let h = r.headers()?;
    let id = configured_col(h, &meta.path, "sample_id_col", &meta.sample_id_col)?;
    let state = configured_col(h, &meta.path, "trait_state_col", &meta.trait_state_col)?;
    let g = configured_col(h, &meta.path, "split_group_col", &meta.split_group_col)?;
    ensure!(
        id != state && id != g && state != g,
        "metadata columns must be distinct"
    );
    let subsets = subset_names
        .map(|name| {
            name.map(|s| configured_col(h, &meta.path, "training_subset_col", s))
                .transpose()
        })
        .collect::<Result<Vec<_>>>()?;
    let mut seen = HashSet::new();
    let mut samples = Vec::new();
    let mut labeled = 0;
    let mut grouped = 0;
    for row in r.records() {
        let row = row?;
        ensure!(
            !row[id].trim().is_empty() && seen.insert(row[id].to_owned()),
            "empty or duplicate sample ID"
        );
        if excluded.contains(&row[id]) {
            continue;
        }
        let label = match row[state].trim() {
            "0" => Some(false),
            "1" => Some(true),
            "" | "NA" => None,
            _ => anyhow::bail!(
                "expected binary trait state or missing value in {} for sample {}",
                meta.trait_state_col,
                &row[id]
            ),
        };
        let has_group = !matches!(row[g].trim(), "" | "NA");
        labeled += usize::from(label.is_some());
        grouped += usize::from(label.is_some() && has_group);
        if label.is_none() || !has_group {
            if predict {
                targets.push(Target {
                    id: row[id].to_owned(),
                    label,
                    pool: if label.is_none() {
                        "discovery_inference"
                    } else {
                        "external_test"
                    },
                });
            }
            continue;
        }
        let positive = label.unwrap();
        if !groups.is_empty() && !groups.contains(&row[g]) {
            continue;
        }
        ensure!(
            !row[g].contains(char::is_whitespace),
            "whitespace in group ID"
        );
        let eligible = subsets
            .iter()
            .map(|s| s.is_none_or(|j| !matches!(row[j].trim(), "" | "NA")))
            .collect();
        samples.push(Sample {
            id: row[id].into(),
            group: row[g].into(),
            positive,
            eligible,
        });
    }
    ensure!(
        !samples.is_empty(),
        "no samples in the requested groups in {}. After exclusions, {labeled} samples have a 0/1 label in {} and {grouped} of them have a group in {}. Check trait_state_col, split_group_col and the selected groups",
        meta.path.display(),
        meta.trait_state_col,
        meta.split_group_col
    );
    Ok((samples, targets))
}

/// Read a TPM table directly without a disk cache.
pub fn expression(spec: &Tpm, samples: &[Sample]) -> Result<Expression> {
    read_tpm(spec, samples, 1)
}

fn read_tpm(spec: &Tpm, samples: &[Sample], threads: usize) -> Result<Expression> {
    let mut ids = samples.iter().map(|s| s.id.clone()).collect();
    read_selected(spec, threads, &mut ids, None)
}

/// For prediction, collect only the requested model columns. With no
/// sample list a prediction file defines its own order by first occurrence.
pub(crate) fn read_selected(
    spec: &Tpm,
    threads: usize,
    sample_ids: &mut Vec<String>,
    wanted: Option<&HashSet<&[u8]>>,
) -> Result<Expression> {
    stream::table(&spec.path, threads, |r| {
        parse_tpm(r, spec, sample_ids, wanted)
    })
}

fn parse_tpm(
    src: &mut dyn Read,
    spec: &Tpm,
    sample_ids: &mut Vec<String>,
    wanted: Option<&HashSet<&[u8]>>,
) -> Result<Expression> {
    let discover = sample_ids.is_empty() && wanted.is_some();
    ensure!(
        (discover || !sample_ids.is_empty()) && u32::try_from(sample_ids.len()).is_ok(),
        "invalid sample count"
    );
    let mut r = csv::ReaderBuilder::new()
        .delimiter(b'\t')
        .buffer_capacity(512 * 1024)
        .from_reader(src);
    let h = r.headers()?;
    let (s, g, v) = (
        configured_col(h, &spec.path, "sample_id_col", &spec.sample_id_col)?,
        configured_col(h, &spec.path, "orthogroup_col", &spec.orthogroup_col)?,
        configured_col(h, &spec.path, "value_col", &spec.value_col)?,
    );
    ensure!(s != g && s != v && g != v, "TPM columns must be distinct");
    let mut ids: HashMap<_, _> = sample_ids
        .iter()
        .enumerate()
        .map(|(i, s)| (s.as_bytes().to_vec(), i))
        .collect();
    let mut genes = HashMap::<Vec<u8>, usize>::new();
    let mut names = Vec::new();
    let mut pending = Vec::new();
    let mut scratch = vec![f64::NAN; sample_ids.len()];
    let mut seen = vec![false; sample_ids.len()];
    let mut last = Vec::new();
    let mut selected = None;
    let mut row = csv::ByteRecord::new();
    while r.read_byte_record(&mut row)? {
        // Cache negative lookups too. No sorting assumption.
        if last != row[s] || row[s].is_empty() {
            ensure!(!row[s].is_empty(), "empty TPM sample ID");
            last.clear();
            last.extend_from_slice(&row[s]);
            selected = ids.get(&row[s]).copied();
            if discover && selected.is_none() {
                let i = sample_ids.len();
                ensure!(i < u32::MAX as usize, "too many target samples");
                let id = std::str::from_utf8(&row[s])?;
                ensure!(!id.trim().is_empty(), "empty TPM sample ID");
                ids.insert(row[s].to_vec(), i);
                sample_ids.push(id.to_owned());
                seen.push(false);
                scratch.push(f64::NAN);
                selected = Some(i);
            }
            if let Some(i) = selected {
                seen[i] = true;
            }
        }
        let Some(i) = selected else { continue };
        if wanted.is_some_and(|names| !names.contains(&row[g])) {
            continue;
        }
        let j = match genes.get(&row[g]) {
            Some(&j) => j,
            None => {
                let j = genes.len();
                ensure!(!row[g].is_empty(), "empty orthogroup ID");
                genes.insert(row[g].to_vec(), j);
                names.push(std::str::from_utf8(&row[g])?.to_owned());
                pending.push(Pending::default());
                j
            }
        };
        let val = std::str::from_utf8(&row[v])?
            .parse::<f64>()
            .context("non-numeric TPM")?;
        ensure!(
            val.is_finite() && val >= 0.,
            "TPM must be finite and nonnegative"
        );
        pending[j].push(i, val, &mut scratch)?;
    }
    drop(genes);
    ensure!(
        !sample_ids.is_empty() && seen.iter().all(|&s| s),
        "missing expression for a requested sample"
    );
    let mut recorded = vec![0; sample_ids.len()];
    let columns = pending
        .into_iter()
        .map(|p| p.finish(&mut scratch, &mut recorded))
        .collect::<Result<Vec<_>>>()?;
    ensure!(
        wanted.is_some() || recorded.iter().all(|&n| n > 0),
        "missing expression for a requested sample"
    );
    Ok(Expression {
        names,
        columns,
        recorded,
    })
}
