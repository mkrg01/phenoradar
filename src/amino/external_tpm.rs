//! Compatibility with the separate per-copy table in older datasets.
//! Only explicit sequence_tpm_path settings use this two-pass join.
use super::{
    cache::{Entry, Weights},
    input::{Alignment, Axis},
};
use crate::data::{col, stream};
use anyhow::{Context, Result, bail, ensure};
use rayon::prelude::*;
use std::{collections::HashMap, path::Path};

pub(super) type Requests = Vec<HashMap<Box<str>, f64>>;

pub(super) fn prepare<'a>(
    entries: impl Iterator<Item = &'a Entry>,
    axis: &Axis<'_>,
    path: Option<&Path>,
    threads: usize,
) -> Result<Requests> {
    let Some(path) = path else { return Ok(vec![]) };
    let missing: Vec<_> = entries.filter(|e| e.load_weights().is_err()).collect();
    if missing.is_empty() {
        return Ok(vec![]);
    }
    let mut requests = Requests::new();
    requests.resize_with(axis.len(), Default::default);
    // Bound resident alignments and deduplicate keys shared across OGs.
    for batch in missing.chunks(threads) {
        let inputs = batch
            .par_iter()
            .map(|e| e.alignment(axis))
            .collect::<Result<Vec<_>>>()?;
        for a in inputs {
            for r in a.records {
                requests[r.row as usize].insert(r.id, f64::NAN);
            }
        }
    }
    match_tpm(path, axis, &mut requests, threads)
        .with_context(|| format!("read {}", path.display()))?;
    Ok(requests)
}

pub(super) fn apply(entry: &Entry, a: &mut Alignment, requests: &Requests) -> Result<()> {
    let Weights::Table(file) = &entry.weights else {
        return Ok(());
    };
    let values = if let Ok(values) = entry.load_weights() {
        values
    } else {
        let mut values = Vec::with_capacity(a.records.len());
        for r in &a.records {
            values.push(
                *requests
                    .get(r.row as usize)
                    .and_then(|m| m.get(&r.id))
                    .context("TPM cache changed, retry")?,
            );
        }
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        file.store(&[&bytes])?;
        values
    };
    ensure!(values.len() == a.records.len(), "invalid weight cache");
    a.tpm = Some(values);
    Ok(())
}

// Only keep requested keys. A key can serve several OGs. Unrelated TPM
// rows are skipped before number parsing or any string allocation.
fn match_tpm(path: &Path, axis: &Axis<'_>, requests: &mut Requests, threads: usize) -> Result<()> {
    stream::table(path, threads, |r| {
        let mut reader = csv::ReaderBuilder::new()
            .delimiter(b'\t')
            .buffer_capacity(512 * 1024)
            .from_reader(r);
        let h = reader.headers()?;
        let (s, g, v) = (col(h, "species")?, col(h, "sequence_id")?, col(h, "tpm")?);
        let mut row = csv::ByteRecord::new();
        let mut previous = Vec::new();
        let mut sample = None;
        while reader.read_byte_record(&mut row)? {
            if row[s] != previous {
                previous.clear();
                previous.extend_from_slice(&row[s]);
                sample = axis.get(std::str::from_utf8(&row[s])?).copied();
            }
            let Some(i) = sample else { continue };
            let genes = &mut requests[i as usize];
            if genes.is_empty() {
                continue;
            }
            let gene = std::str::from_utf8(&row[g])?;
            let Some(weight) = genes.get_mut(gene) else {
                continue;
            };
            ensure!(weight.is_nan(), "duplicate sequence TPM for {gene}");
            let tpm = std::str::from_utf8(&row[v])?
                .trim()
                .parse::<f64>()
                .with_context(|| format!("invalid TPM for {gene}"))?;
            ensure!(tpm.is_finite() && tpm >= 0., "invalid TPM for {gene}");
            *weight = tpm;
        }
        Ok(())
    })?;
    for genes in requests {
        if let Some((id, _)) = genes.iter().find(|(_, v)| v.is_nan()) {
            bail!("missing sequence TPM for {id}");
        }
    }
    Ok(())
}
