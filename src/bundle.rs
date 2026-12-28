//! Versioned, self-contained expression models. The payload is a stream of
//! tagged TSV records using round-trip decimal floats. No training rows or
//! executable objects are needed to apply it.
use crate::{
    contribution::{Options, Values},
    data::Expression,
    features::{self, Training},
    matrix::Design,
    solver::Model,
};
use anyhow::{Context, Result, ensure};
use faer::Mat;
use rayon::prelude::*;
use sha2::{Digest, Sha256};
use std::{
    collections::{HashMap, HashSet},
    fs,
    io::Write,
    path::Path,
};
use tempfile::NamedTempFile;

const MAGIC: &[u8; 8] = b"PRRDG002";
const V1: &[u8; 8] = b"PRRDG001";

#[derive(PartialEq)]
struct Og {
    name: String,
    low: f64,
    high: f64,
    scale: f64,
}

pub(crate) struct Saved {
    pub name: String,
    lambda: f64,
    q: f64,
    clip: bool,
    pub intercept: f64,
    columns: Vec<Og>,
    beta: Vec<f64>,
    pub reference: Option<Vec<f64>>,
}

impl Saved {
    pub fn from_fit(
        name: &str,
        lambda: f64,
        data: &Expression,
        fit: &Training,
        model: &Model,
        reference: Option<Vec<f64>>,
    ) -> Self {
        let t = &fit.transform;
        let columns = t
            .features
            .iter()
            .map(|f| Og {
                name: data.names[f.index].clone(),
                low: f.low,
                high: f.high,
                scale: f.scale,
            })
            .collect();
        Self {
            name: name.into(),
            lambda,
            q: t.q,
            clip: t.clip,
            intercept: model.intercept,
            columns,
            beta: model.beta.clone(),
            reference,
        }
    }

    pub fn gene(&self, i: usize) -> &str {
        &self.columns[i].name
    }
    pub fn genes(&self) -> impl Iterator<Item = &str> {
        self.columns.iter().map(|f| f.name.as_str())
    }

    /// Match by OG name and retain the training order for all reductions.
    /// An unreported TPM enters as zero *before* training-range clipping.
    fn predict_group(
        &self,
        data: &Expression,
        models: &[&Self],
        top: usize,
    ) -> Result<Vec<Prediction>> {
        let index: HashMap<_, _> = data
            .names
            .iter()
            .enumerate()
            .map(|(i, s)| (s.as_str(), i))
            .collect();
        let aligned: Vec<_> = self
            .genes()
            .map(|id| index.get(id).map(|&j| &data.columns[j]))
            .collect();
        let matched = aligned.iter().flatten().count();
        ensure!(
            matched > 0 || aligned.is_empty(),
            "no model OGs found in the target TPMs for {}",
            self.name
        );
        let n = data.recorded.len();
        let mut outputs: Vec<_> = models.iter().map(|_| Vec::with_capacity(n)).collect();
        let options = Options::expression(top);
        let mut contributions: Vec<_> = models
            .iter()
            .map(|_| options.local().then(|| Values::new(options, 0)))
            .collect();
        let mut observed = vec![0usize; n];
        // Keep the dense scoring workspace near 16 MiB even for wide models.
        let batch = (2_000_000 / aligned.len().max(1)).clamp(1, 1024);
        let workers = rayon::current_num_threads();
        for (block, rows) in observed.chunks_mut(batch).enumerate() {
            // Partition a single workspace across workers. Each row still
            // visits all OGs in training order, including unreported TPMs.
            let width = rows.len().div_ceil(workers);
            let parts: Vec<_> = rows
                .par_chunks_mut(width)
                .enumerate()
                .map(|(k, counts)| {
                    let start = block * batch + k * width;
                    let mut x = Mat::from_fn(counts.len(), aligned.len(), |i, j| {
                        let f = &self.columns[j];
                        let tpm = aligned[j].map_or(0., |col| {
                            let v = col[start + i];
                            if v > 0. || col.is_recorded(start + i) {
                                counts[i] += 1;
                            }
                            v
                        });
                        features::scaled(tpm, self.q, self.clip, f.low, f.high, f.scale)
                    });
                    features::normalize(&mut x);
                    models
                        .iter()
                        .map(|m| {
                            let logits = x.mul(&m.beta);
                            let part = options.local().then(|| {
                                let mut values = Values::new(options, x.nrows());
                                values.expression(
                                    &x,
                                    &m.beta,
                                    0..x.ncols(),
                                    m.reference.as_deref().unwrap_or_default(),
                                    |j, i| aligned[j].is_some_and(|col| col.is_recorded(start + i)),
                                );
                                values
                            });
                            (logits, part)
                        })
                        .collect::<Vec<_>>()
                })
                .collect();
            for part in parts {
                for (((logits, model), all), (values, part)) in outputs
                    .iter_mut()
                    .zip(models)
                    .zip(&mut contributions)
                    .zip(part)
                {
                    if let (Some(dst), Some(v)) = (all, part) {
                        dst.append(v);
                    }
                    logits.extend(values.into_iter().map(|v| v + model.intercept));
                }
            }
        }
        let observed: std::sync::Arc<[usize]> = observed.into();
        outputs
            .into_iter()
            .zip(contributions)
            .map(|(logits, contributions)| {
                ensure!(
                    logits.iter().all(|z| z.is_finite()),
                    "nonfinite prediction for {}",
                    self.name
                );
                Ok(Prediction {
                    contributions,
                    logits,
                    observed: observed.clone(),
                    matched,
                    width: self.columns.len(),
                })
            })
            .collect()
    }

    fn same_transform(&self, other: &Self) -> bool {
        self.q == other.q && self.clip == other.clip && self.columns == other.columns
    }
}

// Reuse each normalized panel for every matching model, including
// nonadjacent conditions. Emit results in the original condition order.
pub(crate) fn predict(
    models: &[Saved],
    data: &Expression,
    top: usize,
    mut emit: impl FnMut(&Saved, Prediction) -> Result<()>,
) -> Result<()> {
    let mut pending: Vec<Option<Prediction>> = (0..models.len()).map(|_| None).collect();
    for (i, model) in models.iter().enumerate() {
        if pending[i].is_none() {
            let group: Vec<_> = (i..models.len())
                .filter(|&j| j == i || model.same_transform(&models[j]))
                .collect();
            let batch: Vec<_> = group.iter().map(|&j| &models[j]).collect();
            for (j, p) in group
                .into_iter()
                .zip(model.predict_group(data, &batch, top)?)
            {
                pending[j] = Some(p);
            }
        }
        emit(model, pending[i].take().unwrap())?;
    }
    Ok(())
}

pub(crate) struct Prediction {
    pub contributions: Option<Values>,
    pub logits: Vec<f64>,
    pub observed: std::sync::Arc<[usize]>,
    pub matched: usize,
    pub width: usize,
}

pub(crate) fn save(path: &Path, models: &[Saved]) -> Result<()> {
    ensure!(!models.is_empty(), "no fitted models to save");
    let mut w = csv::WriterBuilder::new()
        .delimiter(b'\t')
        .flexible(true)
        .from_writer(Vec::new());
    for m in models {
        w.serialize((
            "model",
            &m.name,
            m.lambda,
            m.q,
            m.clip,
            m.intercept,
            m.columns.len(),
        ))?;
        let means = m.reference.as_ref().context("missing training reference")?;
        ensure!(
            means.len() == m.columns.len() && means.iter().all(|v| v.is_finite()),
            "invalid negative reference"
        );
        for ((og, beta), mean) in m.columns.iter().zip(&m.beta).zip(means) {
            w.serialize(("og", &og.name, og.low, og.high, og.scale, beta, mean))?;
        }
    }
    let payload = w.into_inner()?;
    let mut file = NamedTempFile::new_in(path.parent().unwrap_or(Path::new(".")))?;
    file.write_all(MAGIC)?;
    file.write_all(&Sha256::digest(&payload))?;
    file.write_all(&payload)?;
    file.as_file().sync_all()?;
    file.persist_noclobber(path)?;
    Ok(())
}

pub(crate) fn load(path: &Path) -> Result<Vec<Saved>> {
    let raw = fs::read(path).with_context(|| format!("open model {}", path.display()))?;
    ensure!(
        raw.len() > 40 && (raw.starts_with(MAGIC) || raw.starts_with(V1)),
        "unsupported or truncated model file"
    );
    let payload = &raw[40..];
    ensure!(
        Sha256::digest(payload)[..] == raw[8..40],
        "model checksum mismatch"
    );
    let mut reader = csv::ReaderBuilder::new()
        .delimiter(b'\t')
        .flexible(true)
        .has_headers(false)
        .from_reader(payload);
    let mut records = reader.records();
    let mut models = vec![];
    let mut seen = HashSet::new();
    while let Some(row) = records.next() {
        let row = row?;
        ensure!(row.len() == 7 && &row[0] == "model", "invalid model header");
        let (_, name, lambda, q, clip, intercept, n): (&str, String, f64, f64, bool, f64, usize) =
            row.deserialize(None)?;
        ensure!(
            !name.trim().is_empty() && seen.insert(name.clone()),
            "invalid or duplicate condition"
        );
        ensure!(
            q.is_finite() && q > 0. && lambda.is_finite() && lambda > 0. && intercept.is_finite(),
            "invalid model parameters"
        );
        let mut reference = raw.starts_with(MAGIC).then(Vec::new);
        let mut columns = vec![];
        let mut beta = vec![];
        let mut names = HashSet::new();
        for _ in 0..n {
            let row = records.next().context("incomplete model")??;
            ensure!(
                row.len() == 6 + usize::from(reference.is_some()) && &row[0] == "og",
                "invalid model OG record"
            );
            if let Some(means) = &mut reference {
                let mean: f64 = row[6].parse()?;
                ensure!(mean.is_finite(), "nonfinite model OG reference");
                means.push(mean);
            }
            let (_, gene, low, high, scale, b): (&str, String, f64, f64, f64, f64) =
                row.deserialize(None)?;
            ensure!(
                !gene.is_empty() && names.insert(gene.clone()),
                "invalid or duplicate OG"
            );
            ensure!(
                0. <= low
                    && low <= high
                    && high.is_finite()
                    && scale.is_finite()
                    && scale > 0.
                    && b.is_finite(),
                "invalid model OG parameters"
            );
            columns.push(Og {
                name: gene,
                low,
                high,
                scale,
            });
            beta.push(b);
        }
        models.push(Saved {
            name,
            lambda,
            q,
            clip,
            intercept,
            columns,
            beta,
            reference,
        });
    }
    ensure!(!models.is_empty(), "empty model file");
    Ok(models)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{config::Tpm, data::read_selected};
    use std::sync::Arc;

    #[test]
    fn predictions_reuse_only_identical_panels_in_original_order() {
        let spec = Tpm {
            path: "examples/new_tpm.tsv".into(),
            sample_id_col: "species".into(),
            orthogroup_col: "orthogroup".into(),
            value_col: "tpm".into(),
        };
        let wanted = HashSet::from([&b"down"[..], &b"up"[..]]);
        let data = read_selected(&spec, 1, &mut vec![], Some(&wanted)).unwrap();
        let make = |name: &str, b, q, clip, scale| Saved {
            name: name.into(),
            lambda: 1.,
            q,
            clip,
            intercept: b,
            columns: vec![
                Og {
                    name: "up".into(),
                    low: 0.,
                    high: 1.,
                    scale,
                },
                Og {
                    name: "down".into(),
                    low: 0.,
                    high: 1.,
                    scale: 1.,
                },
            ],
            beta: vec![b, 1.],
            reference: Some(vec![0., 1.]),
        };
        let models = [
            make("a", 1., 1., true, 1.),
            make("b", 1., 2., true, 1.),
            make("c", 2., 1., true, 1.),
            make("d", 1., 1., false, 1.),
            make("e", 1., 1., true, 0.3),
        ];
        let mut all = vec![];
        predict(&models, &data, 0, |model, prediction| {
            let i = all.len();
            assert_eq!(model.name, models[i].name);
            let direct = model.predict_group(&data, &[model], 0)?.remove(0);
            assert_eq!(prediction.logits, direct.logits);
            assert_eq!(prediction.observed, direct.observed);
            all.push(prediction.observed);
            Ok(())
        })
        .unwrap();
        assert_eq!(all.len(), models.len());
        for i in 1..all.len() {
            assert_eq!(Arc::ptr_eq(&all[0], &all[i]), i == 2);
        }
    }
}
