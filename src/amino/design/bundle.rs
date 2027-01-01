//! Portable inference. Stream bounded batches, preserving the training
//! alphabet even for residues with zero slopes at an active site.
mod scoring;
use super::{AminoDesign, Site, importance::Slopes};
use crate::{
    amino::{Aggregation, Config, Store, views},
    contribution::{Local, Options, Values},
    final_fit::Evaluation,
    output::Reports,
    solver::sigmoid,
};
use anyhow::{Context, Result, ensure};
use sha2::{Digest, Sha256};
use std::{
    collections::{HashMap, HashSet},
    fs::{self, File},
    io::{self, BufReader, Read, Seek, SeekFrom, Write},
    path::Path,
};
use tempfile::NamedTempFile;

// Header, SHA-256 of the compressed stream, zstd payload. All integers (except
// tags) are little-endian u32 and all floating point values are binary64.
const MAGIC: &[u8; 8] = b"PRAAM002";
const V1: &[u8; 8] = b"PRAAM001";
const MAX_NAME: usize = 1 << 20;
fn aggregation(a: Aggregation) -> u8 {
    match a {
        Aggregation::AaFrequency => 0,
        Aggregation::TpmWeightedFrequency => 1,
    }
}
fn put_name(w: &mut impl Write, s: &str) -> Result<()> {
    ensure!(
        !s.is_empty() && s.len() <= MAX_NAME,
        "invalid model identifier"
    );
    w.write_all(&(s.len() as u32).to_le_bytes())?;
    w.write_all(s.as_bytes())?;
    Ok(())
}
fn digest(f: &mut File) -> Result<[u8; 32]> {
    let mut hash = Sha256::new();
    io::copy(f, &mut hash)?;
    Ok(hash.finalize().into())
}

pub(in crate::amino) struct Writer(zstd::stream::write::Encoder<'static, NamedTempFile>);
impl Writer {
    pub(in crate::amino) fn open(out: &Path, a: Aggregation) -> Result<Self> {
        let mut temp = NamedTempFile::new_in(out)?;
        temp.write_all(MAGIC)?;
        temp.write_all(&[0; 32])?;
        let mut enc = zstd::stream::write::Encoder::new(temp, 1)?;
        enc.write_all(&[aggregation(a)])?;
        Ok(Self(enc))
    }

    pub(in crate::amino) fn add(
        &mut self,
        id: usize,
        name: &str,
        intercept: f64,
        x: &AminoDesign<'_>,
        slopes: Slopes<'_>,
        means: &[f64],
    ) -> Result<()> {
        let w = &mut self.0;
        w.write_all(&[1])?;
        w.write_all(&u32::try_from(id)?.to_le_bytes())?;
        put_name(w, name)?;
        ensure!(intercept.is_finite(), "invalid intercept");
        w.write_all(&intercept.to_le_bytes())?;
        let mut block = vec![];
        for seg in &x.segments {
            if !slopes.covers(seg) {
                continue;
            }
            block.clear();
            for (idx, beta, active) in slopes.sites(seg) {
                if !active || idx.scale == 0. {
                    continue;
                }
                block.extend(u32::try_from(idx.position + 1)?.to_le_bytes());
                block.extend(idx.mask.to_le_bytes());
                for (a, &mu) in idx.residues().zip(&seg.means[idx.first..]) {
                    let b = beta[a] * idx.scale;
                    ensure!(mu.is_finite() && b.is_finite(), "invalid model weights");
                    block.extend(mu.to_le_bytes());
                    block.extend(b.to_le_bytes());
                }
            }
            if !block.is_empty() {
                let p = &x.store.profiles[seg.og];
                w.write_all(&[2])?;
                put_name(w, &p.orthogroup)?;
                w.write_all(&u32::try_from(p.sites)?.to_le_bytes())?;
                let mean = means[seg.og];
                ensure!(mean.is_finite(), "invalid negative reference");
                w.write_all(&mean.to_le_bytes())?;
                w.write_all(&block)?;
                w.write_all(&0u32.to_le_bytes())?;
            }
        }
        w.write_all(&[0])?;
        Ok(())
    }
    pub(in crate::amino) fn finish(mut self, out: &Path) -> Result<()> {
        self.0.write_all(&[0])?;
        let mut temp = self.0.finish()?;
        temp.seek(SeekFrom::Start(40))?;
        let hash = digest(temp.as_file_mut())?;
        temp.seek(SeekFrom::Start(8))?;
        temp.write_all(&hash)?;
        temp.as_file().sync_all()?;
        temp.persist_noclobber(out.join("model.prm"))?;
        Ok(())
    }
}

fn read<const N: usize>(r: &mut impl Read) -> Result<[u8; N]> {
    let mut buf = [0; N];
    r.read_exact(&mut buf)?;
    Ok(buf)
}
fn count(r: &mut impl Read) -> Result<usize> {
    Ok(u32::from_le_bytes(read(r)?) as usize)
}
fn number(r: &mut impl Read) -> Result<f64> {
    let x = f64::from_le_bytes(read(r)?);
    ensure!(x.is_finite(), "nonfinite model value");
    Ok(x)
}
fn name(r: &mut impl Read) -> Result<String> {
    let len = count(r)?;
    ensure!((1..=MAX_NAME).contains(&len), "invalid identifier length");
    let mut bytes = vec![0; len];
    r.read_exact(&mut bytes)?;
    Ok(String::from_utf8(bytes)?)
}
fn more(r: &mut impl Read, tag: u8) -> Result<bool> {
    let [t] = read(r)?;
    ensure!(t == 0 || t == tag, "invalid amino-acid model tag");
    Ok(t != 0)
}

fn open(model: &Path, a: Aggregation) -> Result<(impl Read + use<>, bool)> {
    let mut f = File::open(model)?;
    let magic = read::<8>(&mut f)?;
    ensure!(
        &magic == MAGIC || &magic == V1,
        "unsupported amino-acid model"
    );
    let expected = read::<32>(&mut f)?;
    ensure!(
        digest(&mut f)? == expected,
        "amino-acid model checksum mismatch"
    );
    f.seek(SeekFrom::Start(40))?;
    let mut r = BufReader::new(zstd::stream::read::Decoder::new(f)?);
    ensure!(
        read::<1>(&mut r)? == [aggregation(a)],
        "target aggregation differs from training"
    );
    Ok((r, &magic == MAGIC))
}

type ModelSite = (Site, [f64; 20]);

impl Slopes<'_> {
    fn covers(self, seg: &super::Segment) -> bool {
        let Slopes::Sparse(b) = self else {
            return true;
        };
        let k = b.partition_point(|&(j, _)| j < seg.first);
        b.get(k)
            .is_some_and(|&(j, _)| j < seg.first + seg.means.len())
    }
}

// Score a deletion or outer fit on the original target axis. The same bounded
// scoring panels as portable prediction avoid a target-by-site matrix.
pub(in crate::amino) fn outer_logits(
    slots: &[Option<usize>],
    n: usize,
    x: &AminoDesign<'_>,
    intercept: f64,
    slopes: Slopes<'_>,
) -> Result<Vec<f64>> {
    refit_logits(x.store, slots, n, x, intercept, slopes)
}

pub(in crate::amino) fn refit_logits(
    store: &Store,
    slots: &[Option<usize>],
    n: usize,
    x: &AminoDesign<'_>,
    intercept: f64,
    slopes: Slopes<'_>,
) -> Result<Vec<f64>> {
    let mut scorer = scoring::Scorer::new(store, slots, n, intercept, None);
    for seg in &x.segments {
        if !slopes.covers(seg) {
            continue;
        }
        let sites: Vec<_> = slopes
            .sites(seg)
            .filter_map(|(idx, mut beta, on)| {
                if !on || idx.scale == 0. {
                    return None;
                }
                for a in idx.residues() {
                    beta[a] *= idx.scale;
                }
                Some((idx.site(&seg.means), beta))
            })
            .collect();
        if !sites.is_empty() {
            scorer.push(Some(seg.og), seg.og, 0., sites)?;
        }
    }
    Ok(scorer.finish()?.0)
}

fn sites(r: &mut impl Read, width: usize) -> Result<Vec<ModelSite>> {
    let mut result = vec![];
    let mut previous = 0;
    loop {
        let pos = count(r)?;
        if pos == 0 {
            break;
        }
        ensure!(pos > previous && pos <= width, "invalid alignment position");
        previous = pos;
        let known = u32::from_le_bytes(read(r)?);
        ensure!(known > 0 && known < 1 << 20, "invalid residue mask");
        let mut s = Site {
            position: pos - 1,
            observed: 0,
            known,
            means: [0.; 20],
        };
        let mut beta = [0.; 20];
        for a in s.residues() {
            s.means[a] = number(r)?;
            beta[a] = number(r)?;
        }
        ensure!(
            s.means.iter().all(|&v| v >= 0.) && (s.means.iter().sum::<f64>() - 1.).abs() < 1e-8,
            "invalid training means"
        );
        result.push((s, beta));
    }
    ensure!(!result.is_empty(), "empty model OG");
    Ok(result)
}

fn profile_indices(store: &Store) -> HashMap<&str, usize> {
    store
        .profiles
        .iter()
        .enumerate()
        .map(|(i, p)| (p.orthogroup.as_str(), i))
        .collect()
}

struct ModelBlock {
    og: String,
    index: Option<usize>,
    mean: f64,
    block: Vec<ModelSite>,
}

fn read_block(
    r: &mut impl Read,
    has_reference: bool,
    store: &Store,
    ogs: &HashMap<&str, usize>,
    seen: &mut HashSet<String>,
) -> Result<ModelBlock> {
    let og = name(r)?;
    let width = count(r)?;
    let index = ogs.get(og.as_str());
    if let Some(&j) = index {
        ensure!(
            store.profiles[j].sites == width as u64,
            "alignment width differs from training for {og}"
        );
    }
    ensure!(seen.insert(og.clone()), "duplicate model OG");
    let mean = if has_reference { number(r)? } else { 0. };
    let block = sites(r, width)?;
    Ok(ModelBlock {
        og,
        index: index.copied(),
        mean,
        block,
    })
}

pub(in crate::amino) fn validate_targets(
    model: &Path,
    aggregation: Aggregation,
    store: &Store,
) -> Result<()> {
    let (mut r, reference) = open(model, aggregation)?;
    let ogs = profile_indices(store);
    let mut n = 0;
    while more(&mut r, 1)? {
        n += 1;
        ensure!(count(&mut r)? == n, "invalid model ID");
        let condition = name(&mut r)?;
        number(&mut r)?;
        let mut seen = HashSet::new();
        let mut any = false;
        while more(&mut r, 2)? {
            let item = read_block(&mut r, reference, store, &ogs, &mut seen)?;
            any |= item.index.is_some();
        }
        ensure!(any || seen.is_empty(), "no model OGs found for {condition}");
    }
    ensure!(n > 0, "empty amino-acid model");
    Ok(())
}

fn score(
    r: &mut impl Read,
    has_reference: bool,
    store: &Store,
    out: Reports<'_>,
    mut evaluation: Option<Evaluation<'_>>,
    opts: Options,
) -> Result<()> {
    let ogs = profile_indices(store);
    let mut slots = vec![None; store.samples.len()];
    let ids = if let Some(targets) = evaluation.as_ref().map(|v| v.targets) {
        let axis: HashMap<_, _> = store
            .samples
            .iter()
            .enumerate()
            .map(|(i, s)| (s, i))
            .collect();
        let mut w = out.writer("targets.tsv")?;
        w.write_record(["sample_id", "pool", "true_label"])?;
        for (i, t) in targets.iter().enumerate() {
            slots[*axis.get(&t.id).context("target metadata changed")?] = Some(i);
            w.serialize((&t.id, t.pool, t.label.map(u8::from)))?;
        }
        w.flush()?;
        targets.iter().map(|t| &t.id).collect::<Vec<_>>()
    } else {
        let mut ids = Vec::new();
        for (slot, id) in slots.iter_mut().zip(&store.samples) {
            if !store.excluded.contains(id) {
                *slot = Some(ids.len());
                ids.push(id);
            }
        }
        ids
    };
    let mut w = out.writer("prediction.tsv")?;
    w.write_record([
        "condition",
        "model_id",
        "sample_id",
        "prob",
        "pred_label_fixed_threshold",
        "logit",
        "model_sites",
        "supported_sites",
        "partial_sites",
        "novel_only_sites",
        "missing_sites",
    ])?;
    let mut coverage = out.writer("coverage.tsv")?;
    coverage.write_record([
        "condition",
        "model_id",
        "model_ogs",
        "matched_ogs",
        "model_sites",
        "matched_sites",
        "n_samples",
        "samples_without_support",
    ])?;
    let mut local = Local::open_for_model(out, opts, "prediction_", has_reference)?;
    let mut n = 0;
    while more(r, 1)? {
        n += 1;
        ensure!(count(r)? == n, "invalid model ID");
        let condition = name(r)?;
        let z = number(r)?;
        let mut details = opts.local().then(|| Values::new(opts, ids.len()));
        let mut scorer = scoring::Scorer::new(store, &slots, ids.len(), z, details.as_mut());
        let mut seen = HashSet::new();
        // Use the model axis for rankings even if target alignments are absent.
        let mut names = vec![];
        let (mut total, mut matched, mut present) = (0, 0, 0);
        while more(r, 2)? {
            let ModelBlock {
                og,
                index,
                mean,
                block,
            } = read_block(r, has_reference, store, &ogs, &mut seen)?;
            total += block.len();
            if index.is_some() {
                matched += 1;
                present += block.len();
            }
            scorer.push(index, names.len(), mean, block)?;
            names.push(og);
        }
        let (logits, counts) = scorer.finish()?;
        ensure!(
            matched > 0 || seen.is_empty(),
            "no model OGs found for {condition}"
        );
        let empty = counts.iter().filter(|p| p.supported == 0).count();
        if empty > 0 && total > 0 {
            crate::workflow::warning!(
                "Warning: {condition} model {n} has {empty} targets without supported residues"
            );
        }
        coverage.serialize((
            &condition,
            n,
            seen.len(),
            matched,
            total,
            present,
            ids.len(),
            empty,
        ))?;
        if let Some(e) = &mut evaluation {
            e.record(&condition, &logits)?;
        }
        if let (Some(t), Some(v)) = (&mut local, &details) {
            for (i, (id, &logit)) in ids.iter().zip(&logits).enumerate() {
                t.sample((&condition, "", id, Some(n)), v, i, z, logit, |j| &names[j])?;
            }
        }
        for ((id, z), p) in ids.iter().zip(logits).zip(counts) {
            ensure!(z.is_finite(), "nonfinite prediction");
            let prob = sigmoid(z);
            w.serialize((
                &condition,
                n,
                id,
                prob,
                u8::from(prob >= 0.5),
                z,
                total,
                p.supported,
                p.partial,
                p.novel,
                total - p.supported - p.novel,
            ))?;
        }
    }
    ensure!(
        n > 0 && r.read(&mut [0])? == 0,
        "empty or trailing model data"
    );
    w.flush()?;
    coverage.flush()?;
    if let Some(t) = &mut local {
        t.flush()?;
    }
    Ok(())
}

pub(in crate::amino) fn automatic<C: Sync>(
    c: &Config<C>,
    store: Store,
    out: Reports<'_>,
    sites: Option<super::importance::SelectedSites>,
    evaluation: Evaluation<'_>,
) -> Result<()> {
    let (mut r, has_reference) = open(
        &out.path.join("model.prm"),
        c.dataset.amino_acid.aggregation,
    )?;
    rayon::ThreadPoolBuilder::new()
        .num_threads(c.threads)
        .build()?
        .install(|| {
            score(
                &mut r,
                has_reference,
                &store,
                out,
                Some(evaluation),
                c.contributions(false),
            )
        })?;
    if let Some(keys) = sites {
        store.evidence_sites(c, out, false, keys)?;
    }
    Ok(())
}

pub fn predict(file: &Path, model: &Path, out: &Path) -> Result<()> {
    predict_config(Config::preparation(file)?, model, out, 0)
}

pub(in crate::amino) fn predict_config<C: Sync>(
    c: Config<C>,
    model: &Path,
    out: &Path,
    top: usize,
) -> Result<()> {
    ensure!(
        c.split.is_none() && c.profile_samples.is_none(),
        "predict takes target inputs only"
    );
    let (mut r, has_reference) = open(model, c.dataset.amino_acid.aggregation)?;
    let store = Store::load_inputs(&c, views::Requests::new(), crate::amino::InputUse::Scoring)?;
    if let Some(parent) = out.parent() {
        fs::create_dir_all(parent)?
    }
    fs::create_dir(out)?;
    let reports = Reports {
        path: out,
        compression: c.output_compression,
    };
    if let Some(t) =
        crate::workflow::phylogeny::features::Features::for_prediction(reports, model, top, true)?
    {
        store.tree_features(&c, t)?;
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(c.threads)
        .build()?
        .install(|| {
            score(
                &mut r,
                has_reference,
                &store,
                Reports {
                    path: out,
                    compression: c.output_compression,
                },
                None,
                c.contributions(false),
            )
        })
}
