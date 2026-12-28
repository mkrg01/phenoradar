use crate::{
    config::{Split, Strategy, Study},
    data::Sample,
};
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::collections::{BTreeMap, HashSet};

#[derive(Clone, Debug, PartialEq)]
pub struct Fold {
    pub id: String,
    pub training: Vec<String>,
    pub validation: Vec<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Row {
    fold_id: String,
    training_group_ids: String,
    validation_group_ids: String,
}

fn groups(field: &str) -> Vec<String> {
    field.split_whitespace().map(str::to_owned).collect()
}

pub fn plan(split: &Split) -> Result<Vec<Fold>> {
    let mut folds = Vec::new();
    match split {
        Split::Logo {} | Split::GroupKfold { .. } | Split::StratifiedGroupKfold { .. } => {
            return Ok(folds);
        }
        Split::FixedHoldout {
            training_group_ids,
            validation_group_ids,
        } => folds.push(Fold {
            id: "1".into(),
            training: training_group_ids.clone(),
            validation: validation_group_ids.clone(),
        }),
        Split::Plan { path } => {
            let mut reader = crate::data::metadata_reader(path)
                .with_context(|| format!("open split plan {}", path.display()))?;
            for entry in reader.deserialize::<Row>() {
                let r = entry?;
                folds.push(Fold {
                    id: r.fold_id,
                    training: groups(&r.training_group_ids),
                    validation: groups(&r.validation_group_ids),
                });
            }
        }
    }
    ensure!(!folds.is_empty(), "empty split plan");
    let mut ids = HashSet::new();
    for fold in &mut folds {
        ensure!(
            !fold.id.trim().is_empty() && ids.insert(&fold.id),
            "empty or duplicate fold ID"
        );
        ensure!(
            !fold.training.is_empty() && !fold.validation.is_empty(),
            "empty group list in {}",
            fold.id
        );
        fold.training.sort();
        fold.validation.sort();
        let mut seen = HashSet::new();
        for g in fold.training.iter().chain(&fold.validation) {
            ensure!(
                !g.is_empty() && !g.contains(char::is_whitespace) && seen.insert(g),
                "empty, overlapping or duplicated group in fold {}",
                fold.id
            );
        }
    }
    Ok(folds)
}

/// Resolve only the annotated groups requested in the plan. A validation group
/// always includes every labeled member, independent of the training subset.
pub fn group_rows(samples: &[Sample], folds: &[Fold]) -> Result<BTreeMap<String, Vec<usize>>> {
    let mut rows = BTreeMap::<String, Vec<usize>>::new();
    for (i, s) in samples.iter().enumerate() {
        rows.entry(s.group.clone()).or_default().push(i);
    }
    for f in folds {
        for group in f.training.iter().chain(&f.validation) {
            rows.get(group)
                .with_context(|| format!("no labeled samples for group {group}"))?;
        }
    }
    Ok(rows)
}

/// Only groups used for training may enter final selection and refitting.
/// An empty plan means an automatic split over all labeled groups.
pub(crate) fn final_training(
    samples: &mut Vec<Sample>,
    targets: &mut Vec<crate::data::Target>,
    folds: &[Fold],
    predict: bool,
) -> std::collections::BTreeSet<String> {
    use crate::data::Target;
    use std::collections::BTreeSet;
    let groups: BTreeSet<_> = if folds.is_empty() {
        samples.iter().map(|s| s.group.clone()).collect()
    } else {
        folds
            .iter()
            .flat_map(|f| f.training.iter().cloned())
            .collect()
    };
    samples.retain(|s| {
        if groups.contains(&s.group) {
            return true;
        }
        if predict {
            targets.push(Target {
                id: s.id.clone(),
                label: Some(s.positive),
                pool: "holdout",
            });
        }
        false
    });
    groups
}

pub(crate) mod shuffle;

pub type Counts = BTreeMap<String, [usize; 2]>;

pub fn outer(split: &Split, samples: &[Sample]) -> Result<Vec<Fold>> {
    let mut sizes = Counts::new();
    for s in samples {
        sizes.entry(s.group.clone()).or_default()[usize::from(s.positive)] += 1;
    }
    match *split {
        Split::Logo {} => grouped(sizes, Strategy::Logo, 0, 0),
        Split::GroupKfold { n_splits } => grouped(sizes, Strategy::GroupKfold, n_splits, 0),
        Split::StratifiedGroupKfold { n_splits, seed } => {
            grouped(sizes, Strategy::StratifiedGroupKfold, n_splits, seed)
        }
        _ => anyhow::bail!("expected automatic split"),
    }
}

// Assign the next group to minimize mean population SD of per-state
// fractions across validation folds. Break near ties by fold size.
fn destination(totals: [usize; 2], bins: &[[usize; 2]], add: [usize; 2]) -> usize {
    let mut best = f64::INFINITY;
    let mut size = usize::MAX;
    let mut index = 0;
    let n = bins.len() as f64;
    for (j, bin) in bins.iter().enumerate() {
        let mut score = 0.;
        for y in 0..2 {
            let fractions = bins
                .iter()
                .enumerate()
                .map(|(i, b)| (b[y] + if i == j { add[y] } else { 0 }) as f64 / totals[y] as f64);
            let mean = fractions.clone().sum::<f64>() / n;
            score += 0.5 * (fractions.map(|x| (x - mean).powi(2)).sum::<f64>() / n).sqrt();
        }
        let count = bin[0] + bin[1];
        if score < best || ((score - best).abs() <= 1e-8 + 1e-5 * best && count < size) {
            best = score;
            size = count;
            index = j;
        }
    }
    index
}

pub fn grouped(sizes: Counts, strategy: Strategy, k: usize, seed: u32) -> Result<Vec<Fold>> {
    let groups: Vec<_> = sizes.keys().cloned().collect();
    let k = if strategy == Strategy::Logo {
        groups.len()
    } else {
        k
    };
    ensure!(
        (2..=groups.len()).contains(&k),
        "need 2 to {} folds, got {k}",
        groups.len()
    );
    let mut validation = vec![Vec::new(); k];
    if strategy == Strategy::Logo {
        for (bin, id) in validation.iter_mut().zip(&groups) {
            bin.push(id.clone());
        }
    } else {
        let mut order: Vec<_> = sizes.into_iter().collect();
        let stratify = strategy == Strategy::StratifiedGroupKfold;
        let mut totals = [0; 2];
        if stratify {
            for (_, [a, b]) in &order {
                totals[0] += a;
                totals[1] += b;
            }
            ensure!(!totals.contains(&0), "stratification requires both labels");
            shuffle::shuffle(&mut order, seed);
            order.sort_by_key(|(_, [a, b])| std::cmp::Reverse(a.abs_diff(*b)));
        } else {
            order.sort_by_key(|(_, [a, b])| std::cmp::Reverse(a + b));
        }
        let mut bins = vec![[0usize; 2]; k];
        for (id, add) in order {
            let j = if stratify {
                destination(totals, &bins, add)
            } else {
                (0..k).min_by_key(|&j| bins[j][0] + bins[j][1]).unwrap()
            };
            bins[j][0] += add[0];
            bins[j][1] += add[1];
            validation[j].push(id);
        }
    }
    validation
        .into_iter()
        .enumerate()
        .map(|(i, mut validation)| {
            ensure!(
                !validation.is_empty(),
                "empty validation fold, reduce n_splits"
            );
            validation.sort();
            let training = groups
                .iter()
                .filter(|g| validation.binary_search(g).is_err())
                .cloned()
                .collect();
            Ok(Fold {
                id: (i + 1).to_string(),
                training,
                validation,
            })
        })
        .collect()
}

/// Identical training groups can share a refit. Every requested validation
/// partition still has its own prediction rows and performance metrics.
pub(crate) fn training_jobs(folds: &[Fold]) -> Vec<(&[String], Vec<usize>)> {
    let mut jobs = BTreeMap::<&[String], Vec<usize>>::new();
    for (i, f) in folds.iter().enumerate() {
        jobs.entry(&f.training).or_default().push(i);
    }
    jobs.into_iter().collect()
}

pub struct Coordinate {
    pub outer_id: String,
    pub repeat: usize,
    pub count: Option<usize>,
}

pub fn expand(base: Vec<Fold>, study: &Study) -> Result<(Vec<Fold>, Vec<Coordinate>)> {
    use sha2::{Digest, Sha256};
    if study.training_group_counts.is_empty() {
        let coords = base
            .iter()
            .map(|f| Coordinate {
                outer_id: f.id.clone(),
                repeat: 1,
                count: None,
            })
            .collect();
        return Ok((base, coords));
    }
    let mut folds = vec![];
    let mut coords = vec![];
    for repeat in 1..=study.repeats {
        let mut rank = BTreeMap::new();
        for f in &base {
            let mut ordered = f.training.clone();
            for g in &ordered {
                rank.entry(g.clone()).or_insert_with(|| {
                    let key = format!("{}|training_group_subset|{repeat}|{g}", study.seed);
                    let hash = Sha256::digest(key);
                    u64::from_be_bytes(hash[..8].try_into().unwrap()) % 2147483647
                });
            }
            // Base IDs are sorted, so rank ties are resolved lexicographically.
            ordered.sort_by_key(|g| rank[g]);
            for &k in &study.training_group_counts {
                ensure!(
                    k <= ordered.len(),
                    "requested {k} training groups but fold {} has {}",
                    f.id,
                    ordered.len()
                );
                let mut training = ordered[..k].to_vec();
                training.sort();
                folds.push(Fold {
                    id: format!("{k}-{repeat}-{}", f.id),
                    training,
                    validation: f.validation.clone(),
                });
                coords.push(Coordinate {
                    outer_id: f.id.clone(),
                    repeat,
                    count: Some(k),
                });
            }
        }
    }
    Ok((folds, coords))
}
