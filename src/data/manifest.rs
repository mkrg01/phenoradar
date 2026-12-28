//! One row per input sample and condition. Count assignments in the actual
//! outer plan (including repeats), not every inner fit or deletion refit.
use super::{Sample, Target, col, exclusions, metadata_reader};
use crate::{config::Metadata, output::Reports, split::Fold};
use anyhow::Result;
use std::collections::HashMap;

pub(crate) fn write_manifest<'a>(
    out: Reports<'_>,
    meta: &Metadata,
    conditions: impl Iterator<Item = &'a str>,
    samples: &[Sample],
    folds: &[Fold],
    targets: Option<&[Target]>,
) -> Result<()> {
    let explicit = exclusions(&meta.path, &meta.sample_id_col, meta.exclude_col.as_deref())?;
    let members: HashMap<_, _> = samples.iter().map(|s| (s.id.as_str(), s)).collect();
    let outputs: HashMap<_, _> = targets
        .unwrap_or_default()
        .iter()
        .map(|t| (t.id.as_str(), t.pool))
        .collect();
    let mut counts = HashMap::<&str, (usize, usize)>::new();
    for fold in folds {
        for g in &fold.training {
            counts.entry(g).or_default().0 += 1;
        }
        for g in &fold.validation {
            counts.entry(g).or_default().1 += 1;
        }
    }
    let names: Vec<_> = conditions.collect();
    if targets.is_none() && folds.iter().any(|f| !f.validation.is_empty()) {
        diagnostics(out, &names, samples, folds)?;
    }
    let mut w = out.writer("split_manifest.tsv")?;
    w.write_record([
        "condition",
        "sample_id",
        "group_id",
        "trait_state",
        "pool",
        "n_train",
        "n_validation",
        "reason",
    ])?;
    let mut r = metadata_reader(&meta.path)?;
    let h = r.headers()?;
    let id = col(h, &meta.sample_id_col)?;
    let group = col(h, &meta.split_group_col)?;
    let state = col(h, &meta.trait_state_col)?;
    for row in r.records() {
        let row = row?;
        let key = &row[id];
        let g = &row[group];
        let label = row[state].trim();
        for (i, name) in names.iter().enumerate() {
            let (pool, nt, nv, why) = if explicit.contains(key) {
                ("excluded", 0, 0, "exclude_col")
            } else if let Some(&pool) = outputs.get(key) {
                (pool, 0, 0, "")
            } else if let Some(s) = members.get(key) {
                let (train, val) = counts.get(g).copied().unwrap_or_default();
                let restricted = train > 0 && !s.eligible[i];
                let train = if restricted { 0 } else { train };
                let role = match (train > 0, val > 0) {
                    (true, true) => "training_validation",
                    (true, false) => "train",
                    (false, true) => "validation",
                    (false, false) => "unused",
                };
                let why = if restricted {
                    "training_subset"
                } else if train + val == 0 {
                    "not_sampled"
                } else {
                    ""
                };
                (role, train, val, why)
            } else if matches!(label, "" | "NA") || matches!(g.trim(), "" | "NA") {
                (
                    "unused",
                    0,
                    0,
                    if targets.is_none() {
                        "not_cv_sample"
                    } else {
                        "prediction_disabled"
                    },
                )
            } else {
                (
                    "unused",
                    0,
                    0,
                    if targets.is_none() {
                        "outside_plan"
                    } else {
                        "outside_final_training"
                    },
                )
            };
            w.serialize((name, key, g, label, pool, nt, nv, why))?;
        }
    }
    w.flush()?;
    Ok(())
}

// Aggregate once per group so a long study only rescans the split plan.
fn diagnostics(out: Reports<'_>, names: &[&str], samples: &[Sample], folds: &[Fold]) -> Result<()> {
    type Counts<'a> = HashMap<&'a str, [usize; 2]>;
    fn totals(groups: &[String], rows: &Counts<'_>) -> (usize, usize, usize, usize, &'static str) {
        let (mut n, mut pos, mut neg) = (0, 0, 0);
        for id in groups {
            if let Some(&[a, b]) = rows.get(id.as_str()) {
                n += 1;
                pos += b;
                neg += a;
            }
        }
        let labels = match (pos, neg) {
            (0, 0) => "empty",
            (0, _) => "negative_only",
            (_, 0) => "positive_only",
            _ => "both",
        };
        (n, pos + neg, pos, neg, labels)
    }
    let mut w = out.writer("fold_diagnostics.tsv")?;
    w.write_record([
        "condition",
        "fold_id",
        "n_train_groups",
        "n_train_species",
        "n_train_pos",
        "n_train_neg",
        "train_label_profile",
        "n_validation_groups",
        "n_validation_species",
        "n_validation_pos",
        "n_validation_neg",
        "validation_label_profile",
        "two_class_validation_metrics_defined",
    ])?;
    let mut all = Counts::new();
    for s in samples {
        all.entry(&s.group).or_default()[usize::from(s.positive)] += 1;
    }
    for (i, name) in names.iter().enumerate() {
        let mut train = Counts::new();
        for s in samples.iter().filter(|s| s.eligible[i]) {
            train.entry(&s.group).or_default()[usize::from(s.positive)] += 1;
        }
        for f in folds {
            let val = totals(&f.validation, &all);
            w.serialize((
                name,
                &f.id,
                totals(&f.training, &train),
                val,
                val.4 == "both",
            ))?;
        }
    }
    w.flush()?;
    Ok(())
}
