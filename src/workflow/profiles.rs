//! Descriptive raw measurements. Neither transforms for fitting nor model
//! weights enter the group summaries. Count a sample once across CV repeats.
use crate::{
    data::Sample,
    output::{Reports, read},
    pipeline::Inputs,
};
use anyhow::{Context, Result};
use serde::Deserialize;
use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    path::Path,
};

#[derive(Default)]
pub(crate) struct Selection {
    pub ogs: Vec<String>,
    pub groups: BTreeMap<String, [Vec<usize>; 2]>,
}

pub(crate) fn select(
    path: &Path,
    samples: &[Sample],
    refit: bool,
    top: usize,
) -> Result<BTreeMap<String, Selection>> {
    #[derive(Deserialize)]
    struct Score {
        condition: String,
        feature: String,
        training_group_count: Option<String>,
        importance_mean: Option<f64>,
        importance: Option<f64>,
    }
    #[derive(Deserialize)]
    struct Member {
        condition: String,
        sample_id: String,
    }
    let mut selected = BTreeMap::<String, Selection>::new();
    if top == 0 {
        return Ok(selected);
    }
    let (ranking, population) = if refit {
        ("feature_importance", "training_samples")
    } else {
        ("feature_stability", "prediction_cv")
    };
    read(path, ranking, |r: Score| {
        if r.training_group_count.as_deref().is_none_or(|s| s == "all")
            && r.importance.or(r.importance_mean).is_some_and(|x| x > 0.)
        {
            let items = &mut selected.entry(r.condition).or_default().ogs;
            if items.len() < top {
                items.push(r.feature)
            }
        }
        Ok(())
    })?;
    if selected.is_empty() {
        return Ok(selected);
    }
    let axis: HashMap<_, _> = samples
        .iter()
        .enumerate()
        .map(|(i, s)| (s.id.as_str(), i))
        .collect();
    let mut seen = BTreeSet::new();
    read(path, population, |r: Member| {
        if let Some(sel) = selected.get_mut(&r.condition) {
            let i = *axis
                .get(r.sample_id.as_str())
                .context("unknown sample in group profile")?;
            if seen.insert((r.condition, i)) {
                let s = &samples[i];
                sel.groups.entry(s.group.clone()).or_default()[s.positive as usize].push(i);
            }
        }
        Ok(())
    })?;
    selected.retain(|_, s| !s.groups.is_empty());
    Ok(selected)
}

pub(crate) fn quantile(v: &[f64], fraction: f64) -> f64 {
    let k = (v.len() - 1) as f64 * fraction;
    let lo = v[k as usize];
    lo + k.fract() * (v[k.ceil() as usize] - lo)
}

pub(crate) fn expression(inputs: &Inputs, path: &Path, refit: bool, top: usize) -> Result<()> {
    let selected = select(path, &inputs.samples, refit, top)?;
    if selected.is_empty() {
        return Ok(());
    }
    let out = Reports {
        path,
        compression: inputs.config.output_compression,
    };
    let columns: HashMap<_, _> = inputs.data.names.iter().zip(&inputs.data.columns).collect();
    let mut raw = out.writer("og_expression.tsv")?;
    raw.write_record([
        "condition",
        "rank",
        "orthogroup",
        "group_id",
        "trait_state",
        "sample_id",
        "tpm",
        "log2_tpm_plus1",
    ])?;
    let mut stats = out.writer("og_expression_group_trait.tsv")?;
    stats.write_record([
        "condition",
        "rank",
        "orthogroup",
        "group_id",
        "trait_state",
        "n_total",
        "n_observed",
        "n_missing",
        "n_zero",
        "mean_tpm",
        "median_tpm",
        "q25_log2_tpm_plus1",
        "median_log2_tpm_plus1",
        "q75_log2_tpm_plus1",
    ])?;
    let mut diff = out.writer("og_expression_group_contrast.tsv")?;
    diff.write_record([
        "condition",
        "rank",
        "orthogroup",
        "group_id",
        "n_observed_0",
        "n_observed_1",
        "median_0",
        "median_1",
        "delta_median_log2_tpm_plus1",
    ])?;
    for (condition, sel) in selected {
        for (j, og) in sel.ogs.iter().enumerate() {
            let column = columns
                .get(og)
                .context("ranked OG missing from TPM matrix")?;
            for (group, states) in &sel.groups {
                let key = (&condition, j + 1, og, group);
                let mut medians = [None; 2];
                let mut counts = [0; 2];
                for (state, ids) in states.iter().enumerate() {
                    let mut values = vec![];
                    for &i in ids {
                        let tpm = column.is_recorded(i).then(|| column[i]);
                        raw.serialize((
                            key,
                            state,
                            &inputs.samples[i].id,
                            tpm,
                            tpm.map(|v| (v + 1.).log2()),
                        ))?;
                        if let Some(x) = tpm {
                            values.push(x)
                        }
                    }
                    values.sort_unstable_by(f64::total_cmp);
                    let n = values.len();
                    counts[state] = n;
                    let zeros = values.iter().filter(|&&v| v == 0.).count();
                    let mean = (n > 0).then(|| values.iter().sum::<f64>() / n as f64);
                    let median = (n > 0).then(|| quantile(&values, 0.5));
                    for v in &mut values {
                        *v = (*v + 1.).log2()
                    }
                    let q = |f| (n > 0).then(|| quantile(&values, f));
                    medians[state] = q(0.5);
                    stats.serialize((
                        key,
                        state,
                        ids.len(),
                        n,
                        ids.len() - n,
                        zeros,
                        mean,
                        median,
                        q(0.25),
                        medians[state],
                        q(0.75),
                    ))?;
                }
                let delta = medians[1].zip(medians[0]).map(|(a, b)| a - b);
                diff.serialize((key, counts, medians, delta))?;
            }
        }
    }
    raw.flush()?;
    stats.flush()?;
    diff.flush()?;
    Ok(())
}

/// Labeled targets only. Use the final training ranking, never target outcomes.
pub(crate) fn target_expression(
    out: Reports<'_>,
    data: &crate::data::Expression,
    targets: &[crate::data::Target],
    top: usize,
) -> Result<()> {
    if top == 0 || !targets.iter().any(|s| s.label.is_some()) {
        return Ok(());
    }
    #[derive(Deserialize)]
    struct Score {
        condition: String,
        rank: usize,
        feature: String,
        importance: Option<f64>,
    }
    let columns: HashMap<_, _> = data.names.iter().zip(&data.columns).collect();
    let mut raw = out.writer("prediction_og_expression.tsv")?;
    raw.write_record([
        "condition",
        "rank",
        "orthogroup",
        "pool",
        "trait_state",
        "sample_id",
        "tpm",
        "log2_tpm_plus1",
    ])?;
    read(out.path, "feature_importance", |s: Score| {
        if s.rank <= top && s.importance.is_some_and(|v| v > 0.) {
            let column = columns.get(&s.feature);
            for (i, sample) in targets.iter().enumerate() {
                if let Some(label) = sample.label {
                    let tpm = column.filter(|c| c.is_recorded(i)).map(|c| c[i]);
                    raw.serialize((
                        &s.condition,
                        s.rank,
                        &s.feature,
                        sample.pool,
                        u8::from(label),
                        &sample.id,
                        tpm,
                        tpm.map(|x| (x + 1.).log2()),
                    ))?;
                }
            }
        }
        Ok(())
    })?;
    raw.flush()?;
    Ok(())
}
