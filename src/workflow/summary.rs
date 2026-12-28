//! Group assignments are reporting metadata only. Never used when splitting or fitting.
use super::{AnalysisKind, Plan, profiles::quantile};
use crate::{
    config::OutputCompression,
    data::{col, metadata_reader},
    output::{Reports, read},
};
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::{
    collections::{BTreeMap, HashMap, HashSet},
    path::Path,
};

pub(super) struct Groups {
    column: String,
    ids: HashMap<String, String>,
    compression: OutputCompression,
}

#[derive(Deserialize)]
struct Target {
    sample_id: String,
    pool: String,
    true_label: Option<u8>,
}
#[derive(Deserialize)]
struct Prediction {
    condition: String,
    sample_id: String,
    true_label: Option<u8>,
    prob: f64,
    fold_id: Option<String>,
}
#[derive(Deserialize)]
struct Fold {
    fold_id: String,
    training_group_count: usize,
    repeat: usize,
}

#[derive(Default)]
struct Sample {
    label: Option<u8>,
    sum: f64,
    n: usize,
}

#[derive(Default, Ord, PartialOrd, Eq, PartialEq)]
struct Key {
    condition: String,
    pool: String,
    size: Option<usize>,
    repeat: Option<usize>,
    group: String,
}
impl Groups {
    pub(super) fn load(plan: &Plan) -> Result<Option<Self>> {
        let (source, compression) = match &plan.analysis {
            AnalysisKind::Expression(c) => {
                let m = &c.dataset.metadata;
                (
                    m.summary_group_col
                        .as_deref()
                        .map(|s| (m.path.as_path(), m.sample_id_col.as_str(), s)),
                    c.output_compression,
                )
            }
            AnalysisKind::Targets(c) => (
                c.metadata.as_ref().and_then(|m| {
                    Some((
                        m.path.as_path(),
                        m.sample_id_col.as_str(),
                        m.summary_group_col.as_deref()?,
                    ))
                }),
                c.output_compression,
            ),
            AnalysisKind::Amino(c) => (c.summary_source(), c.compression()),
        };
        let Some((path, id, group)) = source else {
            return Ok(None);
        };
        ensure!(!group.trim().is_empty(), "empty summary_group_col");
        let mut r = metadata_reader(path)?;
        let (i, g) = (
            col(r.headers()?, id)?,
            col(r.headers()?, group).context("summary_group_col")?,
        );
        let mut ids = HashMap::new();
        for row in r.records() {
            let row = row?;
            let name = row[g].trim();
            ensure!(
                ids.insert(row[i].to_owned(), name.to_owned()).is_none(),
                "duplicate metadata sample {}",
                &row[i]
            );
        }
        Ok(Some(Self {
            column: group.into(),
            ids,
            compression,
        }))
    }
    pub(super) fn write(&self, root: &Path) -> Result<()> {
        let mut targets = HashMap::new();
        read(root, "prediction/targets", |r: Target| {
            targets.insert(r.sample_id, (r.pool, r.true_label));
            Ok(())
        })?;
        let mut study = false;
        #[derive(Deserialize)]
        struct Size {
            training_group_count: String,
        }
        read(root, "cv/condition_metrics", |r: Size| {
            study |= r.training_group_count != "all";
            Ok(())
        })?;
        let mut coords = HashMap::new();
        if study {
            read(root, "cv/study_folds", |r: Fold| {
                coords.insert(r.fold_id, (r.training_group_count, r.repeat));
                Ok(())
            })?;
        }
        for (stage, file) in [("cv", "prediction_cv"), ("prediction", "prediction")] {
            let path = root.join(stage);
            let cv = stage == "cv";
            let mut groups = BTreeMap::<Key, BTreeMap<String, Sample>>::new();
            let mut missing = HashSet::new();
            if !read(&path, file, |r: Prediction| {
                let group = self
                    .ids
                    .get(&r.sample_id)
                    .context("prediction missing from summary metadata")?;
                if group.is_empty() || group.eq_ignore_ascii_case("NA") {
                    missing.insert(r.sample_id);
                    return Ok(());
                }
                let (pool, label) = if cv {
                    ("validation".to_owned(), r.true_label)
                } else {
                    targets
                        .get(&r.sample_id)
                        .cloned()
                        .unwrap_or_else(|| ("prediction".into(), r.true_label))
                };
                let mut key = Key {
                    condition: r.condition,
                    pool,
                    group: group.clone(),
                    ..Default::default()
                };
                if cv && study {
                    let &(k, n) = coords
                        .get(r.fold_id.as_deref().context("missing study fold")?)
                        .context("missing study coordinate")?;
                    key.size = Some(k);
                    key.repeat = Some(n);
                }
                let rec = groups
                    .entry(key)
                    .or_default()
                    .entry(r.sample_id)
                    .or_default();
                rec.label = label;
                rec.sum += r.prob;
                rec.n += 1;
                Ok(())
            })? {
                continue;
            }
            if !missing.is_empty() {
                super::warning!(
                    "Warning: {} {stage} samples missing {} omitted from group summary",
                    missing.len(),
                    self.column
                );
            }
            let mut w = Reports {
                path: &path,
                compression: self.compression,
            }
            .writer("group_summary.tsv")?;
            w.write_record([
                "condition",
                "pool",
                "training_group_count",
                "repeat",
                "group_col",
                "group_id",
                "n_samples",
                "n_predictions",
                "n_label_0",
                "n_label_1",
                "n_unlabeled",
                "n_pred_negative",
                "n_pred_positive",
                "pred_positive_rate",
                "prob_min",
                "prob_q1",
                "prob_median",
                "prob_mean",
                "prob_q3",
                "prob_max",
                "top_sample_id",
                "tn",
                "fp",
                "fn",
                "tp",
            ])?;
            for (k, samples) in groups {
                let n = samples.len();
                let mut labels = [0usize; 3];
                let mut cells = [0usize; 4];
                let mut count = 0;
                let mut probs = Vec::with_capacity(n);
                let mut best = (-1., String::new());
                for (id, s) in samples {
                    let p = s.sum / s.n as f64;
                    if p > best.0 {
                        best = (p, id);
                    }
                    probs.push(p);
                    count += s.n;
                    labels[s.label.unwrap_or(2) as usize] += 1;
                    if let Some(y) = s.label {
                        cells[2 * usize::from(y) + usize::from(p >= 0.5)] += 1;
                    }
                }
                probs.sort_unstable_by(f64::total_cmp);
                let neg = probs.partition_point(|&x| x < 0.5);
                let q = |p| quantile(&probs, p);
                w.serialize((
                    (
                        k.condition,
                        k.pool,
                        k.size,
                        k.repeat,
                        &self.column,
                        k.group,
                        n,
                        count,
                    ),
                    labels,
                    neg,
                    n - neg,
                    (n - neg) as f64 / n as f64,
                    probs[0],
                    q(0.25),
                    q(0.5),
                    probs.iter().sum::<f64>() / n as f64,
                    q(0.75),
                    best,
                    cells,
                ))?;
            }
            w.flush()?;
        }
        Ok(())
    }
}
