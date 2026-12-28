//! Align predictions to tips by exact ID. A held-out probability and a target
//! prediction may coexist (fixed holdout), but never enter the same average.
use super::Reconstruction;
use crate::output::{Reports, read};
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, HashMap},
    path::Path,
};

#[derive(Serialize, Deserialize)]
pub(crate) struct Tip {
    pub condition: String,
    pub sample_id: String,
    pub observed_state: Option<u8>,
    pub source: String,
    pub group_id: Option<String>,
    pub n_predictions: usize,
    pub prob: Option<f64>,
    pub phylo_prob: Option<f64>,
    pub refit_prob_min: Option<f64>,
    pub refit_prob_max: Option<f64>,
    pub robust: Option<bool>,
}

#[derive(Deserialize)]
struct Target {
    sample_id: String,
    #[serde(default)]
    pool: String,
    true_label: Option<u8>,
}
#[derive(Deserialize)]
struct Prediction {
    condition: String,
    sample_id: String,
    prob: f64,
    true_label: Option<u8>,
    group_id: Option<String>,
}
#[derive(Deserialize)]
struct Audit {
    condition: String,
    sample_id: String,
    status: String,
    refit_prob_min: Option<f64>,
    refit_prob_max: Option<f64>,
    robust: Option<bool>,
}
#[derive(Deserialize)]
struct Metric {
    training_group_count: String,
}
#[derive(Default)]
struct Score {
    label: Option<u8>,
    group: Option<String>,
    source: String,
    sum: f64,
    count: usize,
    audit: Option<Audit>,
}
type Conditions = BTreeMap<String, HashMap<String, Score>>;

fn predictions(run: &Path) -> Result<Conditions> {
    let mut all = Conditions::new();
    // A fit without targets can still display its measured training profiles.
    read(run, "model/tree_feature_key", |k: super::features::Key| {
        all.entry(k.condition).or_default();
        Ok(())
    })?;
    let mut targets = HashMap::new();
    read(run, "prediction/targets", |t: Target| {
        targets.insert(t.sample_id.clone(), t);
        Ok(())
    })?;
    let mut study = false;
    read(run, "cv/condition_metrics", |m: Metric| {
        study |= m.training_group_count != "all";
        Ok(())
    })?;
    for (cv, name) in [(true, "cv/prediction_cv"), (false, "prediction/prediction")] {
        if cv && study {
            continue;
        }
        read(run, name, |r: Prediction| {
            ensure!(
                (0.0..=1.0).contains(&r.prob),
                "invalid probability for {}",
                r.sample_id
            );
            let s = all
                .entry(r.condition)
                .or_default()
                .entry(r.sample_id.clone())
                .or_default();
            if cv {
                ensure!(
                    s.count == 0 || (s.label == r.true_label && s.group == r.group_id),
                    "inconsistent CV labels for {}",
                    r.sample_id
                );
                s.group = r.group_id;
                s.label = r.true_label;
                s.source = "cv".into();
            } else {
                let t = targets.get(&r.sample_id);
                if s.count > 0 {
                    ensure!(s.source == "cv", "duplicate prediction for {}", r.sample_id);
                    ensure!(
                        t.and_then(|t| t.true_label)
                            .is_none_or(|v| Some(v) == s.label),
                        "inconsistent target label"
                    );
                    return Ok(());
                }
                s.label = t.and_then(|t| t.true_label);
                s.source = t.map_or("predict", |v| &v.pool).to_owned();
            }
            s.sum += r.prob;
            s.count += 1;
            Ok(())
        })?;
    }
    read(run, "prediction/prediction_robustness", |r: Audit| {
        if r.status == "complete"
            && let Some(s) = all
                .get_mut(&r.condition)
                .and_then(|m| m.get_mut(&r.sample_id))
            && s.source != "cv"
        {
            ensure!(
                matches!((r.refit_prob_min,r.refit_prob_max),(Some(l),Some(h)) if 0.<=l && l<=h && h<=1.),
                "invalid block-refit interval"
            );
            s.audit = Some(r);
        }
        Ok(())
    })?;
    Ok(all)
}

impl Reconstruction<'_> {
    pub(super) fn tracks(&self, out: Reports<'_>, run: Option<&Path>) -> Result<()> {
        let mut conditions = run.map(predictions).transpose()?.unwrap_or_default();
        // A pure ASR still has observed and reconstructed states to show.
        if conditions.is_empty() {
            conditions.insert("Phylogeny".into(), HashMap::new());
        }
        let mut w = out.writer("tree_prediction.tsv")?;
        for (condition, mut rows) in conditions {
            for (i, node) in self
                .tree
                .iter()
                .enumerate()
                .filter(|(_, n)| n.children.is_empty())
            {
                let s = rows.remove(&node.name).unwrap_or_default();
                let known = self.obs[i];
                ensure!(
                    known.is_none() || s.label.is_none() || known == s.label,
                    "reference and prediction labels disagree for {}",
                    node.name
                );
                let state = known.or(s.label);
                let audit = s.audit;
                w.serialize(Tip {
                    condition: condition.clone(),
                    sample_id: node.name.clone(),
                    observed_state: state,
                    source: s.source,
                    group_id: s.group,
                    n_predictions: s.count,
                    prob: if s.count == 0 {
                        None
                    } else {
                        Some(s.sum / s.count as f64)
                    },
                    phylo_prob: state.is_none().then_some(self.fit.posterior[i][1]),
                    refit_prob_min: audit.as_ref().and_then(|r| r.refit_prob_min),
                    refit_prob_max: audit.as_ref().and_then(|r| r.refit_prob_max),
                    robust: audit.and_then(|r| r.robust),
                })?;
            }
            if !rows.is_empty() {
                crate::workflow::warning!(
                    "{} predictions for {condition} absent from the tree",
                    rows.len()
                );
            }
        }
        w.flush()?;
        Ok(())
    }
}
