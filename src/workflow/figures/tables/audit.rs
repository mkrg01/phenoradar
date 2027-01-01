//! Read only the selected fits and the predictions appropriate for each pool.
use super::diagnostics::Metrics;
use super::*;
use anyhow::Context;

pub(in crate::workflow::figures) enum Audit {
    Loss(Vec<(String, f64, f64)>, bool, bool),
    Counts(Vec<(String, [usize; 3])>, bool, bool),
    Comparison(Box<[Metrics; 3]>, [[usize; 2]; 2]),
    Groups(Vec<Group>),
    Expression(Vec<Expression>),
}
#[derive(Deserialize)]
pub(in crate::workflow::figures) struct Group {
    condition: String,
    pool: String,
    pub group_col: String,
    pub group_id: String,
    pub n_samples: usize,
    pub n_pred_negative: usize,
    pub n_pred_positive: usize,
    pub prob_min: f64,
    pub prob_q1: f64,
    pub prob_median: f64,
    pub prob_q3: f64,
    pub prob_max: f64,
}
#[derive(Default)]
pub(in crate::workflow::figures) struct Expression {
    pub name: String,
    pub values: [Vec<f64>; 4],
    pub totals: [usize; 4],
}

fn key(stage: &'static str, condition: &str, collection: &str, kind: &'static str) -> Key {
    Key {
        stage,
        condition: condition.into(),
        collection: collection.into(),
        kind,
        coefficient_group: None,
    }
}
#[derive(Deserialize)]
struct Loss {
    condition: String,
    fold_id: String,
    train_log_loss: f64,
    validation_log_loss: f64,
}
#[derive(Deserialize)]
struct Fit {
    condition: String,
    fold_id: Option<String>,
    #[serde(alias = "sites")]
    filtered_ogs: usize,
    #[serde(alias = "features")]
    positive_weight_ogs: usize,
    #[serde(alias = "nonzero")]
    nonzero_ogs: usize,
}
#[derive(Deserialize)]
struct Final {
    condition: String,
    pool: String,
    log_loss: f64,
}

pub(super) fn load(dir: &Reports, order: &FoldOrder, data: &mut Data) -> Result<()> {
    for stage in ["cv", "prediction"] {
        let mut grouped = BTreeMap::<_, Vec<_>>::new();
        dir.read(&format!("{stage}/group_summary"), |g: Group| {
            grouped
                .entry((g.condition.clone(), g.pool.clone()))
                .or_default()
                .push(g);
            Ok(())
        })?;
        for ((name, pool), mut rows) in grouped {
            rows.sort_by(|a, b| {
                b.prob_median
                    .total_cmp(&a.prob_median)
                    .then(a.group_id.cmp(&b.group_id))
            });
            data.panels.insert(
                key(
                    stage,
                    &name,
                    if stage == "cv" { "" } else { &pool },
                    "probability_by_summary_group",
                ),
                Panel::Audit(Audit::Groups(rows)),
            );
        }
    }
    let mut losses = BTreeMap::<_, Vec<_>>::new();
    dir.read("cv/loss_by_split_cv", |r: Loss| {
        losses.entry(r.condition).or_default().push((
            order.label(&r.fold_id),
            r.train_log_loss,
            r.validation_log_loss,
        ));
        Ok(())
    })?;
    for (name, mut rows) in losses {
        rows.sort_by(|a, b| compare(&a.0, &b.0));
        data.panels.insert(
            key("cv", &name, "", "log_loss_by_split"),
            Panel::Audit(Audit::Loss(rows, order.groups, false)),
        );
    }
    for (stage, expr) in [("cv", "fits"), ("model", "fits_final")] {
        let mut counts = BTreeMap::<_, Vec<_>>::new();
        let aa = dir.path(&format!("{stage}/amino_acid_models"))?.is_some();
        dir.read(
            &format!("{stage}/{}", if aa { "amino_acid_models" } else { expr }),
            |f: Fit| {
                let id = if stage == "model" {
                    "Final fit".into()
                } else {
                    order.label(f.fold_id.as_deref().context("missing fold_id")?)
                };
                counts
                    .entry(f.condition)
                    .or_default()
                    .push((id, [f.filtered_ogs, f.positive_weight_ogs, f.nonzero_ogs]));
                Ok(())
            },
        )?;
        for (name, mut rows) in counts {
            rows.sort_by(|a, b| compare(&a.0, &b.0));
            data.panels.insert(
                key(stage, &name, "", "feature_counts"),
                Panel::Audit(Audit::Counts(rows, aa, stage == "cv" && order.groups)),
            );
        }
    }
    let mut finals = BTreeMap::<_, BTreeMap<_, _>>::new();
    dir.read("model/metrics_final", |f: Final| {
        finals
            .entry(f.condition)
            .or_default()
            .insert(f.pool, f.log_loss);
        Ok(())
    })?;
    for (condition, rows) in finals {
        if let Some(train) = rows.get("train") {
            let loss = rows
                .iter()
                .filter(|(k, _)| k.as_str() != "train")
                .map(|(k, s)| (k.replace('_', " "), *train, *s))
                .collect::<Vec<_>>();
            if !loss.is_empty() {
                data.panels.insert(
                    key("model", &condition, "", "log_loss_by_split"),
                    Panel::Audit(Audit::Loss(loss, false, true)),
                );
            }
        }
    }
    Ok(())
}

#[derive(Deserialize)]
struct Prediction {
    condition: String,
    sample_id: String,
    prob: f64,
}
#[derive(Deserialize)]
struct Measurement {
    condition: String,
    sample_id: String,
    rank: usize,
    orthogroup: String,
    trait_state: usize,
    log2_tpm_plus1: Option<f64>,
    pool: Option<String>,
}

// Average repeated out-of-fold probabilities before assigning a sample to a
// confusion cell, consistent with the single raw measurement in og_expression.
pub(super) fn expression(
    dir: &Reports,
    stage: &'static str,
    names: &Names,
    top: usize,
    data: &mut Data,
) -> Result<()> {
    let table = if stage == "cv" {
        "og_expression"
    } else {
        "prediction_og_expression"
    };
    if top == 0 || dir.path(&format!("{stage}/{table}"))?.is_none() {
        return Ok(());
    }
    let mut probs = BTreeMap::<_, (f64, usize)>::new();
    dir.read(
        if stage == "cv" {
            "cv/prediction_cv"
        } else {
            "prediction/prediction"
        },
        |r: Prediction| {
            let (sum, n) = probs.entry((r.condition, r.sample_id)).or_default();
            *sum += r.prob;
            *n += 1;
            Ok(())
        },
    )?;
    let mut rows = BTreeMap::<_, BTreeMap<usize, Expression>>::new();
    dir.read(&format!("{stage}/{table}"), |r: Measurement| {
        if r.rank > top {
            return Ok(());
        }
        let &(sum, n) = probs
            .get(&(r.condition.clone(), r.sample_id))
            .context("expression sample without prediction")?;
        ensure!(
            r.trait_state <= 1 && sum.is_finite(),
            "invalid expression group"
        );
        let cell = 2 * r.trait_state + usize::from(sum / n as f64 >= 0.5);
        let f = rows
            .entry((r.condition, r.pool.unwrap_or_default()))
            .or_default()
            .entry(r.rank)
            .or_insert_with(|| Expression {
                name: names.label(&r.orthogroup),
                ..Default::default()
            });
        f.totals[cell] += 1;
        if let Some(value) = r.log2_tpm_plus1 {
            ensure!(value.is_finite() && value >= 0., "invalid expression");
            f.values[cell].push(value);
        }
        Ok(())
    })?;
    for ((condition, pool), features) in rows {
        let mut values: Vec<_> = features.into_values().collect();
        for f in &mut values {
            for v in &mut f.values {
                v.sort_unstable_by(f64::total_cmp);
            }
        }
        data.panels.insert(
            key(stage, &condition, &pool, "og_expression_by_confusion"),
            Panel::Audit(Audit::Expression(values)),
        );
    }
    Ok(())
}
