//! Outer-fold OG importance. Never retain a matrix or model for aggregation.
use crate::{
    features::Training,
    output::{Reports, Table},
    solver::Model,
    split::Coordinate,
};
use anyhow::{Result, ensure};
use std::collections::BTreeMap;

/// Descending raw scores. Display order breaks ties but statistical ranks do not.
pub(crate) fn midranks<T>(
    sorted: &[T],
    value: impl Fn(&T) -> f64 + Copy,
) -> impl Iterator<Item = (&T, Option<f64>)> {
    let mut start = 0;
    sorted
        .chunk_by(move |a, b| value(a) == value(b))
        .flat_map(move |tied| {
            let rank =
                (value(&tied[0]) > 0.).then_some(start as f64 + (tied.len() + 1) as f64 / 2.);
            start += tied.len();
            tied.iter().map(move |row| (row, rank))
        })
}

#[test]
fn midranks_ignore_display_order_and_exclude_zero_importance() {
    let values = [4., 4., 3., 1., 1., 1., 0., 0.];
    let ranks: Vec<_> = midranks(&values, |&v| v).map(|(_, rank)| rank).collect();
    assert_eq!(
        ranks,
        [
            Some(1.5),
            Some(1.5),
            Some(3.),
            Some(5.),
            Some(5.),
            Some(5.),
            None,
            None
        ]
    );
}

pub(crate) struct Score {
    pub index: usize,
    pub raw: f64,
    pub expression: Option<(f64, f64, f64)>,
}

pub(crate) fn expression(train: &Training, sd: &[f64], model: &Model) -> Vec<Score> {
    let mut active = train.transform.features.iter().enumerate().peekable();
    train
        .retained
        .iter()
        .map(|&index| {
            let (beta, spread, weight) = if active.peek().is_some_and(|(_, f)| f.index == index) {
                let (i, f) = active.next().unwrap();
                (model.beta[i], sd[i], f.scale * f.scale)
            } else {
                (0., 0., 0.)
            };
            Score {
                index,
                raw: beta.abs() * spread,
                expression: Some((beta, spread, weight)),
            }
        })
        .collect()
}

#[derive(Default, Clone, Copy)]
pub(crate) struct Moments {
    pub(crate) n: usize,
    mean: f64,
    m2: f64,
}

impl Moments {
    pub(crate) fn push(&mut self, x: f64) {
        self.n += 1;
        let d = x - self.mean;
        self.mean += d / self.n as f64;
        self.m2 += d * (x - self.mean);
    }

    // Pool the observed values with any implicit zeros in one step.
    pub(crate) fn with_zeros(&self, n: usize) -> (f64, f64) {
        let fraction = self.n as f64 / n as f64;
        let variance = self.m2 / n as f64 + fraction * (1. - fraction) * self.mean * self.mean;
        (self.mean * fraction, variance.max(0.).sqrt())
    }
}
#[derive(Default)]
struct Stats {
    importance: Moments,
    ranks: Moments,
    signs: Option<[usize; 2]>,
}

#[derive(Default)]
struct Group {
    folds: usize,
    by_og: BTreeMap<usize, Stats>,
}

pub(crate) struct Report {
    names: Vec<String>,
    folds: Table,
    summary: Table,
    groups: BTreeMap<(String, Option<usize>), Group>,
}

impl Report {
    pub fn new(out: Reports<'_>, names: Vec<String>) -> Result<Self> {
        let mut folds = out.writer("feature_importance_cv.tsv")?;
        folds.write_record([
            "condition",
            "fold_id",
            "feature",
            "rank",
            "raw_importance",
            "importance",
            "coefficient",
            "training_sd",
            "og_weight",
        ])?;
        let mut summary = out.writer("feature_stability.tsv")?;
        summary.write_record([
            "condition",
            "training_group_count",
            "feature",
            "n_folds",
            "retained_folds",
            "positive_folds",
            "selection_frequency",
            "importance_mean",
            "importance_sd",
            "rank_mean",
            "rank_sd",
            "positive_coefficient_folds",
            "negative_coefficient_folds",
            "dominant_sign",
            "sign_agreement_rate",
        ])?;
        Ok(Self {
            names,
            folds,
            summary,
            groups: BTreeMap::new(),
        })
    }

    pub fn add(
        &mut self,
        condition: &str,
        fold: &str,
        coord: &Coordinate,
        scores: &[Score],
    ) -> Result<()> {
        let group = self
            .groups
            .entry((condition.to_owned(), coord.count))
            .or_default();
        group.folds += 1;
        let total = scores.iter().map(|r| r.raw).sum::<f64>();
        ensure!(total.is_finite(), "nonfinite OG importance");
        let mut order = scores.iter().collect::<Vec<_>>();
        order.sort_unstable_by(|a, b| {
            b.raw
                .total_cmp(&a.raw)
                .then(self.names[a.index].cmp(&self.names[b.index]))
        });
        for (score, rank) in midranks(&order, |s| s.raw) {
            let share = if total > 0. { score.raw / total } else { 0. };
            let stats = group.by_og.entry(score.index).or_default();
            stats.importance.push(share);
            if let Some((beta, _, _)) = score.expression {
                let signs = stats.signs.get_or_insert([0; 2]);
                if crate::solver::is_reported_nonzero(beta) {
                    signs[usize::from(beta < 0.)] += 1;
                }
            }
            if let Some(r) = rank {
                stats.ranks.push(r);
            }
            self.folds.serialize((
                condition,
                fold,
                &self.names[score.index],
                rank,
                score.raw,
                share,
                score.expression.map(|v| v.0),
                score.expression.map(|v| v.1),
                score.expression.map(|v| v.2),
            ))?;
        }
        Ok(())
    }

    pub fn finish(mut self) -> Result<()> {
        self.folds.flush()?;
        for ((condition, size), group) in self.groups {
            let label = size.map_or_else(|| "all".into(), |k| k.to_string());
            let n = group.folds;
            let mut rows = group
                .by_og
                .into_iter()
                .map(|(i, x)| {
                    let (mean, sd) = x.importance.with_zeros(n);
                    (i, x, mean, sd)
                })
                .collect::<Vec<_>>();
            rows.sort_unstable_by(|a, b| {
                b.2.total_cmp(&a.2)
                    .then(self.names[a.0].cmp(&self.names[b.0]))
            });
            for (i, stats, mean, sd) in rows {
                let k = stats.ranks.n;
                let rank = (k > 0).then(|| stats.ranks.with_zeros(k));
                let sign = stats.signs.and_then(|[pos, neg]| {
                    if pos > neg {
                        Some("positive")
                    } else if neg > pos {
                        Some("negative")
                    } else {
                        None
                    }
                });
                let agreement = stats.signs.and_then(|[pos, neg]| {
                    (pos + neg > 0).then(|| pos.max(neg) as f64 / (pos + neg) as f64)
                });
                self.summary.serialize((
                    &condition,
                    &label,
                    &self.names[i],
                    n,
                    stats.importance.n,
                    k,
                    k as f64 / n as f64,
                    mean,
                    sd,
                    rank.map(|v| v.0),
                    rank.map(|v| v.1),
                    stats.signs.map(|s| s[0]),
                    stats.signs.map(|s| s[1]),
                    sign,
                    agreement,
                ))?;
            }
        }
        self.summary.flush()?;
        Ok(())
    }
}
