//! Curve geometry shared by numeric reports and SVG figures.
use super::Scores;
use crate::output::{Reports, Table};
use anyhow::Result;
use std::collections::BTreeMap;

pub(crate) type Line = Vec<(f64, f64)>;
pub(crate) struct Summary {
    pub scores: Scores,
    pub roc: Line,
    pub pr: Line,
    pub prevalence: f64,
}

pub(crate) fn summarize(rows: &[(bool, f64)]) -> Result<Summary> {
    let mut scores = super::score_labels(rows.iter().copied(), false)?;
    let pos = rows.iter().filter(|r| r.0).count() as f64;
    let neg = rows.len() as f64 - pos;
    let prevalence = pos / rows.len() as f64;
    let mut roc = vec![];
    let mut pr = vec![];
    if pos > 0. && neg > 0. {
        let mut ranked: Vec<_> = rows.iter().map(|&(y, z)| (z, y)).collect();
        ranked.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        // Each positive adds a vertical step at its negative rank. For tied
        // negatives spread the step linearly across that range of ranks.
        // Range updates also handle overlapping roundoff ties without chaining.
        let n = neg as usize;
        let mut events = vec![(0., 0.); n + 1];
        scores[5] = Some(super::roc_auc(&ranked, |lo, hi| {
            if lo == hi {
                events[n - lo].0 += 1.;
            } else {
                let slope = 1. / (hi - lo) as f64;
                events[n - hi].1 += slope;
                events[n - lo].1 -= slope;
            }
        }));
        let (mut height, mut slope): (f64, f64) = (0., 0.);
        for (i, (jump, delta)) in events.into_iter().enumerate() {
            let x = i as f64 / neg;
            if jump > 0. || delta != 0. || i == 0 || i == n {
                roc.push((x, (height / pos).clamp(0., 1.)));
            }
            if jump > 0. {
                height += jump;
                roc.push((x, (height / pos).clamp(0., 1.)));
            }
            slope += delta;
            height += slope;
        }
        pr.push((0., 1.));
        scores[8] = Some(average_precision(&ranked, pos, |recall, precision| {
            pr.push((recall, precision))
        }));
    }
    Ok(Summary {
        scores,
        roc,
        pr,
        prevalence,
    })
}

// At a vertical ROC segment retain both limits. PR uses the precision at
// the next recall step. The integrated curves then average fold areas.
pub(crate) fn average(lines: &[Line], pr: bool) -> Line {
    let mut grid: Vec<_> = lines.iter().flatten().map(|p| p.0).collect();
    grid.sort_unstable_by(f64::total_cmp);
    grid.dedup();
    let mut out = vec![];
    let mut last = 0.;
    for x in grid {
        let (mut low, mut high) = (0., 0.);
        for line in lines {
            let i = line.partition_point(|p| p.0 < x);
            if pr {
                low += line[i].1;
            } else if line[i].0 == x {
                low += line[i].1;
                high += line[line.partition_point(|p| p.0 <= x) - 1].1;
            } else {
                let ((a, b), (c, d)) = (line[i - 1], line[i]);
                let y = b + (d - b) * (x - a) / (c - a);
                low += y;
                high += y;
            }
        }
        let n = lines.len() as f64;
        if pr {
            out.push((last, low / n));
            out.push((x, low / n));
            last = x;
        } else {
            out.push((x, low / n));
            out.push((x, high / n));
        }
    }
    out
}

// Traverse the increasing-logit order from the top score. Each threshold
// contributes one precision times the newly recovered positive fraction.
pub(super) fn average_precision(
    ranked: &[(f64, bool)],
    pos: f64,
    mut point: impl FnMut(f64, f64),
) -> f64 {
    let (mut tp, mut ap) = (0., 0.);
    let mut end = ranked.len();
    while end > 0 {
        let old = tp;
        let t = ranked[end - 1].0;
        while end > 0 && super::tied_logits(t, ranked[end - 1].0) {
            end -= 1;
            tp += f64::from(ranked[end].1);
        }
        let precision = tp / (ranked.len() - end) as f64;
        point(old / pos, precision);
        point(tp / pos, precision);
        ap += precision * (tp - old) / pos;
    }
    ap.min(1.)
}
pub(super) fn for_pairs(
    samples: &[crate::data::Sample],
    pairs: &[(usize, f64)],
) -> Result<Summary> {
    summarize(
        &pairs
            .iter()
            .map(|&(i, z)| (samples[i].positive, z))
            .collect::<Vec<_>>(),
    )
}
pub(super) struct Writer {
    roc: Table,
    pr: Table,
}
impl Writer {
    pub fn new(out: Reports<'_>) -> Result<Self> {
        let open = |name, x, y| -> Result<Table> {
            let mut w = out.writer(name)?;
            w.write_record(["condition", "aggregation", "fold_id", "point_index", x, y])?;
            Ok(w)
        };
        Ok(Self {
            roc: open("roc_curve.tsv", "false_positive_rate", "true_positive_rate")?,
            pr: open("pr_curve.tsv", "recall", "precision")?,
        })
    }
    pub fn write(
        &mut self,
        name: &str,
        folds: BTreeMap<String, (Line, Line)>,
        pooled: &Summary,
    ) -> Result<()> {
        let emit = |w: &mut Table, scope: &str, id: &str, line: &Line| -> Result<()> {
            for (i, (x, y)) in line.iter().enumerate() {
                w.serialize((name, scope, id, i + 1, x, y))?;
            }
            Ok(())
        };
        let (mut roc, mut pr) = (vec![], vec![]);
        for (id, (a, b)) in folds {
            emit(&mut self.roc, "fold", &id, &a)?;
            emit(&mut self.pr, "fold", &id, &b)?;
            roc.push(a);
            pr.push(b);
        }
        if !roc.is_empty() {
            emit(&mut self.roc, "macro", "", &average(&roc, false))?;
            emit(&mut self.pr, "macro", "", &average(&pr, true))?;
        }
        emit(&mut self.roc, "pooled", "", &pooled.roc)?;
        emit(&mut self.pr, "pooled", "", &pooled.pr)?;
        Ok(())
    }
    pub fn flush(&mut self) -> Result<()> {
        self.roc.flush()?;
        self.pr.flush()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn area(line: &Line) -> f64 {
        line.windows(2)
            .map(|w| (w[1].0 - w[0].0) * (w[1].1 + w[0].1) / 2.)
            .sum()
    }
    #[test]
    fn roc_plot_matches_pairwise_roundoff_ties() {
        let d = 12. * f64::EPSILON;
        let rows = [(false, 0.), (false, d), (true, 2. * d), (true, 3. * d)];
        for pairs in [rows, rows.map(|(y, z)| (!y, -z))] {
            let summary = summarize(&pairs).unwrap();
            assert_eq!(summary.scores[5], Some(0.875));
            assert_eq!(area(&summary.roc), 0.875);
        }
    }
    #[test]
    fn tied_and_unequal_folds_preserve_curve_areas() {
        let a = summarize(&[(true, 5.), (true, 2.), (false, 2.), (false, 1.)]).unwrap();
        let b = summarize(&[(true, -1.), (false, 0.), (false, -2.)]).unwrap();
        assert_eq!(a.scores[5], Some(0.875));
        for (pr, lines, i) in [(true, vec![a.pr, b.pr], 8), (false, vec![a.roc, b.roc], 5)] {
            let correct = (a.scores[i].unwrap() + b.scores[i].unwrap()) / 2.;
            assert!((area(&average(&lines, pr)) - correct).abs() < 1e-12);
        }
        let single = summarize(&[(false, 1.)]).unwrap();
        assert!(single.roc.is_empty() && single.scores[8].is_none());
    }
}
