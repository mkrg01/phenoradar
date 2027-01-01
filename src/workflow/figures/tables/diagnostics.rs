//! ROC and precision–recall curves use logits, including when probabilities round to 0 or 1.
use super::*;
use crate::metrics::curves::{Line, average, summarize};
pub(in crate::workflow::figures) type Metrics = [Option<f64>; 6];
pub struct Curve {
    pub line: Line,
    pub folds: Vec<Line>,
    pub pr: bool,
    pub area: f64,
    pub baseline: f64,
}
pub struct Performance {
    pub groups: bool,
    pub rows: Vec<(String, Metrics)>,
    pub pooled: Metrics,
    pub means: Metrics,
    pub counts: [usize; 2],
}

fn displayed(m: crate::metrics::Scores) -> Metrics {
    [m[3], m[4], m[5], m[8], m[1], m[0]]
}

pub(super) fn insert(
    data: &mut Data,
    key: impl Fn(&'static str) -> Key,
    cv: bool,
    order: &FoldOrder,
    folds: &BTreeMap<String, Vec<(bool, f64)>>,
) -> Result<()> {
    let all: Vec<_> = folds.values().flatten().copied().collect();
    let positives = all.iter().filter(|(label, _)| *label).count();
    let counts = [all.len() - positives, positives];
    let full = summarize(&all)?;
    let pooled = displayed(full.scores);
    for (name, pr, line, id) in [
        ("roc_curve_pooled", false, full.roc, 2),
        ("pr_curve_pooled", true, full.pr, 3),
    ] {
        if let Some(area) = pooled[id] {
            data.panels.insert(
                key(name),
                Panel::Curve(Curve {
                    line,
                    folds: vec![],
                    pr,
                    area,
                    baseline: full.prevalence,
                }),
            );
        }
    }
    if !cv {
        // Score both sources from their logits, including runs saved before
        // average precision was added to the metrics tables.
        let panel = key("performance_metrics_cv_vs_external_test");
        let mut source = key("performance_metrics");
        source.stage = "cv";
        source.collection.clear();
        if panel.collection == "external_test"
            && let Some(Panel::Performance(v)) = data.panels.get(&source)
        {
            let comparison = [v.means, v.pooled, pooled];
            data.panels.insert(
                panel,
                Panel::Audit(audit::Audit::Comparison(
                    Box::new(comparison),
                    [v.counts, counts],
                )),
            );
        }
        return Ok(());
    }
    let mut rows = vec![];
    let (mut rocs, mut prs, mut prevalence) = (vec![], vec![], 0.);
    for (id, values) in folds {
        let fold = summarize(values)?;
        if !fold.roc.is_empty() {
            rocs.push(fold.roc);
            prs.push(fold.pr);
            prevalence += fold.prevalence;
        }
        rows.push((order.label(id), displayed(fold.scores)));
    }
    rows.sort_by(|a, b| compare(&a.0, &b.0));
    let means: Metrics = std::array::from_fn(|i| {
        let mut iter = rows.iter().filter_map(|r| r.1[i]);
        let n = iter.clone().count();
        (n > 0).then(|| iter.by_ref().sum::<f64>() / n as f64)
    });
    if rocs.len() > 1 {
        for (name, pr, folds, id) in [
            ("roc_curve_macro", false, rocs, 2),
            ("pr_curve_macro", true, prs, 3),
        ] {
            let line = average(&folds, pr);
            let baseline = prevalence / folds.len() as f64;
            data.panels.insert(
                key(name),
                Panel::Curve(Curve {
                    line,
                    folds,
                    pr,
                    area: means[id].unwrap(),
                    baseline,
                }),
            );
        }
    }
    data.panels.insert(
        key("performance_metrics"),
        Panel::Performance(Box::new(Performance {
            groups: order.groups,
            rows,
            pooled,
            means,
            counts,
        })),
    );
    Ok(())
}
