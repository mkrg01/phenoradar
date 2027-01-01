use super::*;
use std::rc::Rc;

#[derive(Deserialize)]
struct Target {
    sample_id: String,
    pool: String,
    true_label: Option<usize>,
}
#[derive(Deserialize)]
struct Prediction {
    condition: String,
    sample_id: String,
    prob: f64,
    true_label: Option<usize>,
    fold_id: Option<String>,
    logit: Option<f64>,
}
#[derive(Deserialize)]
struct Audit {
    condition: String,
    pool: String,
    sample_id: String,
    status: String,
    prob: f64,
    refit_prob_min: Option<f64>,
    refit_prob_max: Option<f64>,
    robust: Option<bool>,
}
pub struct TargetScores {
    pub sample: String,
    pub final_prob: f64,
    pub groups: bool,
    pub labels: Rc<Vec<String>>,
    pub probs: Vec<f64>,
}

// Keep these scores outside the held-out evaluation. Older runs and
// final-only fits have no outer target table.
fn outer_scores(
    dir: &Reports,
    order: &FoldOrder,
) -> Result<BTreeMap<(String, String), TargetScores>> {
    let mut folds = order.labels.iter().collect::<Vec<_>>();
    folds.sort_by(|a, b| compare(a.1, b.1));
    let labels = Rc::new(
        folds
            .iter()
            .map(|(_, label)| (*label).clone())
            .collect::<Vec<_>>(),
    );
    let index: BTreeMap<_, _> = folds
        .iter()
        .enumerate()
        .map(|(i, (id, _))| (id.as_str(), i))
        .collect();
    let mut rows = BTreeMap::new();
    dir.read("cv/target_predictions_by_fold", |r: Prediction| {
        let i = r
            .fold_id
            .as_deref()
            .and_then(|id| index.get(id))
            .ok_or_else(|| anyhow::anyhow!("unknown outer fold in target predictions"))?;
        let row = rows
            .entry((r.condition, r.sample_id.clone()))
            .or_insert_with(|| TargetScores {
                sample: r.sample_id,
                final_prob: 0.,
                groups: order.groups,
                labels: labels.clone(),
                probs: vec![f64::NAN; labels.len()],
            });
        ensure!(
            row.probs[*i].is_nan() && (0.0..=1.).contains(&r.prob),
            "invalid or duplicate outer-fold target probability"
        );
        row.probs[*i] = r.prob;
        Ok(())
    })?;
    ensure!(
        rows.values()
            .all(|row| row.probs.iter().all(|p| p.is_finite())),
        "incomplete outer-fold target probabilities"
    );
    Ok(rows)
}

pub struct Interval {
    pub id: String,
    pub prob: f64,
    pub low: f64,
    pub high: f64,
    pub stable: bool,
}

pub type Distribution = [Vec<f64>; 3];
pub struct Folds {
    pub groups: bool,
    pub rows: Vec<(String, Distribution)>,
}
#[derive(Default)]
struct Samples {
    values: Distribution,
    by_fold: BTreeMap<String, Distribution>,
    outer: Vec<Rc<TargetScores>>,
    scores: BTreeMap<String, Vec<(bool, f64)>>,
}

fn sort(v: &mut Distribution) {
    for values in v {
        values.sort_unstable_by(f64::total_cmp);
    }
}
impl Samples {
    fn folds(self, order: &FoldOrder) -> Folds {
        let mut rows: Vec<_> = self
            .by_fold
            .into_iter()
            .map(|(id, mut d)| {
                sort(&mut d);
                let label = order.label(&id);
                (label, d)
            })
            .collect();
        rows.sort_by(|a, b| compare(&a.0, &b.0));
        Folds {
            groups: order.groups,
            rows,
        }
    }
}

pub(super) fn load(
    dir: &Reports,
    study: bool,
    order: &FoldOrder,
    data: &mut Data,
    names: &Names,
) -> Result<()> {
    let mut targets = BTreeMap::new();
    dir.read("prediction/targets", |r: Target| {
        targets.insert(r.sample_id, (r.pool, r.true_label));
        Ok(())
    })?;
    let mut cv_groups = BTreeMap::new();
    let mut outer = outer_scores(dir, order)?;
    for (stage, path) in [
        ("cv", "cv/prediction_cv"),
        ("prediction", "prediction/prediction"),
    ] {
        let cv = stage == "cv";
        if cv && study {
            continue;
        }
        let mut candidates = evidence::Candidates::default();
        let mut panels = BTreeMap::<_, Samples>::new();
        dir.read(path, |r: Prediction| {
            let (pool, state) = targets
                .get(&r.sample_id)
                .filter(|_| !cv)
                .map_or_else(|| (String::new(), r.true_label), Clone::clone);
            ensure!(
                state.is_none_or(|s| s < 2) && (0.0..=1.0).contains(&r.prob),
                "invalid prediction"
            );
            candidates.add(
                &r.condition,
                &pool,
                r.fold_id.as_deref().unwrap_or(""),
                &r.sample_id,
                state,
                r.prob,
            );
            let s = panels.entry((r.condition.clone(), pool)).or_default();
            if !cv && let Some(mut row) = outer.remove(&(r.condition, r.sample_id)) {
                row.final_prob = r.prob;
                s.outer.push(Rc::new(row));
            }
            let index = state.unwrap_or(2);
            s.values[index].push(r.prob);
            let fold = r.fold_id.unwrap_or_default();
            if let (Some(label), Some(z)) = (state, r.logit) {
                ensure!(z.is_finite(), "nonfinite logit");
                s.scores
                    .entry(fold.clone())
                    .or_default()
                    .push((label == 1, z));
            }
            if cv && !fold.is_empty() {
                s.by_fold.entry(fold).or_default()[index].push(r.prob);
            }
            Ok(())
        })?;
        candidates.finish(dir, stage, data, names, order)?;
        for ((condition, pool), mut s) in panels {
            let key = |kind| Key {
                coefficient_group: None,
                stage,
                kind,
                condition: condition.clone(),
                collection: pool.clone(),
            };
            if !s.outer.is_empty() {
                s.outer.sort_by(|a, b| {
                    b.final_prob
                        .total_cmp(&a.final_prob)
                        .then(a.sample.cmp(&b.sample))
                });
                if let Some(samples) = data.samples.get_mut(&key("species_probability_by_trait")) {
                    let rows: BTreeMap<_, _> = s
                        .outer
                        .iter()
                        .map(|row| (row.sample.as_str(), row))
                        .collect();
                    for sample in samples {
                        sample.outer = rows.get(sample.sample.as_str()).map(|row| Rc::clone(row));
                    }
                }
                data.panels.insert(
                    key("target_probability_by_fold"),
                    Panel::TargetFolds(std::mem::take(&mut s.outer)),
                );
            }
            let mut values = std::mem::take(&mut s.values);
            sort(&mut values);
            if !values[0].is_empty() || !values[1].is_empty() {
                let cells = std::array::from_fn(|z| {
                    let n = values[z].partition_point(|&v| v < 0.5);
                    [n, values[z].len() - n]
                });
                data.panels
                    .insert(key("confusion_matrix"), Panel::Confusion(cells));
                if s.scores.values().map(Vec::len).sum::<usize>()
                    == values[0].len() + values[1].len()
                {
                    diagnostics::insert(data, key, cv, order, &s.scores)?;
                }
            }
            if cv {
                cv_groups.insert(condition.clone(), values.clone());
                if !s.by_fold.is_empty() {
                    data.panels.insert(
                        key("species_probability_by_fold_and_trait"),
                        Panel::ByFold(s.folds(order)),
                    );
                }
            }
            if !values[2].is_empty() {
                let mut bins = [0; 10];
                for &p in &values[2] {
                    bins[((p * 10.) as usize).min(9)] += 1;
                }
                data.panels
                    .insert(key("probability_distribution"), Panel::Histogram(bins));
                if let Some(cv) = cv_groups.get(&condition) {
                    let mut combined = cv.clone();
                    combined[2] = values[2].clone();
                    data.panels.insert(
                        key("species_probability_cv_and_inference"),
                        Panel::Probabilities(combined),
                    );
                }
            }
            data.panels.insert(
                key("species_probability_by_trait"),
                Panel::Probabilities(values),
            );
        }
    }
    let mut intervals = BTreeMap::new();
    dir.read("prediction/prediction_robustness", |r: Audit| {
        if r.status != "complete" {
            return Ok(());
        }
        if let (Some(low), Some(high), Some(stable)) =
            (r.refit_prob_min, r.refit_prob_max, r.robust)
        {
            intervals.insert(
                (r.condition.clone(), r.pool.clone(), r.sample_id.clone()),
                (low, high, stable),
            );
            if r.pool != "discovery_inference" || r.prob < 0.5 {
                return Ok(());
            }
            let key = Key {
                coefficient_group: None,
                stage: "prediction",
                condition: r.condition,
                kind: "prediction_robustness",
                collection: r.pool,
            };
            if let Panel::Robustness(items) = data
                .panels
                .entry(key)
                .or_insert_with(|| Panel::Robustness(vec![]))
            {
                items.push(Interval {
                    id: r.sample_id,
                    prob: r.prob,
                    low,
                    high,
                    stable,
                });
            }
        }
        Ok(())
    })?;
    for (key, samples) in &mut data.samples {
        for sample in samples.iter_mut() {
            if key.stage == "prediction" {
                sample.stability = intervals.remove(&(
                    key.condition.clone(),
                    key.collection.clone(),
                    sample.sample.clone(),
                ));
            }
        }
        if key.stage == "prediction" && key.collection == "discovery_inference" {
            let points: Vec<_> = samples
                .iter()
                .filter_map(|s| {
                    if s.state.is_some() {
                        return None;
                    }
                    let (lo, _, _) = s.stability?;
                    Some((s.sample.clone(), lo.min(s.probability), s.reference?))
                })
                .collect();
            if !points.is_empty() {
                let overview = Key {
                    coefficient_group: None,
                    stage: "prediction",
                    condition: key.condition.clone(),
                    collection: key.collection.clone(),
                    kind: "candidate_sensitivity",
                };
                data.panels.insert(overview, Panel::Sensitivity(points));
            }
        }
        samples.sort_by(|a, b| {
            b.probability
                .total_cmp(&a.probability)
                .then(a.sample.cmp(&b.sample))
                .then(a.fold.cmp(&b.fold))
        });
    }
    for panel in data.panels.values_mut() {
        if let Panel::Robustness(v) = panel {
            v.sort_by(|a, b| b.prob.total_cmp(&a.prob).then(a.id.cmp(&b.id)));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::workflow::figures::{Settings, svg};
    use std::fs;

    #[test]
    fn ranks_and_boxes_are_independent_of_sample_order() {
        let d = tempfile::tempdir().unwrap();
        fs::create_dir(d.path().join("cv")).unwrap();
        let rows = [
            "2\ta\t0\t0.9",
            "2\tb\t0\t0.1",
            "2\tc\t0\t0.1",
            "1\td\t1\t1",
            "1\te\t1\t0",
        ];
        let plot = |lines: &[&str]| {
            let text = lines
                .iter()
                .map(|s| format!("A\t{s}\n"))
                .collect::<String>();
            fs::write(
                d.path().join("cv/prediction_cv.tsv"),
                format!("condition\tfold_id\tsample_id\ttrue_label\tprob\n{text}"),
            )
            .unwrap();
            let mut data = Data::default();
            load(
                &Reports::current(d.path()),
                false,
                &FoldOrder::default(),
                &mut data,
                &Names::default(),
            )
            .unwrap();
            let svg_for = |kind| {
                svg::draw(
                    kind,
                    &data.panels[&Key {
                        coefficient_group: None,
                        stage: "cv",
                        condition: "A".into(),
                        collection: String::new(),
                        kind,
                    }],
                    &Settings::default(),
                )
            };
            (
                svg_for("species_probability_by_trait"),
                svg_for("species_probability_by_fold_and_trait"),
            )
        };
        let mut reversed = rows;
        reversed.reverse();
        let plots = plot(&rows);
        assert_eq!(plots, plot(&reversed));
        for (svg, n) in [(&plots.0, 2), (&plots.1, 1)] {
            assert_eq!(svg.matches("class=\"iqr\"").count(), n);
            assert_eq!(svg.matches("class=\"median\"").count(), n);
            for group in svg.split("class=\"distribution\"").skip(1) {
                let coords: Vec<_> = group
                    .split("</g>")
                    .next()
                    .unwrap()
                    .lines()
                    .filter(|r| r.starts_with("<circle"))
                    .map(|r| {
                        let f = |field| {
                            r.split(field)
                                .nth(1)
                                .unwrap()
                                .split('"')
                                .next()
                                .unwrap()
                                .parse::<f64>()
                                .unwrap()
                        };
                        (f("cx=\""), f("cy=\""))
                    })
                    .collect();
                assert!(coords.len() >= 2);
                assert!(
                    coords
                        .windows(2)
                        .all(|ab| ab[0].0 < ab[1].0 && ab[0].1 >= ab[1].1)
                );
            }
        }
    }
}
