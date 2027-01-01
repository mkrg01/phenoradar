//! Join only the displayed OGs to the outer fits and keep each training set separate.
use super::*;
use std::rc::Rc;

#[derive(Clone)]
pub struct Row {
    pub id: String,
    pub label: String,
    pub coefficient: Option<f64>,
}
pub(super) type Top = BTreeMap<(&'static str, String), Vec<Row>>;
pub struct Effects {
    pub rows: Vec<Row>,
    pub labels: Vec<String>,
    pub groups: bool,
    pub importance: Vec<Vec<f64>>,
    pub coefficients: Option<Vec<Vec<f64>>>,
}
#[derive(Deserialize)]
struct Outer {
    condition: String,
    fold_id: String,
    feature: String,
    importance: Option<f64>,
    coefficient: Option<f64>,
}
#[derive(Deserialize)]
struct Fit {
    condition: String,
    fold_id: String,
    fit_id: String,
}
#[derive(Deserialize)]
struct Score {
    condition: String,
    fold_id: Option<String>,
    fit_id: Option<String>,
    metric: String,
    status: String,
    lambda_value: Option<f64>,
    lambda_scale: String,
    alpha: Option<f64>,
    mean: Option<f64>,
    se: Option<f64>,
    selected: Option<bool>,
}
pub struct Candidate {
    pub lambda: f64,
    pub mean: f64,
    pub se: Option<f64>,
    pub selected: bool,
}
pub struct Joint {
    pub metric: String,
    pub ratio: bool,
    pub cv: bool,
    pub cells: Vec<(f64, f64, f64, bool)>,
}

pub struct Selection {
    pub alpha: Option<String>,
    pub metric: String,
    pub ratio: bool,
    pub curves: Vec<(String, Vec<Candidate>)>,
}

#[derive(Deserialize)]
struct InnerCount {
    condition: String,
    fit_id: Option<String>,
    fold_id: Option<String>,
    alpha: f64,
    lambda_value: f64,
    nonzero_ogs: Option<usize>,
    nonzero: Option<usize>,
}
fn selection(
    dir: &Reports,
    stage: &'static str,
    order: &FoldOrder,
    data: &mut Data,
    settings: &super::super::Settings,
) -> Result<()> {
    let cv = stage == "cv";
    let mut fits = BTreeMap::<(String, String), BTreeSet<String>>::new();
    if cv {
        dir.read("cv/fits", |f: Fit| {
            fits.entry((f.condition, f.fit_id))
                .or_default()
                .insert(order.label(&f.fold_id));
            Ok(())
        })?;
    }
    let mut counts = BTreeMap::<_, Vec<f64>>::new();
    dir.read(&format!("{stage}/inner_scores"), |r: InnerCount| {
        if let Some(n) = r.nonzero_ogs.or(r.nonzero) {
            let id = r.fold_id.or(r.fit_id);
            counts
                .entry((r.condition, id, r.alpha.to_bits(), r.lambda_value.to_bits()))
                .or_default()
                .push(n as f64);
        }
        Ok(())
    })?;
    let mut sizes = BTreeMap::<_, BTreeMap<String, Vec<Candidate>>>::new();
    let mut scores =
        BTreeMap::<(String, String, String, bool), BTreeMap<String, Vec<Candidate>>>::new();
    let mut joint = BTreeMap::<String, Joint>::new();
    let mut alphas = BTreeMap::<String, BTreeSet<String>>::new();
    dir.read(&format!("{stage}/selection"), |s: Score| {
        if s.status != "cv" {
            return Ok(());
        }
        let (Some(mean), Some(lambda)) = (s.mean, s.lambda_value) else {
            return Ok(());
        };
        if lambda <= 0. || !lambda.is_finite() || !mean.is_finite() {
            return Ok(());
        }
        let at = (
            s.condition.clone(),
            s.fold_id.clone().or(s.fit_id.clone()),
            s.alpha.unwrap_or_default().to_bits(),
            lambda.to_bits(),
        );
        let id = if !cv {
            String::new()
        } else if let Some(ref fold) = s.fold_id {
            order.label(fold)
        } else if let Some(fit) = s.fit_id.clone() {
            fits.get(&(s.condition.clone(), fit.clone()))
                .map(|ids| ids.iter().cloned().collect::<Vec<_>>().join(", "))
                .unwrap_or(fit)
        } else {
            return Ok(());
        };
        if let Some(a) = s.alpha {
            let panel = joint.entry(s.condition.clone()).or_insert_with(|| Joint {
                metric: s.metric.clone(),
                ratio: s.lambda_scale == "ratio",
                cv,
                cells: vec![],
            });
            // One CV fit can serve multiple validation folds in explicit plans.
            let multiplicity = if cv && s.fold_id.is_none() {
                s.fit_id
                    .as_ref()
                    .and_then(|fit| fits.get(&(s.condition.clone(), fit.clone())))
                    .map_or(1, BTreeSet::len)
            } else {
                1
            };
            panel.cells.push((
                a,
                lambda,
                if cv { multiplicity as f64 } else { mean },
                s.selected == Some(true),
            ));
        }
        let alpha = s.alpha.map(|v| v.to_string()).unwrap_or_default();
        alphas
            .entry(s.condition.clone())
            .or_default()
            .insert(alpha.clone());
        if let Some(v) = counts.get(&at) {
            let (mean, se) = crate::metrics::mean_se(v);
            let metric = if s.fold_id.is_some() {
                "Nonzero residue coefficients"
            } else {
                "Nonzero OGs"
            };
            sizes
                .entry((
                    s.condition.clone(),
                    alpha.clone(),
                    metric.to_owned(),
                    s.lambda_scale == "ratio",
                ))
                .or_default()
                .entry(id.clone())
                .or_default()
                .push(Candidate {
                    lambda,
                    mean,
                    se,
                    selected: s.selected == Some(true),
                });
        }
        scores
            .entry((s.condition, alpha, s.metric, s.lambda_scale == "ratio"))
            .or_default()
            .entry(id)
            .or_default()
            .push(Candidate {
                lambda,
                mean,
                se: s.se,
                selected: s.selected == Some(true),
            });
        Ok(())
    })?;
    for (condition, v) in joint {
        if alphas[&condition].len() > 1 {
            data.panels.insert(
                Key {
                    stage,
                    condition,
                    collection: String::new(),
                    coefficient_group: None,
                    kind: "model_selection_grid",
                },
                Panel::Joint(v),
            );
        }
    }
    for (kind, series) in [
        ("model_selection_curve", scores),
        ("model_selection_feature_count", sizes),
    ] {
        for ((condition, alpha, metric, ratio), curves) in series {
            let mut curves: Vec<_> = curves.into_iter().collect();
            curves.sort_by(|a, b| compare(&a.0, &b.0));
            for (_, points) in &mut curves {
                points.sort_by(|a, b| a.lambda.total_cmp(&b.lambda));
            }
            let alpha = (alphas[&condition].len() > 1).then_some(alpha);
            let collection = alpha
                .as_ref()
                .map(|a| format!("alpha_{a}"))
                .unwrap_or_default();
            if cv {
                let unit = if order.groups {
                    settings.group_display_name.as_str()
                } else {
                    "Fold"
                };
                for (id, _) in &mut curves {
                    let description = id
                        .split(", ")
                        .map(|k| settings.fold(k, order.groups))
                        .collect::<Vec<_>>()
                        .join(", ");
                    *id = if id
                        .split(", ")
                        .all(|s| order.groups && settings.group_labels.contains_key(s))
                    {
                        description
                    } else {
                        format!("{unit} {description}")
                    };
                }
            }
            let key = Key {
                coefficient_group: None,
                condition,
                collection,
                stage,
                kind,
            };
            data.panels.insert(
                key,
                Panel::Selection(Selection {
                    alpha,
                    metric,
                    ratio,
                    curves,
                }),
            );
        }
    }
    Ok(())
}

pub(super) fn load(
    dir: &Reports,
    study: bool,
    order: &FoldOrder,
    data: &mut Data,
    top: Top,
    settings: &super::super::Settings,
) -> Result<()> {
    if study {
        return Ok(());
    }
    for stage in ["cv", "model"] {
        selection(dir, stage, order, data, settings)?;
    }
    let mut tables = BTreeMap::new();
    let mut folds: Vec<_> = order.labels.values().cloned().collect();
    folds.sort_by(|a, b| compare(a, b));
    for ((stage, condition), rows) in top {
        if stage == "model" {
            if rows.iter().all(|r| r.coefficient.is_some()) {
                let key = Key {
                    coefficient_group: None,
                    stage,
                    condition,
                    collection: String::new(),
                    kind: "feature_coefficients_signed_top",
                };
                data.panels.insert(key, Panel::Signed(rows));
            }
        } else if !folds.is_empty() {
            let importance = vec![vec![0.; folds.len()]; rows.len()];
            tables.insert(
                condition,
                Effects {
                    rows,
                    groups: order.groups,
                    labels: folds.clone(),
                    importance,
                    coefficients: None,
                },
            );
        }
    }
    if tables.is_empty() {
        return Ok(());
    }
    let mut seen = BTreeSet::new();
    let found = dir.read("cv/feature_importance_cv", |r: Outer| {
        let Some(table) = tables.get_mut(&r.condition) else {
            return Ok(());
        };
        let Some(i) = table.rows.iter().position(|row| row.id == r.feature) else {
            return Ok(());
        };
        let Some(j) = folds
            .iter()
            .position(|x| Some(x) == order.labels.get(&r.fold_id))
        else {
            return Ok(());
        };
        seen.insert(r.condition);
        // CV importance uses zero for an OG omitted by the training filter.
        table.importance[i][j] = 100. * r.importance.unwrap_or_default();
        if let Some(beta) = r.coefficient {
            table
                .coefficients
                .get_or_insert_with(|| vec![vec![0.; folds.len()]; table.rows.len()])[i][j] = beta;
        }
        Ok(())
    })?;
    if found {
        for (condition, table) in tables {
            if !seen.contains(&condition) {
                continue;
            }
            let values = Rc::new(table);
            let key = |kind| Key {
                coefficient_group: None,
                stage: "cv",
                condition: condition.clone(),
                collection: String::new(),
                kind,
            };
            data.panels.insert(
                key("feature_importance_by_fold_heatmap"),
                Panel::Effects(Rc::clone(&values), true),
            );
            if values.coefficients.is_some() {
                data.panels.insert(
                    key("feature_importance_and_coefficients"),
                    Panel::Effects(values, false),
                );
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::super::{Settings, svg::pages};
    use super::*;

    #[test]
    fn log_scale_preserves_candidate_values_and_requires_positive_error_limits() {
        let draw = |metric: &str, se| {
            let points = vec![
                Candidate {
                    lambda: 0.01,
                    mean: 0.02,
                    se: Some(se),
                    selected: true,
                },
                Candidate {
                    lambda: 1.,
                    mean: 0.4,
                    se: None,
                    selected: false,
                },
            ];
            let panel = Panel::Selection(Selection {
                alpha: None,
                metric: metric.into(),
                ratio: true,
                curves: vec![(String::new(), points)],
            });
            pages("curve", &panel, &Settings::default()).remove(0)
        };
        let curve = draw("log_loss", 0.01);
        assert!(curve.contains("Log loss (log scale)"));
        assert!(curve.contains("λ / λmax = 0.01 · Mean = 0.02 · s.e. = 0.01 · Selected"));
        for curve in [
            draw("log_loss", 0.02),
            draw("log_loss", 0.03),
            draw("mcc", 0.01),
        ] {
            assert!(!curve.contains("log scale"));
            assert!(!curve.contains("NaN") && !curve.contains("inf"));
        }
    }

    #[test]
    fn log_color_scale_is_for_final_loss_only() {
        let draw = |metric: &str, cv, low| {
            let panel = Panel::Joint(Joint {
                metric: metric.into(),
                ratio: false,
                cv,
                cells: vec![(0., 1., low, true), (1., 1., 0.5, false)],
            });
            pages("grid", &panel, &Settings::default()).remove(0)
        };
        let grid = draw("log_loss", false, 0.005);
        assert!(grid.contains("Mean inner CV log loss (log scale)"));
        assert!(grid.contains(">0.05</text>"));
        assert!(grid.contains("<linearGradient"));
        for grid in [
            draw("log_loss", false, 0.),
            draw("log_loss", false, 0.1),
            draw("balanced_accuracy", false, 0.005),
            draw("log_loss", true, 1.),
        ] {
            assert!(!grid.contains("log scale"));
        }
    }
}
