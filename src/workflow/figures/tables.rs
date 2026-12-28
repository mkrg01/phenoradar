pub(super) mod audit;
mod contrasts;
pub(super) mod enrichment;
pub(super) mod profiles;
pub(super) mod tree;
pub(super) use contrasts::Contrasts;
mod evidence;
pub(super) use evidence::Evidence;
mod models;
pub(super) use models::{Effects, Row, Selection};
mod diagnostics;
pub(super) use diagnostics::{Curve, Performance};
mod predictions;
use super::{Names, label};
use anyhow::{Result, ensure};
pub(super) use predictions::{Distribution, Folds, Interval};
use serde::Deserialize;
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
};

#[derive(PartialOrd, Ord, PartialEq, Eq)]
pub(super) struct Key {
    pub stage: &'static str,
    pub condition: String,
    pub kind: &'static str,
    pub collection: String,
    pub coefficient_group: Option<crate::enrichment::CoefficientGroup>,
}

pub(super) struct Point {
    pub label: String,
    pub value: f64,
    pub adjusted: f64,
    pub member_ogs: Option<usize>,
}

#[derive(Deserialize, Clone)]
pub(super) struct Comparison {
    pub condition: String,
    pub sample_id: String,
    pub prob: f64,
    pub phylo_prob: Option<f64>,
    pub positive_candidate: Option<bool>,
}

pub(super) enum Panel {
    Audit(audit::Audit),
    Profiles(std::rc::Rc<profiles::Profiles>, profiles::View),
    Tree(tree::View),
    Importance(Vec<Point>, bool),
    Enrichment(Vec<Point>),
    Stability(Vec<enrichment::Stability>),
    Matrix(enrichment::Matrix),
    Probabilities(Distribution),
    Phylogeny(Vec<Comparison>, bool),
    ByFold(Folds),
    Contrasts(Contrasts),
    Sensitivity(Vec<(String, f64, f64)>),
    Histogram([usize; 10]),
    Robustness(Vec<Interval>),
    Confusion([[usize; 2]; 2]),
    Curve(Curve),
    Performance(Box<Performance>),
    Signed(Vec<Row>),
    Effects(std::rc::Rc<Effects>, bool),
    Selection(Selection),
}

#[derive(Default)]
pub(super) struct Data {
    pub panels: BTreeMap<Key, Panel>,
    pub ogs: BTreeSet<String>,
    pub samples: BTreeMap<Key, Vec<Evidence>>,
}

use crate::output::read;

#[derive(Deserialize)]
struct Importance {
    condition: String,
    feature: String,
    importance: Option<f64>,
    importance_mean: Option<f64>,
    coefficient: Option<f64>,
    training_group_count: Option<String>,
}
#[derive(Deserialize)]
struct Feature {
    feature: String,
}
#[derive(Deserialize)]
struct Metric {
    training_group_count: String,
}
impl Data {
    pub fn load(
        dir: &Path,
        names: &Names,
        kegg: Option<&Path>,
        settings: &super::Settings,
    ) -> Result<Self> {
        let draw = settings.enabled;
        let mut data = Self::default();
        let mut study = false;
        let mut top = models::Top::default();
        read(dir, "cv/condition_metrics", |m: Metric| {
            study |= m.training_group_count != "all";
            Ok(())
        })?;
        for (stage, path) in [
            ("cv", "cv/feature_stability"),
            ("model", "model/feature_importance"),
        ] {
            let cv = stage == "cv";
            let found = read(dir, path, |r: Importance| {
                data.ogs.insert(r.feature.clone());
                if !draw
                    || r.training_group_count
                        .as_deref()
                        .is_some_and(|c| c != "all")
                {
                    return Ok(());
                }
                let value = if cv { r.importance_mean } else { r.importance }.unwrap_or_default();
                if value > 0. && value.is_finite() {
                    let rows = top.entry((stage, r.condition.clone())).or_default();
                    if rows.len() == 20 {
                        return Ok(());
                    }
                    rows.push(Row {
                        id: r.feature.clone(),
                        label: names.label(&r.feature),
                        coefficient: r.coefficient,
                    });
                    let key = Key {
                        coefficient_group: None,
                        stage,
                        condition: r.condition,
                        kind: "feature_importance_top",
                        collection: String::new(),
                    };
                    if let Panel::Importance(v, _) = data
                        .panels
                        .entry(key)
                        .or_insert_with(|| Panel::Importance(vec![], cv))
                    {
                        // Both reports are already sorted by decreasing importance.
                        v.push(Point {
                            value: value * 100.,
                            label: names.label(&r.feature),
                            adjusted: 0.,
                            member_ogs: None,
                        });
                    }
                }
                Ok(())
            })?;
            if cv
                && !found
                && !read(dir, "cv/cv_contribution", |f: Feature| {
                    data.ogs.insert(f.feature);
                    Ok(())
                })?
                && !names.0.is_empty()
            {
                read(dir, "cv/reference_og", |f: Feature| {
                    data.ogs.insert(f.feature);
                    Ok(())
                })?;
            }
        }
        if !dir.join("model").is_dir() && dir.join("prediction").is_dir() {
            data.ogs.extend(names.0.keys().cloned());
        }
        if !draw {
            return Ok(data);
        }
        let mut comparisons = BTreeMap::<String, Vec<Comparison>>::new();
        read(
            dir,
            "phylogeny/phylogenetic_comparison",
            |row: Comparison| {
                if row.phylo_prob.is_some() {
                    comparisons
                        .entry(row.condition.clone())
                        .or_default()
                        .push(row);
                }
                Ok(())
            },
        )?;
        for (condition, rows) in comparisons {
            let key = |kind| Key {
                coefficient_group: None,
                stage: "phylogeny",
                condition: condition.clone(),
                kind,
                collection: String::new(),
            };
            let mut candidates: Vec<_> = rows
                .iter()
                .filter(|r| r.positive_candidate == Some(true))
                .cloned()
                .collect();
            data.panels.insert(
                key("model_vs_phylogenetic_probability"),
                Panel::Phylogeny(rows, false),
            );
            if !candidates.is_empty() {
                let gap = |x: &Comparison| x.prob - x.phylo_prob.unwrap();
                candidates.sort_by(|a, b| {
                    gap(b)
                        .total_cmp(&gap(a))
                        .then(a.sample_id.cmp(&b.sample_id))
                });
                candidates.truncate(20);
                data.panels.insert(
                    key("phylogenetic_positive_candidates"),
                    Panel::Phylogeny(candidates, true),
                );
            }
        }
        let order = FoldOrder::load(dir, study)?;
        predictions::load(dir, study, &order, &mut data, names)?;
        if !study {
            contrasts::load(dir, &top, &mut data)?;
            audit::load(dir, &order, &mut data)?;
            for stage in ["cv", "prediction"] {
                audit::expression(
                    &dir.join(stage),
                    stage,
                    names,
                    settings.profile_top_features,
                    &mut data,
                )?;
            }
        }
        models::load(dir, study, &order, &mut data, top, settings)?;
        enrichment::load(dir, names, kegg, &mut data)?;
        Ok(data)
    }
}

#[derive(Deserialize)]
struct PlanRow {
    fold_id: String,
    validation_group_ids: String,
}

#[derive(Default)]
struct FoldOrder {
    labels: BTreeMap<String, String>,
    groups: bool,
}
impl FoldOrder {
    fn load(dir: &Path, study: bool) -> Result<Self> {
        let mut labels = BTreeMap::new();
        if !study {
            read(dir, "cv/plan", |row: PlanRow| {
                labels.insert(row.fold_id, row.validation_group_ids);
                Ok(())
            })?;
        }
        // Use group IDs only for a one-to-one correspondence with folds.
        let groups = !labels.is_empty()
            && labels.values().all(|s| s.split_whitespace().count() == 1)
            && labels.values().collect::<BTreeSet<_>>().len() == labels.len();
        if !groups {
            for (id, label) in &mut labels {
                label.clone_from(id);
            }
        }
        Ok(Self { labels, groups })
    }
    fn label(&self, id: &str) -> String {
        self.labels
            .get(id)
            .cloned()
            .unwrap_or_else(|| id.to_owned())
    }
}
fn compare(a: &str, b: &str) -> std::cmp::Ordering {
    let token = |s: &str| s.parse::<u64>().ok().map_or((1, 0), |v| (0, v));
    token(a).cmp(&token(b)).then(a.cmp(b))
}
