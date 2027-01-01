pub(super) mod audit;
mod contrasts;
pub(super) mod enrichment;
pub(super) mod profiles;
pub(super) mod tree;
pub(super) use contrasts::Contrasts;
mod evidence;
pub(super) use evidence::{Evidence, Site, Term};
mod models;
pub(super) use models::{Effects, Joint, Row, Selection};
mod diagnostics;
pub(super) use diagnostics::{Curve, Performance};
mod predictions;
use super::{Names, label};
use anyhow::{Result, ensure};
pub(super) use predictions::{Distribution, Folds, Interval, TargetScores};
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
    pub effective_ogs: Option<f64>,
    pub resolution: Option<f64>,
}

#[derive(Deserialize, Clone)]
pub(super) struct Comparison {
    pub condition: String,
    pub sample_id: String,
    pub prob: f64,
    pub phylo_prob: Option<f64>,
    pub positive_candidate: Option<bool>,
    #[serde(skip)]
    pub name: Option<String>,
}

pub(super) enum Panel {
    Learning(Learning),
    Joint(models::Joint),
    Audit(audit::Audit),
    Profiles(std::rc::Rc<profiles::Profiles>, profiles::View),
    Tree(tree::View),
    Importance(Vec<Point>, bool),
    Enrichment(Vec<Point>),
    Stability(Vec<enrichment::Stability>),
    Matrix(enrichment::Matrix),
    Probabilities(Distribution),
    ProbabilityScatter(Vec<Comparison>),
    CandidateScatter(Vec<Comparison>),
    CandidateDifferences(Vec<Comparison>),
    ByFold(Folds),
    TargetFolds(Vec<std::rc::Rc<TargetScores>>),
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

use super::Reports;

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
    condition: String,
    training_group_count: String,
    aggregation: String,
    balanced_accuracy: Option<f64>,
    mcc: Option<f64>,
    roc_auc: Option<f64>,
    average_precision: Option<f64>,
    brier: Option<f64>,
    log_loss: Option<f64>,
}

#[derive(Default)]
pub(super) struct Learning {
    pub sizes: BTreeMap<usize, Vec<diagnostics::Metrics>>,
}

impl Data {
    pub fn load(
        dir: &Reports,
        names: &Names,
        kegg: Option<&Path>,
        settings: &super::Settings,
    ) -> Result<Self> {
        let draw = settings.enabled;
        let mut data = Self::default();
        let mut study = false;
        let mut top = models::Top::default();
        dir.read("cv/condition_metrics", |m: Metric| {
            if m.training_group_count != "all" {
                study = true;
                if draw {
                    let key = Key {
                        stage: "cv",
                        condition: m.condition,
                        kind: match m.aggregation.as_str() {
                            "macro" => "learning_curve_macro",
                            "pooled" => "learning_curve_pooled",
                            _ => anyhow::bail!("unknown study aggregation"),
                        },
                        collection: String::new(),
                        coefficient_group: None,
                    };
                    if let Panel::Learning(v) = data
                        .panels
                        .entry(key)
                        .or_insert_with(|| Panel::Learning(Learning::default()))
                    {
                        v.sizes
                            .entry(m.training_group_count.parse()?)
                            .or_default()
                            .push([
                                m.balanced_accuracy,
                                m.mcc,
                                m.roc_auc,
                                m.average_precision,
                                m.brier,
                                m.log_loss,
                            ]);
                    }
                }
            }
            Ok(())
        })?;
        for (stage, path) in [
            ("cv", "cv/feature_stability"),
            ("model", "model/feature_importance"),
        ] {
            let cv = stage == "cv";
            let found = dir.read(path, |r: Importance| {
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
                            effective_ogs: None,
                            resolution: None,
                        });
                    }
                }
                Ok(())
            })?;
            if cv
                && !found
                && !dir.read("cv/cv_contribution", |f: Feature| {
                    data.ogs.insert(f.feature);
                    Ok(())
                })?
                && !names.0.is_empty()
            {
                dir.read("cv/reference_og", |f: Feature| {
                    data.ogs.insert(f.feature);
                    Ok(())
                })?;
            }
        }
        if !dir.has_stage("model") && dir.has_stage("prediction") {
            data.ogs.extend(names.0.keys().cloned());
        }
        if !draw {
            return Ok(data);
        }
        let mut comparisons = BTreeMap::<String, Vec<Comparison>>::new();
        dir.read("phylogeny/phylogenetic_comparison", |row: Comparison| {
            if row.phylo_prob.is_some() {
                comparisons
                    .entry(row.condition.clone())
                    .or_default()
                    .push(row);
            }
            Ok(())
        })?;
        let mut species = BTreeMap::new();
        dir.read("phylogeny/species_names", |(id, name): (String, String)| {
            species.insert(id, name);
            Ok(())
        })?;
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
                Panel::ProbabilityScatter(rows),
            );
            if !candidates.is_empty() {
                for r in &mut candidates {
                    r.name = species.get(&r.sample_id).cloned();
                }
                let gap = |x: &Comparison| x.prob - x.phylo_prob.unwrap();
                candidates.sort_by(|a, b| {
                    gap(b)
                        .total_cmp(&gap(a))
                        .then(a.sample_id.cmp(&b.sample_id))
                });
                data.panels.insert(
                    key("phylogenetic_positive_candidates"),
                    Panel::CandidateDifferences(candidates.iter().take(20).cloned().collect()),
                );
                data.panels.insert(
                    key("phylogenetic_positive_candidates_scatter"),
                    Panel::CandidateScatter(candidates),
                );
            }
        }
        let order = FoldOrder::load(dir, study)?;
        predictions::load(dir, study, &order, &mut data, names)?;
        if !study {
            contrasts::load(dir, &top, &mut data)?;
            audit::load(dir, &order, &mut data)?;
            for stage in ["cv", "prediction"] {
                audit::expression(dir, stage, names, settings.profile_top_features, &mut data)?;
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
    fn load(dir: &Reports, study: bool) -> Result<Self> {
        let mut labels = BTreeMap::new();
        if !study {
            dir.read("cv/plan", |row: PlanRow| {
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
