//! Match the saved tests by ID. Display names never enter ranking or joins.
use super::{Data, Key, Names, Panel, Point, Reports, label};
use crate::enrichment::CoefficientGroup;
use anyhow::{Result, ensure};
use serde::Deserialize;
use std::{collections::BTreeMap, path::Path};

type GroupKey = (String, String, Option<CoefficientGroup>);

#[derive(Deserialize)]
struct Test {
    condition: String,
    collection: String,
    coefficient_group: Option<CoefficientGroup>,
    term: String,
    term_name: String,
    enrichment_ratio: f64,
    p_value: f64,
    p_adjusted: f64,
    positive_member_features: usize,
    member_ogs: Option<usize>,
    effective_ogs: Option<f64>,
    n_draws: Option<usize>,
    method: Option<String>,
}
#[derive(Deserialize)]
struct Link {
    condition: String,
    collection: String,
    coefficient_group: Option<CoefficientGroup>,
    term: String,
    orthogroup: String,
    annotation_weight: Option<f64>,
    importance_share: Option<f64>,
    positive_features: usize,
    cell_type_cpm: Option<f64>,
    observed_share: Option<f64>,
}
#[derive(Deserialize)]
struct Aspect {
    term: String,
    aspect: String,
}
#[derive(Clone, Copy, PartialEq)]
pub(in crate::workflow::figures) enum Kind {
    Annotation,
    Contribution,
    Cpm,
    Profile,
}
pub(in crate::workflow::figures) struct Matrix {
    pub labels: Vec<String>,
    pub rows: Vec<(String, Vec<f64>)>,
    pub kind: Kind,
    pub binary: bool,
}
#[derive(Default)]
struct Weights {
    importance: f64,
    membership: Vec<f64>,
    numerator: Vec<f64>,
    cpm: Vec<f64>,
}
#[derive(Default)]
struct Group {
    tests: Vec<Test>,
    columns: BTreeMap<String, usize>,
    rows: BTreeMap<String, Weights>,
    has_cpm: bool,
}
fn max(v: &[f64]) -> f64 {
    v.iter().copied().fold(0., f64::max)
}
pub(in crate::workflow::figures) const ROWS: usize = 20;

pub(in crate::workflow::figures) fn load(
    dir: &Reports,
    names: &Names,
    kegg: Option<&Path>,
    data: &mut Data,
) -> Result<()> {
    let mut lookup = BTreeMap::new();
    if let Some(k) = kegg {
        for kind in ["module", "pathway"] {
            lookup.insert(
                format!("kegg_{kind}"),
                crate::enrichment::kegg_names(k, kind)?,
            );
        }
    }
    let mut aspects = BTreeMap::new();
    for go in ["model/go_terms", "cv/go_terms"] {
        dir.read(go, |r: Aspect| {
            aspects.insert(r.term, r.aspect);
            Ok(())
        })?;
    }
    let mut groups = BTreeMap::<GroupKey, Group>::new();
    dir.read("model/enrichment", |mut r: Test| {
        if (r.collection != "cell_type" && r.positive_member_features == 0)
            || !r.enrichment_ratio.is_finite()
        {
            return Ok(());
        }
        if r.term_name.is_empty()
            && let Some(name) = lookup.get(&r.collection).and_then(|t| t.get(&r.term))
        {
            r.term_name = name.clone();
        }
        groups
            .entry((
                r.condition.clone(),
                r.collection.clone(),
                r.coefficient_group,
            ))
            .or_default()
            .tests
            .push(r);
        Ok(())
    })?;
    for ((_, collection, _), g) in &mut groups {
        g.tests.sort_by(|a, b| {
            a.p_adjusted
                .total_cmp(&b.p_adjusted)
                .then(a.p_value.total_cmp(&b.p_value))
                .then(b.enrichment_ratio.total_cmp(&a.enrichment_ratio))
                .then(a.term.cmp(&b.term))
        });
        if collection != "cell_type" {
            g.tests.truncate(12);
        }
        g.columns = g
            .tests
            .iter()
            .enumerate()
            .map(|(j, t)| (t.term.clone(), j))
            .collect();
    }
    stability(dir, &groups, &aspects, data)?;
    if groups.is_empty() {
        return Ok(());
    }
    dir.read("model/feature_annotation", |r: Link| {
        let Some(g) = groups.get_mut(&(r.condition, r.collection, r.coefficient_group)) else {
            return Ok(());
        };
        let Some(&j) = g.columns.get(&r.term) else {
            return Ok(());
        };
        let Some(weight) = r.importance_share.filter(|x| *x > 0.) else {
            return Ok(());
        };
        let n = g.tests.len();
        let v = g.rows.entry(r.orthogroup).or_insert_with(|| Weights {
            importance: weight,
            membership: vec![0.; n],
            numerator: vec![0.; n],
            cpm: vec![0.; n],
        });
        let a = r.annotation_weight.unwrap_or_default();
        v.membership[j] = a;
        // Older runs have no observed_share. Reconstruct before normalizing
        // over every contributing OG, including rows outside the figure.
        let mass = if g.tests[j].method.as_deref() == Some("hypergeometric") {
            r.positive_features as f64
        } else {
            weight
        };
        v.numerator[j] = r.observed_share.unwrap_or(a * mass);
        if let Some(cpm) = r.cell_type_cpm {
            ensure!(cpm.is_finite() && cpm >= 0., "invalid cell-type CPM");
            g.has_cpm = true;
            v.cpm[j] = (1. + cpm).log2();
        }
        Ok(())
    })?;
    for ((condition, collection, coefficient_group), g) in groups {
        let key = |kind| Key {
            stage: "model",
            condition: condition.clone(),
            collection: collection.clone(),
            coefficient_group,
            kind,
        };
        let labels: Vec<_> = g
            .tests
            .iter()
            .map(|t| {
                let name = label(&t.term, &t.term_name);
                if collection == "go"
                    && let Some(a) = aspects.get(&t.term)
                {
                    format!("{a} · {name}")
                } else {
                    name
                }
            })
            .collect();
        let points = g
            .tests
            .iter()
            .zip(&labels)
            .map(|(t, label)| Point {
                value: t.enrichment_ratio,
                label: label.clone(),
                adjusted: t.p_adjusted,
                member_ogs: t.member_ogs,
                effective_ogs: t.effective_ogs,
                resolution: t
                    .n_draws
                    .filter(|&n| n > 0)
                    .map(|n| 1. / (1. + n as f64))
                    .filter(|&limit| t.p_value <= limit),
            })
            .collect();
        data.panels
            .insert(key("enrichment"), Panel::Enrichment(points));
        if g.rows.is_empty() {
            continue;
        }
        let binary = g.tests[0].method.as_deref() == Some("hypergeometric");
        let mut panel = |name, kind, rows| {
            data.panels.insert(
                key(name),
                Panel::Matrix(Matrix {
                    labels: labels.clone(),
                    rows,
                    kind,
                    binary,
                }),
            );
        };
        let mut rows: Vec<_> = g.rows.into_iter().collect();
        rows.sort_by(|a, b| {
            b.1.importance
                .total_cmp(&a.1.importance)
                .then(a.0.cmp(&b.0))
        });
        let display = |kind: Kind| {
            rows.iter()
                .take(ROWS)
                .map(|(id, v)| {
                    let values = match kind {
                        Kind::Cpm => v.cpm.clone(),
                        Kind::Profile => v.membership.iter().map(|x| 100. * x).collect(),
                        _ => v.membership.clone(),
                    };
                    (names.label(id), values)
                })
                .collect()
        };
        if collection == "cell_type" {
            if g.has_cpm {
                panel(
                    "cell_type_expression_heatmap",
                    Kind::Cpm,
                    display(Kind::Cpm),
                );
            }
            panel(
                "cell_type_profile_heatmap",
                Kind::Profile,
                display(Kind::Profile),
            );
        } else {
            panel(
                "functional_annotation_heatmap",
                Kind::Annotation,
                display(Kind::Annotation),
            );
        }
        let mut totals = vec![0.; labels.len()];
        for (_, r) in &rows {
            for (t, v) in totals.iter_mut().zip(&r.numerator) {
                *t += v
            }
        }
        for (_, r) in &mut rows {
            for (x, &t) in r.numerator.iter_mut().zip(&totals) {
                *x = if t > 0. { 100. * *x / t } else { f64::NAN }
            }
        }
        // Rank by the largest share in any displayed term, so a strong
        // contributor to a small term need not have high overall importance.
        rows.sort_by(|a, b| {
            max(&b.1.numerator)
                .total_cmp(&max(&a.1.numerator))
                .then(a.0.cmp(&b.0))
        });
        let mut shown: Vec<_> = rows
            .iter()
            .take(ROWS)
            .map(|(id, r)| (names.label(id), r.numerator.clone()))
            .collect();
        if rows.len() > ROWS {
            let mut other = vec![0.; labels.len()];
            for (_, r) in &rows[ROWS..] {
                for (t, x) in other.iter_mut().zip(&r.numerator) {
                    *t += x
                }
            }
            shown.push(("Other OGs".to_owned(), other));
        }
        panel("enrichment_contribution_heatmap", Kind::Contribution, shown);
    }
    Ok(())
}

#[derive(Deserialize)]
pub(in crate::workflow::figures) struct Stability {
    condition: String,
    collection: String,
    coefficient_group: Option<CoefficientGroup>,
    term: String,
    term_name: String,
    pub n_tested: usize,
    pub n_folds: usize,
    pub n_significant: usize,
    ratio_median: Option<f64>,
    pub final_ratio: Option<f64>,
    pub final_p_adjusted: Option<f64>,
    #[serde(skip)]
    pub label: String,
    #[serde(skip)]
    pub folds: Vec<(String, f64)>,
}

#[derive(Deserialize)]
struct Fold {
    condition: String,
    collection: String,
    coefficient_group: Option<CoefficientGroup>,
    term: String,
    fold_id: String,
    enrichment_ratio: f64,
}
fn stability(
    dir: &Reports,
    finals: &BTreeMap<GroupKey, Group>,
    aspects: &BTreeMap<String, String>,
    data: &mut Data,
) -> Result<()> {
    let mut groups = BTreeMap::<GroupKey, Vec<Stability>>::new();
    if !dir.read("cv/enrichment_stability", |row: Stability| {
        let k = (
            row.condition.clone(),
            row.collection.clone(),
            row.coefficient_group,
        );
        if let Some(g) = finals.get(&k) {
            if !g.columns.contains_key(&row.term) {
                return Ok(());
            }
        } else if row.n_tested == 0 {
            return Ok(());
        }
        groups.entry(k).or_default().push(row);
        Ok(())
    })? {
        return Ok(());
    }
    for (k, rows) in &mut groups {
        if let Some(g) = finals.get(k) {
            rows.sort_by_key(|s| g.columns[&s.term]);
        } else {
            rows.sort_by(|a, b| {
                b.n_significant
                    .cmp(&a.n_significant)
                    .then(
                        b.ratio_median
                            .partial_cmp(&a.ratio_median)
                            .unwrap_or(std::cmp::Ordering::Equal),
                    )
                    .then(a.term.cmp(&b.term))
            });
            if k.1 != "cell_type" {
                rows.truncate(12);
            }
        }
        for row in rows {
            let name = label(&row.term, &row.term_name);
            row.label = if k.1 == "go"
                && let Some(a) = aspects.get(&row.term)
            {
                format!("{a} · {name}")
            } else {
                name
            };
        }
    }
    dir.read("cv/enrichment_by_fold", |r: Fold| {
        if let Some(rows) = groups.get_mut(&(r.condition, r.collection, r.coefficient_group))
            && let Some(row) = rows.iter_mut().find(|x| x.term == r.term)
        {
            ensure!(
                r.enrichment_ratio >= 0. && r.enrichment_ratio.is_finite(),
                "invalid fold ratio"
            );
            row.folds.push((r.fold_id, r.enrichment_ratio));
        }
        Ok(())
    })?;
    for ((condition, collection, coefficient_group), mut rows) in groups {
        for r in &mut rows {
            ensure!(
                r.folds.len() == r.n_tested
                    && r.n_significant <= r.n_tested
                    && r.n_tested <= r.n_folds,
                "inconsistent enrichment stability counts"
            );
            r.folds
                .sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
        }
        data.panels.insert(
            Key {
                stage: "cv",
                condition,
                collection,
                coefficient_group,
                kind: "enrichment_stability",
            },
            Panel::Stability(rows),
        );
    }
    Ok(())
}
