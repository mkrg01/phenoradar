//! Portable group panels. No reads of metadata, alignments or TPM at plot time.
use super::{Data, Key, Names, Panel, compare, read};
use anyhow::{Result, ensure};
use serde::Deserialize;
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
    rc::Rc,
};

#[derive(Clone, Copy)]
pub(in crate::workflow::figures) enum View {
    Expression,
    Medians,
    Contrast,
    Composition,
    Frequencies,
    Alignment,
}
#[derive(Default)]
pub(in crate::workflow::figures) struct Cell {
    pub values: Vec<f64>,
    pub frequencies: BTreeMap<char, f64>,
    pub total: usize,
    pub observed: usize,
}
#[derive(Default)]
pub(in crate::workflow::figures) struct Feature {
    pub label: String,
    pub groups: BTreeMap<String, [Cell; 2]>,
    pub residues: BTreeSet<char>,
    pub sites: Vec<(f64, bool)>,
    pub peak: usize,
}
pub(in crate::workflow::figures) struct Profiles {
    pub cv: bool,
    pub groups: Vec<String>,
    pub features: Vec<Feature>,
}

#[derive(Deserialize)]
struct Measurement {
    condition: String,
    rank: usize,
    orthogroup: String,
    group_id: String,
    trait_state: usize,
    log2_tpm_plus1: Option<f64>,
    residue: Option<char>,
    mean_frequency: Option<f64>,
    n_observed: Option<usize>,
    n_total: Option<usize>,
    position_1based: Option<usize>,
}
#[derive(Deserialize)]
struct Site {
    condition: String,
    rank: usize,
    position_1based: usize,
    importance: f64,
    retained_models: usize,
    peak: bool,
}

pub(in crate::workflow::figures) fn add(
    data: &mut Data,
    run: &Path,
    names: &Names,
    top: usize,
) -> Result<()> {
    use View::*;
    if top == 0 {
        return Ok(());
    }
    for stage in ["cv", "model"] {
        let root = run.join(stage);
        let mut rows = BTreeMap::<String, BTreeMap<usize, Feature>>::new();
        let mut visit = |m: Measurement| -> Result<()> {
            if m.rank > top {
                return Ok(());
            }
            ensure!(m.trait_state <= 1, "invalid trait state in group profile");
            let f = rows
                .entry(m.condition)
                .or_default()
                .entry(m.rank)
                .or_insert_with(|| Feature {
                    label: names.label(&m.orthogroup),
                    ..Default::default()
                });
            let cell = &mut f.groups.entry(m.group_id).or_default()[m.trait_state];
            if let Some(pos) = m.position_1based {
                f.peak = pos;
                cell.total = m.n_total.unwrap_or_default();
                cell.observed = m.n_observed.unwrap_or_default();
                if let Some(r) = m.residue {
                    f.residues.insert(r);
                    if let Some(v) = m.mean_frequency {
                        ensure!(
                            (0.0..=1.000001).contains(&v),
                            "invalid mean residue frequency"
                        );
                        cell.frequencies.insert(r, v.min(1.));
                    }
                }
            } else {
                cell.total += 1;
                if let Some(v) = m.log2_tpm_plus1 {
                    ensure!(v.is_finite() && v >= 0., "invalid expression value");
                    cell.values.push(v);
                    cell.observed += 1;
                }
            }
            Ok(())
        };
        let expression = read(&root, "og_expression", &mut visit)?;
        if !expression {
            read(&root, "residue_group_trait", visit)?;
            read(&root, "alignment_importance", |s: Site| {
                if let Some(f) = rows.get_mut(&s.condition).and_then(|r| r.get_mut(&s.rank)) {
                    ensure!(
                        s.position_1based == f.sites.len() + 1
                            && s.peak == (s.position_1based == f.peak)
                            && s.importance.is_finite()
                            && s.importance >= 0.,
                        "inconsistent alignment profile"
                    );
                    f.sites.push((100. * s.importance, s.retained_models > 0));
                }
                Ok(())
            })?;
        }
        for (condition, ranked) in rows {
            let mut features: Vec<_> = ranked.into_values().collect();
            let mut groups = Vec::new();
            for f in &mut features {
                for (group, cells) in &mut f.groups {
                    groups.push(group.clone());
                    for cell in cells {
                        cell.values.sort_unstable_by(f64::total_cmp)
                    }
                }
            }
            groups.sort_unstable_by(|a, b| compare(a, b));
            groups.dedup();
            let rows = Rc::new(Profiles {
                features,
                groups,
                cv: stage == "cv",
            });
            let views = if expression {
                [
                    ("og_expression_by_group_trait", Expression),
                    ("og_expression_by_group_trait_heatmap", Medians),
                    ("og_expression_by_group_trait_contrast_heatmap", Contrast),
                ]
            } else {
                [
                    ("site_residue_by_group_trait", Composition),
                    ("site_residue_by_group_trait_heatmap", Frequencies),
                    ("alignment_site_importance", Alignment),
                ]
            };
            for (kind, v) in views {
                if matches!(v, Alignment)
                    && rows
                        .features
                        .iter()
                        .any(|f| f.peak == 0 || f.peak > f.sites.len())
                {
                    continue;
                }
                data.panels.insert(
                    Key {
                        coefficient_group: None,
                        stage,
                        condition: condition.clone(),
                        kind,
                        collection: String::new(),
                    },
                    Panel::Profiles(rows.clone(), v),
                );
            }
        }
    }
    Ok(())
}
