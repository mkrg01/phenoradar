//! Rebuild topology from stored branch IDs. A displayed clade inherits its
//! original marginals, feature ranking and colour limits from the full tree.
use super::super::{Clade, TreeSettings};
use super::{Data, Key, Names, Panel, read};
use crate::workflow::phylogeny::Tip;
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::{
    collections::{BTreeMap, HashMap},
    path::Path,
    rc::Rc,
};

#[derive(Deserialize)]
pub struct Node {
    pub branch_id: usize,
    pub parent: i64,
    pub name: String,
    pub p_1: f64,
    pub branch_length: Option<f64>,
    #[serde(skip)]
    pub children: Vec<usize>,
}

#[derive(Deserialize)]
struct Feature {
    condition: String,
    rank: usize,
    orthogroup: String,
    position_1based: Option<usize>,
    sample_id: String,
    tpm: Option<f64>,
    residue: Option<char>,
    frequency: Option<f64>,
}
pub enum Value {
    Tpm(f64),
    Residues(Vec<(char, f64)>),
}
pub struct Column {
    pub label: String,
    pub site: Option<usize>,
    pub values: HashMap<String, Value>,
}
pub struct Tree {
    pub nodes: Rc<Vec<Node>>,
    pub tips: HashMap<String, Tip>,
    pub columns: BTreeMap<usize, Column>,
}
pub struct View {
    pub tree: Rc<Tree>,
    pub root: usize,
    pub compact: bool,
}

fn select(c: &Clade, nodes: &[Node], tips: &HashMap<&str, usize>) -> Result<usize> {
    if let Some(id) = c.branch_id {
        ensure!(
            nodes.get(id).is_some_and(|n| !n.children.is_empty()),
            "{} needs an internal branch_id in this tree",
            c.name
        );
        return Ok(id);
    }
    // Parents always precede their children. Intersect root-to-tip paths.
    let mut common = vec![];
    for (i, name) in c.tips.iter().enumerate() {
        let mut j = *tips
            .get(name.as_str())
            .with_context(|| format!("unknown tree tip {name} in clade {}", c.name))?;
        let mut path = vec![j];
        while j != 0 {
            j = nodes[j].parent as usize;
            path.push(j)
        }
        path.reverse();
        if i == 0 {
            common = path
        } else {
            common.truncate(
                common
                    .iter()
                    .zip(path)
                    .take_while(|(a, b)| **a == *b)
                    .count(),
            );
        }
    }
    common
        .last()
        .copied()
        .context("clade needs two or more tips")
}

pub(in crate::workflow::figures) fn add(
    data: &mut Data,
    dir: &Path,
    names: &Names,
    settings: &TreeSettings,
) -> Result<()> {
    if !settings.enabled {
        return Ok(());
    }
    let mut tracks = BTreeMap::<String, HashMap<String, Tip>>::new();
    if !read(dir, "phylogeny/tree_prediction", |r: Tip| {
        ensure!(
            tracks
                .entry(r.condition.clone())
                .or_default()
                .insert(r.sample_id.clone(), r)
                .is_none(),
            "duplicate tree prediction"
        );
        Ok(())
    })? {
        if !settings.clades.is_empty() {
            crate::workflow::warning!("No saved phylogeny/tree_prediction.tsv. Skipping clades.");
        }
        return Ok(());
    }
    let mut nodes = vec![];
    read(dir, "phylogeny/asr", |n: Node| {
        let i = nodes.len();
        ensure!(
            n.branch_id == i
                && (0.0..=1.0).contains(&n.p_1)
                && (if i == 0 {
                    n.parent == -1
                } else {
                    (0..i as i64).contains(&n.parent)
                        && n.branch_length.is_some_and(|v| v >= 0. && v.is_finite())
                }),
            "invalid ASR node {i}"
        );
        nodes.push(n);
        if i > 0 {
            let p = nodes[i].parent as usize;
            nodes[p].children.push(i)
        }
        Ok(())
    })?;
    ensure!(nodes.len() > 1, "tree report needs saved ASR nodes");
    let tips: HashMap<_, _> = nodes
        .iter()
        .filter(|n| n.children.is_empty())
        .map(|n| (n.name.as_str(), n.branch_id))
        .collect();
    let mut roots = vec![(String::new(), 0)];
    for c in &settings.clades {
        roots.push((c.name.clone(), select(c, &nodes, &tips)?))
    }
    let mut columns = BTreeMap::<String, BTreeMap<usize, Column>>::new();
    if settings.top_features > 0 {
        for file in [
            "model/tree_features",
            "prediction/tree_features",
            "phylogeny/tree_features",
        ] {
            if read(dir, file, |r: Feature| {
                if r.rank > settings.top_features || !tips.contains_key(r.sample_id.as_str()) {
                    return Ok(());
                }
                let c = columns
                    .entry(r.condition)
                    .or_default()
                    .entry(r.rank)
                    .or_insert_with(|| Column {
                        label: names.label(&r.orthogroup),
                        site: r.position_1based,
                        values: HashMap::new(),
                    });
                match (r.tpm, r.residue, r.frequency) {
                    (None, None, None) => (),
                    (Some(v), None, None) if c.site.is_none() && v.is_finite() && v >= 0. => {
                        ensure!(
                            c.values.insert(r.sample_id, Value::Tpm(v)).is_none(),
                            "duplicate tree TPM"
                        );
                    }
                    (None, Some(a), Some(f)) if c.site.is_some() && (0.0..=1.).contains(&f) => {
                        let Value::Residues(v) = c
                            .values
                            .entry(r.sample_id)
                            .or_insert_with(|| Value::Residues(vec![]))
                        else {
                            anyhow::bail!("mixed tree feature types")
                        };
                        v.push((a, f));
                    }
                    _ => anyhow::bail!("invalid tree feature for {}", r.orthogroup),
                }
                Ok(())
            })? {
                break;
            }
        }
    }
    for rows in tracks.values() {
        ensure!(
            rows.len() == tips.len() && tips.keys().all(|&k| rows.contains_key(k)),
            "tree prediction and ASR tips differ"
        );
    }
    let nodes = Rc::new(nodes);
    for (condition, rows) in tracks {
        let tree = Rc::new(Tree {
            nodes: nodes.clone(),
            tips: rows,
            columns: columns.remove(&condition).unwrap_or_default(),
        });
        for (label, root) in &roots {
            for compact in [false, true] {
                if compact && (*root != 0 || tree.tips.len() <= 80 || !label.is_empty()) {
                    continue;
                }
                let kind = if compact {
                    "tree_prediction_overview"
                } else {
                    "tree_prediction"
                };
                let key = Key {
                    coefficient_group: None,
                    stage: "phylogeny",
                    condition: condition.clone(),
                    kind,
                    collection: label.clone(),
                };
                data.panels.insert(
                    key,
                    Panel::Tree(View {
                        tree: tree.clone(),
                        root: *root,
                        compact,
                    }),
                );
            }
        }
    }
    Ok(())
}
