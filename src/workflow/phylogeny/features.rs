//! Small snapshots of final-fit features for portable tree figures. Raw
//! measurements go here, without the transforms used for molecular fitting.
use crate::{
    data::Expression,
    output::{Reports, Table, read},
};
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use std::{collections::HashMap, path::Path};

#[derive(Serialize, Deserialize)]
pub(crate) struct Key {
    pub condition: String,
    pub rank: usize,
    pub orthogroup: String,
    pub position_1based: Option<usize>,
}

pub(crate) struct Features {
    pub keys: Vec<Key>,
    table: Table,
}
pub(crate) const KEYS: &str = "tree_feature_key.tsv";
pub(crate) type Residues = HashMap<(String, usize), Vec<Vec<(char, f64)>>>;
pub(crate) type Sites = HashMap<(usize, String), usize>;

impl Features {
    pub fn fitted(out: Reports<'_>, top: usize, sites: Option<&Sites>) -> Result<Option<Self>> {
        if top == 0 {
            return Ok(None);
        }
        #[derive(Deserialize)]
        struct Model {
            model_id: usize,
            condition: String,
        }
        #[derive(Deserialize)]
        struct Importance {
            condition: String,
            rank: usize,
            feature: String,
            importance: f64,
        }
        let mut models = HashMap::new();
        if sites.is_some() {
            read(out.path, "amino_acid_models", |r: Model| {
                models.insert(r.condition, r.model_id);
                Ok(())
            })?;
        }
        let mut keys = Vec::new();
        read(out.path, "feature_importance", |r: Importance| {
            if r.rank <= top && r.importance > 0. {
                let position_1based = if let Some(sites) = sites {
                    let Some(&m) = models.get(&r.condition) else {
                        anyhow::bail!("missing amino-acid model for {}", r.condition)
                    };
                    let Some(&p) = sites.get(&(m, r.feature.clone())) else {
                        return Ok(());
                    };
                    Some(p)
                } else {
                    None
                };
                keys.push(Key {
                    condition: r.condition,
                    rank: r.rank,
                    orthogroup: r.feature,
                    position_1based,
                });
            }
            Ok(())
        })?;
        if !keys.is_empty() {
            let mut w = csv::WriterBuilder::new()
                .delimiter(b'\t')
                .from_path(out.path.join(KEYS))?;
            for k in &keys {
                w.serialize(k)?;
            }
            w.flush()?;
        }
        Self::open(out, keys)
    }
    pub fn for_prediction(
        out: Reports<'_>,
        model: &Path,
        top: usize,
        amino: bool,
    ) -> Result<Option<Self>> {
        let mut keys = vec![];
        if top > 0
            && let Some(root) = model.parent()
            && model.file_name().is_some_and(|p| p == "model.prm")
        {
            read(root, "tree_feature_key", |r: Key| {
                ensure!(
                    r.position_1based.is_some() == amino,
                    "tree feature key does not match model mode"
                );
                if r.rank <= top {
                    keys.push(r)
                }
                Ok(())
            })?;
        }
        Self::open(out, keys)
    }
    fn open(out: Reports<'_>, keys: Vec<Key>) -> Result<Option<Self>> {
        if keys.is_empty() {
            return Ok(None);
        }
        let mut table = out.writer("tree_features.tsv")?;
        table.write_record([
            "condition",
            "rank",
            "orthogroup",
            "position_1based",
            "sample_id",
            "tpm",
            "residue",
            "frequency",
        ])?;
        Ok(Some(Self { keys, table }))
    }
    pub fn expression<'a>(
        &mut self,
        data: &Expression,
        ids: impl Iterator<Item = &'a str> + Clone,
    ) -> Result<()> {
        let map: HashMap<_, _> = data.names.iter().zip(&data.columns).collect();
        for k in &self.keys {
            let column = map.get(&k.orthogroup);
            for (i, id) in ids.clone().enumerate() {
                let tpm = column.filter(|x| x.is_recorded(i)).map(|x| x[i]);
                self.table.serialize((
                    &k.condition,
                    k.rank,
                    &k.orthogroup,
                    k.position_1based,
                    id,
                    tpm,
                    "",
                    "",
                ))?;
            }
        }
        self.table.flush()?;
        Ok(())
    }
    pub fn residues(
        &mut self,
        values: &Residues,
        samples: &[String],
        excluded: &std::collections::HashSet<String>,
    ) -> Result<()> {
        for k in &self.keys {
            let calls = values.get(&(k.orthogroup.clone(), k.position_1based.unwrap()));
            for (i, id) in samples.iter().enumerate() {
                if excluded.contains(id) {
                    continue;
                }
                let v = calls.map_or(&[][..], |x| x[i].as_slice());
                if v.is_empty() {
                    self.table.serialize((
                        &k.condition,
                        k.rank,
                        &k.orthogroup,
                        k.position_1based,
                        id,
                        "",
                        "",
                        "",
                    ))?;
                }
                for &(residue, f) in v {
                    self.table.serialize((
                        &k.condition,
                        k.rank,
                        &k.orthogroup,
                        k.position_1based,
                        id,
                        "",
                        residue,
                        f,
                    ))?;
                }
            }
        }
        self.table.flush()?;
        Ok(())
    }
}
