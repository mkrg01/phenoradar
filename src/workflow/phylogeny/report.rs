use super::{Reconstruction, SAVED};
use crate::{
    config::OutputCompression,
    output::{Reports, read},
};
use anyhow::{Result, ensure};
use serde::Deserialize;
use std::{
    collections::{BTreeMap, HashMap, HashSet},
    fs,
    path::Path,
};

impl Reconstruction<'_> {
    pub(in crate::workflow) fn write(
        &self,
        out: &Path,
        run: Option<&Path>,
        save: bool,
    ) -> Result<()> {
        let path = out.join("phylogeny");
        fs::create_dir(&path)?;
        fs::write(path.join("tree.nwk"), &self.text)?;
        let reports = Reports {
            path: &path,
            compression: self.compression,
        };
        // Plain portable references can also be supplied directly to --traits.
        let mut w = Reports {
            path: &path,
            compression: OutputCompression::None,
        }
        .writer("traits.tsv")?;
        w.write_record(["leaf_name", "state"])?;
        for r in &self.refs {
            w.serialize(r)?
        }
        w.flush()?;
        if save {
            fs::copy(path.join("traits.tsv"), out.join("model").join(SAVED))?;
        }
        self.nodes(reports)?;
        self.annotate(&path.join("annotated_tree.nhx"))?;
        self.tracks(reports, run)?;
        if let Some(run) = run
            && run.join("prediction").is_dir()
        {
            self.compare(reports, run)?;
        }
        Ok(())
    }

    fn nodes(&self, reports: Reports<'_>) -> Result<()> {
        let mut m = reports.writer("model.tsv")?;
        m.write_record([
            "model",
            "branch_length_mode",
            "root_prior",
            "root_p_0",
            "root_p_1",
            "observed_0",
            "observed_1",
            "unmatched_references",
            "tips",
            "nodes",
            "rate_0_to_1",
            "rate_1_to_0",
            "log_likelihood",
            "at_rate_bound",
        ])?;
        let s = self.options;
        let [n0, n1] = self.counts;
        let tips = self.tree.iter().filter(|n| n.children.is_empty()).count();
        m.serialize((
            s.model,
            s.branch_length_mode,
            s.root_prior,
            self.prior[0],
            self.prior[1],
            n0,
            n1,
            self.refs.len() - n0 - n1,
            tips,
            self.tree.len(),
            self.fit.rates[0],
            self.fit.rates[1],
            self.fit.log_likelihood,
            self.fit.at_bound,
        ))?;
        m.flush()?;

        let mut w = reports.writer("asr.tsv")?;
        w.write_record([
            "branch_id",
            "parent",
            "node_class",
            "name",
            "observed_state",
            "is_imputed",
            "map_state",
            "map_probability",
            "p_0",
            "p_1",
            "branch_length",
        ])?;
        // Breadth-first identifiers preserve the input ordering of siblings.
        let mut order = vec![(0, None)];
        for id in 0..self.tree.len() {
            let (i, parent) = order[id];
            let n = &self.tree[i];
            let tip = n.children.is_empty();
            let class = if tip {
                "leaf"
            } else if i == 0 {
                "root"
            } else {
                "intnode"
            };
            let [p0, p1] = self.fit.posterior[i];
            w.serialize((
                id,
                parent.map_or(-1, |v: usize| v as i64),
                class,
                &n.name,
                self.obs[i],
                tip && self.obs[i].is_none(),
                u8::from(p1 > p0),
                p0.max(p1),
                p0,
                p1,
                parent.map(|_| n.length),
            ))?;
            order.extend(n.children.iter().map(|&j| (j, Some(id))));
        }
        w.flush()?;
        Ok(())
    }

    // Emit the effective tree, retaining labels but replacing input comments.
    // Each stack frame holds a node and the index of its next child.
    fn annotate(&self, path: &Path) -> Result<()> {
        use std::io::{BufWriter, Write};
        let mut w = BufWriter::new(fs::File::create(path)?);
        let mut stack = vec![(0usize, 0usize)];
        while let Some((i, next)) = stack.pop() {
            let n = &self.tree[i];
            if let Some(&child) = n.children.get(next) {
                w.write_all(if next == 0 { b"(" } else { b"," })?;
                stack.push((i, next + 1));
                stack.push((child, 0));
                continue;
            }
            if !n.children.is_empty() {
                w.write_all(b")")?
            }
            if n.name
                .chars()
                .any(|c| c.is_whitespace() || "(),;:[]'\"".contains(c))
            {
                write!(w, "'{}'", n.name.replace('\'', "''"))?;
            } else {
                w.write_all(n.name.as_bytes())?;
            }
            if i != 0 {
                write!(w, ":{}", n.length)?
            }
            let [p0, p1] = self.fit.posterior[i];
            write!(
                w,
                "[&&NHX:asr_state={}:asr_probability={}:asr_p_0={p0}:asr_p_1={p1}]",
                u8::from(p1 > p0),
                p0.max(p1)
            )?;
        }
        writeln!(w, ";")?;
        w.flush()?;
        Ok(())
    }

    fn compare(&self, reports: Reports<'_>, run: &Path) -> Result<()> {
        #[derive(Deserialize)]
        struct Target {
            sample_id: String,
            true_label: Option<u8>,
        }
        #[derive(Deserialize)]
        struct Prediction {
            condition: String,
            sample_id: String,
            prob: f64,
        }
        let mut labeled = HashSet::new();
        read(run, "prediction/targets", |t: Target| {
            if let Some(label) = t.true_label {
                ensure!(
                    self.refs.get(&t.sample_id).is_none_or(|&v| v == label),
                    "conflicting reference states for {}",
                    t.sample_id
                );
                labeled.insert(t.sample_id);
            }
            Ok(())
        })?;
        let scores: HashMap<_, _> = self
            .tree
            .iter()
            .enumerate()
            .filter(|(_, n)| n.children.is_empty())
            .map(|(i, n)| (n.name.as_str(), self.fit.posterior[i][1]))
            .collect();
        let mut labels = BTreeMap::new();
        let mut all = reports.writer("phylogenetic_comparison.tsv")?;
        let mut candidates = reports.writer("phylogenetic_positive_candidates.tsv")?;
        for w in [&mut all, &mut candidates] {
            w.write_record([
                "condition",
                "sample_id",
                "prob",
                "phylo_prob",
                "prob_minus_phylo",
                "status",
                "positive_candidate",
            ])?;
        }
        let found = read(run, "prediction/prediction", |p: Prediction| {
            if labeled.contains(&p.sample_id) || self.refs.contains_key(&p.sample_id) {
                return Ok(());
            }
            ensure!(
                (0.0..=1.0).contains(&p.prob),
                "invalid molecular probability"
            );
            if let Some(label) = self.names.get(&p.sample_id) {
                labels.insert(p.sample_id.clone(), label);
            }
            let phylo = scores.get(p.sample_id.as_str()).copied();
            let status = if phylo.is_some() {
                "ok"
            } else {
                "missing_from_tree"
            };
            let candidate = phylo.map(|q| p.prob >= 0.5 && q < 0.5);
            let row = (
                &p.condition,
                &p.sample_id,
                p.prob,
                phylo,
                phylo.map(|q| p.prob - q),
                status,
                candidate,
            );
            all.serialize(row)?;
            if candidate == Some(true) {
                candidates.serialize(row)?
            }
            Ok(())
        })?;
        ensure!(found, "--run needs prediction/prediction.tsv or .tsv.zst");
        all.flush()?;
        candidates.flush()?;
        if !labels.is_empty() {
            let mut w = reports.writer("species_names.tsv")?;
            w.write_record(["sample_id", "name"])?;
            for row in labels {
                w.serialize(row)?;
            }
            w.flush()?;
        }
        Ok(())
    }
}
