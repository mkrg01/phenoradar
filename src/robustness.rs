//! Sensitivity of final predictions to deleting a training block.
//! Stream individual refits and keep only extrema and sign counts in memory.
use crate::{
    data::Target,
    output::{Reports, Table},
    solver::sigmoid,
    split::Fold,
};
use anyhow::{Result, ensure};
use std::collections::BTreeMap;

pub(crate) fn omissions(groups: &[String]) -> impl Iterator<Item = Fold> + '_ {
    groups.iter().filter(|_| groups.len() > 1).map(|id| Fold {
        id: id.clone(),
        training: groups.iter().filter(|s| *s != id).cloned().collect(),
        validation: vec![],
    })
}

#[derive(Default, Clone)]
struct Range {
    low: Option<(f64, usize)>,
    high: Option<(f64, usize)>,
    positive: usize,
    negative: usize,
}

impl Range {
    fn add(&mut self, z: f64, index: usize) {
        if self.low.is_none_or(|(v, _)| z < v) {
            self.low = Some((z, index));
        }
        if self.high.is_none_or(|(v, _)| z > v) {
            self.high = Some((z, index));
        }
        let p = sigmoid(z);
        self.positive += usize::from(p > 0.5);
        self.negative += usize::from(p < 0.5);
    }
}

struct Summary {
    groups: Vec<String>,
    ranges: Vec<Range>,
}

pub(crate) struct Audit {
    output: Table,
    by_block: Table,
    total: usize,
    targets: Vec<(usize, String, &'static str)>,
    conditions: BTreeMap<String, Summary>,
}
impl Audit {
    pub fn open(
        out: Reports<'_>,
        enabled: bool,
        targets: &[Target],
        total: usize,
    ) -> Result<Option<Self>> {
        if !enabled {
            return Ok(None);
        }
        let targets: Vec<_> = targets
            .iter()
            .enumerate()
            .filter(|(_, t)| matches!(t.pool, "external_test" | "discovery_inference"))
            .map(|(i, t)| (i, t.id.clone(), t.pool))
            .collect();
        if targets.is_empty() {
            return Ok(None);
        }
        let mut output = out.writer("prediction_robustness.tsv")?;
        output.write_record([
            "condition",
            "sample_id",
            "pool",
            "prob",
            "pred_label_fixed_threshold",
            "status",
            "n_blocks",
            "n_refits",
            "n_agree",
            "n_tied",
            "agreement_fraction",
            "refit_prob_min",
            "refit_prob_max",
            "weakest_refit_block_id",
            "min_support",
            "robust",
        ])?;
        let mut by_block = out.writer("prediction_robustness_by_block.tsv")?;
        by_block.write_record([
            "condition",
            "sample_id",
            "pool",
            "omitted_block_id",
            "prob",
            "logit",
            "pred_label_fixed_threshold",
        ])?;
        Ok(Some(Self {
            by_block,
            output,
            total,
            targets,
            conditions: BTreeMap::new(),
        }))
    }

    pub fn ids(&self) -> impl Iterator<Item = &str> {
        self.targets.iter().map(|(_, s, _)| s.as_str())
    }

    pub fn add(&mut self, condition: &str, omitted: &str, logits: &[f64]) -> Result<()> {
        ensure!(
            logits.len() == self.targets.len() && logits.iter().all(|z| z.is_finite()),
            "invalid deletion predictions"
        );
        let s = self
            .conditions
            .entry(condition.to_owned())
            .or_insert_with(|| Summary {
                groups: vec![],
                ranges: vec![Range::default(); self.targets.len()],
            });
        let index = s.groups.len();
        ensure!(
            index < self.total && !s.groups.iter().any(|g| g == omitted),
            "duplicate block refit"
        );
        s.groups.push(omitted.to_owned());
        for ((row, &z), (_, id, pool)) in s.ranges.iter_mut().zip(logits).zip(&self.targets) {
            let p = sigmoid(z);
            self.by_block
                .serialize((condition, id, pool, omitted, p, z, u8::from(p >= 0.5)))?;
            row.add(z, index);
        }
        Ok(())
    }

    // Called with the exact logits sent to the ordinary prediction file.
    pub fn report(&mut self, condition: &str, logits: &[f64]) -> Result<()> {
        let s = self.conditions.remove(condition);
        let n = s.as_ref().map_or(0, |x| x.groups.len());
        let complete = n > 0 && n == self.total;
        let status = if complete {
            "complete"
        } else if n == 0 {
            "unavailable"
        } else {
            "partial"
        };
        if !complete {
            crate::workflow::warning!(
                "Warning: {condition} block robustness {status} ({n}/{} refits)",
                self.total
            );
        }
        for (j, (i, id, pool)) in self.targets.iter().enumerate() {
            let z = logits[*i];
            let p = sigmoid(z);
            let label = p >= 0.5;
            let row = s.as_ref().map(|x| &x.ranges[j]);
            let agree = row.map(|r| if label { r.positive } else { r.negative });
            let tied = row.map(|r| n - r.positive - r.negative);
            let fraction = agree.map(|k| k as f64 / n as f64);
            let low = row.and_then(|r| r.low);
            let high = row.and_then(|r| r.high);
            let worst = if label { low } else { high };
            let block = worst.and_then(|(_, k)| s.as_ref().map(|x| x.groups[k].as_str()));
            let support = worst.filter(|_| complete).map(|(a, _)| {
                if label {
                    p.min(sigmoid(a))
                } else {
                    1. - p.max(sigmoid(a))
                }
            });
            self.output.serialize((
                (condition, id, pool, p, u8::from(label), status),
                self.total,
                n,
                agree,
                tied,
                fraction,
                low.map(|(a, _)| sigmoid(a)),
                high.map(|(a, _)| sigmoid(a)),
                block,
                support,
                support.map(|_| p != 0.5 && agree == Some(n)),
            ))?;
        }
        self.by_block.flush()?;
        self.output.flush()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::OutputCompression;
    use tempfile::tempdir;

    #[test]
    fn incomplete_refits_do_not_assert_stability() {
        let dir = tempdir().unwrap();
        let out = Reports {
            path: dir.path(),
            compression: OutputCompression::None,
        };
        let mut sample = Target {
            id: "a".into(),
            label: None,
            pool: "holdout",
        };
        assert!(
            Audit::open(out, true, std::slice::from_ref(&sample), 3)
                .unwrap()
                .is_none()
        );
        let path = out.path.join("prediction_robustness.tsv");
        assert!(!path.exists());
        sample.pool = "discovery_inference";
        let mut audit = Audit::open(out, true, &[sample], 3).unwrap().unwrap();
        audit.add("abc", "A", &[1.]).unwrap();
        assert!(audit.add("abc", "A", &[1.]).is_err());
        audit.add("abc", "B", &[1.]).unwrap();
        audit.report("abc", &[1.5]).unwrap();
        drop(audit);
        let mut file = csv::ReaderBuilder::new()
            .delimiter(b'\t')
            .from_path(path)
            .unwrap();
        let row: BTreeMap<String, String> = file.deserialize().next().unwrap().unwrap();
        assert_eq!(row["status"], "partial");
        assert_eq!(row["n_agree"], "2");
        assert_eq!(row["weakest_refit_block_id"], "A");
        assert_eq!(row["min_support"], "");
        assert_eq!(row["robust"], "");
    }
}
