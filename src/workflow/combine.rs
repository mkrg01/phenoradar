//! Fixed equal-weight logarithmic pooling on paired, out-of-sample predictions.
mod source;
use super::{Input, Mode, Stage, figures, record};
use crate::{
    config::OutputCompression,
    data::{Sample, Target},
    metrics,
    output::{Reports, Table},
    robustness::Audit,
    solver::sigmoid,
    split::Coordinate,
};
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use source::Source;
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
    time::Instant,
};

#[derive(clap::Args)]
pub struct Combine {
    /// Completed expression full_run directory.
    expression: PathBuf,
    /// Completed amino-acid full_run directory.
    amino_acid: PathBuf,
    /// YAML selecting one condition per run, figure style and output compression.
    #[arg(short, long)]
    config: Option<PathBuf>,
    /// New directory for the paired comparison.
    #[arg(long)]
    out: PathBuf,
}

#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct Request {
    expression_condition: Option<String>,
    amino_acid_condition: Option<String>,
    figures: Option<figures::Settings>,
    output_compression: OutputCompression,
}

const METHODS: [&str; 3] = ["Expression", "Amino acid", "Combined"];
fn logits(e: f64, a: f64) -> [f64; 3] {
    // Work directly with logits even when the stored probabilities round to 0 or 1.
    [e, a, e * 0.5 + a * 0.5]
}

struct Pair<'a> {
    e: &'a Source,
    a: &'a Source,
    targets: Vec<Target>,
}

impl<'a> Pair<'a> {
    fn new(e: &'a Source, a: &'a Source) -> Result<Self> {
        ensure!(
            e.identity == a.identity,
            "different sample, trait or split columns"
        );
        ensure!(e.plan == a.plan, "different CV split plans");
        ensure!(
            e.cv_members == a.cv_members,
            "different CV members, groups or labels"
        );
        ensure!(
            e.training == a.training,
            "different final training members, groups or labels"
        );
        for (fold, rows) in &e.cv {
            ensure!(
                rows.keys().eq(a.cv[fold].keys()),
                "different samples in fold {fold}"
            );
        }
        let mut targets = vec![];
        for (id, &(pool, label)) in &e.targets {
            if let Some(other) = a.targets.get(id) {
                ensure!(*other == (pool, label), "different pool or label for {id}");
                targets.push(Target {
                    id: id.clone(),
                    pool,
                    label,
                });
            }
        }
        Ok(Self { e, a, targets })
    }

    fn cv(&self, out: Reports<'_>) -> Result<()> {
        let mut plan = out.writer("plan.tsv")?;
        plan.write_record(["fold_id", "training_group_ids", "validation_group_ids"])?;
        let join =
            |s: &BTreeSet<String>| s.iter().map(String::as_str).collect::<Vec<_>>().join(" ");
        for (fold, (train, test)) in &self.e.plan {
            plan.serialize((fold, join(train), join(test)))?;
        }
        plan.flush()?;
        let samples: Vec<_> = self
            .e
            .cv_members
            .iter()
            .map(|(id, (group, y, _, _))| Sample {
                id: id.clone(),
                group: group.clone(),
                positive: *y == 1,
                eligible: vec![],
            })
            .collect();
        let idx: BTreeMap<_, _> = samples
            .iter()
            .enumerate()
            .map(|(i, s)| (&s.id, i))
            .collect();
        let mut terms = components(out)?;
        let mut report = metrics::Report::new(out, false)?;
        for (j, name) in METHODS.iter().enumerate() {
            for (fold, rows) in &self.e.cv {
                let coord = Coordinate {
                    outer_id: fold.clone(),
                    repeat: 1,
                    count: None,
                };
                let mut pairs = Vec::with_capacity(rows.len());
                for (id, &e) in rows {
                    let z = logits(e, self.a.cv[fold][id]);
                    if j == 2 {
                        component(&mut terms, fold, id, z)?;
                    }
                    pairs.push((idx[id], z[j]));
                }
                report.add(name, fold, &coord, None, &samples, &pairs)?;
            }
            report.finish_condition(name, &samples)?;
        }
        report.flush()?;
        terms.flush()?;
        Ok(())
    }

    fn model(&self, out: Reports<'_>) -> Result<()> {
        let mut table = out.writer("feature_importance_by_mode.tsv")?;
        table.write_record([
            "feature_mode",
            "source_condition",
            "rank",
            "feature",
            "importance",
            "method",
        ])?;
        for (mode, source) in [("expression", self.e), ("amino_acid", self.a)] {
            for r in &source.importance {
                table.serialize((
                    mode,
                    &source.name,
                    r.rank,
                    &r.feature,
                    r.importance,
                    &r.method,
                ))?;
            }
        }
        table.flush()?;
        Ok(())
    }

    fn prediction(&self, out: Reports<'_>, model: Reports<'_>) -> Result<()> {
        let mut coverage = out.writer("target_pairing.tsv")?;
        coverage.write_record(["sample_id", "pool", "true_label", "status"])?;
        let union: BTreeSet<_> = self.e.targets.keys().chain(self.a.targets.keys()).collect();
        let missing = union.len() - self.targets.len();
        if missing > 0 {
            super::warning!(
                "Warning: excluded {missing} unpaired targets. See prediction/target_pairing.tsv"
            );
        }
        for id in union {
            let e = self.e.targets.get(id);
            let a = self.a.targets.get(id);
            let status = match (e, a) {
                (Some(_), Some(_)) => "paired",
                (Some(_), None) => "expression_only",
                _ => "amino_acid_only",
            };
            let (pool, label) = e.or(a).unwrap();
            coverage.serialize((id, pool, label.map(u8::from), status))?;
        }
        coverage.flush()?;
        if self.targets.is_empty() {
            return Ok(());
        }
        let mut targets = out.writer("targets.tsv")?;
        targets.write_record(["sample_id", "pool", "true_label"])?;
        let mut terms = components(out)?;
        let mut full = vec![];
        for t in &self.targets {
            targets.serialize((&t.id, t.pool, t.label.map(u8::from)))?;
            let z = logits(self.e.logits[&t.id], self.a.logits[&t.id]);
            component(&mut terms, "", &t.id, z)?;
            full.push(z);
        }
        targets.flush()?;
        terms.flush()?;
        let mut predictions = out.writer("prediction.tsv")?;
        predictions.write_record([
            "condition",
            "sample_id",
            "prob",
            "pred_label_fixed_threshold",
            "logit",
        ])?;
        let mut scores = crate::final_fit::metrics_writer(model)?;
        for (j, name) in METHODS.iter().enumerate() {
            let mut values = Vec::with_capacity(full.len());
            for (t, z) in self.targets.iter().zip(&full) {
                let p = sigmoid(z[j]);
                predictions.serialize((name, &t.id, p, u8::from(p >= 0.5), z[j]))?;
                values.push(z[j]);
            }
            crate::final_fit::target_metrics(&mut scores, name, &self.targets, &values)?;
        }
        predictions.flush()?;
        scores.flush()?;
        self.robustness(out, &full)
    }

    fn robustness(&self, out: Reports<'_>, full: &[[f64; 3]]) -> Result<()> {
        let groups: BTreeSet<_> = self.e.training.values().map(|r| &r.0).collect();
        let enabled = self.e.audit || self.a.audit;
        let Some(mut audit) = Audit::open(out, enabled, &self.targets, groups.len())? else {
            return Ok(());
        };
        for g in groups {
            let e = self.e.omissions.get(g);
            let a = self.a.omissions.get(g);
            for (rows, method) in [e, a].into_iter().zip(METHODS) {
                if let Some(rows) = rows {
                    let zs: Vec<_> = audit.ids().map(|id| rows[id]).collect();
                    audit.add(method, g, &zs)?;
                }
            }
            if let (Some(e), Some(a)) = (e, a) {
                let zs: Vec<_> = audit.ids().map(|id| logits(e[id], a[id])[2]).collect();
                audit.add(METHODS[2], g, &zs)?;
            }
        }
        for (j, name) in METHODS.iter().enumerate() {
            audit.report(name, &full.iter().map(|z| z[j]).collect::<Vec<_>>())?;
        }
        Ok(())
    }
}

fn components(out: Reports<'_>) -> Result<Table> {
    let mut table = out.writer("logit_components.tsv")?;
    table.write_record([
        "fold_id",
        "sample_id",
        "expression_logit",
        "amino_acid_logit",
        "expression_term",
        "amino_acid_term",
        "logit",
        "prob",
        "disagree",
    ])?;
    Ok(table)
}
fn component(table: &mut Table, fold: &str, id: &str, [e, a, z]: [f64; 3]) -> Result<()> {
    table.serialize((
        fold,
        id,
        e,
        a,
        e * 0.5,
        a * 0.5,
        z,
        sigmoid(z),
        (sigmoid(e) >= 0.5) != (sigmoid(a) >= 0.5),
    ))?;
    Ok(())
}

impl Combine {
    pub fn execute(&self) -> Result<()> {
        super::capture_warnings();
        let start = Instant::now();
        let out = &self.out;
        ensure!(!out.try_exists()?, "choose a new output directory");
        let text = self
            .config
            .as_ref()
            .map(fs::read_to_string)
            .transpose()?
            .unwrap_or_else(|| "{}\n".into());
        let req: Request = serde_saphyr::from_str(&text)?;
        let mut files = vec![];
        let mut e = Source::load(
            &self.expression,
            Mode::Expression,
            req.expression_condition.as_deref(),
            &mut files,
        )
        .context("expression source")?;
        let a = Source::load(
            &self.amino_acid,
            Mode::AminoAcid,
            req.amino_acid_condition.as_deref(),
            &mut files,
        )
        .context("amino-acid source")?;
        let figures = req
            .figures
            .unwrap_or_else(|| std::mem::take(&mut e.figures));
        figures.validate()?;
        let pair = Pair::new(&e, &a)?;
        let compression = req.output_compression;
        let mut rec = record::Record::create(
            out,
            "combined",
            "combine",
            METHODS.map(String::from).to_vec(),
        )?;
        let result = (|| {
            fs::write(out.join("config.yml"), text)?;
            fs::write(
                out.join("resolved_config.yml"),
                serde_saphyr::to_string(&serde_json::json!({
                    "expression_condition":e.name,"amino_acid_condition":a.name,
                    "figures":figures,"output_compression":compression,
                }))?,
            )?;
            record::inventory(out, &files, true)?;
            let (cv, model, prediction) =
                (out.join("cv"), out.join("model"), out.join("prediction"));
            let reports = |path| Reports { path, compression };
            rec.begin(out, start, "cv")?;
            fs::create_dir(&cv)?;
            pair.cv(reports(&cv))?;
            rec.begin(out, start, "model")?;
            fs::create_dir(&model)?;
            pair.model(reports(&model))?;
            if !e.targets.is_empty() || !a.targets.is_empty() {
                rec.begin(out, start, "prediction")?;
                fs::create_dir(&prediction)?;
                pair.prediction(reports(&prediction), reports(&model))?;
            }
            if figures.enabled {
                rec.begin(out, start, "figures")?;
                figures::Presentation {
                    figures,
                    orthogroup_names: None,
                }
                .finish(out, figures::Names::load(None)?, Stage::FullRun)?;
            }
            rec.begin(out, start, "index")?;
            rec.index_sha256 = Some(record::index(out)?);
            Ok(())
        })();
        rec.finish(out, start, result)?;
        println!("Paired comparison written to {}", out.display());
        Ok(())
    }
}

#[test]
fn saturated_probabilities_keep_their_logit_magnitudes() {
    assert_eq!(sigmoid(1000.), 1.);
    assert_eq!(sigmoid(-800.), 0.);
    assert_eq!(logits(1000., -800.)[2], 100.);
    assert_eq!(logits(f64::MAX, f64::MAX)[2], f64::MAX);
    assert_eq!(sigmoid(logits(2., -2.)[2]), 0.5);
}
