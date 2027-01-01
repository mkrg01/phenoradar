//! Replay the selected outer models and/or final models. Only one fit's
//! features are held at once. Preserve zero scores, including inactive sites.
use super::{CoefficientGroup, Options, Report};
use crate::{
    output::{Reports, read},
    workflow::{Mode, Stage},
};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::Path,
};

#[derive(Clone, Copy, Default, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Scope {
    #[default]
    Auto,
    Cv,
    #[serde(rename = "final")]
    Final,
    Both,
}
#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Settings {
    #[serde(default)]
    pub scope: Scope,
    #[serde(flatten)]
    pub options: Options,
}
#[derive(Clone, Copy)]
pub(crate) struct Stages {
    pub cv: bool,
    pub model: bool,
}
impl Scope {
    pub fn select(self, stage: Stage) -> Result<Stages> {
        let cv = matches!(stage, Stage::CvOnly | Stage::FullRun);
        let model = stage.refit();
        let picked = match self {
            Self::Auto => Stages { cv, model },
            Self::Cv => Stages {
                cv: true,
                model: false,
            },
            Self::Final => Stages {
                cv: false,
                model: true,
            },
            Self::Both => Stages {
                cv: true,
                model: true,
            },
        };
        ensure!(
            (picked.cv || picked.model) && (!picked.cv || cv) && (!picked.model || model),
            "requested enrichment scope unavailable for this run stage"
        );
        Ok(picked)
    }
}

#[derive(Deserialize)]
struct Model {
    condition: String,
    #[serde(default)]
    fold_id: String,
    model_id: Option<usize>,
    filtered_ogs: Option<usize>,
    sites: Option<usize>,
}
#[derive(Deserialize)]
struct Name {
    #[serde(alias = "orthogroup")]
    feature: String,
}
#[derive(Deserialize)]
struct Size {
    training_group_count: String,
}
#[derive(Deserialize)]
struct Expression {
    condition: String,
    #[serde(default)]
    fold_id: String,
    feature: String,
    raw_importance: Option<f64>,
    coefficient: f64,
    training_sd: f64,
}
#[derive(Deserialize)]
struct Site {
    model_id: usize,
    orthogroup: String,
    position_1based: usize,
    raw_importance: f64,
}

struct StageInput<'a> {
    dir: std::path::PathBuf,
    out: Reports<'a>,
    cv: bool,
    aa: bool,
    stem: &'static str,
    models: Vec<Model>,
}
fn exists(dir: &Path, key: &str) -> bool {
    dir.join(format!("{key}.tsv")).is_file() || dir.join(format!("{key}.tsv.zst")).is_file()
}
impl<'a> StageInput<'a> {
    fn open(
        root: &Path,
        out: Reports<'a>,
        cv: bool,
        aa: bool,
        ids: &mut BTreeSet<String>,
    ) -> Result<Self> {
        let dir = root.join(if cv { "cv" } else { "model" });
        if cv {
            read(&dir, "condition_metrics", |r: Size| {
                ensure!(
                    r.training_group_count == "all",
                    "enrich requires a single training size, not a learning-curve study"
                );
                Ok(())
            })?;
        }
        let stem = if aa {
            if exists(&dir, "site_importance") {
                "site_importance"
            } else {
                "site_scores"
            }
        } else if cv {
            "feature_importance_cv"
        } else {
            "feature_importance"
        };
        ensure!(
            exists(&dir, stem),
            "missing {} in {}. Enrichment needs all retained features. Enable cv_importance for expression CV or write_feature_reports for amino-acid sites",
            stem,
            dir.display()
        );
        let features = if !cv {
            "feature_importance"
        } else if aa && !exists(&dir, "feature_stability") {
            "orthogroup_importance"
        } else {
            "feature_stability"
        };
        ensure!(
            read(&dir, features, |row: Name| {
                ids.insert(row.feature);
                Ok(())
            })?,
            "missing {features}"
        );
        let mut models = Vec::new();
        let mut keys = BTreeSet::new();
        let table = if aa {
            "amino_acid_models"
        } else if cv {
            "fits"
        } else {
            "fits_final"
        };
        read(&dir, table, |r: Model| {
            ensure!(!cv || !r.fold_id.is_empty(), "missing fold ID");
            ensure!(
                keys.insert((
                    r.condition.clone(),
                    if cv { r.fold_id.clone() } else { String::new() }
                )),
                "expected one selected fit per condition and fold"
            );
            models.push(r);
            Ok(())
        })?;
        ensure!(!models.is_empty(), "missing or empty {table}");
        Ok(Self {
            dir,
            out,
            cv,
            aa,
            stem,
            models,
        })
    }

    fn evaluate(self, report: &mut Report) -> Result<()> {
        let mut reader =
            crate::output::reader(&self.dir, self.stem)?.context("missing importance")?;
        for m in self.models {
            let fold = self.cv.then_some(m.fold_id.as_str());
            if self.aa {
                let mut groups = BTreeMap::<String, Vec<f64>>::new();
                let model = m.model_id.context("missing model ID")?;
                let n = m.sites.context("missing site count")?;
                let mut sites = BTreeMap::<String, Vec<(usize, f64)>>::new();
                let mut scores = reader.deserialize::<Site>();
                for _ in 0..n {
                    let s = scores.next().context("missing retained sites")??;
                    ensure!(
                        s.model_id == model && s.position_1based > 0,
                        "site importance does not match model {model}"
                    );
                    sites
                        .entry(s.orthogroup)
                        .or_default()
                        .push((s.position_1based, s.raw_importance));
                }
                for (og, mut v) in sites {
                    // Assignment of positive scores to permutation draws must
                    // follow alignment order, not the report's rank order.
                    v.sort_unstable_by_key(|s| s.0);
                    ensure!(
                        v.windows(2).all(|w| w[0].0 != w[1].0),
                        "duplicate site for {og}"
                    );
                    groups.insert(og, v.into_iter().map(|s| s.1).collect());
                }
                report.test(
                    &m.condition,
                    fold,
                    None,
                    groups.iter().map(|(og, v)| (og.as_str(), v.as_slice())),
                )?;
            } else {
                let mut groups = BTreeMap::new();
                let mut scores = reader.deserialize::<Expression>();
                for _ in 0..m.filtered_ogs.context("missing retained OG count")? {
                    let s = scores.next().context("missing retained OGs")??;
                    ensure!(
                        s.condition == m.condition && s.fold_id == m.fold_id,
                        "importance rows do not match fit {} {}",
                        m.condition,
                        m.fold_id
                    );
                    let raw = s
                        .raw_importance
                        .unwrap_or_else(|| s.coefficient.abs() * s.training_sd);
                    ensure!(
                        groups.insert(s.feature, (raw, s.coefficient)).is_none(),
                        "duplicate OG in fit"
                    );
                }
                report.expression(
                    &m.condition,
                    fold,
                    groups
                        .iter()
                        .map(|(og, &(raw, beta))| (og.as_str(), raw, beta)),
                )?;
            }
        }
        ensure!(
            reader.records().next().is_none(),
            "unexpected extra feature rows"
        );
        Ok(())
    }
}

pub(crate) fn run(
    source: &Path,
    output: Reports<'_>,
    mode: Mode,
    stages: Stages,
    opts: &Options,
) -> Result<()> {
    opts.check_mode(mode == Mode::AminoAcid)?;
    let model = output.path.join("model");
    let cv = output.path.join("cv");
    let mut ids = BTreeSet::new();
    let mut open = |path, fold| {
        fs::create_dir_all(path)?;
        StageInput::open(
            source,
            Reports { path, ..output },
            fold,
            mode == Mode::AminoAcid,
            &mut ids,
        )
    };
    let a = stages.model.then(|| open(&model, false)).transpose()?;
    let b = stages.cv.then(|| open(&cv, true)).transpose()?;
    let mut report = Report::start(
        a.as_ref().map(|x| x.out),
        b.as_ref().map(|x| x.out),
        opts,
        mode == Mode::AminoAcid,
        ids.iter().map(String::as_str),
    )?;
    if let Some(input) = a {
        input.evaluate(&mut report)?;
    }
    if let Some(input) = b {
        let out = input.out;
        input.evaluate(&mut report)?;
        drop(report);
        summarize(out, stages.model.then_some(model.as_path()))?;
    }
    Ok(())
}

#[derive(Deserialize)]
struct Background {
    condition: String,
    collection: String,
    coefficient_group: Option<CoefficientGroup>,
}
#[derive(Deserialize)]
struct Test {
    condition: String,
    collection: String,
    coefficient_group: Option<CoefficientGroup>,
    term: String,
    term_name: String,
    enrichment_ratio: f64,
    p_adjusted: f64,
}
#[derive(Default)]
struct Summary {
    name: String,
    ratios: Vec<f64>,
    significant: usize,
    final_ratio: Option<f64>,
    final_p: Option<f64>,
}
fn summarize(out: Reports<'_>, model: Option<&Path>) -> Result<()> {
    let mut counts = BTreeMap::<_, usize>::new();
    read(out.path, "enrichment_background", |b: Background| {
        *counts
            .entry((b.condition, b.collection, b.coefficient_group))
            .or_default() += 1;
        Ok(())
    })?;
    let mut terms = BTreeMap::<_, Summary>::new();
    for (path, key, cv) in [
        (Some(out.path), "enrichment_by_fold", true),
        (model, "enrichment", false),
    ] {
        if let Some(root) = path {
            read(root, key, |r: Test| {
                let item = terms
                    .entry((r.condition, r.collection, r.coefficient_group, r.term))
                    .or_default();
                item.name = r.term_name;
                if cv {
                    item.ratios.push(r.enrichment_ratio);
                    item.significant += usize::from(r.p_adjusted < 0.05);
                } else {
                    item.final_ratio = Some(r.enrichment_ratio);
                    item.final_p = Some(r.p_adjusted);
                }
                Ok(())
            })?;
        }
    }
    let grouped = counts.keys().any(|(_, _, sign)| sign.is_some());
    let mut w = out.writer("enrichment_stability.tsv")?;
    w.write_record(
        [
            "condition",
            "collection",
            "term",
            "term_name",
            "n_folds",
            "n_tested",
            "n_enriched",
            "n_significant",
            "ratio_min",
            "ratio_median",
            "ratio_max",
            "final_ratio",
            "final_p_adjusted",
        ]
        .into_iter()
        .chain(grouped.then_some("coefficient_group")),
    )?;
    for ((condition, collection, sign, term), mut v) in terms {
        let n = counts[&(condition.clone(), collection.clone(), sign)];
        let x = &mut v.ratios;
        x.sort_unstable_by(f64::total_cmp);
        let m = x.len();
        let median = (m > 0).then(|| (x[(m - 1) / 2] + x[m / 2]) * 0.5);
        w.serialize((
            (
                condition,
                collection,
                term,
                v.name,
                n,
                m,
                x.iter().filter(|&&r| r > 1.).count(),
                v.significant,
            ),
            x.first(),
            median,
            x.last(),
            v.final_ratio,
            v.final_p,
            sign.as_slice(),
        ))?;
    }
    w.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn each_direction_keeps_its_own_fold_denominator_and_null() -> Result<()> {
        use CoefficientGroup::{Negative, Positive};
        let tmp = tempfile::tempdir()?;
        let out = Reports {
            path: tmp.path(),
            compression: crate::config::OutputCompression::None,
        };
        let ann = tmp.path().join("terms.tsv");
        fs::write(
            &ann,
            "orthogroup\tcollection\tterm\nA\tF\tx\nB\tF\t\nC\tF\t\n",
        )?;
        let options = Options {
            annotations: Some(ann),
            coefficient_groups: vec![Negative, Positive],
            n_draws: super::super::Draws::Shared(99),
            ..Default::default()
        };
        let mut r = Report::start(None, Some(out), &options, false, std::iter::empty())?;
        for (fold, sign) in [("first", -1.), ("second", 1.)] {
            r.expression(
                "m",
                Some(fold),
                [("A", 3., 1.), ("B", 1., sign), ("C", 0., 0.)].into_iter(),
            )?;
        }
        drop(r);
        summarize(out, None)?;
        let tests = fs::read_to_string(tmp.path().join("enrichment_by_fold.tsv"))?;
        let rows = tests
            .lines()
            .skip(1)
            .map(|s| s.split('\t').collect::<Vec<_>>())
            .collect::<Vec<_>>();
        assert_eq!(rows.len(), 3);
        for r in rows {
            assert_eq!(r[10].parse::<f64>()?, 1. / 3.);
            let expected = match (r[20], r[21]) {
                ("first", "negative") => 0.,
                ("first", "positive") => 1.,
                ("second", "positive") => 0.75,
                _ => unreachable!(),
            };
            assert_eq!(r[9].parse::<f64>()?, expected);
        }
        let bg = fs::read_to_string(tmp.path().join("enrichment_background.tsv"))?;
        assert!(bg.contains("zero_importance\tsecond\tnegative"));
        let summary = fs::read_to_string(tmp.path().join("enrichment_stability.tsv"))?;
        assert!(
            summary
                .lines()
                .any(|s| s.ends_with("\tnegative") && s.contains("x\t\t2\t1\t0\t"))
        );
        assert!(
            summary
                .lines()
                .any(|s| s.ends_with("\tpositive") && s.contains("x\t\t2\t2\t2\t"))
        );
        Ok(())
    }

    #[test]
    fn absent_terms_and_zero_scores_are_distinct() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let out = Reports {
            path: tmp.path(),
            compression: crate::config::OutputCompression::None,
        };
        let ann = tmp.path().join("terms.tsv");
        fs::write(&ann, "orthogroup\tcollection\tterm\nA\tF\tx\nB\tF\ty\n")?;
        let options = Options {
            annotations: Some(ann),
            method: super::super::Method::Hypergeometric,
            ..Default::default()
        };
        let mut r = Report::start(None, Some(out), &options, false, std::iter::empty())?;
        let zero: &[f64] = &[0.];
        let one: &[f64] = &[1.];
        r.test("m", Some("a"), None, [("A", one), ("B", zero)].into_iter())?;
        r.test("m", Some("b"), None, [("B", one)].into_iter())?;
        r.test("m", Some("c"), None, [("A", zero), ("B", zero)].into_iter())?;
        drop(r);
        summarize(out, None)?;
        let text = fs::read_to_string(tmp.path().join("enrichment_stability.tsv"))?;
        assert!(
            text.contains("m\tF\tx\t\t3\t1\t1\t0\t2.0\t2.0\t2.0\t\t\n"),
            "{text}"
        );
        assert!(
            text.contains("m\tF\ty\t\t3\t2\t0\t0\t0.0\t0.5\t1.0\t\t\n"),
            "{text}"
        );
        Ok(())
    }
}
