//! Reuse the same table reader for a completed run and the reporting step
//! of an analysis. The standalone command always owns a separate directory.
use super::{AnalysisKind, Input, Mode, Plan, Stage, figures, record, replay};
use crate::{config::OutputCompression, output::Reports};
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::{
    fs, io,
    path::{Path, PathBuf},
    time::Instant,
};

#[derive(clap::Args)]
pub struct Enrich {
    /// Completed full_run, cv_only or final_fit directory.
    run: PathBuf,
    /// YAML with enrichment, optional threads, figures and output_compression.
    #[arg(short, long)]
    config: PathBuf,
    #[arg(long)]
    out: PathBuf,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    enrichment: replay::Settings,
    threads: Option<usize>,
    figures: Option<figures::Settings>,
    output_compression: Option<OutputCompression>,
}
#[derive(Deserialize)]
struct Previous {
    figures: Option<figures::Settings>,
    output_compression: Option<OutputCompression>,
}
fn execute(
    source: &Path,
    out: Reports<'_>,
    mode: Mode,
    stage: Stage,
    e: &replay::Settings,
    threads: usize,
) -> Result<()> {
    let stages = e.scope.select(stage)?;
    ensure!(threads > 0, "threads must be positive");
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()?
        .install(|| replay::run(source, out, mode, stages, &e.options))
}

impl Plan {
    pub(super) fn enrich(&self, root: &Path, e: &replay::Settings) -> Result<()> {
        let (compression, threads) = match &self.analysis {
            AnalysisKind::Expression(c) => (c.output_compression, c.threads),
            AnalysisKind::Amino(c) => (c.compression(), c.threads()),
            _ => unreachable!(),
        };
        execute(
            root,
            Reports {
                path: root,
                compression,
            },
            self.source.mode,
            self.stage,
            e,
            threads,
        )
    }
}

impl Enrich {
    pub fn execute(&self) -> Result<()> {
        super::capture_warnings();
        let start = Instant::now();
        let source = self.run.canonicalize()?;
        let out = &self.out;
        ensure!(!out.try_exists()?, "choose a new output directory");
        let text = fs::read_to_string(&self.config)?;
        let mut req: Request = serde_saphyr::from_str(&text)?;
        let config = std::path::absolute(&self.config)?;
        req.enrichment
            .options
            .resolve(config.parent().context("missing config directory")?)?;
        record::inspect(&source, false, None, io::sink())?;
        let metadata = source.join("run_metadata.json");
        let old: record::Record = serde_json::from_reader(fs::File::open(&metadata)?)
            .context("enrich needs a training run")?;
        let stages = req.enrichment.scope.select(old.execution_stage)?;
        let threads = req.threads.unwrap_or(1);
        ensure!(threads > 0, "threads must be positive");
        let mut files = vec![
            Input::new("source_metadata", &metadata),
            Input::new("source_index", &source.join("artifacts.tsv")),
        ];
        let mut keys = vec![
            "resolved_config.yml",
            "model/orthogroup_names",
            "cv/orthogroup_names",
        ];
        if stages.cv {
            keys.extend(["cv/plan", "cv/condition_metrics", "cv/feature_stability"]);
            match old.feature_mode {
                Mode::Expression => keys.extend(["cv/fits", "cv/feature_importance_cv"]),
                Mode::AminoAcid => keys.extend([
                    "cv/amino_acid_models",
                    "cv/orthogroup_importance",
                    "cv/site_importance",
                    "cv/site_scores",
                ]),
            }
        }
        if stages.model {
            keys.push("model/feature_importance");
            match old.feature_mode {
                Mode::Expression => keys.push("model/fits_final"),
                Mode::AminoAcid => keys.extend([
                    "model/amino_acid_models",
                    "model/site_importance",
                    "model/site_scores",
                ]),
            }
        }
        record::verified_inputs(&source, &keys, &mut files)?;
        let prior: Previous =
            serde_saphyr::from_str(&fs::read_to_string(source.join("resolved_config.yml"))?)?;
        let figures = req.figures.or(prior.figures).unwrap_or_default();
        figures.validate()?;
        let compression = req
            .output_compression
            .or(prior.output_compression)
            .unwrap_or_default();
        let mut rec = record::Record::create(out, old.feature_mode, "enrich", old.conditions)?;
        let result = (|| {
            fs::write(out.join("config.yml"), text)?;
            fs::write(
                out.join("resolved_config.yml"),
                serde_saphyr::to_string(&serde_json::json!({
                    "enrichment":req.enrichment,"threads":threads,"figures":figures,"output_compression":compression
                }))?,
            )?;
            req.enrichment.options.inputs(&mut files)?;
            record::inventory(out, &files, false)?;
            rec.begin(out, start, "enrichment")?;
            execute(
                &source,
                Reports {
                    path: out,
                    compression,
                },
                old.feature_mode,
                old.execution_stage,
                &req.enrichment,
                threads,
            )?;
            if stages.cv {
                let mut plan =
                    crate::output::reader(&source, "cv/plan")?.context("missing CV plan")?;
                let dir = out.join("cv");
                let mut copy = Reports {
                    path: &dir,
                    compression,
                }
                .writer("plan.tsv")?;
                copy.write_record(plan.headers()?)?;
                for row in plan.records() {
                    copy.write_record(&row?)?;
                }
                copy.flush()?;
            }
            if figures.enabled {
                rec.begin(out, start, "figures")?;
            }
            let stage = if stages.model {
                Stage::FinalFit
            } else {
                Stage::CvOnly
            };
            let names = ["model", "cv"]
                .map(|d| source.join(d).join("orthogroup_names.tsv"))
                .into_iter()
                .find(|p| p.is_file());
            if let Some(p) = &names {
                fs::copy(p, out.join(stage.directory()).join("orthogroup_names.tsv"))?;
            }
            let labels = figures::Names::load(names.as_deref())?;
            figures::Presentation {
                figures,
                orthogroup_names: None,
            }
            .finish(out, labels, stage)?;
            rec.begin(out, start, "index")?;
            rec.index_sha256 = Some(record::index(out)?);
            Ok(())
        })();
        rec.finish(out, start, result)?;
        println!("Enrichment written to {}", out.display());
        Ok(())
    }
}
