#![forbid(unsafe_code)]
use anyhow::{Context, Result, ensure};
use clap::Parser;
use phenoradar::workflow::{self, Mode, Source, Stage};
use std::{
    fs,
    io::{self, Write},
    path::PathBuf,
};

#[derive(Parser)]
#[command(
    about = "PhenoRadar — expression and amino-acid models",
    version = option_env!("PHENORADAR_BUILD_REVISION").unwrap_or(env!("CARGO_PKG_VERSION")),
    after_help = "Start with a new YAML and edit the input paths before running
  phenoradar config --feature-mode expression --out analysis.yml
  phenoradar validate -c analysis.yml
  phenoradar run -c analysis.yml --out runs/example
  phenoradar inspect runs/example --summary

For aligned sequences use --feature-mode amino_acid."
)]
enum Cli {
    /// Create a template or resolve a YAML file with defaults and absolute paths.
    #[command(
        group(clap::ArgGroup::new("source").args(["feature_mode", "config"]).required(true)),
        after_help = "Use --feature-mode to generate a new YAML or -c to resolve an existing one.
For phenoradar_prep output, see the prep_run example in the generated YAML.
To score new samples, generate a separate template with --execution-stage predict."
    )]
    Config {
        /// Choose a training template or use --execution-stage predict for targets.
        #[arg(long, value_enum)]
        feature_mode: Option<Mode>,
        /// Resolve an existing YAML without fitting.
        #[arg(short, long)]
        config: Option<PathBuf>,
        /// Use this stage instead of the template or YAML setting.
        #[arg(long, value_enum)]
        execution_stage: Option<Stage>,
        /// Write to a new file. Omit to print the YAML to stdout.
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Run cross-validation, final training, a full analysis or prediction.
    Run {
        #[command(flatten)]
        options: Options,
        /// Resume an interrupted structured run in the same --out directory.
        #[arg(long, requires = "out")]
        resume: bool,
        /// Override runtime.execution_stage for this run.
        #[arg(long, value_enum)]
        execution_stage: Option<Stage>,
        /// Saved model for the predict stage.
        #[arg(long)]
        model: Option<PathBuf>,
    },
    /// Fit final models without outer CV. Equivalent to run --execution-stage final_fit.
    Fit(Options),
    /// Score new expression or alignment inputs with a saved model.
    #[command(
        after_help = "Create a target YAML with phenoradar config --feature-mode MODE --execution-stage predict.
Choose expression or amino_acid to match the fitted model."
    )]
    Predict {
        #[command(flatten)]
        options: Options,
        /// Saved model, typically RUN/model/model.prm.
        #[arg(long)]
        model: PathBuf,
    },
    /// Show run status, list files, verify checksums or export a table.
    Inspect {
        /// Run directory, including a moved copy.
        run: PathBuf,
        /// Show status and, when complete, output locations and sizes.
        #[arg(long, conflicts_with = "table")]
        summary: bool,
        /// Verify every indexed file of a completed run.
        #[arg(long)]
        verify: bool,
        /// Export a table key (cv/condition_metrics) or indexed TSV path as plain TSV on stdout.
        #[arg(long)]
        table: Option<String>,
    },
    /// Redraw saved reports in a new directory without refitting.
    Plot {
        run: PathBuf,
        #[arg(long)]
        out: PathBuf,
        /// Optional YAML with figures and orthogroup_names.
        #[arg(short, long)]
        config: Option<PathBuf>,
        /// Optional directory of KEGG name tables for older results.
        #[arg(long)]
        kegg_dir: Option<PathBuf>,
    },
    /// Map final-fit amino-acid importance onto PDB and AlphaFold DB structures.
    AnnotateSites(workflow::AnnotateSites),
    /// Infer binary ancestral states and optionally compare a previous run.
    Asr(workflow::Asr),
    /// Compare two full runs and average matched expression and amino-acid logits.
    Combine(workflow::Combine),
    /// Test functional or cell-type enrichment from saved importance, without fitting.
    Enrich(workflow::Enrich),
    /// Profile amino-acid inputs and cache residue compositions without fitting.
    #[command(
        after_help = "Use an amino_acid training or prediction YAML to profile inputs only.
Use a dedicated preparation YAML for per-fold diagnostics.
Use validate to check training splits or prediction model compatibility."
    )]
    PrepareAa(Options),
    /// Check input files, sample assignments and CV feasibility without fitting.
    Validate {
        /// YAML file, as for run.
        #[arg(short, long)]
        config: PathBuf,
        /// Check this stage instead of runtime.execution_stage.
        #[arg(long, value_enum)]
        execution_stage: Option<Stage>,
        /// Saved model required for the prediction stage.
        #[arg(long)]
        model: Option<PathBuf>,
    },
}

#[derive(clap::Args)]
struct Options {
    /// YAML file. Relative input paths start in its directory.
    #[arg(short, long)]
    config: PathBuf,
    /// New output directory. Omit to create a unique directory under runs/.
    #[arg(long)]
    out: Option<PathBuf>,
}

// Only a paired Linux distribution embeds the expected companion digest.
// A standalone executable, missing companion or failed exec uses the portable path.
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
fn accelerated_expression() {
    use sha2::{Digest, Sha256};
    use std::{env, os::unix::process::CommandExt, process::Command};
    let Some(expected) = option_env!("PHENORADAR_AVX2_SHA256") else {
        return;
    };
    if !is_x86_feature_detected!("avx2") || !is_x86_feature_detected!("popcnt") {
        return;
    }
    let Ok(exe) = env::current_exe() else {
        return;
    };
    let path = exe.with_file_name("phenoradar-avx2");
    let Ok(image) = std::fs::read(&path) else {
        return;
    };
    if format!("{:x}", Sha256::digest(image)) == expected {
        let _ = Command::new(path)
            .arg0("phenoradar")
            .args(env::args_os().skip(1))
            .exec();
    }
}

fn config_text(mode: Option<Mode>, file: Option<PathBuf>, stage: Option<Stage>) -> Result<String> {
    if let Some(file) = file {
        return Source::open(&file)?
            .resolve(stage)
            .with_context(|| format!("resolve configuration {}", file.display()))?
            .yaml();
    }
    let mode = mode.expect("clap requires --feature-mode or --config");
    let template = match (mode, stage) {
        (Mode::Expression, Some(Stage::Predict)) => {
            include_str!("../examples/targets_expression.yml")
        }
        (Mode::AminoAcid, Some(Stage::Predict)) => {
            include_str!("../examples/targets_amino_acid.yml")
        }
        (Mode::Expression, _) => include_str!("../examples/run_expression.yml"),
        (Mode::AminoAcid, _) => include_str!("../examples/run_amino_acid.yml"),
    };
    let value = match stage {
        Some(Stage::FinalFit) => "final_fit",
        Some(Stage::CvOnly) => "cv_only",
        _ => return Ok(template.into()),
    };
    Ok(template.replacen(
        "execution_stage: full_run",
        &format!("execution_stage: {value}"),
        1,
    ))
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let options = match &cli {
        Cli::AnnotateSites(a) => return a.execute(),
        Cli::Asr(a) => return a.execute(),
        Cli::Combine(c) => return c.execute(),
        Cli::Enrich(e) => return e.execute(),
        Cli::Config {
            feature_mode,
            config,
            execution_stage,
            out,
        } => {
            let text = config_text(*feature_mode, config.clone(), *execution_stage)?;
            if let Some(path) = out {
                fs::File::create_new(path)
                    .with_context(|| format!("create new configuration {}", path.display()))?
                    .write_all(text.as_bytes())?;
            } else {
                print!("{text}");
            }
            return Ok(());
        }
        Cli::Plot {
            run,
            out,
            config,
            kegg_dir,
        } => return workflow::plot(run, out, config.as_deref(), kegg_dir.as_deref()),
        Cli::Inspect {
            run,
            summary,
            verify,
            table,
        } => {
            if *summary {
                return workflow::inspect_summary(run, *verify, io::stdout().lock());
            }
            return workflow::inspect(run, *verify, table.as_deref(), io::stdout().lock());
        }
        Cli::Validate {
            config,
            execution_stage,
            model,
        } => {
            return Source::open(config)?
                .resolve(*execution_stage)
                .with_context(|| format!("resolve configuration {}", config.display()))?
                .validate(model.as_deref(), io::stdout().lock());
        }
        Cli::PrepareAa(o)
        | Cli::Fit(o)
        | Cli::Run { options: o, .. }
        | Cli::Predict { options: o, .. } => o,
    };
    let config = &options.config;
    let out = options.out.clone().unwrap_or_else(|| {
        let time = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default();
        PathBuf::from(format!("runs/{}-{}", time.as_millis(), std::process::id()))
    });
    let resume = matches!(cli, Cli::Run { resume: true, .. });
    ensure!(
        resume || !out.try_exists()?,
        "output directory already exists at {}. Choose a new --out path",
        out.display()
    );
    let out = &out;
    if matches!(cli, Cli::PrepareAa(_)) {
        phenoradar::amino::prepare(config, out)
            .with_context(|| format!("prepare amino-acid inputs from {}", config.display()))?;
        println!("Input reports in {}", out.display());
        return Ok(());
    }
    let source = Source::open(config)?;
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    if source.mode == Mode::Expression {
        accelerated_expression();
    }
    let (stage, model) = match &cli {
        Cli::Run {
            execution_stage,
            model,
            ..
        } => (*execution_stage, model.as_deref()),
        Cli::Fit(_) => (Some(Stage::FinalFit), None),
        Cli::Predict { model, .. } => (Some(Stage::Predict), Some(model.as_path())),
        _ => unreachable!(),
    };
    let plan = source
        .resolve(stage)
        .with_context(|| format!("resolve configuration {}", config.display()))?;
    workflow::capture_warnings();
    if resume {
        plan.resume(out, model)?;
    } else {
        plan.execute(out, model)?;
    }
    println!("Completed run in {}", out.display());
    Ok(())
}
