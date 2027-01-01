//! Grouped CV and a single final model per condition for the shared CLI.
mod evidence;
mod profiles;
mod sequence_map;
use super::{Config, design::bundle, input, training};
use crate::{
    config::{Split, validate_conditions},
    workflow::{Input, Request, Stage},
};
use anyhow::{Context, Result, ensure};
use std::path::Path;

#[derive(serde::Serialize)]
pub(crate) struct Analysis(Config<training::Condition>);

impl Analysis {
    pub(crate) fn read(
        text: &str,
        base: &Path,
        stage: Stage,
    ) -> Result<(Self, crate::workflow::ReportsConfig)> {
        let request: Request<Config<training::Condition>> = serde_saphyr::from_str(text)?;
        let (mut c, threads, p) = request.unpack(base)?;
        c.threads = threads.unwrap_or(c.threads);
        let mut c = c.resolve(base)?;
        ensure!(
            !c.write_site_means && c.profile_samples.is_none(),
            "profiling options require prepare-aa"
        );
        if stage == Stage::Predict {
            ensure!(
                c.split.is_none()
                    && c.conditions.is_none()
                    && c.study.training_group_counts.is_empty()
                    && c.save_model.is_none()
                    && c.final_fit.is_none()
                    && c.cv_importance.is_none()
                    && c.cv_contribution.is_none()
                    && c.output.is_none()
                    && c.write_feature_reports.is_none()
                    && c.model_selection.is_none()
                    && c.sparse_solver.is_none()
                    && c.ridge_solver.is_none()
                    && c.input_cache_mib.is_none(),
                "predict takes target inputs only. Generate a target YAML with phenoradar config --feature-mode amino_acid --execution-stage predict"
            );
        } else {
            c.dataset.metadata.labeled()?;
            if stage.refit() {
                p.check_backbone(&c.dataset.metadata.path)?;
            }
            let arms = c.conditions.as_deref().context("missing conditions")?;
            validate_conditions(arms, *c.sparse_solver.get_or_insert_with(Default::default))?;
            c.ridge_solver.get_or_insert_with(Default::default);
            c.input_cache_mib
                .get_or_insert(6144)
                .checked_mul(1 << 20)
                .context("input_cache_mib is too large")?;
            let selection = c.model_selection.get_or_insert_with(Default::default);
            selection.cache_mib.get_or_insert(1536);
            selection.validate()?;
            if c.split.is_none() {
                c.split = Some(Split::Logo {});
            }
            let study = !c.study.training_group_counts.is_empty();
            ensure!(
                !study || !stage.refit(),
                "study is only available with cv_only"
            );
            let detail = *c.write_feature_reports.get_or_insert(!study);
            let output = c.output.get_or_insert_with(|| {
                if detail {
                    super::Output::default()
                } else {
                    super::Output {
                        residue_tables: super::ResidueTables::None,
                    }
                }
            });
            ensure!(
                detail || output.residue_tables == super::ResidueTables::None,
                "set write_feature_reports: true to save residue tables, or use output.residue_tables: none"
            );
            let mut need_cv = false;
            if let Some(e) = &p.enrichment {
                e.options.check_mode(true)?;
                need_cv = e.scope.select(stage)?.cv;
                ensure!(
                    c.final_fit.as_ref().is_none_or(|f| f.enrichment.is_none()),
                    "choose either enrichment or final_fit.enrichment"
                );
                ensure!(
                    !study,
                    "enrichment is unavailable for training-size studies"
                );
                ensure!(
                    !need_cv || detail || c.cv_importance != Some(false),
                    "outer enrichment requires cv_importance or write_feature_reports"
                );
            }
            c.cv_importance.get_or_insert(detail || need_cv);
            c.cv_contribution.get_or_insert(!study);
            ensure!(
                c.save_model.is_none_or(|save| save == stage.refit()),
                "save_model conflicts with execution stage"
            );
            c.save_model = None;
            c.final_fit.get_or_insert_with(Default::default);
        }
        c.contribution_top_k
            .get_or_insert(if c.study.training_group_counts.is_empty() {
                crate::contribution::DEFAULT_K
            } else {
                0
            });
        c.site_contribution_top_k.get_or_insert(0);
        Ok((Self(c), p))
    }

    pub(crate) fn prepare(&self, out: &Path) -> Result<()> {
        super::prepare_inputs(&self.0, out, |_| Ok(None))
    }

    pub(crate) fn trait_source(&self) -> (&Path, &str, Option<&str>, Option<&str>) {
        let m = &self.0.dataset.metadata;
        (
            &m.path,
            &m.sample_id_col,
            m.trait_state_col.as_deref(),
            m.exclude_col.as_deref(),
        )
    }

    pub(crate) fn summary_source(&self) -> Option<(&Path, &str, &str)> {
        let m = &self.0.dataset.metadata;
        Some((&m.path, &m.sample_id_col, m.summary_group_col.as_deref()?))
    }
    pub(crate) fn threads(&self) -> usize {
        self.0.threads
    }
    pub(crate) fn compression(&self) -> crate::config::OutputCompression {
        self.0.output_compression
    }

    pub(crate) fn names(&self) -> Vec<String> {
        self.0
            .conditions
            .iter()
            .flatten()
            .map(|a| a.name.clone())
            .collect()
    }

    pub(crate) fn inputs(&self, stage: Stage) -> Result<Vec<Input>> {
        let d = &self.0.dataset;
        let mut files = vec![Input::new("metadata", &d.metadata.path)];
        if let Some(Split::Plan { path }) = &self.0.split {
            files.push(Input::new("plan", path));
        }
        if let Some(path) = d.amino_acid.external_table() {
            files.push(Input::new("sequence_tpm", path));
        }
        for path in input::files(&d.amino_acid.alignment_dir)?.values() {
            files.push(Input::new("alignment", path));
        }
        if stage.refit()
            && let Some(opts) = self
                .0
                .final_fit
                .as_ref()
                .and_then(|f| f.enrichment.as_ref())
        {
            opts.inputs(&mut files)?;
        }
        Ok(files)
    }

    pub(crate) fn validate(
        &self,
        stage: Stage,
        model: Option<&Path>,
        out: &mut impl std::io::Write,
    ) -> Result<()> {
        let c = &self.0;
        if stage != Stage::Predict {
            crate::workflow::validate::Training {
                metadata: &c.dataset.metadata.labeled()?,
                split: c.split.as_ref().context("missing split")?,
                study: &c.study,
                arms: c.conditions.as_deref().context("missing conditions")?,
                selection: c
                    .model_selection
                    .as_ref()
                    .context("missing model selection")?,
                predict: c.final_fit.as_ref().is_some_and(|f| f.predict),
            }
            .check(stage, |w| *w == super::design::Weighting::SiteCross, out)?;
        }
        let store =
            super::Store::load_inputs(c, super::views::Requests::new(), super::InputUse::Scoring)?;
        if let Some(path) = model {
            bundle::validate_targets(path, c.dataset.amino_acid.aggregation, &store)?;
        }
        writeln!(
            out,
            "Amino acid  {} samples, {} alignments",
            store
                .samples
                .iter()
                .filter(|id| !store.excluded.contains(*id))
                .count(),
            store.profiles.len()
        )?;
        Ok(())
    }

    pub(crate) fn execute(
        &self,
        stage: Stage,
        out: &Path,
        model: Option<&Path>,
        top: usize,
        profiles: usize,
        full_run: bool,
    ) -> Result<()> {
        let mut c = self.0.clone();
        if stage == Stage::Predict {
            return bundle::predict_config(c, model.context("missing --model")?, out, top);
        }
        let refit = stage.refit();
        let score_targets = full_run && !refit && c.final_fit.as_ref().is_some_and(|f| f.predict);
        c.save_model = Some(refit);
        if refit {
            c.cv_importance = Some(false);
        } else {
            c.final_fit = None;
        }
        training::fit_config(c, out, refit, top, profiles, score_targets)
    }
}

// Read only the chosen OGs. A projected cache may outlive its raw calls,
// so use the same checked cache loader and aggregation as molecular fitting.
type SiteSet<'a> = std::collections::HashMap<&'a str, std::collections::BTreeSet<usize>>;
impl super::Store {
    pub(super) fn tree_features<C>(
        &self,
        c: &Config<C>,
        mut report: crate::workflow::phylogeny::features::Features,
    ) -> Result<()> {
        let mut sites = std::collections::HashMap::<_, std::collections::BTreeSet<_>>::new();
        for k in &report.keys {
            sites
                .entry(k.orthogroup.as_str())
                .or_default()
                .insert(k.position_1based.context("missing tree site")?);
        }
        report.residues(
            &self.site_columns(c, &sites)?,
            &self.samples,
            &self.excluded,
        )
    }
    fn site_columns<C>(
        &self,
        c: &Config<C>,
        sites: &SiteSet<'_>,
    ) -> Result<crate::workflow::phylogeny::features::Residues> {
        let axis = self
            .samples
            .iter()
            .enumerate()
            .map(|(i, s)| (s.as_str(), i as u32))
            .collect();
        let entries = self
            .entries
            .iter()
            .filter(|e| sites.contains_key(e.og.as_str()))
            .collect::<Vec<_>>();
        let aa = &c.dataset.amino_acid;
        let tpm = aa.external_table();
        let threads = c.threads.min(entries.len().max(1));
        let values = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()?
            .install(|| {
                super::load(&entries, &axis, tpm, threads, |e, x, _| {
                    let mut columns = std::collections::BTreeMap::new();
                    for &j in &sites[e.og.as_str()] {
                        ensure!(
                            (1..=x.width).contains(&j),
                            "invalid alignment site in {}",
                            e.og
                        );
                        columns.insert(j, vec![vec![]; self.samples.len()]);
                    }
                    x.visit(|j, i, mix| {
                        if let Some(rows) = columns.get_mut(&(j + 1)) {
                            rows[i].extend(
                                mix.iter()
                                    .map(|&(r, f)| (super::ALPHABET[r as usize] as char, f)),
                            );
                        }
                    })?;
                    Ok(columns
                        .into_iter()
                        .map(|(j, v)| ((e.og.clone(), j), v))
                        .collect::<Vec<_>>())
                })
            })?;
        Ok(values.into_iter().flatten().collect())
    }
}
