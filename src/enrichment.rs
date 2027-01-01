//! Competitive enrichment on each fit's own retained features.
//! Site scores are additive here, distinct from the SD of an OG's net logit.
mod annotations;
mod go;
pub(crate) mod replay;
pub(crate) use annotations::kegg_names;
mod permutation;
mod stats;

use crate::{
    output::{Reports, Table},
    workflow::{Input, warning},
};
use annotations::Collection;
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
};

#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum Method {
    #[default]
    RandomSet,
    Hypergeometric,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialOrd, Ord, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub(crate) enum CoefficientGroup {
    All,
    Positive,
    Negative,
}

impl CoefficientGroup {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::All => "all",
            Self::Positive => "positive",
            Self::Negative => "negative",
        }
    }

    fn includes(self, coefficient: f64) -> bool {
        match self {
            Self::All => true,
            Self::Positive => coefficient > 0.,
            Self::Negative => coefficient < 0.,
        }
    }
}

fn all_only(groups: &[CoefficientGroup]) -> bool {
    groups == [CoefficientGroup::All]
}

#[derive(Clone, Copy, Deserialize, Serialize)]
#[serde(untagged, deny_unknown_fields)]
enum Draws {
    Shared(u32),
    ByStage {
        cv: u32,
        #[serde(rename = "final")]
        final_fit: u32,
    },
}

impl Draws {
    fn counts(self) -> [u32; 2] {
        match self {
            Self::Shared(n) => [n, n],
            Self::ByStage { cv, final_fit } => [cv, final_fit],
        }
    }
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct Options {
    #[serde(skip_serializing_if = "all_only")]
    coefficient_groups: Vec<CoefficientGroup>,
    method: Method,
    n_draws: Draws,
    seed: u32,
    go: Option<go::Source>,
    kegg_dir: Option<PathBuf>,
    mapman_dir: Option<PathBuf>,
    bin_depth: usize,
    annotations: Option<PathBuf>,
    cell_type_cpm: Option<PathBuf>,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            coefficient_groups: vec![CoefficientGroup::All],
            method: Method::RandomSet,
            n_draws: Draws::ByStage {
                cv: 199_999,
                final_fit: 999_999,
            },
            seed: 42,
            go: None,
            kegg_dir: None,
            mapman_dir: None,
            bin_depth: 2,
            annotations: None,
            cell_type_cpm: None,
        }
    }
}
impl Options {
    pub(crate) fn check_mode(&self, sites: bool) -> Result<()> {
        ensure!(
            !sites || all_only(&self.coefficient_groups),
            "positive and negative coefficient_groups require expression mode"
        );
        Ok(())
    }

    pub(crate) fn resolve(&mut self, base: &Path) -> Result<()> {
        ensure!(
            !self.coefficient_groups.is_empty()
                && self
                    .coefficient_groups
                    .iter()
                    .collect::<BTreeSet<_>>()
                    .len()
                    == self.coefficient_groups.len(),
            "coefficient_groups must be a nonempty list without duplicates"
        );
        ensure!(
            !self.n_draws.counts().contains(&0) && self.bin_depth > 0,
            "enrichment n_draws and bin_depth must be positive"
        );
        if let Some(g) = &mut self.go {
            g.resolve(base)?;
        }
        for path in [
            &mut self.kegg_dir,
            &mut self.mapman_dir,
            &mut self.annotations,
            &mut self.cell_type_cpm,
        ]
        .into_iter()
        .flatten()
        {
            ensure!(!path.as_os_str().is_empty(), "empty enrichment path");
            *path = base.join(&*path);
        }
        ensure!(
            self.go.is_some()
                || self.kegg_dir.is_some()
                || self.mapman_dir.is_some()
                || self.annotations.is_some()
                || self.cell_type_cpm.is_some(),
            "enrichment requires an annotation source or cell_type_cpm"
        );
        Ok(())
    }
    pub(crate) fn inputs(&self, inputs: &mut Vec<Input>) -> Result<()> {
        if let Some(g) = &self.go {
            g.inputs(inputs)?;
        }
        if let Some(k) = &self.kegg_dir {
            for name in ["ko_names.tsv", "module_names.tsv", "pathway_names.tsv"] {
                if k.join(name).is_file() {
                    inputs.push(Input::new("kegg", &k.join(name)));
                }
            }
            for name in ["og_kos.tsv", "ko_modules.tsv", "ko_pathways.tsv"] {
                inputs.push(Input::new("kegg", &k.join(name)));
            }
        }
        if let Some(m) = &self.mapman_dir {
            for name in ["og_mapman.tsv", "bins.tsv"] {
                inputs.push(Input::new("mapman", &m.join(name)));
            }
        }
        if let Some(a) = &self.annotations {
            inputs.push(Input::new("annotations", a));
        }
        if let Some(a) = &self.cell_type_cpm {
            inputs.push(Input::new("cell_type_cpm", a));
        }
        Ok(())
    }
}

pub(crate) struct Report {
    options: Options,
    unit: &'static str,
    collections: BTreeMap<String, Collection>,
    kos: Option<(annotations::Kos, Table)>,
    fitted: Option<Tables>,
    folds: Option<Tables>,
}

#[derive(Clone, Default)]
struct Concentration<'a> {
    top: Option<&'a str>,
    share: f64,
    squares: f64,
}
impl<'a> Concentration<'a> {
    fn add(&mut self, og: &'a str, share: f64) {
        // OGs arrive in lexical order, including for ties.
        if share > self.share {
            self.top = Some(og);
            self.share = share;
        }
        self.squares += share * share;
    }
    fn fields(&self) -> (Option<&'a str>, f64, f64) {
        (
            self.top,
            self.share,
            if self.squares > 0. {
                self.squares.recip()
            } else {
                0.
            },
        )
    }
}

struct Tables {
    annotations: Option<Table>,
    background: Table,
    tests: Table,
}
// An absent group keeps the original all-only table layout.
fn emit(
    w: &mut Table,
    fold: Option<&str>,
    group: Option<CoefficientGroup>,
    row: impl Serialize,
) -> Result<()> {
    w.serialize((row, fold.as_slice(), group.as_slice()))?;
    Ok(())
}
impl Report {
    pub(crate) fn open<'a>(
        out: Reports<'_>,
        settings: Option<&Options>,
        sites: bool,
        orthogroups: impl Iterator<Item = &'a str>,
    ) -> Result<Option<Self>> {
        settings
            .map(|o| Self::start(Some(out), None, o, sites, orthogroups))
            .transpose()
    }
    fn start<'a>(
        model: Option<Reports<'_>>,
        cv: Option<Reports<'_>>,
        options: &Options,
        sites: bool,
        orthogroups: impl Iterator<Item = &'a str>,
    ) -> Result<Self> {
        options.check_mode(sites)?;
        let grouped = !all_only(&options.coefficient_groups);
        let out = model.or(cv).expect("an enrichment stage");
        let (mut collections, kos) = annotations::load(options)?;
        if let Some(g) = &options.go {
            collections.insert("go".into(), g.load(out, orthogroups, grouped)?);
        }
        let kos = if let (Some(data), Some(out)) = (kos, model) {
            let mut table = out.writer("feature_ko.tsv")?;
            table.write_record(["condition", "orthogroup", "ko", "ko_name"])?;
            Some((data, table))
        } else {
            None
        };
        if sites {
            warning!(
                "Warning: enrichment uses individual sites. Within-OG correlation is not preserved and p-values may be optimistic."
            );
        }
        Ok(Self {
            options: options.clone(),
            unit: if sites { "site" } else { "og" },
            collections,
            kos,
            fitted: model
                .map(|out| Self::tables(out, false, grouped))
                .transpose()?,
            folds: cv.map(|out| Self::tables(out, true, grouped)).transpose()?,
        })
    }
    fn tables(out: Reports<'_>, cv: bool, grouped: bool) -> Result<Tables> {
        let group = grouped.then_some("coefficient_group");
        let annotations = if cv {
            None
        } else {
            let mut annotations = out.writer("feature_annotation.tsv")?;
            annotations.write_record(
                [
                    "condition",
                    "orthogroup",
                    "n_features",
                    "positive_features",
                    "importance_share",
                    "collection",
                    "term",
                    "term_name",
                    "annotation_weight",
                    "cell_type_cpm",
                    "observed_share",
                ]
                .into_iter()
                .chain(group),
            )?;
            Some(annotations)
        };
        let extra = cv.then_some("fold_id");
        let mut background = out.writer("enrichment_background.tsv")?;
        background.write_record(
            [
                "condition",
                "collection",
                "unit",
                "method",
                "retained_ogs",
                "retained_features",
                "background_ogs",
                "background_features",
                "positive_features",
                "background_importance_share",
                "n_tests",
                "status",
            ]
            .into_iter()
            .chain(extra)
            .chain(group),
        )?;
        let mut tests = out.writer(if cv {
            "enrichment_by_fold.tsv"
        } else {
            "enrichment.tsv"
        })?;
        tests.write_record(
            [
                "condition",
                "collection",
                "unit",
                "method",
                "term",
                "term_name",
                "member_ogs",
                "member_features",
                "positive_member_features",
                "observed",
                "expected",
                "enrichment_ratio",
                "p_value",
                "adjustment",
                "p_adjusted",
                "n_draws",
                "seed",
                "top_og",
                "top_og_share",
                "effective_ogs",
            ]
            .into_iter()
            .chain(extra)
            .chain(group),
        )?;
        Ok(Tables {
            annotations,
            background,
            tests,
        })
    }

    pub(crate) fn add<'a>(
        &mut self,
        condition: &str,
        rows: impl Iterator<Item = (&'a str, &'a [f64])>,
    ) -> Result<()> {
        self.test(condition, None, None, rows)
    }

    pub(crate) fn expression<'a>(
        &mut self,
        condition: &str,
        fold: Option<&str>,
        scores: impl Iterator<Item = (&'a str, f64, f64)>,
    ) -> Result<()> {
        let scores: Vec<_> = scores.collect();
        ensure!(
            scores.iter().all(|&(_, w, b)| b.is_finite()
                && w.is_finite()
                && w >= 0.
                && (w == 0. || b != 0.)),
            "invalid expression coefficient or importance"
        );
        let groups = self.options.coefficient_groups.clone();
        let grouped = !all_only(&groups);
        for group in groups {
            // Keep the full eligible universe. A score from the opposite
            // direction has zero mass but still contributes to the null.
            self.test(
                condition,
                fold,
                grouped.then_some(group),
                scores.iter().map(|(og, weight, beta)| {
                    let score = if group.includes(*beta) { weight } else { &0. };
                    (*og, std::slice::from_ref(score))
                }),
            )?;
        }
        Ok(())
    }

    fn test<'a>(
        &mut self,
        condition: &str,
        fold: Option<&str>,
        group: Option<CoefficientGroup>,
        rows: impl Iterator<Item = (&'a str, &'a [f64])>,
    ) -> Result<()> {
        let [cv_draws, final_draws] = self.options.n_draws.counts();
        let (tables, draws) = if fold.is_some() {
            (&mut self.folds, cv_draws)
        } else {
            (&mut self.fitted, final_draws)
        };
        let t = tables.as_mut().expect("requested stage");
        let mut rows: Vec<_> = rows.collect();
        rows.sort_unstable_by_key(|r| r.0);
        let retained = rows.iter().map(|r| r.1.len()).sum::<usize>();
        let total = rows.iter().flat_map(|r| r.1).sum::<f64>();
        ensure!(
            total.is_finite() && rows.iter().flat_map(|r| r.1).all(|&x| x >= 0.),
            "invalid feature importance"
        );
        if fold.is_none()
            && group.is_none_or(|g| g == self.options.coefficient_groups[0])
            && let Some((data, table)) = &mut self.kos
        {
            for &(og, _) in &rows {
                if let Some(kos) = data.accepted.get(og) {
                    for ko in kos {
                        table.serialize((condition, og, ko, data.names.get(ko)))?;
                    }
                }
            }
            table.flush()?;
        }
        for (name, c) in &self.collections {
            let binary = !c.cell && self.options.method == Method::Hypergeometric;
            let method = if binary {
                "hypergeometric"
            } else {
                "random_set"
            };
            let eligible: Vec<_> = rows
                .iter()
                .filter_map(|&(og, s)| c.rows.get(og).map(|terms| (og, s, terms)))
                .collect();
            // Keep the same GO background across aspects. Terms shared by
            // every eligible OG are uninformative and outside the BH family.
            let mut terms: BTreeSet<_> = eligible.iter().flat_map(|(_, _, t)| t.keys()).collect();
            if self.options.go.is_some()
                && name == "go"
                && let Some((_, _, first)) = eligible.first()
            {
                for term in first.keys() {
                    if eligible.iter().all(|(_, _, t)| t.contains_key(term)) {
                        terms.remove(term);
                    }
                }
            }
            let ids: BTreeMap<_, _> = terms.iter().enumerate().map(|(i, &t)| (t, i)).collect();
            let mut sizes = Vec::new();
            let mut positive = Vec::new();
            let mut sums = Vec::new();
            let mut profiles = Vec::new();
            let mut members = vec![0usize; terms.len()];
            let mut feature_count = members.clone();
            let mut hits = members.clone();
            for &(_, s, labels) in &eligible {
                let start = positive.len();
                positive.extend(s.iter().copied().filter(|&x| x > 0.));
                let nonzero = positive.len() - start;
                let mass = s.iter().sum::<f64>();
                sizes.push(s.len());
                sums.push(if binary { nonzero as f64 } else { mass });
                let mut profile = Vec::new();
                for (term, &value) in labels {
                    if let Some(&id) = ids.get(term) {
                        members[id] += 1;
                        feature_count[id] += s.len();
                        hits[id] += nonzero;
                        profile.push((id, value));
                    }
                }
                profiles.push(profile);
            }
            let n = sizes.iter().sum::<usize>();
            ensure!(
                u32::try_from(n).is_ok(),
                "too many features for enrichment permutation"
            );
            let active = positive.len();
            let bg_mass = positive.iter().sum::<f64>();
            let mut observed = vec![0.; terms.len()];
            stats::score(&profiles, &sums, &mut observed);
            // Aggregate sites within OG before computing concentration. Use
            // fractions of the observed numerator, including cell specificity.
            let mut concentration = vec![Concentration::default(); terms.len()];
            for ((&mass, profile), &(og, _, _)) in sums.iter().zip(&profiles).zip(&eligible) {
                if mass > 0. {
                    for &(j, value) in profile {
                        if observed[j] > 0. {
                            concentration[j].add(og, value * mass / observed[j]);
                        }
                    }
                }
            }
            // A column in the contribution plot partitions the observed
            // numerator, using the same weights as the selected test.
            if let Some(annotations) = &mut t.annotations {
                for (&(og, s, labels), &sum) in eligible.iter().zip(&sums) {
                    let prefix = (
                        condition,
                        og,
                        s.len(),
                        s.iter().filter(|&&x| x > 0.).count(),
                        (total > 0.).then(|| s.iter().sum::<f64>() / total),
                        name,
                    );
                    if labels.is_empty() {
                        emit(annotations, None, group, (prefix, "", "", "", "", ""))?;
                    }
                    let raw = c.cpm.get(og);
                    for (term, &value) in labels {
                        let share = ids
                            .get(term)
                            .and_then(|&j| (observed[j] > 0.).then(|| value * sum / observed[j]));
                        emit(
                            annotations,
                            None,
                            group,
                            (
                                prefix,
                                term,
                                c.names.get(term),
                                value,
                                raw.and_then(|r| r.get(term)),
                                share,
                            ),
                        )?;
                    }
                }
            }
            let status = if n == 0 {
                "no_background"
            } else if terms.is_empty() {
                "no_terms"
            } else if active == 0 {
                "zero_importance"
            } else {
                "ok"
            };
            emit(
                &mut t.background,
                fold,
                group,
                (
                    (
                        condition,
                        name,
                        self.unit,
                        method,
                        rows.len(),
                        retained,
                        eligible.len(),
                        n,
                        active,
                    ),
                    (total > 0.).then_some(bg_mass / total),
                    if status == "ok" { terms.len() } else { 0 },
                    status,
                ),
            )?;
            if status != "ok" {
                let id = fold.map_or_else(|| "final".to_owned(), |v| format!("fold {v}"));
                let sign = group.map(|g| format!(" {}", g.name())).unwrap_or_default();
                warning!("Warning: {condition} {id} {name}{sign} enrichment skipped ({status})");
                continue;
            }
            let mut expected = observed.clone();
            stats::score(
                &profiles,
                &sizes.iter().map(|&n| n as f64).collect::<Vec<_>>(),
                &mut expected,
            );
            let p = if binary {
                feature_count
                    .iter()
                    .zip(&hits)
                    .map(|(&m, &k)| stats::hypergeometric(n, m, active, k))
                    .collect()
            } else {
                permutation::random_set(
                    &profiles,
                    &sizes,
                    &positive,
                    &observed,
                    draws,
                    self.options.seed,
                    self.unit == "og",
                )
            };
            let adjusted = stats::adjust(&p, c.cell);
            let denom = if binary { active as f64 } else { bg_mass };
            for (j, term) in terms.iter().enumerate() {
                let value = observed[j] / denom;
                let null = expected[j] / n as f64;
                emit(
                    &mut t.tests,
                    fold,
                    group,
                    (
                        (
                            condition,
                            name,
                            self.unit,
                            method,
                            *term,
                            c.names.get(*term),
                            members[j],
                            feature_count[j],
                            hits[j],
                        ),
                        value,
                        null,
                        value / null,
                        p[j],
                        if c.cell { "holm" } else { "bh" },
                        adjusted[j],
                        if binary { 0 } else { draws },
                        (!binary).then_some(self.options.seed),
                        concentration[j].fields(),
                    ),
                )?;
            }
        }
        if let Some(annotations) = &mut t.annotations {
            annotations.flush()?;
        }
        t.background.flush()?;
        t.tests.flush()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::OutputCompression;
    use std::fs;

    #[test]
    fn draw_counts_accept_a_shared_budget_or_two_positive_stage_counts() -> Result<()> {
        let parse = |yaml: &str| -> Result<[u32; 2]> {
            let mut opts: Options =
                serde_saphyr::from_str(&format!("annotations: terms.tsv\n{yaml}"))?;
            opts.resolve(Path::new("."))?;
            Ok(opts.n_draws.counts())
        };
        assert_eq!(parse("")?, [199_999, 999_999]);
        assert_eq!(parse("n_draws: 99")?, [99, 99]);
        assert_eq!(parse("n_draws: {cv: 19, final: 99}")?, [19, 99]);
        for value in [
            "0",
            "{cv: 1}",
            "{cv: 0, final: 1}",
            "{cv: 1, final: 0}",
            "{cv: 1, final: 2, other: 3}",
        ] {
            assert!(parse(&format!("n_draws: {value}")).is_err(), "{value}");
        }
        Ok(())
    }

    #[test]
    fn concentration_uses_og_mass_after_site_and_cell_weighting() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let p = dir.path();
        fs::write(
            p.join("ann.tsv"),
            "orthogroup\tcollection\tterm\nA\tF\tx\nB\tF\tx\nC\tF\ty\n",
        )?;
        fs::write(
            p.join("cell.tsv"),
            "orthogroup\tcell_type\tcpm\nA\tone\t1\nA\ttwo\t2\nB\tone\t1\nC\ttwo\t1\n",
        )?;
        let opts = Options {
            annotations: Some(p.join("ann.tsv")),
            cell_type_cpm: Some(p.join("cell.tsv")),
            n_draws: Draws::Shared(99),
            ..Default::default()
        };
        let mut t = Report::open(
            Reports {
                path: p,
                compression: OutputCompression::None,
            },
            Some(&opts),
            true,
            std::iter::empty(),
        )?
        .unwrap();
        t.add(
            "fit",
            [("C", &[0.][..]), ("B", &[1.][..]), ("A", &[2., 1.][..])].into_iter(),
        )?;
        #[derive(serde::Deserialize)]
        struct Term {
            term: String,
            top_og: Option<String>,
            top_og_share: f64,
            effective_ogs: f64,
        }
        let mut n = 0;
        crate::output::read(p, "enrichment", |r: Term| {
            let expected = match r.term.as_str() {
                "x" => (Some("A"), 0.75, 1.6),
                "y" => (None, 0., 0.),
                "one" => (Some("A"), 0.5, 2.),
                "two" => (Some("A"), 1., 1.),
                _ => panic!(),
            };
            assert_eq!(
                (r.top_og.as_deref(), r.top_og_share, r.effective_ogs),
                expected
            );
            n += 1;
            Ok(())
        })?;
        assert_eq!(n, 4);
        Ok(())
    }

    #[test]
    fn annotation_universes_and_hypergeometric() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path();
        for (file, data) in [
            (
                "og_kos",
                "orthogroup\tko\taccepted\na\tK1\t1\na\tK2\t1\nb\tK3\t1\nc\tK1\t0\n",
            ),
            ("ko_names", "ko\tname\nK1\tOfficial KO\n"),
            ("module_names", "module\tname\nM\tOfficial module\n"),
            ("ko_modules", "ko\tmodule\nK1\tM\nK2\tM\n"),
            ("ko_pathways", "ko\tpathway\nK4\tP\n"),
            ("bins", "bin_id\tname\n2.1\tLight\n2.1.2\tLight2\n"),
            (
                "og_mapman",
                "orthogroup\tbin_id\tassignment_status\na\t2.1.2\tassigned\na\t2.1\tassigned\nb\t\tunassigned\n",
            ),
            (
                "cell",
                "orthogroup\tcell_type\tcpm\na\tA\t30\nb\tB\t5\nc\tA\t0\n",
            ),
        ] {
            fs::write(p.join(format!("{file}.tsv")), data).unwrap();
        }
        let config = Options {
            method: Method::Hypergeometric,
            kegg_dir: Some(p.to_owned()),
            mapman_dir: Some(p.to_owned()),
            cell_type_cpm: Some(p.join("cell.tsv")),
            n_draws: Draws::Shared(499),
            ..Default::default()
        };
        let mut report = Report::open(
            Reports {
                path: p,
                compression: OutputCompression::None,
            },
            Some(&config),
            true,
            std::iter::empty(),
        )
        .unwrap()
        .unwrap();
        let rows = [
            ("a", &[2., 1.][..]),
            ("b", &[0., 0.][..]),
            ("c", &[100.][..]),
        ];
        report.add("fit", rows.into_iter()).unwrap();
        report.add("empty", [("a", &[0.][..])].into_iter()).unwrap();
        report
            .add("missing", [("unknown", &[3.][..])].into_iter())
            .unwrap();
        let tests = fs::read_to_string(p.join("enrichment.tsv")).unwrap();
        let bg = fs::read_to_string(p.join("enrichment_background.tsv")).unwrap();
        assert!(
            bg.contains("no_terms")
                && bg.contains("zero_importance")
                && bg.contains("no_background")
        );
        assert!(tests.contains("cell_type\tsite\trandom_set\tA\t\t1\t2\t2\t1.0\t0.5"));
        assert!(tests.contains(
            "kegg_module\tsite\thypergeometric\tM\tOfficial module\t1\t2\t2\t1.0\t0.5\t2.0\t0.16666"
        ));
        assert!(tests.contains("2.1\tLight\t1\t2\t2"));
        assert_eq!(tests.lines().count(), 5);
        let ko = fs::read_to_string(p.join("feature_ko.tsv")).unwrap();
        assert!(
            ko.contains("fit\ta\tK1\tOfficial KO")
                && ko.contains("fit\ta\tK2\t\n")
                && !ko.contains("fit\tc\tK1")
        );
        let mappings = fs::read_to_string(p.join("feature_annotation.tsv")).unwrap();
        assert!(mappings.contains("kegg_module\tM\tOfficial module\t"));
    }
}
