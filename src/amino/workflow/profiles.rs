//! Aggregate site shares only for the selected OGs. A filtered site contributes
//! zero to an outer-fold mean, while its retention count stays explicit.
use super::{Config, SiteSet};
use crate::{
    amino::Store,
    data::{Sample, col},
    output::{Reports, read, reader},
    workflow::profiles::{Selection, select},
};
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::collections::{BTreeMap, HashMap};

#[derive(Default, Clone, Copy)]
struct Position {
    sum: f64,
    importance: crate::importance::Moments,
    rank: crate::importance::Moments,
}
type Alignments<'a> = BTreeMap<&'a str, HashMap<&'a str, Vec<Position>>>;

type Peaks<'a> = HashMap<(&'a str, &'a str), usize>;
fn aggregate<'a>(
    out: Reports<'_>,
    selected: &'a BTreeMap<String, Selection>,
    store: &Store,
) -> Result<Peaks<'a>> {
    #[derive(Deserialize)]
    struct Model {
        model_id: usize,
        condition: String,
    }
    let mut models = HashMap::new();
    let mut counts = HashMap::new();
    read(out.path, "amino_acid_models", |m: Model| {
        *counts.entry(m.condition.clone()).or_insert(0usize) += 1;
        models.insert(m.model_id.to_string(), m.condition);
        Ok(())
    })?;
    let lengths: HashMap<_, _> = store
        .profiles
        .iter()
        .map(|p| (&p.orthogroup, p.sites))
        .collect();
    let mut profiles = Alignments::new();
    let mut wanted = std::collections::HashSet::new();
    for (condition, sel) in selected {
        let rows = profiles.entry(condition).or_default();
        for og in &sel.ogs {
            let width = usize::try_from(*lengths.get(og).context("missing alignment")?)?;
            rows.insert(og, vec![Position::default(); width]);
            wanted.insert(og.as_bytes());
        }
    }
    // This report can contain millions of sites. Reuse a single byte buffer
    // and decode numeric fields only after matching the OG.
    let mut input = reader(out.path, "site_importance")?.context("missing site report")?;
    let headers = input.headers()?;
    let id = col(headers, "model_id")?;
    let og = col(headers, "orthogroup")?;
    let position = col(headers, "position_1based")?;
    let share = col(headers, "importance")?;
    let rank = col(headers, "midrank")?;
    let mut row = csv::ByteRecord::new();
    while input.read_byte_record(&mut row)? {
        if !wanted.contains(&row[og]) {
            continue;
        }
        let field = |i: usize| std::str::from_utf8(&row[i]);
        let condition = models.get(field(id)?).context("missing site model")?;
        if let Some(sites) = profiles
            .get_mut(condition.as_str())
            .and_then(|m| m.get_mut(field(og).ok()?))
        {
            let j = field(position)?.parse::<usize>()?;
            ensure!((1..=sites.len()).contains(&j), "invalid alignment position");
            let site = &mut sites[j - 1];
            let value = field(share)?.parse::<f64>()?;
            site.sum += value;
            site.importance.push(value);
            if value > 0. {
                site.rank.push(field(rank)?.parse::<f64>()?);
            }
        }
    }
    let mut table = out.writer("alignment_importance.tsv")?;
    table.write_record([
        "condition",
        "rank",
        "orthogroup",
        "position_1based",
        "n_models",
        "retained_models",
        "importance",
        "peak",
        "positive_models",
        "selection_frequency",
        "selection_frequency_when_retained",
        "importance_sd",
        "rank_mean",
        "rank_sd",
    ])?;
    let mut peaks = Peaks::new();
    for (condition, sel) in selected {
        let n = counts[condition];
        for (rank, og) in sel.ogs.iter().enumerate() {
            let sites = &profiles[condition.as_str()][og.as_str()];
            let peak = sites
                .iter()
                .enumerate()
                .filter(|(_, s)| s.sum > 0.)
                .max_by(|(i, a), (j, b)| a.sum.total_cmp(&b.sum).then(j.cmp(i)))
                .map(|(i, _)| i + 1)
                .context("ranked OG has no positive site")?;
            peaks.insert((condition, og), peak);
            for (i, s) in sites.iter().enumerate() {
                let k = s.rank.n;
                let rank_stats = (k > 0).then(|| s.rank.with_zeros(k));
                table.serialize((
                    condition,
                    rank + 1,
                    og,
                    i + 1,
                    n,
                    s.importance.n,
                    s.sum / n as f64,
                    peak == i + 1,
                    k,
                    k as f64 / n as f64,
                    (s.importance.n > 0).then_some(k as f64 / s.importance.n as f64),
                    s.importance.with_zeros(n).1,
                    rank_stats.map(|v| v.0),
                    rank_stats.map(|v| v.1),
                ))?;
            }
        }
    }
    table.flush()?;
    Ok(peaks)
}

impl Store {
    pub(in crate::amino) fn group_profiles<C>(
        &self,
        c: &Config<C>,
        out: Reports<'_>,
        samples: &[Sample],
        refit: bool,
        top: usize,
    ) -> Result<()> {
        let selected = select(out.path, samples, refit, top)?;
        if selected.is_empty() {
            return Ok(());
        }
        let peaks = aggregate(out, &selected, self)?;
        if c.sequence_map_top_sites > 0 {
            super::sequence_map::write(self, c, out)?;
        }
        let mut requested = SiteSet::new();
        for (&(_, og), &p) in &peaks {
            requested.entry(og).or_default().insert(p);
        }
        let columns = self.site_columns(c, &requested)?;
        let axis = self.map_samples(samples)?;
        let mut table = out.writer("residue_group_trait.tsv")?;
        table.write_record([
            "condition",
            "rank",
            "orthogroup",
            "position_1based",
            "group_id",
            "trait_state",
            "n_total",
            "n_observed",
            "n_missing",
            "residue",
            "mean_frequency",
        ])?;
        let mut raw = out.writer("site_residues.tsv")?;
        raw.write_record([
            "condition",
            "rank",
            "orthogroup",
            "position_1based",
            "group_id",
            "trait_state",
            "sample_id",
            "residue",
            "frequency",
        ])?;
        for (condition, sel) in &selected {
            for (j, og) in sel.ogs.iter().enumerate() {
                let pos = peaks[&(condition.as_str(), og.as_str())];
                let values = &columns[&(og.clone(), pos)];
                let mut letters = std::collections::BTreeSet::new();
                for &i in sel.groups.values().flatten().flatten() {
                    letters.extend(values[axis[i]].iter().map(|&(r, _)| Some(r)));
                }
                if letters.is_empty() {
                    letters.insert(None);
                }
                for (group, states) in &sel.groups {
                    for (state, ids) in states.iter().enumerate() {
                        let key = (condition, j + 1, og, pos, group, state);
                        let mut sums = BTreeMap::<_, f64>::new();
                        let mut n = 0;
                        for &i in ids {
                            let mix = &values[axis[i]];
                            let id = &samples[i].id;
                            if mix.is_empty() {
                                raw.serialize((key, id, "", ""))?;
                                continue;
                            }
                            n += 1;
                            for &(r, f) in mix {
                                raw.serialize((key, id, r, f))?;
                                *sums.entry(Some(r)).or_default() += f;
                            }
                        }
                        for r in &letters {
                            let mean = (n > 0)
                                .then(|| sums.get(r).copied().unwrap_or_default() / n as f64);
                            table.serialize((key, ids.len(), n, ids.len() - n, r, mean))?;
                        }
                    }
                }
            }
        }
        raw.flush()?;
        table.flush()?;
        Ok(())
    }
}
