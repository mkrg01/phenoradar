//! Save just the site profiles needed by individual prediction plots.
//! Training membership comes from the fit, including any subset selection.
use super::{Config, SiteSet};
use crate::{
    amino::{Store, design::importance::SelectedSites},
    contribution::{DISPLAY_RANK, show_evidence},
    output::{Reports, read},
};
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

#[derive(Deserialize)]
struct Fitted {
    model_id: usize,
    partition: String,
    sample_id: String,
    #[serde(rename = "trait")]
    state: usize,
    probability: f64,
}
#[derive(Deserialize)]
struct Target {
    sample_id: String,
    true_label: Option<usize>,
}
#[derive(Deserialize)]
struct Prediction {
    model_id: usize,
    sample_id: String,
    prob: f64,
}
#[derive(Deserialize)]
struct Effect {
    model_id: usize,
    sample_id: String,
    rank: usize,
    feature: String,
}

fn frequencies(column: &[Vec<(char, f64)>], group: &[usize]) -> Result<(usize, String)> {
    let mut totals = BTreeMap::<char, f64>::new();
    let mut n = 0;
    for &i in group {
        if column[i].is_empty() {
            continue;
        }
        n += 1;
        for &(aa, f) in &column[i] {
            *totals.entry(aa).or_default() += f;
        }
    }
    for v in totals.values_mut() {
        *v /= n as f64;
    }
    Ok((n, serde_json::to_string(&totals)?))
}

impl Store {
    pub(in crate::amino) fn evidence_sites<C>(
        &self,
        c: &Config<C>,
        out: Reports<'_>,
        cv: bool,
        selected: SelectedSites,
    ) -> Result<()> {
        if selected.is_empty() {
            return Ok(());
        }
        let slots: HashMap<_, _> = self
            .samples
            .iter()
            .enumerate()
            .map(|(i, id)| (id.as_str(), i))
            .collect();
        let slot = |id: &str| slots.get(id).copied().context("unknown prediction sample");
        let mut training = HashMap::<usize, [Vec<usize>; 2]>::new();
        let mut candidates = HashSet::new();
        read(out.path, "amino_acid_predictions", |r: Fitted| {
            if r.partition == "training" {
                ensure!(r.state <= 1, "invalid training label");
                training.entry(r.model_id).or_default()[r.state].push(slot(&r.sample_id)?);
            } else if cv
                && r.partition == "validation"
                && show_evidence(Some(r.state), r.probability)
            {
                candidates.insert((r.model_id, slot(&r.sample_id)?));
            }
            Ok(())
        })?;
        if !cv {
            let mut targets = HashMap::new();
            read(out.path, "targets", |r: Target| {
                targets.insert(r.sample_id, r.true_label);
                Ok(())
            })?;
            read(out.path, "prediction", |r: Prediction| {
                let state = *targets
                    .get(&r.sample_id)
                    .context("missing prediction target")?;
                if show_evidence(state, r.prob) {
                    candidates.insert((r.model_id, slot(&r.sample_id)?));
                }
                Ok(())
            })?;
        }
        if candidates.is_empty() {
            return Ok(());
        }
        let mut visible = BTreeMap::<_, BTreeSet<_>>::new();
        let name = if cv {
            "reference_og"
        } else {
            "prediction_reference_og"
        };
        read(out.path, name, |r: Effect| {
            if r.rank <= DISPLAY_RANK && candidates.contains(&(r.model_id, slot(&r.sample_id)?)) {
                let key = (r.model_id, r.feature);
                if selected.contains_key(&key) {
                    visible.entry(key).or_default().insert(r.sample_id);
                }
            }
            Ok(())
        })?;
        let mut sites = SiteSet::new();
        for key in visible.keys() {
            sites.entry(&key.1).or_default().extend(&selected[key]);
        }
        if sites.is_empty() {
            return Ok(());
        }
        let calls = self.site_columns(c, &sites)?;
        let mut table = out.writer(if cv {
            "reference_sites.tsv"
        } else {
            "prediction_reference_sites.tsv"
        })?;
        table.write_record([
            "model_id",
            "sample_id",
            "feature",
            "position_1based",
            "n_0",
            "n_1",
            "frequency_0",
            "frequency_1",
            "frequency_sample",
        ])?;
        for (key, samples) in visible {
            let (model, og) = &key;
            let groups = training.get(model).context("missing training partition")?;
            for &j in &selected[&key] {
                let col = calls.get(&(og.clone(), j)).context("missing site column")?;
                let (n0, f0) = frequencies(col, &groups[0])?;
                let (n1, f1) = frequencies(col, &groups[1])?;
                for sample in &samples {
                    let (_, observed) = frequencies(col, &[slot(sample)?])?;
                    table.serialize((model, sample, og, j, n0, n1, &f0, &f1, observed))?;
                }
            }
        }
        table.flush()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn profiles_average_samples_with_calls_only() {
        let calls = vec![
            vec![('A', 0.25), ('G', 0.75)],
            vec![],
            vec![('A', 1.)],
            vec![('W', 1.)],
        ];
        let (n, json) = frequencies(&calls, &[0, 1, 2]).unwrap();
        assert_eq!(n, 2);
        assert_eq!(json, r#"{"A":0.625,"G":0.375}"#);
        assert_eq!(frequencies(&calls, &[1]).unwrap(), (0, "{}".into()));
    }
}
