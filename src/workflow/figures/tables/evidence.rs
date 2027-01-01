//! Match only misclassifications and unlabeled positives to the correct fit.
use super::*;
use std::rc::Rc;

pub struct TrainingPoints {
    pub delta: [Vec<f64>; 2],
    pub expression: Option<[Vec<f64>; 2]>,
}

#[derive(Clone, Copy, Default)]
pub struct Totals {
    pub baseline: f64,
    pub positive: f64,
    pub negative: f64,
    pub logit: f64,
}

impl Totals {
    pub fn share(&self, magnitude: f64) -> f64 {
        let total = self.positive - self.negative;
        if total > 0. {
            100. * magnitude / total
        } else {
            0.
        }
    }
}

pub struct Term {
    pub row: Row,
    pub delta: f64,
    pub raw: f64,
    pub baseline: f64,
    pub supported: bool,
    pub tpm: Option<f64>,
    pub points: Option<Rc<TrainingPoints>>,
    pub ranges: Option<[[f64; 3]; 2]>,
}
pub struct Evidence {
    pub sample: String,
    pub fold: String,
    pub group: Option<String>,
    pub state: Option<usize>,
    pub probability: f64,
    pub outer: Option<Rc<TargetScores>>,
    pub reference: Option<f64>,
    pub stability: Option<(f64, f64, bool)>,
    pub terms: Vec<Term>,
    pub totals: Totals,
    pool: String,
    model: Option<usize>,
}

impl Evidence {
    pub fn is_amino_acid(&self) -> bool {
        // Only amino acid fits assign a model_id. An expression prediction
        // may have no recorded TPM for any of its displayed OGs.
        self.model.is_some()
    }
}

#[derive(Default)]
pub(super) struct Candidates(BTreeMap<(String, String, String), Evidence>);

#[derive(Deserialize)]
struct Summary {
    condition: String,
    fold_id: String,
    sample_id: String,
    model_id: Option<usize>,
    probability_if_unsupported_terms_at_reference: f64,
    logit: f64,
    negative_reference_logit: f64,
    positive_delta: f64,
    negative_delta: f64,
}
#[derive(Deserialize)]
struct Effect {
    condition: String,
    fold_id: String,
    sample_id: String,
    model_id: Option<usize>,
    feature: String,
    delta: f64,
    raw_contribution: f64,
    training_negative_mean: f64,
    rank: usize,
    support_count: usize,
    tpm: Option<f64>,
}
#[derive(Deserialize)]
struct DistributionRow {
    condition: String,
    fold_id: String,
    model_id: Option<usize>,
    feature: String,
    q25_0: f64,
    median_0: f64,
    q75_0: f64,
    q25_1: f64,
    median_1: f64,
    q75_1: f64,
    training_delta: Option<String>,
    training_tpm: Option<String>,
}
impl Candidates {
    pub fn add(
        &mut self,
        condition: &str,
        pool: &str,
        fold: &str,
        sample: &str,
        state: Option<usize>,
        probability: f64,
    ) {
        // Labeled errors and unlabeled positive calls use the same threshold.
        let positive = probability >= 0.5;
        if state.map_or(!positive, |y| (y == 1) == positive) {
            return;
        }
        self.0.insert(
            (condition.into(), fold.into(), sample.into()),
            Evidence {
                sample: sample.into(),
                fold: fold.into(),
                group: None,
                pool: pool.into(),
                state,
                probability,
                outer: None,
                model: None,
                reference: None,
                stability: None,
                terms: vec![],
                totals: Totals::default(),
            },
        );
    }
    pub fn finish(
        mut self,
        dir: &Reports,
        stage: &'static str,
        data: &mut Data,
        names: &Names,
        order: &FoldOrder,
    ) -> Result<()> {
        if self.0.is_empty() {
            return Ok(());
        }
        let cv = stage == "cv";
        let prefix = if cv { "cv/" } else { "prediction/prediction_" };
        if !dir.read(&format!("{prefix}reference_summary"), |r: Summary| {
            if let Some(s) = self.0.get_mut(&(r.condition, r.fold_id, r.sample_id)) {
                ensure!(
                    s.reference.is_none(),
                    "multiple selected models for one prediction"
                );
                s.reference = Some(r.probability_if_unsupported_terms_at_reference);
                s.model = r.model_id;
                s.totals = Totals {
                    baseline: r.negative_reference_logit,
                    positive: r.positive_delta,
                    negative: r.negative_delta,
                    logit: r.logit,
                };
            }
            Ok(())
        })? {
            return Ok(());
        }
        self.0.retain(|_, s| s.reference.is_some());
        // Collect distribution keys only for visible OGs. Never approximate a
        // training distribution from the truncated per-sample term reports.
        let mut ranges = BTreeMap::new();
        dir.read(&format!("{prefix}reference_og"), |t: Effect| {
            if t.rank > 5 {
                return Ok(());
            }
            let k = (t.condition, t.fold_id, t.sample_id);
            if let Some(s) = self.0.get_mut(&k) {
                ensure!(
                    s.model == t.model_id,
                    "contribution belongs to a different fit"
                );
                ranges.insert((k.0, k.1, t.model_id, t.feature.clone()), None);
                s.terms.push(Term {
                    row: Row {
                        label: names.label(&t.feature),
                        id: t.feature,
                        coefficient: None,
                    },
                    delta: t.delta,
                    raw: t.raw_contribution,
                    baseline: t.training_negative_mean,
                    supported: t.support_count > 0,
                    ranges: None,
                    points: None,
                    tpm: t.tpm,
                });
            }
            Ok(())
        })?;
        let file = if cv {
            "cv/reference_distribution"
        } else {
            "model/reference_distribution"
        };
        let mut observations = BTreeMap::new();
        dir.read(file, |r: DistributionRow| {
            let key = (r.condition, r.fold_id, r.model_id, r.feature);
            if let Some(q) = ranges.get_mut(&key) {
                if let Some(raw) = r.training_delta {
                    let delta: [Vec<f64>; 2] = serde_json::from_str(&raw)?;
                    let mut expression = r
                        .training_tpm
                        .as_deref()
                        .map(serde_json::from_str::<[Vec<f64>; 2]>)
                        .transpose()?;
                    if let Some(v) = &mut expression {
                        for group in v {
                            for x in group.iter_mut() {
                                ensure!(*x >= 0., "invalid evidence TPM");
                                *x = (*x + 1.).log2();
                            }
                            group.sort_unstable_by(f64::total_cmp);
                        }
                    }
                    observations.insert(key, Rc::new(TrainingPoints { delta, expression }));
                }
                *q = Some([
                    [r.q25_0, r.median_0, r.q75_0],
                    [r.q25_1, r.median_1, r.q75_1],
                ]);
            }
            Ok(())
        })?;
        for ((condition, fold, _), mut s) in self.0 {
            if cv && order.groups {
                s.group = order.labels.get(&fold).cloned();
            }
            s.terms
                .sort_by(|a, b| b.delta.total_cmp(&a.delta).then(a.row.id.cmp(&b.row.id)));
            for t in &mut s.terms {
                let key = (condition.clone(), fold.clone(), s.model, t.row.id.clone());
                t.ranges = ranges[&key];
                t.points = observations.get(&key).cloned();
            }
            let key = Key {
                coefficient_group: None,
                stage,
                condition,
                collection: std::mem::take(&mut s.pool),
                kind: "species_probability_by_trait",
            };
            data.samples.entry(key).or_default().push(s);
        }
        Ok(())
    }
}
