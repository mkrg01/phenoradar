//! Read only the indexed reports used by combine. Never reopen raw inputs or model files.
use super::*;
use serde::de::DeserializeOwned;

#[derive(Deserialize, PartialEq)]
pub(super) struct Identity {
    sample_id_col: String,
    trait_state_col: String,
    split_group_col: String,
}
#[derive(Deserialize)]
struct Dataset {
    metadata: Identity,
}
#[derive(Deserialize)]
struct Saved {
    dataset: Dataset,
    figures: figures::Settings,
    #[serde(default)]
    study: crate::config::Study,
}

#[derive(Deserialize)]
struct Plan {
    fold_id: String,
    training_group_ids: String,
    validation_group_ids: String,
}
#[derive(Deserialize)]
struct Member {
    condition: String,
    sample_id: String,
    group_id: String,
    trait_state: String,
    n_train: usize,
    n_validation: usize,
}
#[derive(Deserialize)]
struct CvRow {
    condition: String,
    sample_id: String,
    fold_id: String,
    group_id: String,
    true_label: u8,
    logit: f64,
}
#[derive(Deserialize)]
struct TargetRow {
    sample_id: String,
    pool: String,
    true_label: Option<u8>,
}
#[derive(Deserialize)]
struct Prediction {
    condition: String,
    sample_id: String,
    logit: f64,
}
#[derive(Deserialize)]
struct Omission {
    condition: String,
    sample_id: String,
    pool: String,
    omitted_block_id: String,
    logit: f64,
}
#[derive(Deserialize)]
pub(super) struct Importance {
    condition: String,
    pub rank: usize,
    pub feature: String,
    pub importance: f64,
    pub method: String,
}

struct Reader<'a> {
    reports: record::Reports,
    files: &'a mut Vec<Input>,
    role: &'static str,
}
impl Reader<'_> {
    fn path(&mut self, key: &str, required: bool) -> Result<Option<PathBuf>> {
        let path = self.reports.path(key)?;
        if let Some(p) = &path {
            self.files.push(Input::new(self.role, p));
        } else {
            ensure!(!required, "missing {key}");
        }
        Ok(path)
    }

    fn rows<T: DeserializeOwned>(
        &mut self,
        key: &str,
        required: bool,
        mut visit: impl FnMut(T) -> Result<()>,
    ) -> Result<bool> {
        let Some(path) = self.path(key, required)? else {
            return Ok(false);
        };
        for row in crate::output::open_table(&path)?.deserialize() {
            visit(row.with_context(|| format!("read {key}"))?)?;
        }
        Ok(true)
    }

    fn members(&mut self, key: &str, name: &str) -> Result<Members> {
        let mut members = Members::new();
        self.rows(key, true, |r: Member| {
            if r.condition == name && (r.n_train > 0 || r.n_validation > 0) {
                let label = r.trait_state.parse::<u8>()?;
                ensure!(
                    label <= 1 && !r.group_id.is_empty(),
                    "invalid label or group in {key}"
                );
                ensure!(
                    members
                        .insert(r.sample_id, (r.group_id, label, r.n_train, r.n_validation))
                        .is_none(),
                    "duplicate member in {key}"
                );
            }
            Ok(())
        })?;
        ensure!(!members.is_empty(), "no members in {key} for {name}");
        Ok(members)
    }
}

// (group, trait, number of training folds, number of validation folds).
type Members = BTreeMap<String, (String, u8, usize, usize)>;
type Logits = BTreeMap<String, f64>;
type Groups = BTreeSet<String>;
pub(super) struct Source {
    pub name: String,
    pub identity: Identity,
    pub figures: figures::Settings,
    pub plan: BTreeMap<String, (Groups, Groups)>,
    pub cv_members: Members,
    pub training: Members,
    pub cv: BTreeMap<String, Logits>,
    pub targets: BTreeMap<String, (&'static str, Option<bool>)>,
    pub logits: Logits,
    pub audit: bool,
    pub omissions: BTreeMap<String, Logits>,
    pub importance: Vec<Importance>,
}

impl Source {
    pub fn load(
        root: &Path,
        mode: Mode,
        choice: Option<&str>,
        files: &mut Vec<Input>,
    ) -> Result<Self> {
        let root = root.canonicalize()?;
        let reports = record::Reports::saved(&root)?;
        let metadata = root.join("run_metadata.json");
        let old: record::Record = serde_json::from_reader(fs::File::open(&metadata)?)?;
        let role = match mode {
            Mode::Expression => "expression",
            Mode::AminoAcid => "amino_acid",
        };
        ensure!(
            old.feature_mode == mode && old.execution_stage == Stage::FullRun,
            "expected a completed {role} full_run"
        );
        let name = match (choice, &old.conditions[..]) {
            (None, [only]) => only.clone(),
            (None, _) => anyhow::bail!("set {role}_condition to one of {:?}", old.conditions),
            (Some(s), _) => {
                ensure!(
                    old.conditions.iter().any(|c| c == s),
                    "unknown {role} condition {s}"
                );
                s.to_owned()
            }
        };
        files.push(Input::new(role, &metadata));
        files.push(Input::new(role, &root.join("artifacts.tsv")));
        let mut reader = Reader {
            reports,
            files,
            role,
        };
        let config = reader.path("resolved_config.yml", true)?.unwrap();
        let saved: Saved = serde_saphyr::from_str(&fs::read_to_string(config)?)?;
        ensure!(
            saved.study.training_group_counts.is_empty(),
            "combine does not support learning-curve studies"
        );

        let mut plan = BTreeMap::new();
        reader.rows("cv/plan", true, |r: Plan| {
            let groups = |s: String| s.split_whitespace().map(str::to_owned).collect::<Groups>();
            let train = groups(r.training_group_ids);
            let test = groups(r.validation_group_ids);
            ensure!(
                !train.is_empty() && !test.is_empty() && train.is_disjoint(&test),
                "invalid split {}",
                r.fold_id
            );
            ensure!(
                plan.insert(r.fold_id, (train, test)).is_none(),
                "duplicate fold"
            );
            Ok(())
        })?;
        let cv_members = reader.members("cv/split_manifest", &name)?;
        let training = reader.members("model/split_manifest", &name)?;
        let mut cv = BTreeMap::<String, Logits>::new();
        reader.rows("cv/prediction_cv", true, |r: CvRow| {
            if r.condition == name {
                let (group, label, _, _) = cv_members
                    .get(&r.sample_id)
                    .context("unknown validation sample")?;
                ensure!(
                    r.logit.is_finite()
                        && group == &r.group_id
                        && r.true_label == *label
                        && plan.get(&r.fold_id).is_some_and(|(_, v)| v.contains(group)),
                    "invalid validation prediction for {}",
                    r.sample_id
                );
                ensure!(
                    cv.entry(r.fold_id)
                        .or_default()
                        .insert(r.sample_id, r.logit)
                        .is_none(),
                    "duplicate validation prediction"
                );
            }
            Ok(())
        })?;
        ensure!(
            !cv.is_empty()
                && cv.keys().eq(plan.keys())
                && cv.values().map(Logits::len).sum::<usize>()
                    == cv_members.values().map(|m| m.3).sum::<usize>(),
            "incomplete validation predictions"
        );

        let mut targets = BTreeMap::new();
        let has_targets = reader.rows("prediction/targets", false, |r: TargetRow| {
            let pool = match (r.pool.as_str(), r.true_label) {
                ("external_test", Some(0 | 1)) => "external_test",
                ("holdout", Some(0 | 1)) => "holdout",
                ("discovery_inference", None) => "discovery_inference",
                _ => anyhow::bail!("invalid target pool or label for {}", r.sample_id),
            };
            ensure!(
                !training.contains_key(&r.sample_id)
                    && cv_members
                        .get(&r.sample_id)
                        .is_none_or(|m| pool == "holdout" && m.2 == 0 && Some(m.1) == r.true_label),
                "target overlaps training or validation: {}",
                r.sample_id
            );
            ensure!(
                targets
                    .insert(r.sample_id, (pool, r.true_label.map(|x| x == 1)))
                    .is_none(),
                "duplicate target"
            );
            Ok(())
        })?;
        let mut logits = Logits::new();
        reader.rows("prediction/prediction", has_targets, |r: Prediction| {
            if r.condition == name {
                ensure!(
                    r.logit.is_finite() && logits.insert(r.sample_id, r.logit).is_none(),
                    "invalid or duplicate target prediction"
                );
            }
            Ok(())
        })?;
        ensure!(
            targets.keys().eq(logits.keys()),
            "target predictions do not match target IDs"
        );
        let mut omissions = BTreeMap::<String, Logits>::new();
        let blocks = training.values().map(|m| &m.0).collect::<BTreeSet<_>>();
        let audit = reader.rows(
            "prediction/prediction_robustness_by_block",
            false,
            |r: Omission| {
                if r.condition == name {
                    ensure!(
                        r.logit.is_finite()
                            && blocks.contains(&r.omitted_block_id)
                            && r.pool != "holdout"
                            && targets.get(&r.sample_id).is_some_and(|t| t.0 == r.pool),
                        "invalid block omission for {}",
                        r.sample_id
                    );
                    ensure!(
                        omissions
                            .entry(r.omitted_block_id)
                            .or_default()
                            .insert(r.sample_id, r.logit)
                            .is_none(),
                        "duplicate block omission"
                    );
                }
                Ok(())
            },
        )?;
        let audited = targets
            .values()
            .filter(|(pool, _)| *pool != "holdout")
            .count();
        ensure!(
            omissions.values().all(|m| m.len() == audited),
            "incomplete target list for a block omission"
        );
        let mut importance = vec![];
        reader.rows("model/feature_importance", true, |r: Importance| {
            if r.condition == name {
                importance.push(r);
            }
            Ok(())
        })?;
        Ok(Self {
            name,
            identity: saved.dataset.metadata,
            figures: saved.figures,
            plan,
            cv_members,
            training,
            cv,
            targets,
            logits,
            omissions,
            audit,
            importance,
        })
    }
}
