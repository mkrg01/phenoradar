//! Reporting only. Join display names by exact OG ID after all fitting steps.
mod svg;
mod tables;
use super::{Stage, record::Reports};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::fmt::Write;
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
};
use tables::Data;

#[derive(Clone, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
struct Colors {
    trait_0: String,
    trait_1: String,
    accent: String,
}
impl Default for Colors {
    fn default() -> Self {
        Self {
            trait_0: "#252B37".into(),
            trait_1: "#00A878".into(),
            accent: "#11678D".into(),
        }
    }
}

#[test]
fn training_and_prediction_templates_use_default_colors() {
    let defaults = serde_json::to_value(Colors::default()).unwrap();
    for template in [
        include_str!("../../examples/run_expression.yml"),
        include_str!("../../examples/run_amino_acid.yml"),
        include_str!("../../examples/targets_expression.yml"),
        include_str!("../../examples/targets_amino_acid.yml"),
    ] {
        let config: serde_json::Value = serde_saphyr::from_str(template).unwrap();
        assert_eq!(config["figures"]["colors"], defaults);
    }
}

#[derive(Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub(crate) struct Settings {
    pub(super) enabled: bool,
    colors: Colors,
    trait_state_labels: [String; 2],
    group_display_name: String,
    group_labels: BTreeMap<String, String>,
    pub(super) tree: TreeSettings,
    pub(super) profile_top_features: usize,
}
impl Default for Settings {
    fn default() -> Self {
        Self {
            enabled: true,
            colors: Colors::default(),
            trait_state_labels: ["Trait 0".into(), "Trait 1".into()],
            group_display_name: "Group".into(),
            group_labels: BTreeMap::new(),
            tree: TreeSettings::default(),
            profile_top_features: 6,
        }
    }
}
#[derive(Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Clade {
    name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    branch_id: Option<usize>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    tips: Vec<String>,
}

#[derive(Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub(super) struct TreeSettings {
    pub(super) enabled: bool,
    pub(super) top_features: usize,
    clades: Vec<Clade>,
}
impl Default for TreeSettings {
    fn default() -> Self {
        Self {
            enabled: true,
            top_features: 6,
            clades: vec![],
        }
    }
}

impl Settings {
    fn state(&self, i: usize) -> &str {
        &self.trait_state_labels[i]
    }
    fn inline_state(&self, i: usize) -> &str {
        match (i, self.state(i)) {
            (0, "Trait 0") => "trait 0",
            (1, "Trait 1") => "trait 1",
            (_, s) => s,
        }
    }
    fn group<'a>(&'a self, id: &'a str) -> &'a str {
        self.group_labels.get(id).map_or(id, String::as_str)
    }
    fn fold<'a>(&'a self, id: &'a str, group: bool) -> &'a str {
        if group { self.group(id) } else { id }
    }
    fn held_out(&self) -> String {
        // Sentence case for ordinary nouns, preserving initialisms and proper labels.
        let name = &self.group_display_name;
        let mut chars = name.chars();
        if let Some(first) = chars.next()
            && first.is_uppercase()
            && chars.clone().next().is_some_and(char::is_lowercase)
            && !chars.clone().any(char::is_uppercase)
        {
            return format!("Held-out {}{}", first.to_lowercase(), chars.as_str());
        }
        format!("Held-out {name}")
    }

    pub(super) fn validate(&self) -> Result<()> {
        let valid = |s: &str| !s.trim().is_empty() && !s.chars().any(char::is_control);
        ensure!(
            self.trait_state_labels.iter().all(|s| valid(s))
                && self.state(0).trim() != self.state(1).trim(),
            "figures.trait_state_labels requires two distinct nonempty labels"
        );
        ensure!(
            valid(&self.group_display_name)
                && self
                    .group_labels
                    .iter()
                    .all(|(id, s)| valid(id) && valid(s)),
            "empty or invalid figures.group_display_name or group_labels"
        );
        let mut names = std::collections::HashSet::new();
        for clade in &self.tree.clades {
            ensure!(
                !clade.name.trim().is_empty() && names.insert(&clade.name),
                "empty or duplicate clade name"
            );
            let unique = clade.tips.iter().collect::<std::collections::HashSet<_>>();
            ensure!(
                matches!((clade.branch_id, unique.len()), (Some(_), 0) | (None, 2..))
                    && unique.len() == clade.tips.len(),
                "clade {} needs one branch_id or at least two distinct tips",
                clade.name
            );
        }
        let c = &self.colors;
        for (key, value) in [
            ("trait_0", &c.trait_0),
            ("trait_1", &c.trait_1),
            ("accent", &c.accent),
        ] {
            ensure!(
                value.len() == 7
                    && value.starts_with('#')
                    && value[1..].bytes().all(|b| b.is_ascii_hexdigit()),
                "figures.colors.{key} must be a quoted #RRGGBB color"
            );
        }
        Ok(())
    }
}

#[derive(Deserialize, Default)]
#[serde(default, deny_unknown_fields)]
pub(crate) struct Presentation {
    pub(super) figures: Settings,
    pub(super) orthogroup_names: Option<PathBuf>,
}

#[derive(Default, Deserialize)]
struct Entry {
    orthogroup: String,
    #[serde(default)]
    taxid: String,
    #[serde(default)]
    orthodb_release: String,
    orthodb_name: String,
}
#[derive(Default)]
pub(super) struct Names(BTreeMap<String, Entry>);

fn label(id: &str, name: &str) -> String {
    if matches!(name.trim(), "" | "-" | "\\N") {
        id.to_owned()
    } else {
        format!("{name} ({id})")
    }
}
impl Names {
    pub(super) fn load(path: Option<&Path>) -> Result<Self> {
        let mut m = BTreeMap::new();
        if let Some(path) = path {
            let mut reader = crate::data::metadata_reader(path)?;
            for key in ["orthogroup", "orthodb_name"] {
                crate::data::col(reader.headers()?, key)?;
            }
            for row in reader.deserialize::<Entry>() {
                let e = row?;
                let id = e.orthogroup.clone();
                ensure!(
                    !id.trim().is_empty() && m.insert(id.clone(), e).is_none(),
                    "empty or duplicate orthogroup {id} in {}",
                    path.display()
                );
            }
        }
        Ok(Self(m))
    }
    fn label(&self, id: &str) -> String {
        self.0
            .get(id)
            .map_or_else(|| id.to_owned(), |v| label(id, &v.orthodb_name))
    }
    fn save(&self, dir: &Path, ids: &std::collections::BTreeSet<String>) -> Result<()> {
        let mut w = csv::WriterBuilder::new()
            .delimiter(b'\t')
            .from_path(dir.join("orthogroup_names.tsv"))?;
        w.write_record([
            "orthogroup",
            "taxid",
            "orthodb_release",
            "orthodb_name",
            "label",
        ])?;
        let blank = Entry::default();
        for id in ids {
            let entry = self.0.get(id).unwrap_or(&blank);
            w.serialize((
                id,
                &entry.taxid,
                &entry.orthodb_release,
                &entry.orthodb_name,
                self.label(id),
            ))?;
        }
        w.flush()?;
        Ok(())
    }
}

impl Presentation {
    pub(super) fn source(&self, model: Option<&Path>) -> Result<Option<PathBuf>> {
        if let Some(p) = &self.orthogroup_names {
            return Ok(Some(p.clone()));
        }
        if let Some(m) = model
            && m.file_name().is_some_and(|f| f == "model.prm")
        {
            let p = std::path::absolute(m.with_file_name("orthogroup_names.tsv"))?;
            if p.try_exists()? {
                return Ok(Some(p));
            }
        }
        Ok(None)
    }
    pub(super) fn finish(&self, run: &Path, names: Names, stage: Stage) -> Result<()> {
        let reports = Reports::current(run);
        let mut data = Data::load(&reports, &names, None, &self.figures)?;
        if self.figures.enabled {
            tables::profiles::add(
                &mut data,
                &reports,
                &names,
                self.figures.profile_top_features,
            )?;
        }
        if self.figures.enabled && stage != Stage::CvOnly {
            tables::tree::add(&mut data, &reports, &names, &self.figures.tree)?;
        }
        let dir = if stage.refit() {
            "model"
        } else {
            stage.directory()
        };
        if !data.ogs.is_empty() {
            names.save(&run.join(dir), &data.ogs)?;
        }
        if self.figures.enabled && !data.panels.is_empty() {
            render(&run.join("figures"), data, &self.figures)?;
        }
        Ok(())
    }
}

fn render(out: &Path, data: Data, style: &Settings) -> Result<()> {
    let parent = out
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(parent)?;
    ensure!(!out.try_exists()?, "choose a new figure directory");
    let work = tempfile::tempdir_in(parent)?;
    let mut index = csv::WriterBuilder::new()
        .delimiter(b'\t')
        .from_path(work.path().join("index.tsv"))?;
    let grouped = data.panels.keys().any(|k| k.coefficient_group.is_some());
    index.write_record(
        ["path", "stage", "condition", "collection"]
            .into_iter()
            .chain(grouped.then_some("coefficient_group")),
    )?;
    // Never treat user-supplied conditions or collection names as paths.
    let mut manifest = if data.samples.is_empty() {
        None
    } else {
        let mut w = csv::WriterBuilder::new()
            .delimiter(b'\t')
            .from_path(work.path().join("evidence.tsv"))?;
        w.write_record([
            "path",
            "stage",
            "condition",
            "pool",
            "fold_id",
            "sample_id",
            "true_label",
            "prob",
            "probability_if_unsupported_terms_at_reference",
            "refit_prob_min",
            "refit_prob_max",
            "robust",
        ])?;
        Some(w)
    };
    let mut gallery = String::new();
    let mut number = 0;
    let mut card = |path: &Path, key: &tables::Key, label: &str| {
        number += 1;
        let src = svg::xml(&path.to_string_lossy().replace('\\', "/"));
        let stage = key.stage;
        let context = [
            stage,
            key.condition.as_str(),
            key.collection.as_str(),
            key.coefficient_group.map_or("", |g| g.name()),
        ]
        .into_iter()
        .filter(|s| !s.is_empty())
        .map(svg::xml)
        .collect::<Vec<_>>()
        .join(" · ");
        let label = svg::xml(label);
        writeln!(gallery,r#"<a data-stage="{stage}" href="{src}" target="_blank" rel="noopener"><small>{number:03} · {context}</small> <strong>{label}</strong><img loading="lazy" src="{src}" alt="{label}"></a>"#).unwrap();
    };
    let mut conditions = BTreeMap::new();
    let mut collections = BTreeMap::new();
    for (key, panel) in &data.panels {
        let next = conditions.len() + 1;
        let id = conditions.entry(&key.condition).or_insert(next);
        let mut dir = PathBuf::from(format!("condition_{id:02}")).join(key.stage);
        if !key.collection.is_empty() {
            let next = collections.len() + 1;
            let group = collections.entry(&key.collection).or_insert(next);
            let slug: String = key
                .collection
                .chars()
                .take(48)
                .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
                .collect();
            dir.push(format!("{group:02}_{slug}"));
        }
        let sign = key.coefficient_group.map(|g| g.name());
        if let Some(s) = sign {
            dir.push(s);
        }
        let field = grouped.then_some(sign.unwrap_or_default());
        fs::create_dir_all(work.path().join(&dir))?;
        let mut title = format!(
            "{} · {} · {} {}",
            key.condition, key.stage, key.kind, key.collection
        );
        if let Some(s) = sign {
            title.push_str(&format!(" · {s}"));
        }
        let pages = svg::pages(&title, panel, style);
        for (i, svg) in pages.iter().enumerate() {
            let suffix = if pages.len() > 1 {
                format!("_{:03}", i + 1)
            } else {
                String::new()
            };
            let path = dir.join(format!("{}{suffix}.svg", key.kind));
            fs::write(work.path().join(&path), svg)?;
            card(
                &path,
                key,
                &format!("{}{suffix}", key.kind).replace('_', " "),
            );
            index.serialize((
                &path,
                key.stage,
                &key.condition,
                &key.collection,
                field.as_slice(),
            ))?;
        }
        if let Some(samples) = data.samples.get(key) {
            let sub = dir.join("evidence");
            fs::create_dir_all(work.path().join(&sub))?;
            for (i, s) in samples.iter().enumerate() {
                let path = sub.join(format!("sample_{:04}.svg", i + 1));
                fs::write(work.path().join(&path), svg::individual(s, style))?;
                card(&path, key, &s.sample);
                index.serialize((
                    &path,
                    key.stage,
                    &key.condition,
                    &key.collection,
                    field.as_slice(),
                ))?;
                let audit = s.stability;
                manifest.as_mut().unwrap().serialize((
                    &path,
                    key.stage,
                    &key.condition,
                    &key.collection,
                    &s.fold,
                    &s.sample,
                    s.state,
                    s.probability,
                    s.reference,
                    audit.map(|x| x.0),
                    audit.map(|x| x.1),
                    audit.map(|x| x.2),
                ))?;
            }
        }
    }
    if let Some(mut w) = manifest {
        w.flush()?;
    }
    index.flush()?;
    drop(index);
    fs::write(
        work.path().join("index.html"),
        include_str!("figures/index.html").replace("<!-- figures -->", &gallery),
    )?;
    fs::rename(work.path(), out)?;
    Ok(())
}

/// Replot from stored reports. Never write into the original analysis.
pub fn plot(run: &Path, out: &Path, config: Option<&Path>, kegg: Option<&Path>) -> Result<()> {
    ensure!(!out.try_exists()?, "choose a new figure directory");
    let reports = if !run.join("run_metadata.json").try_exists()?
        && run.join("asr_metadata.json").try_exists()?
    {
        let record: serde_json::Value =
            serde_json::from_reader(fs::File::open(run.join("asr_metadata.json"))?)?;
        ensure!(record["status"] == "complete", "plot needs a completed ASR");
        Reports::current(run)
    } else {
        Reports::saved(run)?
    };
    #[derive(Deserialize, Default)]
    #[serde(default)]
    struct Saved {
        figures: Settings,
    }
    let mut settings = Presentation::default();
    if let Some(path) = reports.path("resolved_config.yml")? {
        settings.figures = serde_saphyr::from_str::<Saved>(&fs::read_to_string(path)?)?.figures;
    }
    if let Some(p) = config {
        // Merge color and tree keys independently. Lists and the user-defined
        // group name map are replaced as units so they can also be cleared.
        #[derive(Deserialize, Default)]
        #[serde(default, deny_unknown_fields)]
        struct Overrides {
            figures: BTreeMap<String, serde_json::Value>,
            orthogroup_names: Option<PathBuf>,
        }
        let changes: Overrides = serde_saphyr::from_str(&fs::read_to_string(p)?)?;
        let mut saved = serde_json::to_value(&settings.figures)?;
        for (k, v) in changes.figures {
            if matches!(k.as_str(), "tree" | "colors")
                && let Some(fields) = v.as_object()
            {
                for (sub, x) in fields {
                    saved[&k][sub] = x.clone();
                }
            } else {
                saved[k] = v;
            }
        }
        settings.figures = serde_json::from_value(saved)?;
        if let Some(src) = changes.orthogroup_names {
            settings.orthogroup_names =
                Some(p.parent().context("missing config directory")?.join(src));
        }
    }
    settings.figures.validate()?;
    let mut path = settings.orthogroup_names;
    for stage in ["model", "cv", "prediction", "phylogeny"] {
        if path.is_some() {
            break;
        }
        path = reports.path(&format!("{stage}/orthogroup_names"))?;
    }
    let names = Names::load(path.as_deref())?;
    settings.figures.enabled = true;
    let mut data = Data::load(&reports, &names, kegg, &settings.figures)?;
    tables::tree::add(&mut data, &reports, &names, &settings.figures.tree)?;
    tables::profiles::add(
        &mut data,
        &reports,
        &names,
        settings.figures.profile_top_features,
    )?;
    ensure!(!data.panels.is_empty(), "no plottable reports in this run");
    render(out, data, &settings.figures)
}
