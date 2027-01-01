//! Versioned GO annotations from OrthoDB OG_xrefs and go-basic.obo.
//! Resolve the whole DAG before filtering the requested aspects, so changing
//! an aspect does not silently change the competition background.
use super::Collection;
use crate::{output::Reports, workflow::Input};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    fs::{self, File},
    io::{self, BufRead, BufReader},
    path::{Path, PathBuf},
    time::Duration,
};

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq, Hash)]
enum Aspect {
    BP,
    MF,
    CC,
}
fn all() -> Vec<Aspect> {
    vec![Aspect::BP, Aspect::MF, Aspect::CC]
}
fn cache() -> PathBuf {
    PathBuf::from(".phenoradar-cache/annotations")
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Source {
    orthodb_release: String,
    ontology_release: String,
    #[serde(default = "all")]
    aspects: Vec<Aspect>,
    #[serde(default = "cache")]
    cache_dir: PathBuf,
    xrefs: Option<PathBuf>,
    ontology: Option<PathBuf>,
}

struct Reference {
    path: PathBuf,
    url: String,
    local: bool,
}
impl Reference {
    fn obtain(&self, validate: impl FnOnce(&Path) -> Result<()>) -> Result<()> {
        let path = &self.path;
        if self.local || path.try_exists()? {
            ensure!(
                path.is_file() && path.metadata()?.len() > 0,
                "missing or empty GO input {}",
                path.display()
            );
            return Ok(());
        }
        let dir = path.parent().context("invalid cache path")?;
        fs::create_dir_all(dir)?;
        let lock = File::options()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(path.with_added_extension("lock"))?;
        lock.lock()?;
        if path.is_file() {
            return Ok(());
        }
        let mut tmp = tempfile::Builder::new()
            .suffix(path.file_name().context("missing reference name")?)
            .tempfile_in(dir)?;
        eprintln!("Downloading {} to {}", self.url, path.display());
        let config = ureq::Agent::config_builder()
            .https_only(true)
            .timeout_connect(Some(Duration::from_secs(30)))
            .timeout_per_read(Some(Duration::from_secs(120)))
            .build();
        let agent: ureq::Agent = config.into();
        let mut response = agent
            .get(&self.url)
            .header("Accept-Encoding", "identity")
            .call()?;
        let size = response
            .headers()
            .get("content-length")
            .and_then(|n| n.to_str().ok()?.parse::<u64>().ok());
        let bytes = io::copy(&mut response.body_mut().as_reader(), &mut tmp)?;
        ensure!(
            bytes > 0 && size.is_none_or(|n| n == bytes),
            "incomplete reference download"
        );
        validate(tmp.path())?;
        tmp.persist(path)?;
        Ok(())
    }
}

fn version(release: &str) -> Result<(u32, u32)> {
    let (a, b) = release
        .strip_prefix('v')
        .and_then(|s| s.split_once('.'))
        .context("use an exact orthodb_release such as v12.2")?;
    let (a, b) = (a.parse::<u32>()?, b.parse::<u32>()?);
    ensure!(
        a > 0 && format!("v{a}.{b}") == release,
        "invalid orthodb_release"
    );
    Ok((a, b))
}
impl Source {
    pub(super) fn resolve(&mut self, base: &Path) -> Result<()> {
        version(&self.orthodb_release)?;
        let date = &self.ontology_release;
        ensure!(
            date.len() == 10
                && date.bytes().enumerate().all(|(i, b)| if i == 4 || i == 7 {
                    b == b'-'
                } else {
                    b.is_ascii_digit()
                })
                && (1..=12).contains(&date[5..7].parse::<u8>()?)
                && (1..=31).contains(&date[8..].parse::<u8>()?),
            "use a dated ontology_release (YYYY-MM-DD)"
        );
        ensure!(
            !self.aspects.is_empty()
                && self.aspects.iter().collect::<HashSet<_>>().len() == self.aspects.len(),
            "GO aspects must be nonempty and unique"
        );
        for path in [
            Some(&mut self.cache_dir),
            self.xrefs.as_mut(),
            self.ontology.as_mut(),
        ]
        .into_iter()
        .flatten()
        {
            ensure!(!path.as_os_str().is_empty(), "empty GO path");
            *path = base.join(&*path);
        }
        Ok(())
    }

    fn files(&self) -> Result<(Reference, Reference)> {
        let release = &self.orthodb_release;
        let (major, minor) = version(release)?;
        let archive = release.replace('.', "-");
        let directory = if release == "v12.1" {
            "download"
        } else {
            "download/odb_data_dump"
        };
        let name = format!("odb{major}v{minor}_OG_xrefs.tab.gz");
        let xrefs = Reference {
            url: format!("https://data.orthodb.org/{archive}/{directory}/{name}"),
            path: self
                .xrefs
                .clone()
                .unwrap_or_else(|| self.cache_dir.join("orthodb").join(name)),
            local: self.xrefs.is_some(),
        };
        let date = &self.ontology_release;
        let ontology = Reference {
            url: format!(
                "https://github.com/geneontology/go-ontology/releases/download/v{date}/go-basic.obo"
            ),
            path: self.ontology.clone().unwrap_or_else(|| {
                self.cache_dir
                    .join("go")
                    .join(format!("go-basic.{date}.obo"))
            }),
            local: self.ontology.is_some(),
        };
        ontology
            .obtain(|p| Ontology::parse(p, date).map(drop))
            .with_context(|| {
                format!(
                    "GO {} ({}), or set go.ontology to a local OBO file",
                    date, ontology.url
                )
            })?;
        xrefs
            .obtain(|p| {
                let mut r = xref_reader(p)?;
                let mut line = Vec::new();
                r.read_until(b'\n', &mut line)?;
                ensure!(
                    line.split(|&b| b == b'\t').count() == 4
                        && line
                            .split(|&b| b == b'\t')
                            .next()
                            .is_some_and(|id| id.windows(2).any(|x| x == b"at")),
                    "invalid OrthoDB OG_xrefs archive"
                );
                io::copy(&mut r, &mut io::sink())?;
                Ok(())
            })
            .with_context(|| {
                format!(
                    "OrthoDB {release} ({}), or set go.xrefs to a local OG_xrefs.tab.gz",
                    xrefs.url
                )
            })?;
        Ok((xrefs, ontology))
    }

    pub(super) fn inputs(&self, inputs: &mut Vec<Input>) -> Result<()> {
        let (x, o) = self.files()?;
        inputs.push(Input::new("orthodb_xrefs", &x.path));
        inputs.push(Input::new("go_ontology", &o.path));
        Ok(())
    }
    pub(super) fn load<'a>(
        &self,
        out: Reports<'_>,
        ogs: impl Iterator<Item = &'a str>,
        grouped: bool,
    ) -> Result<Collection> {
        let (x, o) = self.files()?;
        let ont = Ontology::parse(&o.path, &self.ontology_release)?;
        let wanted: HashSet<&[u8]> = ogs.map(str::as_bytes).collect();
        let mut collection = Collection::default();
        let mut memo = HashMap::new();
        let mut unresolved = BTreeSet::new();
        let mut input = xref_reader(&x.path)?;
        let mut line = Vec::new();
        let mut matches = 0;
        loop {
            line.clear();
            if input.read_until(b'\n', &mut line)? == 0 {
                break;
            }
            let mut fields = line.split(|&b| b == b'\t');
            let key = fields.next().unwrap();
            if !wanted.contains(key) {
                continue;
            }
            let go = fields.nth(1).context("missing OrthoDB xref")?;
            ensure!(
                fields.count() == 1,
                "expected four OrthoDB OG_xrefs columns"
            );
            if !go.starts_with(b"GO:") {
                continue;
            }
            matches += 1;
            let og = std::str::from_utf8(key)?;
            let id = std::str::from_utf8(go)?;
            let primary = ont.aliases.get(id).map_or(id, String::as_str);
            let Some((id, term)) = ont.terms.get_key_value(primary) else {
                unresolved.insert(id.to_owned());
                continue;
            };
            if ROOTS.contains(&id.as_str()) {
                continue;
            }
            collection.add(og, "");
            if !self.aspects.contains(&term.aspect) {
                continue;
            }
            ont.expand(id, &mut memo, &mut HashSet::new())?;
            for &parent in &memo[id.as_str()] {
                collection.add(og, parent);
                if !collection.names.contains_key(parent) {
                    collection
                        .names
                        .insert(parent.to_owned(), ont.terms[parent].name.clone());
                }
            }
        }
        ensure!(
            !collection.rows.is_empty(),
            "no input OG with a resolved non-root GO term ({matches} GO links), check orthodb_release and OG IDs"
        );
        let mut terms = out.writer("go_terms.tsv")?;
        terms.write_record(["term", "term_name", "aspect"])?;
        for (id, name) in &collection.names {
            terms.serialize((id, name, format!("{:?}", ont.terms[id].aspect)))?;
        }
        terms.flush()?;
        let mut obsolete = BTreeMap::new();
        let mut missing = Vec::new();
        for id in &unresolved {
            if let Some(term) = ont.obsolete.get(id) {
                obsolete.insert(id, term);
            } else {
                missing.push(id);
            }
        }
        if !unresolved.is_empty() {
            crate::workflow::warning!(
                "Warning: skipped {} obsolete GO IDs and {} IDs absent from the ontology, see go_metadata.json",
                obsolete.len(),
                missing.len()
            );
        }
        let adjustment = if grouped {
            "BH across eligible GO terms across requested aspects per condition, fit and coefficient group"
        } else {
            "BH across eligible GO terms across requested aspects per condition"
        };
        let metadata = serde_json::json!({
            "orthodb_release":self.orthodb_release,"ontology_release":self.ontology_release,
            "ontology_data_version":ont.version,"aspects":self.aspects,
            "orthodb_url":(!x.local).then_some(x.url),"ontology_url":(!o.local).then_some(o.url),
            "go_parent_relations":["is_a","part_of"],"unresolved_go_ids":unresolved,
            "obsolete_go_ids":obsolete,"missing_go_ids":missing,
            "input_ogs":wanted.len(),"annotated_input_ogs":collection.rows.len(),
            "background":"retained features in OGs with a resolved non-root term in any aspect",
            "adjustment":adjustment
        });
        serde_json::to_writer_pretty(File::create(out.path.join("go_metadata.json"))?, &metadata)?;
        Ok(collection)
    }
}

fn xref_reader(p: &Path) -> Result<impl BufRead> {
    Ok(BufReader::with_capacity(
        256 * 1024,
        crate::data::stream::open(p)?,
    ))
}

const ROOTS: [&str; 3] = ["GO:0008150", "GO:0003674", "GO:0005575"];
struct Term {
    name: String,
    aspect: Aspect,
    parents: Vec<String>,
}
#[derive(Default)]
struct Ontology {
    terms: HashMap<String, Term>,
    aliases: HashMap<String, String>,
    obsolete: HashMap<String, Obsolete>,
    version: String,
}
// Keep the ontology's suggestions for auditing. They do not confer membership.
#[derive(Default, Clone, Serialize)]
struct Obsolete {
    replaced_by: Vec<String>,
    consider: Vec<String>,
}
#[derive(Default)]
struct Stanza {
    id: String,
    name: String,
    namespace: String,
    parents: Vec<String>,
    aliases: Vec<String>,
    obsolete: bool,
    suggestions: Obsolete,
}
impl Ontology {
    fn insert(&mut self, s: Stanza) -> Result<()> {
        if s.obsolete {
            for alias in s.aliases {
                self.obsolete.insert(alias, s.suggestions.clone());
            }
            self.obsolete.insert(s.id, s.suggestions);
            return Ok(());
        }
        let aspect = match s.namespace.as_str() {
            "biological_process" => Aspect::BP,
            "molecular_function" => Aspect::MF,
            "cellular_component" => Aspect::CC,
            _ => anyhow::bail!("invalid GO namespace for {}", s.id),
        };
        ensure!(
            s.id.starts_with("GO:") && !s.name.is_empty(),
            "incomplete GO term"
        );
        for alias in s.aliases {
            ensure!(
                self.aliases.insert(alias, s.id.clone()).is_none(),
                "duplicate GO alias"
            );
        }
        ensure!(
            self.terms
                .insert(
                    s.id,
                    Term {
                        name: s.name,
                        aspect,
                        parents: s.parents
                    }
                )
                .is_none(),
            "duplicate GO ID"
        );
        Ok(())
    }
    fn parse(path: &Path, release: &str) -> Result<Self> {
        let mut ont = Self::default();
        let mut stanza = None;
        for line in BufReader::new(crate::data::stream::open(path)?).lines() {
            let line = line?;
            if line.starts_with('[') {
                if let Some(s) = stanza.take() {
                    ont.insert(s)?
                }
                if line.trim() == "[Term]" {
                    stanza = Some(Stanza::default())
                }
                continue;
            }
            let Some((key, value)) = line.split_once(": ") else {
                continue;
            };
            let value = value.trim();
            let Some(s) = stanza.as_mut() else {
                if key == "data-version" {
                    ont.version = value.to_owned()
                }
                continue;
            };
            let id = |v: &str| -> Result<String> {
                Ok(v.split_whitespace().next().context("empty GO ID")?.into())
            };
            match key {
                "id" => s.id = id(value)?,
                "namespace" => s.namespace = value.into(),
                "name" => s.name = value.into(),
                "alt_id" => s.aliases.push(id(value)?),
                "is_obsolete" => s.obsolete = value == "true",
                "replaced_by" => s.suggestions.replaced_by.push(id(value)?),
                "consider" => s.suggestions.consider.push(id(value)?),
                "is_a" => s.parents.push(id(value)?),
                "relationship" => {
                    if let Some(parent) = value.strip_prefix("part_of ") {
                        s.parents.push(id(parent)?)
                    }
                }
                _ => (),
            }
        }
        if let Some(s) = stanza {
            ont.insert(s)?
        }
        ensure!(
            ont.version.rsplit('/').next() == Some(release),
            "GO data-version '{}' does not match {release}",
            ont.version
        );
        ensure!(
            ROOTS.iter().all(|r| ont.terms.contains_key(*r)),
            "missing GO root"
        );
        Ok(ont)
    }

    fn expand<'a>(
        &'a self,
        id: &'a str,
        memo: &mut HashMap<&'a str, BTreeSet<&'a str>>,
        visiting: &mut HashSet<&'a str>,
    ) -> Result<()> {
        if memo.contains_key(id) {
            return Ok(());
        }
        ensure!(visiting.insert(id), "cycle in GO at {id}");
        let mut result = BTreeSet::new();
        if !ROOTS.contains(&id) {
            result.insert(id);
            let term = &self.terms[id];
            for parent in &term.parents {
                if self
                    .terms
                    .get(parent)
                    .is_some_and(|p| p.aspect == term.aspect)
                {
                    self.expand(parent, memo, visiting)?;
                    result.extend(&memo[parent.as_str()]);
                }
            }
        }
        visiting.remove(id);
        memo.insert(id, result);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        config::OutputCompression,
        enrichment::{Options, Report},
    };
    use std::io::Write;
    const DATA: &str = "data-version: releases/2026-12-14
[Term]
id: GO:0008150
name: process
namespace: biological_process
[Term]
id: GO:0003674
name: function
namespace: molecular_function
[Term]
id: GO:0005575
name: component
namespace: cellular_component
[Term]
id: GO:1
name: child
namespace: biological_process
alt_id: GO:11
is_a: GO:2
relationship: part_of GO:3 ! same aspect
relationship: part_of GO:4 ! different aspect
relationship: regulates GO:5
[Term]
id: GO:2
name: first
namespace: biological_process
is_a: GO:6
[Term]
id: GO:3
name: second
namespace: biological_process
is_a: GO:6
[Term]
id: GO:4
name: activity
namespace: molecular_function
[Term]
id: GO:5
name: other
namespace: biological_process
[Term]
id: GO:6
name: shared ancestor
namespace: biological_process
is_a: GO:0008150
[Term]
id: GO:7
alt_id: GO:17
replaced_by: GO:1 ! child
is_obsolete: true
[Term]
id: GO:8
is_obsolete: true
consider: GO:2
consider: GO:3
[Term]
id: GO:9
is_obsolete: true
";
    #[test]
    fn propagation_keeps_the_full_background_and_limits_the_bh_family() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path();
        fs::write(path.join("go.obo"), DATA)?;
        let mut gz = flate2::write::GzEncoder::new(
            File::create(path.join("x.tsv.gz"))?,
            flate2::Compression::fast(),
        );
        gz.write_all(b"a\tBP\tGO:11\t8\na\tBP\tGO:1\t9\nb\tMF\tGO:4\t2\nc\tBP\tGO:7\t9\nc\tBP\tGO:17\t9\nc\tBP\tGO:8\t9\nc\tBP\tGO:9\t9\nc\tBP\tGO:99\t9\nc\tBP\tGO:99\t9\nc\tBP\tGO:0008150\t3\nx\tBP\tGO:5\t3\n")?;
        gz.finish()?;
        let mut opts: Options = serde_saphyr::from_str(
            "go: {orthodb_release: v12.2, ontology_release: '2026-12-14', aspects: [BP], xrefs: x.tsv.gz, ontology: go.obo}\nmethod: hypergeometric",
        )?;
        opts.resolve(path)?;
        let out = Reports {
            path,
            compression: OutputCompression::None,
        };
        let mut report =
            Report::open(out, Some(&opts), true, ["a", "b", "c"].into_iter())?.unwrap();
        report.add(
            "one",
            [("a", &[1., 2.][..]), ("b", &[0.][..]), ("c", &[7.][..])].into_iter(),
        )?;
        report.add("universal", [("a", &[1.][..])].into_iter())?;
        let links = fs::read_to_string(path.join("feature_annotation.tsv"))?;
        assert_eq!(
            links.lines().filter(|l| l.starts_with("one\ta\t")).count(),
            4
        );
        assert!(links.contains("one\tb\t1\t0") && !links.contains("one\tc\t"));
        let rows = fs::read_to_string(path.join("enrichment.tsv"))?;
        assert_eq!(rows.lines().count(), 5);
        for line in rows.lines().skip(1) {
            let r: Vec<_> = line.split('\t').collect();
            assert!(matches!(r[4], "GO:1" | "GO:2" | "GO:3" | "GO:6"));
            assert_eq!(r[0], "one");
            assert!((r[14].parse::<f64>()? - 1. / 3.).abs() < 1e-12);
        }
        let meta: serde_json::Value =
            serde_json::from_reader(File::open(path.join("go_metadata.json"))?)?;
        let old = &meta["obsolete_go_ids"];
        assert_eq!(old.as_object().unwrap().len(), 4);
        assert_eq!(old["GO:7"]["replaced_by"], serde_json::json!(["GO:1"]));
        assert_eq!(old["GO:17"], old["GO:7"]);
        assert_eq!(old["GO:8"]["consider"], serde_json::json!(["GO:2", "GO:3"]));
        assert_eq!(
            old["GO:9"],
            serde_json::json!({"replaced_by":[],"consider":[]})
        );
        assert_eq!(meta["missing_go_ids"], serde_json::json!(["GO:99"]));
        assert_eq!(meta["unresolved_go_ids"].as_array().unwrap().len(), 5);
        assert!(fs::read_to_string(path.join("enrichment_background.tsv"))?.contains("no_terms"));
        Ok(())
    }

    #[test]
    fn pinned_release_cycle_and_aspect_checks() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let p = dir.path().join("cycle.obo");
        fs::write(&p, DATA.replace("is_a: GO:0008150", "is_a: GO:1"))?;
        assert!(Ontology::parse(&p, "2025-01-01").is_err());
        let ont = Ontology::parse(&p, "2026-12-14")?;
        assert!(
            ont.expand("GO:1", &mut HashMap::new(), &mut HashSet::new())
                .is_err()
        );
        for bad in [
            "orthodb_release: latest, ontology_release: '2026-12-14'",
            "orthodb_release: v12.2, ontology_release: latest",
            "orthodb_release: v12.2, ontology_release: '2026-12-14', aspects: [CC,CC]",
        ] {
            let mut source: Source = serde_saphyr::from_str(&format!("{{{bad}}}"))?;
            assert!(source.resolve(dir.path()).is_err());
        }
        Ok(())
    }
}
