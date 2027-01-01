//! Pinned OrthoDB membership, UniProt sequences and independent structure sources.
//! An explicit catalog may freeze both coordinates and membership for offline use.
use super::{
    Settings, Source,
    membership::{Member, Members},
    record, table, valid_id,
};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, File},
    io::{self, BufRead, BufReader},
    path::{Path, PathBuf},
    time::Duration,
};

#[derive(Deserialize)]
struct Catalog {
    orthodb_release: String,
    references: Vec<Reference>,
}

#[derive(Deserialize, Clone)]
pub(super) struct Reference {
    pub orthogroup: String,
    pub orthodb_gene_ids: Vec<String>,
    pub membership_verified: bool,
    pub accession: String,
    pub sequence: String,
    pub fragment: bool,
    pub uniprot_json: Option<PathBuf>,
    pub structures: Option<Vec<Structure>>,
}

#[derive(Serialize, Deserialize, Clone)]
#[serde(deny_unknown_fields)]
pub(super) struct Structure {
    pub source: Source,
    pub structure_id: String,
    pub chain: String,
    pub path: PathBuf,
    pub method: Option<String>,
    pub resolution: Option<f64>,
    pub sifts: Option<PathBuf>,
    pub sequence_start: Option<usize>,
    pub sequence_end: Option<usize>,
}

pub(super) struct Resources<'a> {
    settings: &'a Settings,
    catalog: Option<Catalog>,
    local: Option<BTreeMap<String, Members>>,
    discovery: csv::Writer<File>,
    agent: ureq::Agent,
    downloads: csv::Writer<File>,
    release: Option<Result<(), String>>,
}
impl<'a> Resources<'a> {
    pub fn new(
        settings: &'a Settings,
        out: &Path,
        ogs: impl Iterator<Item = String>,
    ) -> Result<Self> {
        let local = settings
            .orthodb_tables
            .as_ref()
            .map(|tables| tables.read(ogs))
            .transpose()?;
        let mut discovery = table(&out.join("reference_discovery.tsv"))?;
        discovery.write_record([
            "orthogroup",
            "source",
            "gene_id",
            "protein_id",
            "sequence_id",
            "uniprot_id",
            "primary_accession",
            "status",
        ])?;
        let catalog = if let Some(path) = &settings.catalog {
            let mut c: Catalog = serde_json::from_reader(File::open(path)?)?;
            ensure!(
                c.orthodb_release == settings.orthodb_release,
                "structure catalog release mismatch"
            );
            let base = path.parent().context("missing catalog directory")?;
            for r in &mut c.references {
                if let Some(path) = &mut r.uniprot_json {
                    *path = base.join(&*path);
                }
                if let Some(list) = &mut r.structures {
                    for s in list {
                        s.path = base.join(&s.path);
                        if let Some(p) = &mut s.sifts {
                            *p = base.join(&*p);
                        }
                    }
                }
            }
            Some(c)
        } else {
            None
        };
        let agent = ureq::Agent::config_builder()
            .https_only(true)
            .timeout_connect(Some(Duration::from_secs(15)))
            .timeout_per_read(Some(Duration::from_secs(60)))
            .http_status_as_error(false)
            .build()
            .into();
        let mut downloads = table(&out.join("resources.tsv"))?;
        downloads.write_record(["url", "sha256", "status"])?;
        Ok(Self {
            settings,
            catalog,
            local,
            discovery,
            agent,
            downloads,
            release: None,
        })
    }
    pub fn finish(&mut self) -> Result<()> {
        self.discovery.flush()?;
        Ok(self.downloads.flush()?)
    }

    fn fetch(&mut self, url: &str, ext: &str, optional: bool) -> Result<Option<PathBuf>> {
        let dir = self.settings.cache_dir.join(&self.settings.orthodb_release);
        let key = format!("{:x}", Sha256::digest(url.as_bytes()));
        let path = dir.join(format!("{key}.{ext}"));
        let absent = dir.join(format!("{key}.absent"));
        if !path.is_file() && !absent.is_file() {
            ensure!(!self.settings.offline, "not cached: {url}");
            fs::create_dir_all(&dir)?;
            let mut response = self
                .agent
                .get(url)
                .header("Accept-Encoding", "identity")
                .call()
                .with_context(|| format!("GET {url}"))?;
            if optional && response.status().as_u16() == 404 {
                fs::write(&absent, [])?;
            } else {
                ensure!(
                    response.status().is_success(),
                    "HTTP {} for {url}",
                    response.status()
                );
                let size = response
                    .headers()
                    .get("content-length")
                    .and_then(|s| s.to_str().ok()?.parse::<u64>().ok());
                let mut tmp = tempfile::NamedTempFile::new_in(&dir)?;
                let n = io::copy(&mut response.body_mut().as_reader(), &mut tmp)?;
                ensure!(
                    n > 0 && size.is_none_or(|m| m == n),
                    "incomplete download: {url}"
                );
                if ext == "json" {
                    serde_json::from_reader::<_, Value>(File::open(tmp.path())?)
                        .with_context(|| format!("invalid JSON from {url}"))?;
                }
                tmp.persist(&path)?;
            }
        }
        if absent.is_file() && !path.is_file() {
            self.downloads.write_record([url, "", "not_found"])?;
            ensure!(optional, "missing {url}");
            return Ok(None);
        }
        // Some AlphaFold .cif URLs return gzip bytes even for identity encoding.
        // Handle cached copies too, and leave SIFTS .xml.gz files compressed.
        if ext == "cif" {
            unpack_cif(&path)?;
        }
        self.downloads
            .write_record([url, &record::digest(&path)?, "ok"])?;
        Ok(Some(path))
    }
    fn json(&mut self, url: &str, optional: bool) -> Result<Value> {
        let Some(file) = self.fetch(url, "json", optional)? else {
            return Ok(Value::Null);
        };
        Ok(serde_json::from_reader(File::open(file)?)?)
    }

    fn uniprot(&mut self, accession: &str) -> Result<Option<PathBuf>> {
        let url = format!("https://rest.uniprot.org/uniprotkb/{accession}.json");
        self.fetch(&url, "json", true)
    }

    // Keep the file from the original lookup even if a secondary accession
    // resolves to a different primary ID.
    fn discovered_entry(&mut self, accession: &str) -> Result<Option<(PathBuf, Value)>> {
        let Some(path) = self.uniprot(accession)? else {
            return Ok(None);
        };
        let doc = serde_json::from_reader(File::open(&path)?)?;
        Ok(Some((path, doc)))
    }

    pub fn entry(&mut self, r: &Reference) -> Result<PathBuf> {
        match &r.uniprot_json {
            Some(path) => Ok(path.clone()),
            None => self
                .uniprot(&r.accession)?
                .context("UniProt entry not found"),
        }
    }

    pub fn references(&mut self, og: &str, issues: &mut Vec<String>) -> Result<Vec<Reference>> {
        let mut refs = if let Some(c) = &self.catalog {
            c.references
                .iter()
                .filter(|r| r.orthogroup == og)
                .cloned()
                .collect()
        } else {
            self.discover(og, issues)?
        };
        refs.retain(|r| {
            let ok = r.membership_verified
                && !r.fragment
                && !r.orthodb_gene_ids.is_empty()
                && r.orthodb_gene_ids.iter().all(|g| !g.trim().is_empty())
                && valid_id(&r.accession)
                && !r.sequence.is_empty()
                && r.sequence.bytes().all(|b| b.is_ascii_uppercase());
            if !ok {
                issues.push(format!(
                    "{}: invalid, unverified or fragment reference",
                    r.accession
                ));
            }
            ok
        });
        refs.sort_by(|a, b| a.accession.cmp(&b.accession));
        ensure!(
            refs.windows(2).all(|r| r[0].accession != r[1].accession),
            "duplicate catalog accession in {og}"
        );
        if self.catalog.is_some() {
            for r in &refs {
                for gene in &r.orthodb_gene_ids {
                    self.discovery.write_record([
                        og,
                        "catalog",
                        gene,
                        "",
                        "",
                        "",
                        &r.accession,
                        "supplied",
                    ])?;
                }
            }
        }
        Ok(refs)
    }

    fn remote_members(&mut self, og: &str) -> Result<Members> {
        let release = &self.settings.orthodb_release;
        let base = format!(
            "https://data.orthodb.org/{}",
            release.split_once('.').unwrap().0
        );
        if self.release.is_none() {
            self.release = Some(
                self.json(&format!("{base}/orthodb_release_id"), false)
                    .and_then(|v| {
                        ensure!(v == *release, "OrthoDB returned {v}, expected {release}");
                        Ok(())
                    })
                    .map_err(|e| format!("{e:#}")),
            );
        }
        if let Some(Err(msg)) = &self.release {
            anyhow::bail!("{msg}");
        }
        let group = odb(self.json(&format!("{base}/group?id={og}"), false)?)?;
        let count = group["phyletic_profile"]["gene_count"]
            .to_string()
            .trim_matches('"')
            .parse::<usize>()?;
        let file = self
            .fetch(&format!("{base}/fasta?id={og}"), "fa", false)?
            .unwrap();
        let sequences = fasta(&fs::read_to_string(file)?)?;
        ensure!(
            sequences.len() == count,
            "incomplete OrthoDB FASTA for {og}"
        );
        let mut members = Members::new();
        for (gene, sequence) in sequences {
            let id = gene.replace(':', "%3A");
            ensure!(valid_id(&gene.replace(':', "_")), "invalid OrthoDB gene ID");
            let info = odb(self.json(&format!("{base}/ogdetails?id={id}"), false)?)?;
            ensure!(info["gene_id"]["id"] == gene, "OrthoDB gene ID mismatch");
            let mut member = Member {
                sequence_id: gene.clone(),
                sequence,
                ..Default::default()
            };
            for x in info["uniprot"].as_array().into_iter().flatten() {
                if let Some(a) = x["id"].as_str().filter(|s| valid_id(s)) {
                    member.accessions.insert(a.into());
                }
            }
            members.insert(gene, member);
        }
        Ok(members)
    }

    fn discover(&mut self, og: &str, issues: &mut Vec<String>) -> Result<Vec<Reference>> {
        let (source, members) = if let Some(local) = &mut self.local {
            ("tables", local.remove(og).context("missing OrthoDB group")?)
        } else {
            ("api", self.remote_members(og)?)
        };
        ensure!(!members.is_empty(), "no OrthoDB members found for {og}");
        let mut links = BTreeMap::<String, BTreeSet<String>>::new();
        let mut missing = 0;
        for (gene, m) in &members {
            let key = (og, source, gene, &m.protein, &m.sequence_id);
            if m.accessions.is_empty() {
                self.discovery.serialize((key, "", "", "no_uniprot"))?;
            } else if m.sequence.is_empty() {
                missing += 1;
                for a in &m.accessions {
                    self.discovery.serialize((key, a, "", "missing_sequence"))?;
                }
            } else {
                for a in &m.accessions {
                    links.entry(a.clone()).or_default().insert(gene.clone());
                }
            }
        }
        if missing > 0 {
            issues.push(format!(
                "missing protein sequences for {missing} linked genes in {og}"
            ));
        }
        let mut unique = BTreeMap::<String, Reference>::new();
        for (accession, genes) in links {
            let result = self.discovered_entry(&accession);
            let mut audit = |gene: &str, primary: &str, status: &str| {
                let m = &members[gene];
                self.discovery.write_record([
                    og,
                    source,
                    gene,
                    &m.protein,
                    &m.sequence_id,
                    &accession,
                    primary,
                    status,
                ])
            };
            let (path, entry) = match result {
                Ok(Some(v)) if !v.1.is_null() && v.1["entryType"] != "Inactive" => v,
                other => {
                    let status = match other {
                        Ok(Some(_)) => "inactive",
                        Ok(None) => "not_found",
                        Err(e) => {
                            issues.push(format!("{accession}: {e:#}"));
                            "unavailable"
                        }
                    };
                    for gene in genes {
                        audit(&gene, "", status)?;
                    }
                    continue;
                }
            };
            let id = entry["primaryAccession"]
                .as_str()
                .context("missing UniProt accession")?;
            let seq = entry["sequence"]["value"]
                .as_str()
                .context("missing UniProt sequence")?;
            let fragment = entry["proteinDescription"]["flag"]
                .as_str()
                .is_some_and(|s| s.to_lowercase().contains("fragment"))
                || entry["features"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .any(|f| f["type"] == "Non-terminal residue");
            let mut matching = vec![];
            for gene in genes {
                if fragment {
                    audit(&gene, id, "fragment")?;
                } else if members[&gene].sequence != seq {
                    audit(&gene, id, "sequence_mismatch")?;
                } else {
                    audit(&gene, id, "verified")?;
                    matching.push(gene);
                }
            }
            if matching.is_empty() {
                continue;
            }
            let r = unique.entry(id.into()).or_insert_with(|| Reference {
                orthogroup: og.to_owned(),
                accession: id.into(),
                sequence: seq.into(),
                fragment,
                membership_verified: true,
                orthodb_gene_ids: vec![],
                uniprot_json: Some(path),
                structures: None,
            });
            ensure!(r.sequence == seq, "conflicting sequences for {id}");
            r.orthodb_gene_ids.extend(matching);
            r.orthodb_gene_ids.sort();
            r.orthodb_gene_ids.dedup();
        }
        Ok(unique.into_values().collect())
    }

    pub fn structures(&mut self, r: &Reference, issues: &mut Vec<String>) -> Vec<Structure> {
        let mut candidates = if let Some(s) = &r.structures {
            s.clone()
        } else {
            let mut list = vec![];
            if let Err(e) = self.pdb(r, &mut list, issues) {
                issues.push(format!("{} PDB: {e:#}", r.accession));
            }
            if let Err(e) = self.af(r, &mut list, issues) {
                issues.push(format!("{} AlphaFold: {e:#}", r.accession));
            }
            list
        };
        let mut keys = BTreeMap::new();
        for s in &candidates {
            *keys
                .entry((s.source.name(), s.structure_id.clone(), s.chain.clone()))
                .or_insert(0) += 1;
        }
        candidates.retain(|s| {
            let ok = valid_id(&s.structure_id)
                && valid_id(&s.chain)
                && keys[&(s.source.name(), s.structure_id.clone(), s.chain.clone())] == 1
                && s.resolution.is_none_or(|x| x > 0. && x.is_finite())
                && s.path.extension().is_some_and(|e| e == "cif" || e == "pdb")
                && match s.source {
                    Source::Predicted => s.sifts.is_none() && s.resolution.is_none(),
                    Source::Experimental => s.sifts.is_some(),
                };
            if !ok {
                issues.push(format!(
                    "{} {} {}: invalid or duplicate candidate",
                    r.accession, s.structure_id, s.chain
                ));
            }
            ok
        });
        candidates.sort_by(|a, b| (&a.structure_id, &a.chain).cmp(&(&b.structure_id, &b.chain)));
        candidates
    }

    fn pdb(
        &mut self,
        r: &Reference,
        out: &mut Vec<Structure>,
        issues: &mut Vec<String>,
    ) -> Result<()> {
        let acc = &r.accession;
        let data = self.json(
            &format!("https://www.ebi.ac.uk/pdbe/api/mappings/best_structures/{acc}"),
            true,
        )?;
        if data.is_null() || data.as_object().is_some_and(|m| m.is_empty()) {
            return Ok(());
        }
        let mut seen = BTreeSet::new();
        for row in data[acc].as_array().context("unexpected PDBe response")? {
            let id = row["pdb_id"]
                .as_str()
                .context("missing PDB ID")?
                .to_ascii_uppercase();
            let chain = row["chain_id"]
                .as_str()
                .context("missing chain ID")?
                .to_owned();
            ensure!(valid_id(&id), "invalid PDB ID");
            if !seen.insert((id.clone(), chain.clone())) {
                continue;
            }
            let lower = id.to_ascii_lowercase();
            let mut fetch = || -> Result<Structure> {
                let path = self
                    .fetch(
                        &format!("https://files.rcsb.org/download/{id}.cif"),
                        "cif",
                        false,
                    )?
                    .unwrap();
                let sifts = self.fetch(
                    &format!("https://ftp.ebi.ac.uk/pub/databases/msd/sifts/xml/{lower}.xml.gz"),
                    "xml.gz",
                    false,
                )?;
                Ok(Structure {
                    source: Source::Experimental,
                    structure_id: id.clone(),
                    chain: chain.clone(),
                    path,
                    sifts,
                    resolution: row["resolution"].as_f64().filter(|x| *x > 0.),
                    method: row["experimental_method"].as_str().map(str::to_owned),
                    sequence_start: None,
                    sequence_end: None,
                })
            };
            match fetch() {
                Ok(s) => out.push(s),
                Err(e) => issues.push(format!("{acc} {id} {chain}: {e:#}")),
            }
        }
        Ok(())
    }
    fn af(
        &mut self,
        r: &Reference,
        out: &mut Vec<Structure>,
        issues: &mut Vec<String>,
    ) -> Result<()> {
        let acc = &r.accession;
        let data = self.json(
            &format!("https://alphafold.ebi.ac.uk/api/prediction/{acc}"),
            true,
        )?;
        if data.is_null() {
            return Ok(());
        }
        for row in data.as_array().context("unexpected AlphaFold response")? {
            if row["isComplex"] == true
                || row["uniprotAccession"].as_str().is_some_and(|a| a != acc)
            {
                continue;
            }
            let mut fetch = || -> Result<Structure> {
                let first = row["sequenceStart"]
                    .as_u64()
                    .or(row["uniprotStart"].as_u64())
                    .unwrap_or(1) as usize;
                let last = row["sequenceEnd"]
                    .as_u64()
                    .or(row["uniprotEnd"].as_u64())
                    .unwrap_or(r.sequence.len() as u64) as usize;
                let seq = row["sequence"]
                    .as_str()
                    .or(row["uniprotSequence"].as_str())
                    .context("missing AlphaFold sequence")?;
                ensure!(
                    row["uniprotAccession"] == *acc
                        && first > 0
                        && last >= first
                        && last <= r.sequence.len()
                        && (seq == r.sequence || Some(seq) == r.sequence.get(first - 1..last)),
                    "AlphaFold sequence mismatch"
                );
                let id = row["entryId"]
                    .as_str()
                    .or(row["modelEntityId"].as_str())
                    .context("missing AlphaFold ID")?;
                let url = row["cifUrl"]
                    .as_str()
                    .context("missing AlphaFold coordinates")?;
                ensure!(
                    url.strip_prefix("https://alphafold.ebi.ac.uk/files/")
                        .is_some_and(valid_id)
                        && url.ends_with(".cif"),
                    "invalid AlphaFold coordinate URL"
                );
                let path = self.fetch(url, "cif", false)?.unwrap();
                Ok(Structure {
                    source: Source::Predicted,
                    structure_id: id.to_owned(),
                    chain: row["chainId"].as_str().unwrap_or("A").to_owned(),
                    path,
                    method: None,
                    resolution: None,
                    sifts: None,
                    sequence_start: Some(first),
                    sequence_end: Some(last),
                })
            };
            match fetch() {
                Ok(s) => out.push(s),
                Err(e) => issues.push(format!("{acc} AlphaFold: {e:#}")),
            }
        }
        Ok(())
    }
}

fn odb(mut v: Value) -> Result<Value> {
    ensure!(
        v["status"] == "ok" && !v["data"].is_null(),
        "invalid OrthoDB response"
    );
    Ok(v["data"].take())
}
fn fasta(text: &str) -> Result<BTreeMap<String, String>> {
    let mut records = BTreeMap::new();
    let mut gene = "";
    for line in text.lines().map(str::trim).filter(|l| !l.is_empty()) {
        if let Some(header) = line.strip_prefix('>') {
            gene = header
                .split_whitespace()
                .next()
                .context("missing FASTA ID")?;
            ensure!(
                records.insert(gene.to_owned(), String::new()).is_none(),
                "duplicate FASTA ID"
            );
        } else {
            records
                .get_mut(gene)
                .context("missing FASTA header")?
                .push_str(&line.to_ascii_uppercase());
        }
    }
    ensure!(
        !records.is_empty() && records.values().all(|s| !s.is_empty()),
        "empty OrthoDB sequence"
    );
    Ok(records)
}

fn unpack_cif(path: &Path) -> Result<()> {
    let mut input = BufReader::new(File::open(path)?);
    if !input.fill_buf()?.starts_with(&[0x1f, 0x8b]) {
        return Ok(());
    }
    let mut decoded = flate2::read::MultiGzDecoder::new(input);
    let mut tmp = tempfile::NamedTempFile::new_in(path.parent().context("missing cache")?)?;
    ensure!(
        io::copy(&mut decoded, &mut tmp)? > 0,
        "empty compressed CIF"
    );
    drop(decoded);
    tmp.persist(path)?;
    Ok(())
}

#[test]
fn gzipped_cif_downloads_are_decoded_once_and_truncation_keeps_original() {
    use std::io::Write;
    let d = tempfile::tempdir().unwrap();
    let path = d.path().join("model.cif");
    let mut encoder = flate2::write::GzEncoder::new(Vec::new(), Default::default());
    encoder.write_all(b"data_model\n").unwrap();
    let data = encoder.finish().unwrap();
    fs::write(&path, &data[..12]).unwrap();
    assert!(unpack_cif(&path).is_err());
    assert_eq!(fs::read(&path).unwrap(), &data[..12]);
    fs::write(&path, &data).unwrap();
    unpack_cif(&path).unwrap();
    unpack_cif(&path).unwrap();
    assert_eq!(fs::read(&path).unwrap(), b"data_model\n");
}

#[test]
fn cached_discovery_pins_membership_and_keeps_sources_independent() {
    let tmp = tempfile::tempdir().unwrap();
    let settings = serde_saphyr::from_str::<Settings>("orthodb_release: v12.2\noffline: true")
        .unwrap()
        .resolve(tmp.path())
        .unwrap();
    let cache = settings.cache_dir.join("v12.2");
    fs::create_dir_all(&cache).unwrap();
    let put = |url: &str, ext: &str, body: &str| {
        let key = format!("{:x}", Sha256::digest(url.as_bytes()));
        fs::write(cache.join(format!("{key}.{ext}")), body).unwrap();
    };
    put(
        "https://data.orthodb.org/v12/orthodb_release_id",
        "json",
        r#""v12.2""#,
    );
    put(
        "https://data.orthodb.org/v12/group?id=OG",
        "json",
        r#"{"status":"ok","data":{"phyletic_profile":{"gene_count":1}}}"#,
    );
    put(
        "https://data.orthodb.org/v12/fasta?id=OG",
        "fa",
        ">1:2 text\nACDE\n",
    );
    put(
        "https://data.orthodb.org/v12/ogdetails?id=1%3A2",
        "json",
        r#"{"status":"ok","data":{"gene_id":{"id":"1:2"},"uniprot":[{"id":"P_OLD"},{"id":"F"},{"id":"M"}]}}"#,
    );
    put(
        "https://rest.uniprot.org/uniprotkb/P_OLD.json",
        "json",
        r#"{"primaryAccession":"P","sequence":{"value":"ACDE"}}"#,
    );
    put(
        "https://rest.uniprot.org/uniprotkb/F.json",
        "json",
        r#"{"primaryAccession":"F","sequence":{"value":"ACDE"},"proteinDescription":{"flag":"Fragment"}}"#,
    );
    put(
        "https://rest.uniprot.org/uniprotkb/M.json",
        "json",
        r#"{"primaryAccession":"M","sequence":{"value":"ACDF"}}"#,
    );
    put(
        "https://www.ebi.ac.uk/pdbe/api/mappings/best_structures/P",
        "json",
        r#"{"P":[{"pdb_id":"1xyz","chain_id":"A","experimental_method":"X-ray diffraction","resolution":1.5}]}"#,
    );
    put("https://files.rcsb.org/download/1XYZ.cif", "cif", "fixture");
    put(
        "https://ftp.ebi.ac.uk/pub/databases/msd/sifts/xml/1xyz.xml.gz",
        "xml.gz",
        "fixture",
    );
    put(
        "https://alphafold.ebi.ac.uk/api/prediction/P",
        "json",
        r#"[{"entryId":"AF-P-F1","sequence":"ACDE","uniprotAccession":"P","cifUrl":"https://alphafold.ebi.ac.uk/files/AF-P-F1.cif"},{"uniprotAccession":"P-2"}]"#,
    );
    let mut resources = Resources::new(&settings, tmp.path(), std::iter::empty()).unwrap();
    let mut issues = vec![];
    let refs = resources.references("OG", &mut issues).unwrap();
    assert_eq!(refs.len(), 1);
    assert_eq!(refs[0].accession, "P");
    super::functional::Entry::read(&mut resources, &refs[0]).unwrap();
    let structures = resources.structures(&refs[0], &mut issues);
    assert_eq!(structures.len(), 1);
    assert_eq!(structures[0].structure_id, "1XYZ");
    assert_eq!(issues.len(), 1);
    assert!(issues[0].contains("not cached"));
    put(
        "https://alphafold.ebi.ac.uk/files/AF-P-F1.cif",
        "cif",
        "fixture",
    );
    issues.clear();
    assert_eq!(resources.structures(&refs[0], &mut issues).len(), 2);
    assert!(issues.is_empty());
}

#[test]
fn local_tables_use_the_same_sequence_gate_and_audit_exclusions() {
    let tmp = tempfile::tempdir().unwrap();
    let d = tmp.path();
    let config = "orthodb_release: v12.2\noffline: true\northodb_tables: {members: groups.tsv, genes: genes.tsv, proteins: proteins.fa}\n";
    let mut genes = String::new();
    let mut groups = String::new();
    let mut proteins = String::new();
    for (i, acc) in ["P", "P", "F", "D", "", "A", "B", "C"].iter().enumerate() {
        groups += &format!("G\t1_0:{i}\n");
        genes += &format!("1_0:{i}\t1_0\tNP_{i}.1\t\t{acc}\tunused\n");
        if i != 5 {
            proteins += &format!(">NP_{i}.1\n{}\n", if i == 1 { "ACDF" } else { "ACDE" });
        }
    }
    fs::write(d.join("groups.tsv"), groups).unwrap();
    fs::write(d.join("genes.tsv"), genes).unwrap();
    fs::write(d.join("proteins.fa"), proteins).unwrap();
    let parse = |text: &str| serde_saphyr::from_str::<Settings>(text).unwrap().resolve(d);
    assert!(parse(&format!("{config}catalog: genes.tsv\n")).is_err());
    let settings = parse(config).unwrap();
    let cache = settings.cache_dir.join("v12.2");
    fs::create_dir_all(&cache).unwrap();
    for (id, body) in [
        (
            "P",
            r#"{"primaryAccession":"P","sequence":{"value":"ACDE"}}"#,
        ),
        (
            "F",
            r#"{"primaryAccession":"F","sequence":{"value":"ACDE"},"proteinDescription":{"flag":"Fragment"}}"#,
        ),
        ("D", r#"{"primaryAccession":"D","entryType":"Inactive"}"#),
        (
            "B",
            r#"{"primaryAccession":"P","sequence":{"value":"ACDE"}}"#,
        ),
    ] {
        let url = format!("https://rest.uniprot.org/uniprotkb/{id}.json");
        let key = format!("{:x}", Sha256::digest(url.as_bytes()));
        fs::write(cache.join(format!("{key}.json")), body).unwrap();
    }
    let mut store = Resources::new(&settings, d, ["G".into()].into_iter()).unwrap();
    let mut issues = vec![];
    let refs = store.references("G", &mut issues).unwrap();
    store.finish().unwrap();
    assert_eq!(refs.len(), 1);
    assert_eq!(refs[0].orthodb_gene_ids, ["1_0:0", "1_0:6"]);
    assert_eq!(issues.len(), 2);
    let audit = fs::read_to_string(d.join("reference_discovery.tsv")).unwrap();
    assert_eq!(audit.lines().count(), 9);
    for status in [
        "verified",
        "sequence_mismatch",
        "no_uniprot",
        "fragment",
        "inactive",
        "missing_sequence",
        "unavailable",
    ] {
        assert!(
            audit
                .lines()
                .any(|row| row.ends_with(&format!("\t{status}"))),
            "{audit}"
        );
    }
}
