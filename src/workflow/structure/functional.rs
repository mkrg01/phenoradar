//! Reference annotations are descriptive and are applied after structure selection.
use super::{Candidate, Reference, Resources, Task, table};
use anyhow::{Context, Result, ensure};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs::{self, File},
    path::Path,
};

pub(super) struct Entry {
    sha: String,
    organism: String,
    taxon_id: Option<u64>,
    entry_type: String,
    version: Option<u64>,
    sequence_version: Option<u64>,
    features: Vec<Feature>,
}

struct Feature {
    kind: String,
    start: usize,
    end: usize,
    description: String,
    ligand: String,
    evidence: String,
    id: String,
}

impl Feature {
    fn parse(f: &Value, len: usize) -> Option<Self> {
        // Only point and interval annotations on the canonical sequence.
        // In particular, a bond between two residues is not an interval.
        let kind = f["type"].as_str()?;
        if !matches!(
            kind,
            "Active site"
                | "Binding site"
                | "Site"
                | "Modified residue"
                | "Transit peptide"
                | "Signal"
                | "Propeptide"
                | "Transmembrane"
                | "Intramembrane"
                | "Topological domain"
                | "Domain"
                | "Region"
                | "Motif"
                | "Repeat"
                | "DNA binding"
                | "Zinc finger"
                | "Glycosylation"
                | "Lipidation"
        ) {
            return None;
        }
        let loc = &f["location"];
        if !loc["sequence"].is_null() {
            return None;
        }
        let exact = |key: &str| {
            let p = &loc[key];
            if p["modifier"] != "EXACT" {
                return None;
            }
            usize::try_from(p["value"].as_u64()?).ok()
        };
        let start = exact("start")?;
        let end = exact("end")?;
        if start == 0 || start > end || end > len {
            return None;
        }
        let evidence = f["evidences"]
            .as_array()
            .into_iter()
            .flatten()
            .map(|e| {
                ["evidenceCode", "source", "id"]
                    .iter()
                    .filter_map(|&k| e[k].as_str())
                    .collect::<Vec<_>>()
                    .join(":")
            })
            .collect::<Vec<_>>()
            .join("; ");
        Some(Self {
            kind: kind.into(),
            start,
            end,
            id: f["featureId"].as_str().unwrap_or_default().into(),
            description: f["description"].as_str().unwrap_or_default().into(),
            ligand: f["ligand"]["name"].as_str().unwrap_or_default().into(),
            evidence,
        })
    }
}

impl Entry {
    pub(super) fn read(resources: &mut Resources<'_>, r: &Reference) -> Result<Self> {
        let path = resources.entry(r)?;
        let bytes = fs::read(&path).with_context(|| format!("read {}", path.display()))?;
        Self::parse(&bytes, &r.accession, &r.sequence)
    }
    fn parse(bytes: &[u8], accession: &str, sequence: &str) -> Result<Self> {
        let entry: Value = serde_json::from_slice(bytes)?;
        ensure!(
            entry["primaryAccession"] == accession,
            "UniProt accession mismatch"
        );
        ensure!(
            entry["sequence"]["value"] == sequence,
            "UniProt sequence mismatch"
        );
        ensure!(
            entry["features"].is_null() || entry["features"].is_array(),
            "invalid UniProt features"
        );
        let audit = &entry["entryAudit"];
        let features = entry["features"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|f| Feature::parse(f, sequence.len()))
            .collect();
        Ok(Self {
            sha: format!("{:x}", Sha256::digest(bytes)),
            organism: entry["organism"]["scientificName"]
                .as_str()
                .unwrap_or_default()
                .to_owned(),
            taxon_id: entry["organism"]["taxonId"].as_u64(),
            entry_type: entry["entryType"].as_str().unwrap_or_default().to_owned(),
            version: audit["entryVersion"].as_u64(),
            sequence_version: audit["sequenceVersion"].as_u64(),
            features,
        })
    }
}

type Points = BTreeMap<usize, [f64; 3]>;

fn nearest(query: Option<&[f64; 3]>, anchors: &Points) -> (Option<usize>, Option<f64>) {
    let Some(&[x, y, z]) = query else {
        return (None, None);
    };
    // Ordered by UniProt position, taking the first minimum on a tie.
    anchors
        .iter()
        .map(|(&pos, &[a, b, c])| (pos, (x - a).powi(2) + (y - b).powi(2) + (z - c).powi(2)))
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map_or((None, None), |(p, d)| (Some(p), Some(d.sqrt())))
}

pub(super) fn report(root: &Path) -> Result<csv::Writer<File>> {
    let mut status = table(&root.join("annotation_status.tsv"))?;
    status.write_record([
        "condition",
        "model_id",
        "orthogroup",
        "source",
        "structure_id",
        "chain",
        "accession",
        "status",
        "organism",
        "taxon_id",
        "entry_type",
        "entry_version",
        "sequence_version",
        "uniprot_sha256",
        "features",
        "active_sites_with_ca",
        "binding_sites_with_ca",
        "detail",
    ])?;
    Ok(status)
}

// Include sites outside the fitted columns and retain author IDs for PDB chains.
#[derive(serde::Serialize)]
pub(super) struct Anchor {
    position: usize,
    auth: String,
    aa: char,
    active: bool,
    binding: bool,
    ligands: Vec<String>,
}

pub(super) fn write(
    report: &mut csv::Writer<File>,
    dir: &Path,
    task: &Task,
    r: &Reference,
    c: &Candidate,
    i: usize,
    entry: &Result<Entry, String>,
) -> Result<Vec<Anchor>> {
    let st = &c.structure;
    let key = (
        &task.condition,
        task.model_id,
        &r.orthogroup,
        st.source,
        &st.structure_id,
        &st.chain,
        &r.accession,
    );
    let entry = match entry {
        Ok(v) => v,
        Err(message) => {
            report.serialize((
                key,
                "unavailable",
                ["", "", "", "", "", "", "", "", ""],
                message,
            ))?;
            return Ok(Vec::new());
        }
    };
    let mut features = table(&dir.join("reference_features.tsv"))?;
    features.write_record([
        "accession",
        "feature_index",
        "type",
        "start",
        "end",
        "description",
        "ligand",
        "evidence",
        "uniprot_feature_id",
    ])?;
    let mut anchors = BTreeMap::new();
    let mut active = Points::new();
    let mut binding = Points::new();
    for (j, f) in entry.features.iter().enumerate() {
        features.serialize((
            &r.accession,
            j + 1,
            &f.kind,
            f.start,
            f.end,
            &f.description,
            &f.ligand,
            &f.evidence,
            &f.id,
        ))?;
        if f.start == f.end
            && matches!(f.kind.as_str(), "Active site" | "Binding site")
            && let Some((auth, ca)) = c.coordinates.get(&f.start)
        {
            let a = anchors.entry(f.start).or_insert_with(|| Anchor {
                position: f.start,
                auth: auth.clone(),
                aa: r.sequence.as_bytes()[f.start - 1] as char,
                active: false,
                binding: false,
                ligands: Vec::new(),
            });
            if f.kind == "Active site" {
                active.insert(f.start, *ca);
                a.active = true;
            } else {
                binding.insert(f.start, *ca);
                a.binding = true;
                if !f.ligand.is_empty() && !a.ligands.contains(&f.ligand) {
                    a.ligands.push(f.ligand.clone());
                }
            }
        }
    }
    features.flush()?;
    let status = if entry.features.is_empty() {
        "no_features"
    } else {
        "ok"
    };
    report.serialize((
        key,
        status,
        &entry.organism,
        entry.taxon_id,
        &entry.entry_type,
        entry.version,
        entry.sequence_version,
        &entry.sha,
        entry.features.len(),
        active.len(),
        binding.len(),
        "",
    ))?;

    let mut sites = table(&dir.join("site_context.tsv"))?;
    sites.write_record([
        "position_1based",
        "raw_importance",
        "accession",
        "uniprot_position",
        "reference_aa",
        "auth_residue",
        "status",
        "plddt",
        "feature_indices",
        "features",
        "nearest_active_site",
        "active_ca_distance_angstrom",
        "nearest_binding_site",
        "binding_ca_distance_angstrom",
    ])?;
    for site in c.scores[i].ordered() {
        let mut ids = vec![];
        let mut labels = vec![];
        if let Some(pos) = site.uniprot_position {
            for (j, f) in entry.features.iter().enumerate() {
                if (f.start..=f.end).contains(&pos) {
                    ids.push((j + 1).to_string());
                    let label = if f.start == f.end {
                        format!("{} {}", f.kind, f.start)
                    } else {
                        format!("{} {}-{}", f.kind, f.start, f.end)
                    };
                    if !labels.contains(&label) {
                        labels.push(label);
                    }
                }
            }
        }
        let query = site
            .uniprot_position
            .and_then(|pos| c.coordinates.get(&pos))
            .map(|(_, ca)| ca);
        sites.serialize((
            site.position_1based,
            site.raw_importance,
            &r.accession,
            site.uniprot_position,
            site.reference_aa,
            &site.auth_residue,
            site.status,
            site.plddt,
            ids.join(";"),
            labels.join(";"),
            nearest(query, &active),
            nearest(query, &binding),
        ))?;
    }
    sites.flush()?;
    Ok(anchors.into_values().collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn only_exact_canonical_features_within_the_verified_sequence() {
        let pos = json!({"value":1,"modifier":"EXACT"});
        let valid = json!({"type":"Active site","location":{"start":pos,"end":pos}});
        let mut features = vec![valid.clone()];
        for (key, value) in [
            ("start", json!({"value":1,"modifier":"UNSURE"})),
            ("end", json!({"value":4,"modifier":"EXACT"})),
            ("start", json!({"value":0,"modifier":"EXACT"})),
            ("start", json!({"value":2,"modifier":"EXACT"})),
            ("sequence", json!("U1-2")),
        ] {
            let mut f = valid.clone();
            f["location"][key] = value;
            features.push(f);
        }
        features.push(json!({"type":"Disulfide bond","location":{"start":pos,"end":pos}}));
        let doc = json!({"primaryAccession":"U1","sequence":{"value":"ACD"},"features":features})
            .to_string();
        let parse = |acc, seq| Entry::parse(doc.as_bytes(), acc, seq);
        assert_eq!(parse("U1", "ACD").unwrap().features.len(), 1);
        assert!(parse("U1", "ACE").is_err());
        assert!(parse("U2", "ACD").is_err());
    }

    #[test]
    fn nearest_requires_coordinates_and_breaks_ties_by_reference_position() {
        let anchors = Points::from([(17, [3., -4., 0.]), (12, [0., 3., 4.])]);
        let query = Some(&[0.; 3]);
        assert_eq!(nearest(query, &anchors), (Some(12), Some(5.)));
        assert_eq!(nearest(None, &anchors), (None, None));
        assert_eq!(nearest(query, &Points::new()), (None, None));
        assert_eq!(nearest(anchors.get(&17), &anchors), (Some(17), Some(0.)));
    }
}
