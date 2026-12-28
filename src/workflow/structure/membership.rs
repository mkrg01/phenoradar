//! Stream the pinned OrthoDB dump once across all requested OGs.
//! An external protein FASTA must use the exact version in the genes table.
use super::{Input, valid_id};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    io::{BufRead, BufReader},
    path::{Path, PathBuf},
};

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Tables {
    pub members: PathBuf,
    pub genes: PathBuf,
    pub proteins: PathBuf,
}

#[derive(Default)]
pub(super) struct Member {
    pub protein: String,
    pub accessions: BTreeSet<String>,
    pub sequence_id: String,
    pub sequence: String,
}

pub(super) type Members = BTreeMap<String, Member>;

fn reader(path: &Path) -> Result<impl BufRead> {
    let input = crate::data::stream::open(path)?;
    Ok(BufReader::with_capacity(256 * 1024, input))
}

fn rows(path: &Path, mut visit: impl FnMut(&str, &[u8]) -> Result<()>) -> Result<()> {
    let mut stream = reader(path)?;
    let mut buf = Vec::new();
    while stream.read_until(b'\n', &mut buf)? > 0 {
        while matches!(buf.last(), Some(b'\n' | b'\r')) {
            buf.pop();
        }
        let cut = buf
            .iter()
            .position(|&b| b == b'\t')
            .with_context(|| format!("invalid OrthoDB row in {}", path.display()))?;
        let id = std::str::from_utf8(&buf[..cut])?;
        // Leave the descriptions and all unselected rows undecoded.
        visit(id, &buf[cut + 1..])?;
        buf.clear();
    }
    Ok(())
}

impl Tables {
    pub fn resolve(&mut self, base: &Path, release: &str) -> Result<()> {
        let prefix = format!("odb{}", release[1..].replace('.', "v"));
        for file in [&mut self.members, &mut self.genes, &mut self.proteins] {
            *file = base.join(&*file);
            ensure!(file.is_file(), "missing OrthoDB input {}", file.display());
            if let Some((tag, _)) = file
                .file_name()
                .and_then(|x| x.to_str())
                .and_then(|s| s.split_once('_'))
                && let Some((major, minor)) =
                    tag.strip_prefix("odb").and_then(|s| s.split_once('v'))
                && major.parse::<u32>().is_ok()
                && minor.parse::<u32>().is_ok()
            {
                ensure!(
                    tag == prefix,
                    "OrthoDB release mismatch for {}",
                    file.display()
                );
            }
        }
        Ok(())
    }

    pub fn inputs(&self, files: &mut Vec<Input>) {
        files.push(Input::new("structure_members", &self.members));
        files.push(Input::new("structure_genes", &self.genes));
        files.push(Input::new("structure_proteins", &self.proteins));
    }

    pub fn read(&self, ogs: impl Iterator<Item = String>) -> Result<BTreeMap<String, Members>> {
        let mut sets: BTreeMap<_, _> = ogs.map(|og| (og, Members::new())).collect();
        if sets.is_empty() {
            return Ok(sets);
        }
        let mut owners = HashMap::new();
        rows(&self.members, |og, gene| {
            if let Some(members) = sets.get_mut(og) {
                let gene = std::str::from_utf8(gene)?;
                ensure!(
                    !gene.is_empty()
                        && !gene.contains(char::is_whitespace)
                        && members.insert(gene.into(), Member::default()).is_none(),
                    "invalid or duplicate OrthoDB member {og} {gene}"
                );
                owners
                    .entry(gene.to_string())
                    .or_insert_with(Vec::new)
                    .push(og.to_string());
            }
            Ok(())
        })?;
        let mut lookup = HashMap::new();
        rows(&self.genes, |gene, fields| {
            let Some(groups) = owners.get(gene) else {
                return Ok(());
            };
            let mut f = fields.split(|b| *b == b'\t');
            let species = std::str::from_utf8(f.next().unwrap())?;
            let protein = std::str::from_utf8(f.next().context("missing original protein ID")?)?;
            let links = std::str::from_utf8(f.nth(1).context("missing UniProt column")?)?;
            ensure!(
                gene.split_once(':').is_some_and(|(s, _)| s == species) && !protein.is_empty(),
                "invalid OrthoDB gene record {gene}"
            );
            for og in groups {
                let member = sets.get_mut(og).unwrap().get_mut(gene).unwrap();
                ensure!(member.protein.is_empty(), "duplicate OrthoDB gene {gene}");
                member.protein = protein.to_owned();
                for acc in links.split(';').map(str::trim).filter(|s| !s.is_empty()) {
                    ensure!(valid_id(acc), "invalid UniProt ID for {gene}");
                    member.accessions.insert(acc.into());
                }
            }
            lookup
                .entry(gene.to_owned())
                .or_insert_with(Vec::new)
                .push(gene.to_owned());
            if versioned(protein) {
                lookup
                    .entry(protein.to_owned())
                    .or_default()
                    .push(gene.to_owned());
            }
            Ok(())
        })?;
        for members in sets.values() {
            for (gene, m) in members {
                ensure!(
                    !m.protein.is_empty(),
                    "missing OrthoDB gene record for {gene}"
                );
            }
        }
        proteins(&self.proteins, &lookup, |gene, id, seq| {
            for og in &owners[gene] {
                let m = sets.get_mut(og).unwrap().get_mut(gene).unwrap();
                ensure!(
                    m.sequence_id.is_empty(),
                    "duplicate FASTA mapping for {gene}"
                );
                m.sequence_id = id.into();
                m.sequence = seq.to_ascii_uppercase();
            }
            Ok(())
        })?;
        Ok(sets)
    }
}

fn versioned(id: &str) -> bool {
    id.rsplit_once('.').is_some_and(|(base, ver)| {
        base.starts_with(|c: char| c.is_ascii_uppercase())
            && base.ends_with(|c: char| c.is_ascii_digit())
            && base
                .bytes()
                .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == b'_')
            && ver
                .parse::<u32>()
                .is_ok_and(|v| v > 0 && v.to_string() == ver)
    })
}

fn proteins(
    path: &Path,
    lookup: &HashMap<String, Vec<String>>,
    mut visit: impl FnMut(&str, &str, &str) -> Result<()>,
) -> Result<()> {
    let mut stream = reader(path)?;
    let mut buf = String::new();
    let mut current: Option<(&str, &[String])> = None;
    let mut seq = String::new();
    loop {
        buf.clear();
        let eof = stream.read_line(&mut buf)? == 0;
        if eof || buf.starts_with('>') {
            if let Some((id, genes)) = current.take() {
                ensure!(
                    !seq.is_empty() && seq.bytes().all(|b| b.is_ascii_alphabetic() || b == b'*'),
                    "invalid protein sequence {id}"
                );
                for gene in genes {
                    visit(gene, id, &seq)?;
                }
            }
            if eof {
                break;
            }
            let id = buf[1..]
                .split_whitespace()
                .next()
                .context("empty FASTA header")?;
            current = lookup
                .get_key_value(id)
                .map(|(k, v)| (k.as_str(), v.as_slice()));
            seq.clear();
        } else if current.is_some() {
            seq.push_str(buf.trim());
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::{Compression, write::GzEncoder};
    use std::fs;
    use std::io::Write;

    fn fixture(dir: &Path) -> Tables {
        let t = Tables {
            members: dir.join("odb12v2_OG2genes.tab.gz"),
            genes: dir.join("odb12v2_genes.tab"),
            proteins: dir.join("proteins.fa"),
        };
        let mut gzip = GzEncoder::new(
            std::fs::File::create(&t.members).unwrap(),
            Compression::fast(),
        );
        gzip.write_all(b"A\t1_0:1\r\nB\t1_0:1\nB\t2_0:2\nC\t3_0:3\n")
            .unwrap();
        gzip.finish().unwrap();
        fs::write(
            &t.genes,
            b"1_0:1\t1_0\tNP_111.2\t\tP;Q\t\xff\n2_0:2\t2_0\tlocal_gene\t\tR\n",
        )
        .unwrap();
        fs::write(
            &t.proteins,
            ">NP_111.2 description\nac\nde\n>2_0:2 gene\nMN\n",
        )
        .unwrap();
        t
    }

    #[test]
    fn stream_only_requested_groups_and_keep_versioned_identifiers() {
        let tmp = tempfile::tempdir().unwrap();
        let t = fixture(tmp.path());
        let load = || t.read(["A".into(), "B".into()].into_iter());
        let groups = load().unwrap();
        assert_eq!(groups.len(), 2);
        assert_eq!(groups["A"]["1_0:1"].sequence, "ACDE");
        assert_eq!(groups["B"]["1_0:1"].accessions.len(), 2);
        assert_eq!(groups["B"]["2_0:2"].sequence_id, "2_0:2");
        fs::write(&t.proteins, ">NP_111.1\nACDE\n>local_gene\nMN\n").unwrap();
        assert!(
            load()
                .unwrap()
                .values()
                .flat_map(|g| g.values())
                .all(|m| m.sequence.is_empty())
        );
        fs::write(&t.proteins, ">NP_111.2\nACDE\n>1_0:1\nACDE\n").unwrap();
        assert!(load().is_err());
    }

    #[test]
    fn reject_incomplete_or_inconsistent_inputs() {
        let tmp = tempfile::tempdir().unwrap();
        let mut t = fixture(tmp.path());
        assert!(t.resolve(tmp.path(), "v12.1").is_err());
        assert!(t.read(["C".into()].into_iter()).is_err());
        fs::write(&t.genes, "1_0:1\t2_0\tNP_111.2\t\tP\n").unwrap();
        assert!(t.read(["A".into()].into_iter()).is_err());
        fs::write(&t.genes, "1_0:1\t1_0\tNP_111.2\t\tP\n".repeat(2)).unwrap();
        assert!(t.read(["A".into()].into_iter()).is_err());
    }
}
