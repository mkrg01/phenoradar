//! FASTA identifiers are resolved against the entire sample axis, including
//! samples outside any training or profiling subset.
use super::ALPHABET;
use crate::data::stream;
use anyhow::{Context, Result, ensure};
use std::{
    collections::{BTreeMap, HashMap, HashSet},
    fs,
    io::{BufRead, BufReader},
    path::{Path, PathBuf},
};

pub(super) type Axis<'a> = HashMap<&'a str, u32>;
pub(crate) fn alignment_name(path: &Path) -> Result<Option<&str>> {
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .context("invalid filename")?;
    let stem = name
        .strip_suffix(".gz")
        .or_else(|| name.strip_suffix(".zst"))
        .unwrap_or(name);
    let Some((og, "fa" | "faa" | "fasta")) = stem.rsplit_once('.') else {
        return Ok(None);
    };
    ensure!(!og.trim().is_empty(), "empty orthogroup name");
    Ok(Some(og))
}

pub(super) fn files(dir: &Path) -> Result<BTreeMap<String, PathBuf>> {
    // A v2 manifest specifies an exact filename pattern. Ignore other
    // FASTA files that may be present alongside the exported alignments.
    let pattern = dir
        .file_name()
        .and_then(|s| s.to_str())
        .and_then(|name| name.strip_prefix("{orthogroup}."));
    let dir = if pattern.is_some() {
        dir.parent().context("missing alignment directory")?
    } else {
        dir
    };
    let mut files = BTreeMap::new();
    for item in fs::read_dir(dir).with_context(|| format!("read {}", dir.display()))? {
        let path = item?.path();
        let Some(og) = alignment_name(&path)? else {
            continue;
        };
        if let Some(suffix) = pattern {
            let actual = path
                .file_name()
                .and_then(|s| s.to_str())
                .and_then(|name| name.strip_prefix(og))
                .and_then(|rest| rest.strip_prefix('.'));
            if actual != Some(suffix) {
                continue;
            }
        }
        if path.is_dir() {
            continue;
        }
        ensure!(
            files.insert(og.to_owned(), path.clone()).is_none(),
            "duplicate orthogroup {og}"
        );
    }
    ensure!(
        !files.is_empty(),
        "no aligned FASTA inputs in {}",
        dir.display()
    );
    Ok(files)
}

fn resolve(id: &str, axis: &Axis<'_>) -> Result<u32> {
    sample_index(id, axis)?.context("no matching sample")
}

pub(crate) fn sample_index(mut id: &str, axis: &Axis<'_>) -> Result<Option<u32>> {
    let mut row = None;
    loop {
        if let Some(&i) = axis.get(id) {
            ensure!(row.replace(i).is_none(), "ambiguous sample prefix");
        }
        let Some((prefix, _)) = id.rsplit_once('_') else {
            break;
        };
        id = prefix;
    }
    Ok(row)
}

fn copy_tpm<'a>(id: &str, fields: impl Iterator<Item = &'a str>) -> Result<f64> {
    let mut tags = fields.filter_map(|s| s.strip_prefix("tpm="));
    let tag = tags.next().with_context(|| format!("missing tpm= in FASTA header for {id}. For an external table set dataset.amino_acid.sequence_tpm_path"))?;
    ensure!(
        tags.next().is_none(),
        "duplicate tpm= in FASTA header for {id}"
    );
    let tpm = tag
        .parse::<f64>()
        .with_context(|| format!("invalid tpm= in FASTA header for {id}"))?;
    ensure!(
        tpm.is_finite() && tpm >= 0.,
        "tpm= must be finite and nonnegative for {id}"
    );
    Ok(tpm)
}

// 0..20 are canonical, 20 is an unknown and 21 is a gap. Bytes above
// 21 extend the same gap run, so ungapped coordinates remain recoverable.
const CODES: [u8; 256] = {
    let mut x = [255; 256];
    let mut i = 0;
    while i < 26 {
        x[(b'A' + i) as usize] = 20;
        i += 1;
    }
    x[b'*' as usize] = 20;
    x[b'.' as usize] = 21;
    x[b'-' as usize] = 21;
    let mut j = 0;
    while j < 20 {
        x[ALPHABET[j] as usize] = j as u8;
        j += 1;
    }
    x
};

pub(super) struct Record {
    pub row: u32,
    pub id: Box<str>,
    pub codes: Vec<u8>,
}

pub(super) struct Alignment {
    pub width: usize,
    pub records: Vec<Record>,
    pub tpm: Option<Vec<f64>>,
}

impl Alignment {
    pub fn parse(path: &Path, axis: &Axis<'_>, header_tpm: bool) -> Result<Self> {
        Self::read::<false>(path, axis, header_tpm)
    }

    // The packed training representation intentionally merges unknown symbols.
    // Only reread a selected OG when exporting original copy coordinates.
    pub(super) fn sequences(path: &Path, axis: &Axis<'_>, header_tpm: bool) -> Result<Self> {
        Self::read::<true>(path, axis, header_tpm)
    }

    fn read<const RAW: bool>(path: &Path, axis: &Axis<'_>, header_tpm: bool) -> Result<Self> {
        let mut input = BufReader::with_capacity(128 * 1024, stream::open(path)?);
        let mut tpm = header_tpm.then(Vec::new);
        let mut records: Vec<Record> = vec![];
        let mut seen = HashSet::new();
        let mut line = vec![];
        let mut width = None;
        let mut len = 0usize;
        let finish = |len: usize, width: &mut Option<usize>| -> Result<()> {
            ensure!(len > 0, "empty sequence");
            ensure!(
                *width.get_or_insert(len) == len,
                "unequal alignment lengths"
            );
            Ok(())
        };
        loop {
            line.clear();
            if input.read_until(b'\n', &mut line)? == 0 {
                break;
            }
            if let Some(head) = line.strip_prefix(b">") {
                if !records.is_empty() {
                    finish(len, &mut width)?;
                }
                let mut fields = std::str::from_utf8(head)?.split_whitespace();
                let id = fields.next().context("empty FASTA header")?;
                if let Some(values) = &mut tpm {
                    values.push(copy_tpm(id, fields)?);
                }
                ensure!(seen.insert(id.to_owned()), "duplicate FASTA ID {id}");
                let row = resolve(id, axis).with_context(|| format!("map FASTA ID {id}"))?;
                records.push(Record {
                    row,
                    id: id.into(),
                    codes: vec![],
                });
                len = 0;
            } else {
                let seq = line.trim_ascii();
                if seq.is_empty() {
                    continue;
                }
                let r = records.last_mut().context("sequence before FASTA header")?;
                len += seq.len();
                for &b in seq {
                    let c = CODES[b.to_ascii_uppercase() as usize];
                    ensure!(c != 255, "invalid sequence character for {}", r.id);
                    if RAW {
                        r.codes.push(b.to_ascii_uppercase());
                    } else if c == 21
                        && let Some(last @ 21..=254) = r.codes.last_mut()
                    {
                        *last += 1;
                    } else {
                        r.codes.push(c);
                    }
                }
            }
        }
        ensure!(!records.is_empty(), "empty alignment");
        finish(len, &mut width)?;
        Ok(Self {
            width: width.unwrap(),
            records,
            tpm,
        })
    }
}
