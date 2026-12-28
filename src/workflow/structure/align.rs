//! Add each distinct reference independently, keeping every fitted column fixed.
use super::{Settings, record};
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    fs::{self, File},
    io::{self, BufRead, BufReader, BufWriter, Write},
    path::{Path, PathBuf},
    time::UNIX_EPOCH,
};

#[derive(Default, Clone, Copy, Debug, PartialEq, Eq, Deserialize, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Backbone {
    All,
    Training,
    #[default]
    Representatives,
}

pub(super) type Members = BTreeSet<String>;

// Read the saved cohort so replay does not need the original metadata.
// Older runs without a manifest always used the complete input alignment.
pub(super) fn all_samples(run: &Path) -> Result<Option<Members>> {
    #[derive(Deserialize)]
    struct Assignment {
        sample_id: String,
        pool: String,
    }
    let mut keep = Members::new();
    let mut filtered = false;
    crate::output::read(&run.join("model"), "split_manifest", |m: Assignment| {
        if m.pool == "excluded" {
            filtered = true;
        } else {
            keep.insert(m.sample_id);
        }
        Ok(())
    })?;
    Ok(filtered.then_some(keep))
}

// fit_id starts at 1 separately within each final condition, not globally.
pub(super) fn training_samples(run: &Path) -> Result<BTreeMap<String, Members>> {
    #[derive(Deserialize)]
    struct Member {
        condition: String,
        fit_id: usize,
        sample_id: String,
    }
    let mut sets = BTreeMap::<String, Members>::new();
    ensure!(
        crate::output::read(&run.join("model"), "training_samples", |m: Member| {
            ensure!(
                m.fit_id == 1
                    && !m.sample_id.is_empty()
                    && sets.entry(m.condition).or_default().insert(m.sample_id),
                "invalid or duplicate final-fit training sample"
            );
            Ok(())
        })?,
        "training backbone requires model/training_samples"
    );
    Ok(sets)
}

#[derive(Deserialize)]
pub(super) struct Input {
    role: String,
    path: PathBuf,
    bytes: u64,
    modified_unix_ns: Option<u128>,
    sha256: String,
}
pub(super) fn check_column(path: &Path, column: &str) -> Result<()> {
    let mut reader = crate::data::metadata_reader(path)?;
    crate::data::col(reader.headers()?, column).with_context(|| format!(
        "representatives requires metadata column {column}. Set structure.representative_pair_col or choose structure.mafft_backbone: training or all"
    ))?;
    Ok(())
}

pub(super) fn representatives(
    run: &Path,
    sets: &mut BTreeMap<String, Members>,
    column: &str,
) -> Result<()> {
    #[derive(Deserialize)]
    struct Resolved {
        dataset: Dataset,
    }
    #[derive(Deserialize)]
    struct Dataset {
        metadata: crate::config::Metadata,
    }
    let cfg: Resolved =
        serde_saphyr::from_str(&fs::read_to_string(run.join("resolved_config.yml"))?)?;
    let spec = &cfg.dataset.metadata;
    let source = crate::output::reader(run, "inputs")?
        .context("missing input inventory")?
        .deserialize::<Input>()
        .find_map(|r| match r {
            Ok(r) if r.role == "metadata" => Some(Ok(r)),
            Err(e) => Some(Err(e)),
            _ => None,
        })
        .transpose()?
        .context("missing original metadata")?;
    ensure!(
        source.path == spec.path && record::digest(&source.path)? == source.sha256,
        "metadata changed since training"
    );
    check_column(&spec.path, column)?;
    let (samples, _) = crate::data::labeled_rows(spec, std::iter::once(Some(column)), &[], false)?;
    for (condition, members) in sets {
        let mut groups = BTreeSet::new();
        let mut represented = BTreeSet::new();
        let mut selected = Members::new();
        for sample in samples.iter().filter(|s| members.contains(&s.id)) {
            let key = (sample.group.as_str(), sample.positive);
            groups.insert(key);
            if sample.eligible[0] {
                ensure!(
                    represented.insert(key),
                    "multiple representatives in {condition} for group {} and state {}",
                    sample.group,
                    u8::from(sample.positive)
                );
                selected.insert(sample.id.clone());
            }
        }
        ensure!(
            !selected.is_empty(),
            "no training representatives in {condition} for column {column}. Check the column or choose structure.mafft_backbone: training or all"
        );
        if groups.len() != represented.len() {
            crate::workflow::warn(format!(
                "structure {condition}: {} training group/state combinations lack a representative in {column}",
                groups.len() - represented.len()
            ));
        }
        *members = selected;
    }
    Ok(())
}

pub(super) fn sources(run: &Path) -> Result<BTreeMap<String, Input>> {
    let mut sources = BTreeMap::new();
    for row in csv::ReaderBuilder::new()
        .delimiter(b'\t')
        .from_path(run.join("inputs.tsv"))?
        .deserialize()
    {
        let row: Input = row?;
        if row.role != "alignment" {
            continue;
        }
        let key = crate::amino::alignment_name(&row.path)?
            .context("invalid alignment filename")?
            .to_owned();
        ensure!(
            sources.insert(key.to_owned(), row).is_none(),
            "duplicate alignment for {key}"
        );
    }
    Ok(sources)
}

pub(super) struct Alignment {
    dir: tempfile::TempDir,
    pub width: usize,
    pub rows: usize,
    pub sha: String,
}
impl Alignment {
    pub fn open(input: &Input, members: Option<&Members>) -> Result<Self> {
        let path = &input.path;
        let info = path
            .metadata()
            .with_context(|| format!("missing alignment {}", path.display()))?;
        let sha = record::digest(path)?;
        let same = if input.sha256.is_empty() {
            input.modified_unix_ns.is_some_and(|ns| {
                info.modified()
                    .ok()
                    .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                    .is_some_and(|d| d.as_nanos() == ns)
            })
        } else {
            input.sha256 == sha
        };
        ensure!(
            info.len() == input.bytes && same,
            "alignment changed since training: {}",
            path.display()
        );
        let dir = tempfile::tempdir()?;
        let orig = dir.path().join("in.fa");
        let reader = crate::data::stream::open(path)?;
        let (rows, width) = copy_rows(
            BufReader::with_capacity(256 * 1024, reader),
            BufWriter::new(File::create(&orig)?),
            members,
        )?;
        // Include actual backbone content in the key. Distinct training conditions
        // sharing the same retained FASTA rows can reuse a map.
        let sha = record::digest(&orig)?;
        Ok(Self {
            dir,
            width,
            sha,
            rows,
        })
    }
    pub fn positions(&self, sequence: &str, settings: &Settings) -> Result<BTreeMap<usize, usize>> {
        let mut hash = Sha256::new();
        hash.update(b"mafft-rs-0.3.0-add-keeplength-v1");
        hash.update(&self.sha);
        hash.update(sequence);
        let cache = settings
            .cache_dir
            .join(format!("{:x}.map", hash.finalize()));
        if cache.is_file() {
            return parse(&fs::read_to_string(cache)?, sequence, self.width);
        }
        let added = self.dir.path().join("add.fa");
        let orig = self.dir.path().join("in.fa");
        let file = self.dir.path().join("add.fa.map");
        if file.try_exists()? {
            fs::remove_file(&file)?;
        }
        fs::write(&added, format!(">reference\n{sequence}\n"))?;
        let args = [
            "mafft",
            "--quiet",
            "--amino",
            "--anysymbol",
            "--add",
            added.to_str().context("invalid path")?,
            "--keeplength",
            "--mapout",
            "--thread",
            "1",
            "--inputorder",
            orig.to_str().context("invalid path")?,
        ];
        std::panic::catch_unwind(|| mafft_rs::run_from(args, &mut io::sink()))
            .map_err(|_| anyhow::anyhow!("reference alignment failed"))??;
        let text = fs::read_to_string(file)?;
        let positions = parse(&text, sequence, self.width)?;
        fs::create_dir_all(&settings.cache_dir)?;
        let mut tmp = tempfile::NamedTempFile::new_in(&settings.cache_dir)?;
        io::Write::write_all(&mut tmp, text.as_bytes())?;
        tmp.persist(cache)?;
        Ok(positions)
    }
}

// Copy complete records in input order, including all paralogs and even columns
// that become all gaps. Re-aligning the backbone would change fitted site IDs.
fn copy_rows(
    mut input: impl BufRead,
    mut out: impl Write,
    members: Option<&Members>,
) -> Result<(usize, usize)> {
    let axis = members.map(|set| {
        set.iter()
            .enumerate()
            .map(|(i, id)| (id.as_str(), i as u32))
            .collect::<HashMap<_, _>>()
    });
    let (mut rows, mut width, mut keep) = (0, 0, false);
    let mut line = vec![];
    loop {
        line.clear();
        if input.read_until(b'\n', &mut line)? == 0 {
            break;
        }
        if let Some(header) = line.strip_prefix(b">") {
            let id = std::str::from_utf8(header)?
                .split_whitespace()
                .next()
                .context("empty FASTA ID")?;
            keep = match &axis {
                None => true,
                Some(a) => crate::amino::sample_index(id, a)?.is_some(),
            };
            rows += usize::from(keep);
        } else if keep && rows == 1 {
            width += line.trim_ascii().len();
        }
        if keep {
            out.write_all(&line)?;
        }
    }
    out.flush()?;
    ensure!(width > 0, "no usable sequences in MAFFT backbone");
    Ok((rows, width))
}

fn parse(text: &str, seq: &str, width: usize) -> Result<BTreeMap<usize, usize>> {
    let mut map = BTreeMap::new();
    let mut count = 0;
    for line in text
        .lines()
        .filter(|l| !l.is_empty() && !l.starts_with(['>', '#']))
    {
        let mut f = line.split(',').map(str::trim);
        let aa = f.next().context("missing residue")?;
        let pos: usize = f.next().context("missing reference position")?.parse()?;
        count += 1;
        ensure!(
            pos == count && aa.len() == 1 && seq.as_bytes().get(pos - 1) == aa.as_bytes().first(),
            "inconsistent MAFFT residue at {pos}"
        );
        let c = f.next().context("missing alignment column")?;
        if c != "-" {
            let col = c.parse::<usize>()?;
            ensure!(
                (1..=width).contains(&col)
                    && map.last_key_value().is_none_or(|(&prev, _)| prev < col),
                "invalid MAFFT column {col}"
            );
            map.insert(col, pos);
        }
    }
    ensure!(count == seq.len(), "incomplete MAFFT map");
    Ok(map)
}
#[test]
fn insertions_do_not_shift_columns() {
    let map = parse(">reference\nA, 1, 2\nT, 2, -\nM, 3, 6\n", "ATM", 6).unwrap();
    assert_eq!(map, BTreeMap::from([(2, 1), (6, 3)]));
    assert!(parse("A, 1, 2\nM, 2, 2\n", "AM", 2).is_err());
}

#[test]
fn backbone_filter_never_renumbers_columns_or_includes_unrelated_ids() {
    let fa =
        b">sample_b_x\nACAAG\n>sample_a_1 note\nA--\n-C\n>sample_a_2\nD---E\n>sample_a2\nWWWWW\n";
    let keep = Members::from(["sample_a".into()]);
    let mut out = vec![];
    assert_eq!(copy_rows(&fa[..], &mut out, Some(&keep)).unwrap(), (2, 5));
    assert_eq!(out, b">sample_a_1 note\nA--\n-C\n>sample_a_2\nD---E\n");
    assert!(copy_rows(&fa[..], io::sink(), Some(&Members::new())).is_err());
}
