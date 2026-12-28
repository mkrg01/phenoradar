//! Local raw-TPM cache. The key identifies the interpretation of a table,
//! independently of training labels, sampling, filtering and penalties.
use super::{Column, Expression, Sample, read_tpm, stream::CHUNK};
use crate::config::{Cache, Config, Tpm};
use anyhow::{Context, Result, ensure};
use sha2::{Digest, Sha256};
use std::{
    collections::HashSet,
    fs::{self, File},
    io::{self, BufReader, BufWriter, Read, Write},
    path::{Path, PathBuf},
};
use tempfile::NamedTempFile;

const MAGIC: &[u8; 8] = b"PRTPM001";
const DIGEST_LEN: usize = 32;
type DigestBytes = [u8; DIGEST_LEN];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CacheStatus {
    Disabled,
    Created,
    Rebuilt,
    Hit,
    Unavailable,
}

const TARGET_MAGIC: &[u8; 8] = b"PRTGT001";
fn key<'a>(
    spec: &Tpm,
    ids: impl ExactSizeIterator<Item = &'a str>,
    wanted: Option<&HashSet<&[u8]>>,
) -> Result<DigestBytes> {
    let mut hash = Sha256::new();
    let mut field = |b: &[u8]| {
        hash.update((b.len() as u64).to_le_bytes());
        hash.update(b);
    };
    field(if wanted.is_some() {
        TARGET_MAGIC
    } else {
        MAGIC
    });
    field(fs::canonicalize(&spec.path)?.as_os_str().as_encoded_bytes());
    field(&[super::stream::compression(&spec.path) as u8]);
    for name in [&spec.sample_id_col, &spec.orthogroup_col, &spec.value_col] {
        field(name.as_bytes());
    }
    if let Some(genes) = wanted {
        // Input order matters for samples but not the union of requested OGs.
        field(&(ids.len() as u64).to_le_bytes());
        let mut sorted: Vec<_> = genes.iter().copied().collect();
        sorted.sort_unstable();
        field(&(sorted.len() as u64).to_le_bytes());
        for gene in sorted {
            field(gene);
        }
    }
    for id in ids {
        field(id.as_bytes());
    }
    Ok(hash.finalize().into())
}

// Match the Unix source identity used by the Python input caches. ctime
// catches rewrites even when the size and modification time are preserved.
#[cfg(unix)]
pub(crate) fn signature(path: &Path) -> Result<DigestBytes> {
    use std::os::unix::fs::MetadataExt;
    let m = fs::metadata(path).with_context(|| format!("stat {}", path.display()))?;
    let mut hash = Sha256::new();
    for x in [m.dev(), m.ino(), m.len()] {
        hash.update(x.to_le_bytes());
    }
    for x in [m.mtime(), m.mtime_nsec(), m.ctime(), m.ctime_nsec()] {
        hash.update(x.to_le_bytes());
    }
    Ok(hash.finalize().into())
}

#[cfg(not(unix))]
pub(crate) fn signature(path: &Path) -> Result<DigestBytes> {
    let mut hash = Sha256::new();
    io::copy(&mut File::open(path)?, &mut hash)?;
    Ok(hash.finalize().into())
}

struct Payload {
    data: Expression,
    discovered: Vec<String>,
}

struct Entry {
    path: PathBuf,
    key: DigestBytes,
    signature: DigestBytes,
    rows: usize,
    prediction: bool,
}

impl Entry {
    fn new(
        spec: &Tpm,
        cache: &Cache,
        key: DigestBytes,
        rows: usize,
        prediction: bool,
    ) -> Result<Self> {
        let signature = signature(&spec.path)?;
        let prefix = if prediction { "targets" } else { "tpm" };
        let hex = key.iter().map(|b| format!("{b:02x}")).collect::<String>();
        let path = cache.directory.join(format!("{prefix}-{hex}.bin"));
        Ok(Self {
            path,
            key,
            signature,
            rows,
            prediction,
        })
    }

    fn verify_source(&self, spec: &Tpm) -> Result<()> {
        ensure!(
            signature(&spec.path)? == self.signature,
            "TPM file changed while loading, retry with a stable input"
        );
        Ok(())
    }

    fn lock(&self) -> Result<File> {
        fs::create_dir_all(self.path.parent().unwrap())?;
        let file = File::options()
            .create(true)
            .truncate(false)
            .write(true)
            .open(self.path.with_extension("lock"))?;
        file.lock()?;
        Ok(file)
    }

    fn header(&self) -> Vec<u8> {
        let mut header = Vec::new();
        header.extend(if self.prediction { TARGET_MAGIC } else { MAGIC });
        header.extend(self.key);
        header.extend(self.signature);
        header.extend((self.rows as u64).to_le_bytes());
        header
    }

    // Little-endian header, OG count, then one record per OG. Row counts
    // and rank offsets are reconstructed from bitsets and explicit zeros.
    fn store(&self, payload: &Payload) -> Result<()> {
        let data = &payload.data;
        let mut tmp = NamedTempFile::new_in(self.path.parent().unwrap())?;
        let mut digest = Sha256::new();
        {
            let sink = Checked {
                inner: tmp.as_file_mut(),
                digest: &mut digest,
            };
            let mut w = BufWriter::with_capacity(CHUNK, sink);
            w.write_all(&self.header())?;
            if self.prediction && self.rows == 0 {
                w.write_all(&(payload.discovered.len() as u64).to_le_bytes())?;
                for id in &payload.discovered {
                    w.write_all(&(id.len() as u64).to_le_bytes())?;
                    w.write_all(id.as_bytes())?;
                }
            }
            w.write_all(&(data.names.len() as u64).to_le_bytes())?;
            for (name, col) in data.names.iter().zip(&data.columns) {
                w.write_all(&(name.len() as u64).to_le_bytes())?;
                w.write_all(name.as_bytes())?;
                for word in &col.words {
                    w.write_all(&word.to_le_bytes())?;
                }
                for val in &col.values {
                    w.write_all(&val.to_le_bytes())?;
                }
                w.write_all(&(col.zeros.len() as u32).to_le_bytes())?;
                for row in &col.zeros {
                    w.write_all(&row.to_le_bytes())?;
                }
            }
            w.flush()?;
        }
        tmp.write_all(&digest.finalize())?;
        tmp.as_file().sync_all()?;
        tmp.persist(&self.path)?;
        Ok(())
    }

    fn read(&self) -> Result<Payload> {
        let mut file = File::open(&self.path)?;
        let bytes = file
            .metadata()?
            .len()
            .checked_sub(DIGEST_LEN as u64)
            .context("short cache")?;
        let mut digest = Sha256::new();
        let checked = Checked {
            inner: (&mut file).take(bytes),
            digest: &mut digest,
        };
        let mut r = BufReader::with_capacity(CHUNK, checked);
        let header = self.header();
        let mut stored = vec![0; header.len()];
        r.read_exact(&mut stored)?;
        ensure!(stored == header, "stale TPM cache");
        let mut discovered = Vec::new();
        if self.prediction && self.rows == 0 {
            let count = read_u64(&mut r)?;
            ensure!(
                count > 0 && count <= bytes / 9 && u32::try_from(count).is_ok(),
                "invalid cached sample count"
            );
            for _ in 0..count {
                discovered.push(read_name(&mut r, bytes)?);
            }
        }
        let data = decode(
            &mut r,
            self.rows.max(discovered.len()),
            bytes,
            self.prediction,
        )?;
        ensure!(r.read(&mut [0])? == 0, "extra data in cache");
        let mut expected = [0; DIGEST_LEN];
        file.read_exact(&mut expected)?;
        ensure!(
            DigestBytes::from(digest.finalize()) == expected,
            "cache checksum mismatch"
        );
        Ok(Payload { data, discovered })
    }
}

fn read_u64(r: &mut impl Read) -> io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}
fn read_u32(r: &mut impl Read) -> io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_name(r: &mut impl Read, bytes: u64) -> Result<String> {
    let n = read_u64(r)?;
    ensure!(n > 0 && n <= bytes, "invalid cache identifier length");
    let mut name = String::new();
    ensure!(
        r.take(n).read_to_string(&mut name)? as u64 == n,
        "short cache identifier"
    );
    Ok(name)
}

fn decode(r: &mut impl Read, rows: usize, bytes: u64, prediction: bool) -> Result<Expression> {
    let p = read_u64(r)?;
    let nw = rows.div_ceil(64);
    ensure!(
        (prediction || p > 0) && p <= bytes / (13 + 8 * nw as u64),
        "invalid OG count"
    );
    let mut names = Vec::new();
    let mut columns = Vec::new();
    let mut recorded = vec![0; rows];
    for _ in 0..p {
        names.push(read_name(r, bytes)?);
        let mut words = Vec::with_capacity(nw);
        let mut count = 0;
        for k in 0..nw {
            let word = read_u64(r)?;
            words.push(word);
            let mut bits = word;
            while bits != 0 {
                let i = 64 * k + bits.trailing_zeros() as usize;
                ensure!(i < rows, "set padding bit");
                recorded[i] += 1;
                count += 1;
                bits &= bits - 1;
            }
        }
        let mut values = Vec::with_capacity(count);
        for _ in 0..count {
            let v = f64::from_bits(read_u64(r)?);
            ensure!(v > 0. && v.is_finite(), "invalid cached TPM");
            values.push(v);
        }
        let nzeros = read_u32(r)? as usize;
        ensure!(
            nzeros <= rows - count && nzeros + count > 0,
            "invalid zero count"
        );
        let mut zeros = Vec::with_capacity(nzeros);
        for _ in 0..nzeros {
            let i = read_u32(r)?;
            let row = i as usize;
            ensure!(
                row < rows
                    && zeros.last().is_none_or(|&last| last < i)
                    && words[row / 64] & (1 << (row % 64)) == 0,
                "invalid zero index"
            );
            recorded[row] += 1;
            zeros.push(i);
        }
        columns.push(Column::new(rows, words, values, zeros));
    }
    // IDs were verified against the source before filtering to model OGs.
    // A valid target may have no observations among these OGs.
    ensure!(
        prediction || recorded.iter().all(|&n| n > 0),
        "missing cached sample"
    );
    Ok(Expression {
        names,
        columns,
        recorded,
    })
}

// Checksum large buffered blocks, not individual scalar fields.
struct Checked<'a, T> {
    inner: T,
    digest: &'a mut Sha256,
}
impl<T: Read> Read for Checked<'_, T> {
    fn read(&mut self, b: &mut [u8]) -> io::Result<usize> {
        let n = self.inner.read(b)?;
        self.digest.update(&b[..n]);
        Ok(n)
    }
}
impl<T: Write> Write for Checked<'_, T> {
    fn write(&mut self, b: &[u8]) -> io::Result<usize> {
        let n = self.inner.write(b)?;
        self.digest.update(&b[..n]);
        Ok(n)
    }
    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

pub(crate) fn load(config: &Config, samples: &[Sample]) -> Result<(Expression, CacheStatus)> {
    let spec = &config.dataset.orthogroup_tpm;
    let parse = || read_tpm(spec, samples, config.threads);
    if !config.cache.enabled {
        return Ok((parse()?, CacheStatus::Disabled));
    }
    let digest = key(spec, samples.iter().map(|s| s.id.as_str()), None)?;
    let entry = Entry::new(spec, &config.cache, digest, samples.len(), false)?;
    let (payload, status) = get_or_create(spec, &entry, || {
        Ok(Payload {
            data: parse()?,
            discovered: Vec::new(),
        })
    })?;
    Ok((payload.data, status))
}

pub(crate) fn load_targets(
    spec: &Tpm,
    cache: &Cache,
    threads: usize,
    ids: &mut Vec<String>,
    wanted: &HashSet<&[u8]>,
) -> Result<(Expression, CacheStatus)> {
    if !cache.enabled {
        return Ok((
            super::read_selected(spec, threads, ids, Some(wanted))?,
            CacheStatus::Disabled,
        ));
    }
    let digest = key(spec, ids.iter().map(String::as_str), Some(wanted))?;
    let entry = Entry::new(spec, cache, digest, ids.len(), true)?;
    let (payload, status) = get_or_create(spec, &entry, || {
        let mut discovered = Vec::new();
        let samples = if ids.is_empty() {
            &mut discovered
        } else {
            &mut *ids
        };
        let data = super::read_selected(spec, threads, samples, Some(wanted))?;
        Ok(Payload { data, discovered })
    })?;
    if ids.is_empty() {
        *ids = payload.discovered;
    }
    Ok((payload.data, status))
}

fn get_or_create(
    spec: &Tpm,
    entry: &Entry,
    parse: impl FnOnce() -> Result<Payload>,
) -> Result<(Payload, CacheStatus)> {
    if let Ok(data) = entry.read() {
        entry.verify_source(spec)?;
        return Ok((data, CacheStatus::Hit));
    }
    // Serialize writers. Another process may have published the entry while
    // we waited. Readers see either the old file or the complete new file.
    let _lock = match entry.lock() {
        Ok(f) => f,
        Err(e) => {
            crate::workflow::warning!(
                "Warning: cannot lock TPM cache, reading input directly ({e})"
            );
            return Ok((parse()?, CacheStatus::Unavailable));
        }
    };
    if let Ok(data) = entry.read() {
        entry.verify_source(spec)?;
        return Ok((data, CacheStatus::Hit));
    }
    let data = parse()?;
    entry.verify_source(spec)?;
    let status = if entry.path.exists() {
        CacheStatus::Rebuilt
    } else {
        CacheStatus::Created
    };
    if let Err(e) = entry.store(&data) {
        crate::workflow::warning!("Warning: cannot publish TPM cache ({e})");
        return Ok((data, CacheStatus::Unavailable));
    }
    Ok((data, status))
}

#[cfg(test)]
mod tests {
    use super::*;
    use CacheStatus::*;

    #[test]
    fn target_cache_keys_coverage_and_source_invalidation() {
        let dir = tempfile::tempdir().unwrap();
        let spec = Tpm {
            path: dir.path().join("input"),
            sample_id_col: "id".into(),
            orthogroup_col: "og".into(),
            value_col: "v".into(),
        };
        let text = "id\tog\tv\nz\tother\t3\na\tgene\t0\nb\tgene\t2\n";
        fs::write(&spec.path, text).unwrap();
        let cache = Cache {
            enabled: true,
            directory: dir.path().join("cache"),
        };
        let get = |ids: &[&str], gene: &str, status| {
            let mut names: Vec<_> = ids.iter().map(|s| s.to_string()).collect();
            let (x, st) = load_targets(
                &spec,
                &cache,
                1,
                &mut names,
                &HashSet::from([gene.as_bytes()]),
            )
            .unwrap();
            assert_eq!(st, status);
            assert_eq!(
                names,
                if ids.is_empty() {
                    &["z", "a", "b"][..]
                } else {
                    ids
                }
            );
            x
        };
        for status in [Created, Hit] {
            let x = get(&[], "gene", status);
            assert_eq!(x.recorded, [0, 1, 1]);
            assert!(!x.columns[0].is_recorded(0));
            assert!(x.columns[0].is_recorded(1));
            assert_eq!(x.columns[0][1], 0.);
            assert_eq!(x.columns[0][2], 2.);
        }
        let bin = fs::read_dir(&cache.directory)
            .unwrap()
            .map(|f| f.unwrap().path())
            .find(|p| p.extension().unwrap() == "bin")
            .unwrap();
        fs::write(bin, b"broken").unwrap();
        get(&[], "gene", Rebuilt);
        for status in [Created, Hit] {
            assert_eq!(get(&["b", "a"], "gene", status).columns[0][0], 2.);
            assert_eq!(get(&["a", "b"], "gene", status).columns[0][0], 0.);
            assert_eq!(get(&[], "other", status).recorded, [1, 0, 0]);
            assert!(get(&[], "absent", status).names.is_empty());
        }
        fs::write(&spec.path, text.replace("\t2\n", "\t23\n")).unwrap();
        assert_eq!(get(&[], "gene", Rebuilt).columns[0][2], 23.);
        let disabled = Cache {
            enabled: false,
            ..cache
        };
        let mut ids = Vec::new();
        let (_, status) = load_targets(&spec, &disabled, 1, &mut ids, &HashSet::new()).unwrap();
        assert_eq!(status, Disabled);
        assert_eq!(ids, ["z", "a", "b"]);
    }
}
