//! Immutable per-OG artifacts. Publish atomically so concurrent runs can
//! finish independently. Only raw input identities participate in keys.
use super::{
    input::{Alignment, Axis, Record},
    packed::{Compositions, read_int, take},
};
use crate::data::signature;
use anyhow::{Context, Result, ensure};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
};
use tempfile::NamedTempFile;

pub(super) type Key = [u8; 32];
pub(super) fn source(path: &Path) -> Result<Key> {
    let mut h = Sha256::new();
    h.update(signature(path)?);
    h.update([crate::data::stream::compression(path) as u8]);
    h.update(fs::canonicalize(path)?.as_os_str().as_encoded_bytes());
    Ok(h.finalize().into())
}

pub(super) fn axis_key(names: &[String]) -> Key {
    let mut hash = Sha256::new();
    for name in names {
        hash.update((name.len() as u64).to_le_bytes());
        hash.update(name.as_bytes());
    }
    hash.finalize().into()
}

pub(super) struct Artifact {
    path: PathBuf,
    key: Key,
}
impl Artifact {
    fn new(dir: &Path, kind: &str, a: Key, b: Option<Key>) -> Self {
        let mut h = Sha256::new();
        h.update(b"PRAA001");
        h.update(kind.as_bytes());
        h.update(a);
        if let Some(b) = b {
            h.update(b);
        }
        let key: Key = h.finalize().into();
        let hex = key.iter().map(|b| format!("{b:02x}")).collect::<String>();
        // Keep logical keys stable so weights and already compressed views
        // remain reusable. Never overwrite raw files held by older readers.
        let suffix = match kind {
            "alignment" | "sites" | "sites-tpm" => "bin.zst",
            _ => "bin",
        };
        Self {
            path: dir.join(&hex[..2]).join(format!("{kind}-{hex}.{suffix}")),
            key,
        }
    }
    fn compressed(&self) -> bool {
        self.path.extension().is_some_and(|ext| ext == "zst")
    }
    pub fn store(&self, parts: &[&[u8]]) -> Result<()> {
        let parent = self.path.parent().unwrap();
        fs::create_dir_all(parent)?;
        let mut tmp = NamedTempFile::new_in(parent)?;
        let write = |out: &mut dyn Write| -> Result<()> {
            let mut hash = Sha256::new();
            hash.update(self.key);
            for part in parts {
                out.write_all(part)?;
                hash.update(part);
            }
            out.write_all(&hash.finalize())?;
            Ok(())
        };
        if self.compressed() {
            let size = parts.iter().map(|p| p.len() as u64).sum::<u64>() + 32;
            let mut encoder = zstd::Encoder::new(&mut tmp, 1)?;
            encoder.set_pledged_src_size(Some(size))?;
            write(&mut encoder)?;
            encoder.finish()?;
        } else {
            write(&mut tmp)?;
        }
        tmp.persist(&self.path)?;
        Ok(())
    }
    pub(super) fn projection(dir: &Path, axis: Key, entries: &[Entry]) -> Self {
        let mut h = Sha256::new();
        for e in entries {
            h.update(e.sites.key);
        }
        Self::new(dir, "view-v1", axis, Some(h.finalize().into()))
    }

    pub(super) fn read(&self) -> Result<Vec<u8>> {
        let mut data = if self.compressed() {
            zstd::decode_all(fs::File::open(&self.path)?)?
        } else {
            fs::read(&self.path)?
        };
        let n = data.len().checked_sub(32).context("short cache")?;
        let mut hash = Sha256::new();
        hash.update(self.key);
        hash.update(&data[..n]);
        ensure!(
            hash.finalize()[..] == data[n..],
            "amino-acid cache checksum mismatch"
        );
        data.truncate(n);
        Ok(data)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Weights<T> {
    Uniform,
    Header,
    Table(T),
}

pub(super) struct Entry {
    pub og: String,
    pub path: PathBuf,
    id: Key,
    raw: Artifact,
    pub weights: Weights<Artifact>,
    sites: Artifact,
}

impl Entry {
    pub fn new(
        dir: &Path,
        og: String,
        path: PathBuf,
        samples: Key,
        tpm: Weights<Key>,
    ) -> Result<Self> {
        let id = source(&path)?;
        let raw = Artifact::new(dir, "alignment", id, Some(samples));
        // The source of copy weights changes the compositions and projections.
        // Keep the previous cache keys for explicit tables and uniform calls.
        let (weights, sites) = match tpm {
            Weights::Uniform => (Weights::Uniform, Artifact::new(dir, "sites", raw.key, None)),
            Weights::Table(k) => (
                Weights::Table(Artifact::new(dir, "weights", raw.key, Some(k))),
                Artifact::new(dir, "sites", raw.key, Some(k)),
            ),
            Weights::Header => (
                Weights::Header,
                Artifact::new(dir, "sites-tpm", raw.key, None),
            ),
        };
        Ok(Self {
            og,
            path,
            id,
            raw,
            weights,
            sites,
        })
    }
    pub fn verify(&self) -> Result<()> {
        ensure!(
            source(&self.path)? == self.id,
            "alignment changed while loading {}",
            self.og
        );
        Ok(())
    }
    pub fn alignment(&self, axis: &Axis<'_>) -> Result<Alignment> {
        // Header weights and residues arrive together. Skip the intermediate
        // alignment cache used for the two-pass external table join.
        if matches!(self.weights, Weights::Header) {
            let a = Alignment::parse(&self.path, axis, true)
                .with_context(|| format!("read {}", self.path.display()))?;
            self.verify()?;
            return Ok(a);
        }
        if let Ok(data) = self.raw.read() {
            let mut b = data.as_slice();
            let width = read_int(&mut b)?;
            let mut records = vec![];
            while !b.is_empty() {
                let row = read_int(&mut b)? as u32;
                let n = read_int(&mut b)?;
                let id = std::str::from_utf8(take(&mut b, n)?)?.into();
                let n = read_int(&mut b)?;
                let codes = take(&mut b, n)?.to_vec();
                records.push(Record { row, id, codes });
            }
            return Ok(Alignment {
                width,
                records,
                tpm: None,
            });
        }
        let a = Alignment::parse(&self.path, axis, false)
            .with_context(|| format!("read {}", self.path.display()))?;
        self.verify()?;
        let mut b = vec![];
        b.extend(u32::try_from(a.width)?.to_le_bytes());
        for r in &a.records {
            b.extend(r.row.to_le_bytes());
            b.extend(u32::try_from(r.id.len())?.to_le_bytes());
            b.extend(r.id.as_bytes());
            b.extend(u32::try_from(r.codes.len())?.to_le_bytes());
            b.extend(&r.codes);
        }
        self.raw.store(&[&b])?;
        Ok(a)
    }
    pub fn load_weights(&self) -> Result<Vec<f64>> {
        let Weights::Table(file) = &self.weights else {
            anyhow::bail!("no TPM input")
        };
        let data = file.read()?;
        let (values, rest) = data.as_chunks::<8>();
        ensure!(rest.is_empty(), "invalid weight cache");
        Ok(values.iter().map(|&x| f64::from_le_bytes(x)).collect())
    }
    pub fn save(&self, x: &Compositions) -> Result<()> {
        self.sites.store(&[
            &u32::try_from(x.width)?.to_le_bytes(),
            &u32::try_from(x.records)?.to_le_bytes(),
            &x.data,
        ])
    }
    pub fn read(&self, rows: usize) -> Result<Compositions> {
        let mut data = self.sites.read()?;
        let mut head = data.as_slice();
        let width = read_int(&mut head)?;
        let records = read_int(&mut head)?;
        ensure!(
            width > 0 && records > 0 && width <= head.len() / 5,
            "bad site cache header"
        );
        data.drain(..8);
        Ok(Compositions {
            rows,
            width,
            records,
            data,
        })
    }
}
