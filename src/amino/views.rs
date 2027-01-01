//! Sample-axis projections contain only input calls. Independent Zstd frames
//! let each worker decode one OG at a time, even for disk-only fits.
use super::{
    Compositions, Profile,
    cache::{Artifact, Entry, Key},
    input::Axis,
    packed::{Projection, read_int, take},
};
use anyhow::{Context, Result, ensure};
use rayon::prelude::*;
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    path::Path,
    sync::atomic::{AtomicUsize, Ordering::Relaxed},
};

const CHUNK: usize = 64;

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Scope {
    Outer,
    Inner(usize),
}
pub(super) type Requests<'a> = BTreeMap<Scope, Vec<&'a str>>;

#[derive(Default)]
pub(super) struct Views {
    by_scope: BTreeMap<Scope, usize>,
    axes: Vec<Rows>,
    chunks: Vec<Vec<Shard>>,
    budget: usize,
    support_bytes: usize,
    hits: usize,
}

struct Rows {
    map: Vec<usize>,
    len: usize,
    key: Key,
}

impl Rows {
    fn new(axis: &Axis<'_>, ids: Vec<&str>) -> Result<Self> {
        let mut map = vec![usize::MAX; axis.len()];
        for id in ids {
            map[*axis.get(id).context("metadata changed during import")? as usize] = 0;
        }
        // Preserve source order, including the order of floating point sums.
        let mut len = 0;
        let mut h = Sha256::new();
        for (raw, j) in map.iter_mut().enumerate() {
            if *j != usize::MAX {
                *j = len;
                len += 1;
                h.update((raw as u64).to_le_bytes());
            }
        }
        Ok(Self {
            map,
            len,
            key: h.finalize().into(),
        })
    }
}

struct Frame {
    width: usize,
    records: usize,
    size: usize,
    range: std::ops::Range<usize>,
}

struct Shard {
    file: Artifact,
    frames: Vec<Frame>,
    packed: usize,
    expanded: usize,
    payload: Payload,
}

enum Payload {
    Disk,
    Compressed(Box<[u8]>),
    Ready(Vec<Compositions>),
}

fn number(data: &mut &[u8]) -> Result<usize> {
    Ok(usize::try_from(u64::from_le_bytes(
        take(data, 8)?.try_into()?,
    ))?)
}

impl Shard {
    fn new(file: Artifact) -> Self {
        Self {
            file,
            frames: Vec::new(),
            packed: 0,
            expanded: 0,
            payload: Payload::Disk,
        }
    }

    fn accept(&mut self, bytes: Vec<u8>, count: usize, free: &AtomicUsize) -> Result<()> {
        let mut b = bytes.as_slice();
        let mut frames = Vec::with_capacity(count);
        let mut expanded = 0usize;
        for _ in 0..count {
            let width = read_int(&mut b)?;
            let records = read_int(&mut b)?;
            let size = number(&mut b)?;
            let n = number(&mut b)?;
            ensure!(
                records > 0 && width > 0 && width <= size / 5 && n > 0,
                "invalid projection header"
            );
            let start = bytes.len() - b.len();
            take(&mut b, n)?;
            frames.push(Frame {
                width,
                records,
                size,
                range: start..start + n,
            });
            expanded = expanded.checked_add(size).context("projection too large")?;
        }
        ensure!(b.is_empty(), "trailing projection data");
        self.frames = frames;
        self.expanded = expanded;
        self.packed = bytes.len();
        if free
            .try_update(Relaxed, Relaxed, |n| n.checked_sub(bytes.len()))
            .is_ok()
        {
            self.payload = Payload::Compressed(bytes.into());
        }
        Ok(())
    }

    fn decode(frame: &Frame, bytes: &[u8], rows: usize) -> Result<Compositions> {
        let encoded = bytes
            .get(frame.range.clone())
            .context("short projected input")?;
        let data = zstd::bulk::decompress(encoded, frame.size)?;
        ensure!(data.len() == frame.size, "incorrect projection size");
        Ok(Compositions {
            rows,
            records: frame.records,
            width: frame.width,
            data,
        })
    }

    fn map<T: Send>(
        &self,
        rows: usize,
        visit: impl Fn(usize, &Compositions) -> Result<T> + Sync,
    ) -> Result<Vec<T>> {
        let disk;
        let bytes = match &self.payload {
            Payload::Ready(values) => {
                return values
                    .par_iter()
                    .enumerate()
                    .map(|(j, x)| visit(j, x))
                    .collect();
            }
            Payload::Compressed(data) => &data[..],
            Payload::Disk => {
                disk = self.file.read()?;
                &disk[..]
            }
        };
        self.frames
            .par_iter()
            .enumerate()
            .map(|(j, f)| visit(j, &Self::decode(f, bytes, rows)?))
            .collect()
    }
}

// Build only absent axes in one pass through the raw calls. Defer missing
// source compositions to the shared TPM importer so it scans the table once.
fn project(
    shards: &mut [Shard],
    axes: &[Rows],
    entries: &[Entry],
    rows: usize,
    free: &AtomicUsize,
) -> Result<bool> {
    let mut missing = shards
        .iter_mut()
        .zip(axes)
        .filter(|(s, _)| s.frames.is_empty())
        .map(|(s, a)| (s, a, Vec::<u8>::new()))
        .collect::<Vec<_>>();
    if missing.is_empty() {
        return Ok(true);
    }
    for entry in entries {
        let Ok(x) = entry.read(rows) else {
            return Ok(false);
        };
        let mut projections: Vec<_> = missing
            .iter()
            .map(|(_, a, _)| Projection::new(a.len))
            .collect();
        x.visit(|site, row, call| {
            for ((_, a, _), p) in missing.iter().zip(&mut projections) {
                let j = a.map[row];
                if j != usize::MAX {
                    p.push(site, j, call);
                }
            }
        })?;
        for ((_, _, buf), p) in missing.iter_mut().zip(projections) {
            let value = p.finish(x.width, x.records);
            let z = zstd::bulk::compress(&value.data, 1)?;
            buf.extend(u32::try_from(x.width)?.to_le_bytes());
            buf.extend(u32::try_from(x.records)?.to_le_bytes());
            buf.extend((value.data.len() as u64).to_le_bytes());
            buf.extend((z.len() as u64).to_le_bytes());
            buf.extend(z);
        }
    }
    for (shard, _, buf) in missing {
        shard.file.store(&[&buf])?;
        shard.accept(buf, entries.len(), free)?;
    }
    Ok(true)
}

impl Views {
    pub fn load(
        axis: &Axis<'_>,
        requests: Requests<'_>,
        entries: &[Entry],
        dir: &Path,
        budget: usize,
        repair: impl FnOnce(&[&Entry]) -> Result<()>,
    ) -> Result<(Self, Vec<Profile>)> {
        let mut views = Self::default();
        // Inner inputs have priority. A shared inner/outer set has one slot.
        let mut requests: Vec<_> = requests.into_iter().collect();
        requests.sort_by_key(|(s, _)| *s == Scope::Outer);
        for (scope, ids) in requests {
            let a = Rows::new(axis, ids)?;
            let i = views
                .axes
                .iter()
                .position(|other| other.map == a.map)
                .unwrap_or_else(|| {
                    views.axes.push(a);
                    views.axes.len() - 1
                });
            views.by_scope.insert(scope, i);
        }
        let free = AtomicUsize::new(budget);
        let hits = AtomicUsize::new(0);
        let axes = &views.axes;
        views.chunks = entries
            .par_chunks(CHUNK)
            .map(|part| {
                axes.iter()
                    .map(|a| {
                        let mut s = Shard::new(Artifact::projection(dir, a.key, part));
                        if let Ok(bytes) = s.file.read()
                            && s.accept(bytes, part.len(), &free).is_ok()
                        {
                            hits.fetch_add(part.len(), Relaxed);
                        }
                        s
                    })
                    .collect()
            })
            .collect();
        let build = |chunks: &mut [Vec<Shard>]| {
            chunks
                .par_iter_mut()
                .zip(entries.par_chunks(CHUNK))
                .map(|(shards, part)| project(shards, axes, part, axis.len(), &free))
                .collect::<Result<Vec<_>>>()
        };
        let ok = build(&mut views.chunks)?;
        if ok.contains(&false) {
            let missing = entries
                .chunks(CHUNK)
                .zip(ok)
                .filter(|(_, ok)| !*ok)
                .flat_map(|(part, _)| part)
                .collect::<Vec<_>>();
            repair(&missing)?;
            ensure!(
                !build(&mut views.chunks)?.contains(&false),
                "composition cache changed during projection"
            );
        }
        // fit-aa needs only the identities and widths. prepare-aa still
        // computes its diagnostic histograms on the full input.
        let mut profiles = Vec::with_capacity(entries.len());
        for chunk in &views.chunks {
            for (j, frame) in chunk[0].frames.iter().enumerate() {
                ensure!(
                    chunk.iter().all(|s| s.frames[j].width == frame.width),
                    "inconsistent OG widths"
                );
                profiles.push(Profile {
                    orthogroup: entries[profiles.len()].og.clone(),
                    sites: frame.width as u64,
                    records: frame.records,
                    ..Default::default()
                });
            }
        }
        // The exact inner training sets are known after CV planning. Keep
        // the staged frames compressed until support and inputs split the budget.
        views.budget = budget;
        views.hits = hits.into_inner();
        Ok((views, profiles))
    }

    pub fn summarize(
        &mut self,
        axis: usize,
        row_bytes: usize,
        build: impl Fn(&Compositions, usize, usize) -> Result<Option<super::support::Table>> + Sync,
    ) -> Result<Vec<Option<super::support::Table>>> {
        let mut remaining = self.budget - self.support_bytes;
        if remaining < row_bytes {
            return Ok(vec![]);
        }
        // Reclaim staged frames in reverse priority order. A disk-backed
        // shard is already checksummed and never needs to be rewritten.
        let mut staged = 0;
        let mut resident = Vec::new();
        for i in 0..self.axes.len() {
            for (j, chunk) in self.chunks.iter().enumerate() {
                if let Payload::Compressed(bytes) = &chunk[i].payload {
                    staged += bytes.len();
                    resident.push((j, i));
                }
            }
        }
        // Protect the count/mask index even if every remaining position
        // passes the filter. Release the unused reservation after each batch.
        let reserve = |chunk: &Vec<Shard>| {
            chunk[axis].frames.iter().fold(0usize, |bytes, f| {
                bytes.saturating_add(f.width.saturating_mul(row_bytes))
            })
        };
        let mut reserved = self
            .chunks
            .iter()
            .map(reserve)
            .fold(0usize, usize::saturating_add);
        let rows = self.axes[axis].len;
        let mut tables = Vec::new();
        let batch = rayon::current_num_threads();
        for start in (0..self.chunks.len()).step_by(batch) {
            let end = self.chunks.len().min(start.saturating_add(batch));
            // Additional sums must not consume space already used by staged inputs.
            let mut spare = remaining.saturating_sub(staged).saturating_sub(reserved);
            let parts = self.chunks[start..end]
                .par_iter()
                .map(|chunk| chunk[axis].map(rows, |_, x| build(x, remaining, spare)))
                .collect::<Result<Vec<_>>>()?;
            for mut table in parts.into_iter().flatten() {
                if let Some(t) = &mut table {
                    spare -= t.retain_statistics(spare);
                }
                let bytes = table.as_ref().map_or(0, super::support::Table::bytes);
                if bytes > remaining {
                    tables.push(None);
                    continue;
                }
                remaining -= bytes;
                while staged > remaining {
                    let (j, i) = resident.pop().context("invalid input memory accounting")?;
                    let s = &mut self.chunks[j][i];
                    staged -= s.packed;
                    s.payload = Payload::Disk;
                }
                tables.push(table);
            }
            for chunk in &self.chunks[start..end] {
                reserved = reserved.saturating_sub(reserve(chunk));
            }
            if remaining < row_bytes {
                break;
            }
        }
        self.support_bytes = self.budget - remaining;
        Ok(tables)
    }

    pub fn finish(&mut self) -> Result<()> {
        self.allocate(self.budget - self.support_bytes)?;
        let count = self.chunks.iter().map(|chunk| chunk[0].frames.len()).sum();
        self.report(self.hits, count);
        Ok(())
    }

    // Reserve the smaller representation first. Spend remaining space on
    // avoiding decompression, keeping inner folds first in both passes.
    fn allocate(&mut self, mut remaining: usize) -> Result<()> {
        #[derive(Clone, Copy, PartialEq)]
        enum Target {
            Disk,
            Compressed,
            Ready,
        }
        let mut targets = vec![vec![Target::Disk; self.axes.len()]; self.chunks.len()];
        for i in 0..self.axes.len() {
            for (chunk, plan) in self.chunks.iter_mut().zip(&mut targets) {
                let s = &mut chunk[i];
                if let Some(left) = remaining.checked_sub(s.expanded.min(s.packed)) {
                    remaining = left;
                    plan[i] = if s.expanded <= s.packed {
                        Target::Ready
                    } else {
                        Target::Compressed
                    };
                } else {
                    s.payload = Payload::Disk;
                }
            }
        }
        for i in 0..self.axes.len() {
            for (chunk, plan) in self.chunks.iter().zip(&mut targets) {
                let s = &chunk[i];
                if plan[i] == Target::Compressed
                    && let Some(left) = remaining.checked_sub(s.expanded - s.packed)
                {
                    remaining = left;
                    plan[i] = Target::Ready;
                }
            }
        }
        self.chunks
            .par_iter_mut()
            .zip(targets)
            .try_for_each(|(chunk, plan)| -> Result<()> {
                for ((s, target), a) in chunk.iter_mut().zip(plan).zip(&self.axes) {
                    if target == Target::Disk {
                        continue;
                    }
                    let bytes = match std::mem::replace(&mut s.payload, Payload::Disk) {
                        Payload::Compressed(bytes) => bytes,
                        _ => s.file.read()?.into_boxed_slice(),
                    };
                    s.payload = if target == Target::Ready {
                        Payload::Ready(
                            s.frames
                                .iter()
                                .map(|f| Shard::decode(f, &bytes, a.len))
                                .collect::<Result<_>>()?,
                        )
                    } else {
                        Payload::Compressed(bytes)
                    };
                }
                Ok(())
            })
    }

    pub fn get(&self, scope: Scope) -> Option<View<'_>> {
        self.by_scope.get(&scope).map(|&i| View { views: self, i })
    }

    fn report(&self, hits: usize, count: usize) {
        let (mut raw, mut compressed, mut disk) = (0, 0, 0);
        for s in self.chunks.iter().flatten() {
            match s.payload {
                Payload::Ready(_) => raw += s.expanded,
                Payload::Compressed(_) => compressed += s.packed,
                Payload::Disk => disk += s.packed,
            }
        }
        eprintln!(
            "Amino-acid input cache: {} sample sets, {hits}/{} projected OGs reused, {:.1} MiB expanded, {:.1} MiB compressed in RAM, {:.1} MiB disk only, {:.1} MiB block support",
            self.axes.len(),
            count * self.axes.len(),
            raw as f64 / 1048576.,
            compressed as f64 / 1048576.,
            disk as f64 / 1048576.,
            self.support_bytes as f64 / 1048576.
        );
    }
}

#[derive(Clone, Copy)]
pub(super) struct View<'a> {
    views: &'a Views,
    i: usize,
}
impl View<'_> {
    pub fn rows(self) -> usize {
        self.views.axes[self.i].len
    }
    pub fn axis(self) -> usize {
        self.i
    }
    pub fn projected(self, raw: usize) -> Option<usize> {
        self.views.axes[self.i]
            .map
            .get(raw)
            .copied()
            .filter(|&i| i != usize::MAX)
    }
    pub fn index(self, raw: usize) -> Result<usize> {
        let i = self.views.axes[self.i].map[raw];
        ensure!(
            i != usize::MAX,
            "requested sample missing from amino-acid input view"
        );
        Ok(i)
    }
    pub fn map<T: Send>(
        self,
        visit: impl Fn(usize, &Compositions) -> Result<T> + Sync,
    ) -> Result<Vec<T>> {
        let pieces = self
            .views
            .chunks
            .par_iter()
            .enumerate()
            .map(|(i, chunk)| chunk[self.i].map(self.rows(), |j, x| visit(i * CHUNK + j, x)))
            .collect::<Result<Vec<_>>>()?;
        Ok(pieces.into_iter().flatten().collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn entry(dir: &Path, name: &str) -> Result<Entry> {
        let path = dir.join(name);
        if !path.exists() {
            fs::write(&path, name)?;
        }
        Entry::new(
            dir,
            name.into(),
            path,
            [0; 32],
            crate::amino::cache::Weights::Uniform,
        )
    }

    fn calls() -> Compositions {
        let mut p = Projection::new(4);
        for j in 0..512 {
            if j % 3 != 0 {
                p.push(j, 0, &[(0, 1.)]);
                p.push(j, 1, &[(1, 1. / 3.), (2, 2. / 3.)]);
            }
            if j % 5 == 0 {
                p.push(j, 3, &[(3, 1.)]);
            }
        }
        p.finish(512, 5)
    }

    #[test]
    fn shared_sets_keep_sample_order_mixtures_and_gaps_in_all_tiers() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let dir = temp.path();
        let entries = [entry(dir, "og")?];
        let raw = calls();
        entries[0].save(&raw)?;
        let axis = Axis::from([("a", 0), ("b", 1), ("c", 2), ("d", 3)]);
        let load = |budget| {
            Views::load(
                &axis,
                Requests::from([
                    (Scope::Outer, vec!["a", "b", "c", "d"]),
                    (Scope::Inner(0), vec!["d", "b"]),
                    (Scope::Inner(1), vec!["b", "d"]),
                ]),
                &entries,
                dir,
                budget,
                |_| panic!("raw compositions available"),
            )
            .and_then(|(mut views, _)| {
                views.finish()?;
                Ok(views)
            })
        };
        let views = load(usize::MAX)?;
        assert_eq!(views.axes.len(), 2);
        assert_eq!(
            views.by_scope[&Scope::Inner(0)],
            views.by_scope[&Scope::Inner(1)]
        );
        let inner = views.by_scope[&Scope::Inner(0)];
        let outer = views.by_scope[&Scope::Outer];
        let compressed = views.chunks[0][inner].packed;
        assert!(compressed < views.chunks[0][inner].expanded);
        let limited = load(compressed)?;
        assert!(matches!(
            limited.chunks[0][inner].payload,
            Payload::Compressed(_)
        ));
        assert!(matches!(limited.chunks[0][outer].payload, Payload::Disk));
        let disk = load(0)?;
        assert!(
            disk.chunks[0]
                .iter()
                .all(|s| matches!(s.payload, Payload::Disk))
        );
        assert!(
            views.chunks[0]
                .iter()
                .all(|s| matches!(s.payload, Payload::Ready(_)))
        );
        for v in [&views, &limited, &disk] {
            let data = v
                .get(Scope::Outer)
                .unwrap()
                .map(|_, x| Ok(x.data.clone()))?;
            assert_eq!(data[0], raw.data);
            let pair = v.get(Scope::Inner(1)).unwrap();
            assert!(pair.index(0).is_err());
            assert_eq!((pair.index(1)?, pair.index(3)?), (0, 1));
            let actual = pair.map(|_, x| {
                let mut calls = Vec::new();
                x.visit(|s, i, c| calls.push((s, i, c.to_vec())))?;
                Ok(calls)
            })?;
            let mut expected = Vec::new();
            raw.visit(|s, i, c| {
                if i == 1 || i == 3 {
                    expected.push((s, i / 2, c.to_vec()))
                }
            })?;
            assert_eq!(actual[0], expected);
        }
        Ok(())
    }

    fn files(dir: &Path, prefix: &str) -> Vec<std::path::PathBuf> {
        fs::read_dir(dir)
            .unwrap()
            .flatten()
            .filter(|d| d.path().is_dir())
            .flat_map(|d| fs::read_dir(d.path()).unwrap().flatten())
            .filter(|p| p.file_name().to_string_lossy().starts_with(prefix))
            .map(|p| p.path())
            .collect()
    }

    #[test]
    fn cache_matches_input_and_axis_and_recovers_after_corruption() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let dir = temp.path();
        let axis = Axis::from([("a", 0), ("b", 1), ("c", 2), ("d", 3)]);
        let raw = calls();
        let entries = [entry(dir, "og")?];
        entries[0].save(&raw)?;
        let load = |entries: &[Entry], ids| {
            Views::load(
                &axis,
                Requests::from([(Scope::Outer, ids)]),
                entries,
                dir,
                0,
                |_| panic!("unexpected source read"),
            )
            .and_then(|(mut views, _)| {
                views.finish()?;
                Ok(views)
            })
        };
        let get = |views: &Views| {
            views
                .get(Scope::Outer)
                .unwrap()
                .map(|_, x| Ok(x.data.clone()))
        };
        let first = load(&entries, vec!["a", "b"])?;
        let expected = get(&first)?;
        let file = files(dir, "view-v1-").pop().unwrap();
        fs::write(&file, b"truncated")?;
        assert!(get(&first).is_err());
        assert_eq!(get(&load(&entries, vec!["b", "a"])?)?, expected);
        let other = get(&load(&entries, vec!["a", "d"])?)?;
        assert_ne!(other, expected);
        // A warm view stands alone even if the larger raw cache was evicted.
        fs::remove_file(files(dir, "sites-").pop().unwrap())?;
        assert_eq!(get(&load(&entries, vec!["a", "b"])?)?, expected);
        fs::write(dir.join("og"), "changed alignment")?;
        let entries = [entry(dir, "og")?];
        let changed = Projection::new(4).finish(1, 4);
        entries[0].save(&changed)?;
        assert_ne!(get(&load(&entries, vec!["a", "b"])?)?, expected);
        assert_eq!(files(dir, "view-v1-").len(), 3);
        Ok(())
    }

    #[test]
    fn late_miss_repairs_only_one_chunk_and_keeps_og_order() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let dir = temp.path();
        let axis = Axis::from([("a", 0)]);
        let entries = (0..=CHUNK)
            .map(|i| entry(dir, &format!("og{i}")))
            .collect::<Result<Vec<_>>>()?;
        for (i, e) in entries[..CHUNK].iter().enumerate() {
            e.save(&Projection::new(1).finish(i + 1, 1))?;
        }
        let (views, profiles) = Views::load(
            &axis,
            Requests::from([(Scope::Outer, vec!["a"]), (Scope::Inner(0), vec!["a"])]),
            &entries,
            dir,
            0,
            |part| {
                assert_eq!(part.len(), 1);
                part[0].save(&Projection::new(1).finish(CHUNK + 1, 1))
            },
        )?;
        assert_eq!(views.axes.len(), 1);
        assert_eq!(views.chunks.len(), 2);
        let seq = views
            .get(Scope::Outer)
            .unwrap()
            .map(|i, x| Ok((i, x.width)))?;
        for (i, (og, w)) in seq.into_iter().enumerate() {
            assert_eq!((og, w), (i, i + 1));
            assert_eq!(profiles[i].orthogroup, entries[i].og);
        }
        Ok(())
    }

    #[test]
    fn repeated_sets_share_the_budget_with_inputs_and_fall_back_per_og() -> Result<()> {
        use crate::amino::{SiteFilter, support::Plan};
        let tmp = tempfile::tempdir()?;
        let dir = tmp.path();
        let axis = Axis::from([("a", 0), ("b", 1)]);
        let entries = [entry(dir, "first")?, entry(dir, "second")?];
        let mut p = Projection::new(2);
        p.push(0, 0, &[(0, 1.)]);
        p.push(0, 1, &[(1, 1.)]);
        let raw = p.finish(2, 2);
        for entry in &entries {
            entry.save(&raw)?;
        }
        let groups = ["A".to_string(), "B".to_string()];
        let filter = SiteFilter::default();
        for (budget, repeated, expected) in [
            (0, true, 0),
            (15, true, 0),
            (16, true, 1),
            (32, true, 2),
            (128, true, 2),
            (128, false, 0),
        ] {
            let (mut views, _) = Views::load(
                &axis,
                Requests::from([
                    (Scope::Outer, vec!["a", "b"]),
                    (Scope::Inner(1), vec!["a", "b"]),
                ]),
                &entries,
                dir,
                budget,
                |_| panic!(),
            )?;
            let mut plan = Plan::new(groups.iter());
            plan.request(
                &views,
                Scope::Outer,
                0,
                false,
                groups.iter().zip(0..).map(|(g, i)| (g, i, false)),
                std::iter::once(groups.as_slice()),
            )?;
            if repeated {
                plan.request(
                    &views,
                    Scope::Inner(1),
                    1,
                    false,
                    groups.iter().zip(0..).map(|(g, i)| (g, i, false)),
                    std::iter::once(&groups[..1]),
                )?;
            }
            plan.prepare(&mut views, filter)?;
            views.finish()?;
            let used = views
                .chunks
                .iter()
                .flatten()
                .map(|s| match s.payload {
                    Payload::Disk => 0,
                    Payload::Compressed(_) => s.packed,
                    Payload::Ready(_) => s.expanded,
                })
                .sum::<usize>();
            assert_eq!(views.support_bytes, 16 * expected);
            assert!(views.support_bytes + used <= budget);
            let sel = plan.select(Scope::Outer, 0, &groups, 2, filter)?;
            for i in 0..2 {
                let sites = sel.as_ref().and_then(|s| s.sites(i)).map(Iterator::count);
                assert_eq!(sites, (i < expected).then_some(1));
            }
            if expected > 0 {
                let inner = plan
                    .select(Scope::Inner(1), 1, &groups[..1], 1, filter)?
                    .unwrap();
                assert_eq!(inner.sites(0).unwrap().count(), 0);
            }
            let restored = views
                .get(Scope::Outer)
                .unwrap()
                .map(|_, x| Ok(x.data.clone()))?;
            assert!(restored.iter().all(|data| *data == raw.data));
        }
        Ok(())
    }

    #[test]
    fn oversized_training_block_uses_direct_scan() -> Result<()> {
        use crate::amino::{SiteFilter, support::Plan};
        let names = (0..4096).map(|i| i.to_string()).collect::<Vec<_>>();
        let axis = names
            .iter()
            .enumerate()
            .map(|(i, s)| (s.as_str(), i as u32))
            .collect::<Axis<'_>>();
        let tmp = tempfile::tempdir()?;
        let entries = [entry(tmp.path(), "huge")?];
        entries[0].save(&Projection::new(names.len()).finish(1, names.len()))?;
        let (mut views, _) = Views::load(
            &axis,
            Requests::from([(Scope::Outer, names.iter().map(String::as_str).collect())]),
            &entries,
            tmp.path(),
            4096,
            |_| panic!(),
        )?;
        let groups = ["A".to_string()];
        let mut plan = Plan::new(groups.iter());
        let f = SiteFilter::default();
        plan.request(
            &views,
            Scope::Outer,
            0,
            false,
            (0..names.len()).map(|i| (&groups[0], i, false)),
            [groups.as_slice(); 2].into_iter(),
        )?;
        plan.prepare(&mut views, f)?;
        assert!(
            plan.select(Scope::Outer, 0, &groups, names.len(), f)?
                .is_none()
        );
        Ok(())
    }
}
