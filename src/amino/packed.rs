//! Column-oriented compositions. Missing cells have no payload. For each
//! site we choose the shortest of a list of row indices, a presence bitmap
//! or a dense byte column. Mixed cells carry the full f64 composition.
use super::input::Alignment;
use anyhow::{Context, Result, ensure};
use std::io::Read;

const MIXED: u8 = 20;
const MISSING: u8 = 21;
const TILE: usize = 128;
const DENSE: u8 = 0;
const BITMAP: u8 = 1;
const LIST: u8 = 2;

#[derive(Clone)]
pub struct Compositions {
    pub(crate) data: Vec<u8>,
    pub(crate) rows: usize,
    pub(crate) width: usize,
    pub(crate) records: usize,
}

#[derive(Default)]
struct Builder {
    indices: Vec<u32>,
    codes: Vec<u8>,
    extra: Vec<u8>,
}

impl Builder {
    fn add(&mut self, row: u32, code: u8) {
        self.indices.push(row);
        self.codes.push(code);
    }
    fn mixture(&mut self, row: u32, values: &mut [f64; 20], mut mask: u32) -> Result<()> {
        let count = mask.count_ones();
        if count == 0 {
            return Ok(());
        }
        if count == 1 {
            let i = mask.trailing_zeros();
            values[i as usize] = 0.;
            self.add(row, i as u8);
            return Ok(());
        }
        let total = values.iter().sum::<f64>();
        ensure!(total.is_finite(), "overflow in callable TPM sum");
        self.add(row, MIXED);
        self.extra.push(count as u8);
        while mask != 0 {
            let i = mask.trailing_zeros() as usize;
            let f = values[i] / total;
            ensure!(f > 0., "residue frequency underflow");
            self.extra.push(i as u8);
            self.extra.extend(f.to_le_bytes());
            values[i] = 0.;
            mask &= mask - 1;
        }
        Ok(())
    }
    fn write(&mut self, n: usize, out: &mut Vec<u8>) {
        let k = self.codes.len();
        let row_size = if n <= 65536 { 2 } else { 4 };
        let bitmap = n.div_ceil(8);
        let format = if n <= k + bitmap && n <= k * (1 + row_size) {
            DENSE
        } else if bitmap <= k * row_size {
            BITMAP
        } else {
            LIST
        };
        out.push(format);
        out.extend((k as u32).to_le_bytes());
        let start = out.len();
        if format == DENSE {
            out.resize(start + n, MISSING);
            for (&index, &code) in self.indices.iter().zip(&self.codes) {
                out[start + index as usize] = code;
            }
        } else {
            if format == BITMAP {
                out.resize(start + bitmap, 0);
                for &i in &self.indices {
                    out[start + i as usize / 8] |= 1 << (i % 8);
                }
            } else {
                for i in &self.indices {
                    out.extend_from_slice(&i.to_le_bytes()[..row_size]);
                }
            }
            out.extend_from_slice(&self.codes);
        }
        out.append(&mut self.extra);
        self.indices.clear();
        self.codes.clear();
    }
}

/// Repack a subsequence of calls in site and row order. Frequencies have
/// already been normalized, including residues unseen in a training split.
pub(super) struct Projection {
    rows: usize,
    next: usize,
    site: Builder,
    data: Vec<u8>,
}

impl Projection {
    pub fn new(rows: usize) -> Self {
        Self {
            rows,
            next: 0,
            site: Builder::default(),
            data: Vec::new(),
        }
    }

    fn advance(&mut self, pos: usize) {
        while self.next < pos {
            self.site.write(self.rows, &mut self.data);
            self.next += 1;
        }
    }

    pub fn push(&mut self, pos: usize, row: usize, call: &[(u8, f64)]) {
        self.advance(pos);
        debug_assert_eq!(self.next, pos);
        self.push_pending(row, call);
    }

    pub(super) fn push_pending(&mut self, row: usize, call: &[(u8, f64)]) {
        debug_assert!(row < self.rows);
        debug_assert!(self.site.indices.last().is_none_or(|&i| (i as usize) < row));
        if call.len() == 1 {
            self.site.add(row as u32, call[0].0);
        } else {
            self.site.add(row as u32, MIXED);
            self.site.extra.push(call.len() as u8);
            for &(a, v) in call {
                self.site.extra.push(a);
                self.site.extra.extend(v.to_le_bytes());
            }
        }
    }

    pub(super) fn offset(&self) -> usize {
        self.data.len()
    }

    /// Retain or discard the pending validation site after its training
    /// coverage and residue mask are known.
    pub(super) fn commit_site(&mut self, keep: bool) {
        if keep {
            self.advance(self.next + 1);
        } else {
            self.site.indices.clear();
            self.site.codes.clear();
            self.site.extra.clear();
        }
    }

    pub fn finish(mut self, width: usize, records: usize) -> Compositions {
        self.advance(width);
        self.data.shrink_to_fit();
        Compositions {
            rows: self.rows,
            width,
            records,
            data: self.data,
        }
    }
}

// Consume runs once, even if a gap spans several tiles.
struct Gene<'a> {
    row: u32,
    weight: f64,
    bytes: &'a [u8],
    skip: usize,
}
impl Gene<'_> {
    fn visit(&mut self, n: usize, mut f: impl FnMut(usize, u8)) {
        let mut pos = self.skip;
        while pos < n {
            let (&c, rest) = self.bytes.split_first().unwrap();
            self.bytes = rest;
            if c < 20 {
                f(pos, c)
            }
            pos += usize::from(c.saturating_sub(21)) + 1;
        }
        self.skip = pos - n;
    }
}

impl Compositions {
    pub(super) fn build(a: &Alignment, rows: usize, weights: Option<&[f64]>) -> Result<Self> {
        let mut genes = vec![];
        for (i, r) in a.records.iter().enumerate() {
            let weight = weights.map_or(1., |w| w[i]);
            if weight > 0. {
                genes.push(Gene {
                    row: r.row,
                    weight,
                    bytes: &r.codes,
                    skip: 0,
                });
            }
        }
        genes.sort_by_key(|g| g.row);
        let mut sites = Vec::from_iter((0..TILE).map(|_| Builder::default()));
        let mut values = [[0.; 20]; TILE];
        let mut states = [0u32; TILE];
        let mut data = vec![];
        for start in (0..a.width).step_by(TILE) {
            let n = TILE.min(a.width - start);
            for copies in genes.chunk_by_mut(|a, b| a.row == b.row) {
                let row = copies[0].row;
                if copies.len() == 1 {
                    copies[0].visit(n, |pos, c| sites[pos].add(row, c));
                } else {
                    for g in copies {
                        let weight = g.weight;
                        g.visit(n, |pos, c| {
                            values[pos][c as usize] += weight;
                            states[pos] |= 1 << c;
                        });
                    }
                    for j in 0..n {
                        sites[j].mixture(row, &mut values[j], states[j])?;
                        states[j] = 0;
                    }
                }
            }
            for site in &mut sites[..n] {
                site.write(rows, &mut data);
            }
        }
        Ok(Self {
            rows,
            width: a.width,
            records: a.records.len(),
            data,
        })
    }

    pub fn site_count(&self) -> usize {
        self.width
    }
    pub fn record_count(&self) -> usize {
        self.records
    }
    pub fn packed_bytes(&self) -> usize {
        self.data.len()
    }

    /// Visit observed samples in increasing row order at each zero-based site.
    /// A missing sample emits no call. Residues index ALPHABET.
    pub fn visit(&self, mut f: impl FnMut(usize, usize, &[(u8, f64)])) -> Result<()> {
        self.try_visit(|j, i, values| {
            f(j, i, values);
            Ok(())
        })
    }

    pub(super) fn try_visit(
        &self,
        mut f: impl FnMut(usize, usize, &[(u8, f64)]) -> Result<()>,
    ) -> Result<()> {
        self.visit_sites(&[], |_| true, &mut f)
    }

    // Only the in-process validation pack supplies offsets. Cached input
    // compositions always go through the complete, checked decoder.
    pub(super) fn visit_sites(
        &self,
        ends: &[usize],
        mut active: impl FnMut(usize) -> bool,
        mut f: impl FnMut(usize, usize, &[(u8, f64)]) -> Result<()>,
    ) -> Result<()> {
        ensure!(
            ends.is_empty() || ends.len() == self.width,
            "invalid site index"
        );
        let mut bytes = self.data.as_slice();
        let mut mix = [(0u8, 0.); 20];
        for site in 0..self.width {
            if !ends.is_empty() && !active(site) {
                bytes = self.data.get(ends[site]..).context("invalid site offset")?;
                continue;
            }
            self.decode_site(&mut bytes, &mut mix, |row, call| f(site, row, call))?;
        }
        ensure!(bytes.is_empty(), "trailing site data");
        Ok(())
    }

    // Offsets are local to this exact projected OG. This pass checks the
    // complete input before any indexed access, including excluded sites.
    pub(super) fn scan_offsets(
        &self,
        mut visit: impl FnMut(usize, usize, usize, &[(u8, f64)]),
    ) -> Result<()> {
        let mut bytes = self.data.as_slice();
        let mut mix = [(0u8, 0.); 20];
        for site in 0..self.width {
            let offset = self.data.len() - bytes.len();
            self.decode_site(&mut bytes, &mut mix, |row, call| {
                visit(site, offset, row, call);
                Ok(())
            })?;
        }
        ensure!(bytes.is_empty(), "trailing site data");
        Ok(())
    }

    pub(super) fn visit_selected(
        &self,
        sites: impl Iterator<Item = (usize, usize)>,
        mut visit: impl FnMut(usize, usize, &[(u8, f64)]),
    ) -> Result<()> {
        let mut mix = [(0u8, 0.); 20];
        for (site, offset) in sites {
            let mut bytes = self.data.get(offset..).context("invalid support offset")?;
            self.decode_site(&mut bytes, &mut mix, |row, call| {
                visit(site, row, call);
                Ok(())
            })?;
        }
        Ok(())
    }

    #[inline]
    fn decode_site(
        &self,
        bytes: &mut &[u8],
        mix: &mut [(u8, f64); 20],
        mut f: impl FnMut(usize, &[(u8, f64)]) -> Result<()>,
    ) -> Result<()> {
        let format = take(bytes, 1)?[0];
        let k = read_int(bytes)?;
        ensure!(k <= self.rows, "invalid sample count");
        let (indices, codes) = match format {
            DENSE => (None, take(bytes, self.rows)?),
            BITMAP => (Some(take(bytes, self.rows.div_ceil(8))?), take(bytes, k)?),
            LIST => (
                Some(take(bytes, k * if self.rows <= 65536 { 2 } else { 4 })?),
                take(bytes, k)?,
            ),
            _ => anyhow::bail!("unknown amino-acid storage format"),
        };
        let mut emit = |row: usize, c: u8| -> Result<()> {
            if c < 20 {
                f(row, &[(c, 1.)])?;
            } else {
                ensure!(c == MIXED, "bad residue tag");
                let n = take(bytes, 1)?[0] as usize;
                ensure!((2..=20).contains(&n), "bad mixture size");
                let mut total = 0.;
                let mut last = None;
                for entry in &mut mix[..n] {
                    let x = take(bytes, 9)?;
                    let v = f64::from_le_bytes(x[1..].try_into().unwrap());
                    ensure!(
                        x[0] < 20 && last.is_none_or(|i| i < x[0]) && v > 0.,
                        "bad mixture"
                    );
                    last = Some(x[0]);
                    *entry = (x[0], v);
                    total += v;
                }
                ensure!((total - 1.).abs() < 1e-12, "invalid frequency sum");
                f(row, &mix[..n])?;
            }
            Ok(())
        };
        match indices {
            None => {
                let mut seen = 0;
                for (i, &c) in codes.iter().enumerate() {
                    if c != MISSING {
                        emit(i, c)?;
                        seen += 1;
                    }
                }
                ensure!(seen == k, "bad dense count");
            }
            Some(mask) if format == BITMAP => {
                let mut seen = 0;
                for (i, &byte) in mask.iter().enumerate() {
                    let mut b = byte;
                    while b != 0 {
                        let row = 8 * i + b.trailing_zeros() as usize;
                        ensure!(row < self.rows && seen < k, "bad bitmap");
                        emit(row, codes[seen])?;
                        seen += 1;
                        b &= b - 1;
                    }
                }
                ensure!(seen == k, "bad bitmap count");
            }
            Some(mut list) => {
                let mut last = None;
                for &c in codes {
                    let row = if self.rows <= 65536 {
                        u16::from_le_bytes(take(&mut list, 2)?.try_into().unwrap()) as usize
                    } else {
                        read_int(&mut list)?
                    };
                    ensure!(
                        row < self.rows && last.is_none_or(|i| i < row),
                        "invalid row index"
                    );
                    last = Some(row);
                    emit(row, c)?;
                }
            }
        }
        Ok(())
    }
}

pub(super) fn take<'a>(b: &mut &'a [u8], n: usize) -> Result<&'a [u8]> {
    b.split_off(..n).context("short amino-acid cache")
}
pub(super) fn read_int(b: &mut &[u8]) -> Result<usize> {
    let mut n = [0; 4];
    b.read_exact(&mut n)?;
    Ok(u32::from_le_bytes(n) as usize)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn validation_index_skips_gaps_and_mixtures_between_active_sites() -> Result<()> {
        let mut p = Projection::new(64);
        let mut ends = Vec::new();
        let mix = [(0, 0.25), (1, 0.75)];
        for n in [64, 0, 1, 7, 63, 2, 0, 64] {
            for i in 0..n {
                if i % 3 == 0 {
                    p.push_pending(i, &mix);
                } else {
                    p.push_pending(i, &[(2, 1.)]);
                }
            }
            p.commit_site(true);
            ends.push(p.offset());
        }
        let x = p.finish(ends.len(), 64);
        for mask in 0..256 {
            let selected = |site: usize| mask & (1 << site) != 0;
            let mut expected = Vec::new();
            let mut actual = Vec::new();
            x.visit(|s, r, c| {
                if selected(s) {
                    expected.push((s, r, c.to_vec()))
                }
            })?;
            x.visit_sites(&ends, selected, |s, r, c| {
                actual.push((s, r, c.to_vec()));
                Ok(())
            })?;
            assert_eq!(actual, expected);
        }
        Ok(())
    }
}
