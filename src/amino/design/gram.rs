//! Training and cross Gram products in ordered, bounded groups of OGs.
use super::{AminoDesign, Index, NO_SINGLE, Segment};
use crate::matrix::Design;
use crate::selection::cache::Budget;
use anyhow::{Result, ensure};
use faer::{
    Accum, Mat, Par,
    linalg::matmul::{
        self,
        triangular::{
            self,
            BlockStructure::{Rectangular, TriangularLower},
        },
    },
};
use rayon::prelude::*;

pub struct Gram {
    pub train: Mat<f64>,
    pub validation: Mat<f64>,
    pub(crate) entry_bound: f64,
}

// Bound partial Gram matrices across workers and panel payload per worker.
// Group boundaries do not depend on thread count or validation data.
const PARTIAL_BYTES: usize = 160 << 20;
const PANEL_BYTES: usize = 64 << 20;
const GROUP_COLUMNS: usize = 24_000;

// Keep the short dense products for small folds. The sparse correction
// and the final triangular reduction both have a fixed setup cost.
pub(crate) const LARGE_GRAM: usize = 512;

impl Gram {
    fn zeros(n: usize, v: usize) -> Self {
        Self {
            train: Mat::zeros(n, n),
            validation: Mat::zeros(v, n),
            entry_bound: 1.,
        }
    }

    fn accumulate(&mut self, part: Self) {
        self.entry_bound = self.entry_bound.max(part.entry_bound);
        for j in 0..self.train.ncols() {
            for (a, &b) in self.train.col_as_slice_mut(j)[j..]
                .iter_mut()
                .zip(&part.train.col_as_slice(j)[j..])
            {
                *a += b;
            }
        }
        if self.validation.nrows() != 0 {
            self.validation += part.validation;
        }
    }

    // Entries for training precede validation. Never form a validation square.
    fn sparse_outer(&mut self, calls: &[(usize, f64)], train: usize, scale: f64) {
        let n = self.train.nrows();
        for (k, &(i, f)) in calls[..train].iter().enumerate() {
            let w = scale * scale * f;
            if n >= LARGE_GRAM {
                // Mixtures can follow single residues out of row order.
                // Keep writes in one column, fold the upper half once per group.
                let col = self.train.col_as_slice_mut(i);
                for &(j, g) in &calls[k..train] {
                    col[j] += w * g;
                }
            } else {
                for &(j, g) in &calls[..=k] {
                    self.train[(i.max(j), i.min(j))] += w * g;
                }
            }
            for &(j, g) in &calls[train..] {
                self.validation[(j - n, i)] += w * g;
            }
        }
    }
}

struct Panel {
    columns: Mat<f64>,
    used: usize,
    sign: f64,
}

impl Panel {
    fn new(rows: usize, capacity: usize, sign: f64) -> Self {
        Self {
            columns: Mat::zeros(rows, capacity),
            used: 0,
            sign,
        }
    }

    fn next(&mut self, gram: &mut Gram) -> &mut [f64] {
        if self.used == self.columns.ncols() {
            self.flush(gram);
        }
        self.used += 1;
        self.columns.col_as_slice_mut(self.used - 1)
    }

    fn flush(&mut self, gram: &mut Gram) {
        if self.used == 0 {
            return;
        }
        let (n, v) = (gram.train.nrows(), gram.validation.nrows());
        let panel = self.columns.as_ref().subcols(0, self.used);
        let x = panel.subrows(0, n);
        triangular::matmul(
            &mut gram.train,
            TriangularLower,
            Accum::Add,
            x,
            Rectangular,
            x.transpose(),
            Rectangular,
            self.sign,
            Par::Seq,
        );
        if v > 0 {
            matmul::matmul(
                &mut gram.validation,
                Accum::Add,
                panel.subrows(n, v),
                x.transpose(),
                self.sign,
                Par::Seq,
            );
        }
        self.used = 0;
    }
}

// Scratch for a single site. The last rows contain only validation mass
// supported by the training alphabet. Missing observations have zero mass.
struct SiteProduct {
    calls: [Vec<(usize, f64)>; 20],
    mass: Vec<f64>,
    projection: Vec<f64>,
    correction: Correction,
    positive: Panel,
    negative: Panel,
    anchor: Vec<f64>,
    diff: Vec<(usize, f64)>,
    b: Vec<f64>,
    width: usize,
}

impl SiteProduct {
    fn new(rows: usize, width: usize) -> Self {
        Self {
            calls: Default::default(),
            anchor: Vec::new(),
            diff: Vec::new(),
            b: vec![0.; rows],
            width: 0,
            mass: vec![0.; rows],
            projection: vec![0.; rows],
            correction: Correction::default(),
            positive: Panel::new(rows, width, 1.),
            negative: Panel::new(rows, (width / 2).max(1), -1.),
        }
    }

    fn push(&mut self, i: usize, a: u8, f: f64) {
        self.calls[a as usize].push((i, f));
        self.mass[i] += f;
    }

    fn site(&mut self, gram: &mut Gram, seg: &Segment, k: usize, held: &[(usize, u8, f64)]) {
        let site = &seg.sites[k];
        if site.scale == 0. {
            return;
        }
        let n = gram.train.nrows();
        gram.entry_bound = gram.entry_bound.max(site.scale);
        self.mass.fill(0.);
        for a in site.residues() {
            self.calls[a].clear();
        }
        for (i, &code) in seg.codes[k * n..(k + 1) * n].iter().enumerate() {
            if code != NO_SINGLE {
                self.push(i, code, 1.);
            }
        }
        seg.mixtures(k, |i, call| {
            for &(a, f) in call {
                self.push(i, a, f);
            }
        });
        let mut count = [0; 20];
        for a in site.residues() {
            count[a] = self.calls[a].len();
        }
        for &(i, a, f) in held {
            if site.mask & (1 << a) != 0 {
                self.push(n + i, a, f);
            }
        }
        self.product(gram, site, &seg.means[site.first..], count);
    }

    // F - m μᵀ is unchanged if we subtract m from one column of F
    // and 1 from the matching mean. The modal column then has support
    // only on rows with some mass in another residue.
    fn shift_modal(&mut self, a: usize, n: usize) -> usize {
        let column = &mut self.calls[a];
        for (v, m) in self.projection.iter_mut().zip(&self.mass) {
            *v = -*m;
        }
        for &(i, f) in column.iter() {
            self.projection[i] += f;
        }
        column.clear();
        column.extend(
            self.projection
                .iter()
                .copied()
                .enumerate()
                .filter(|&(_, f)| f != 0.),
        );
        column.partition_point(|&(i, _)| i < n)
    }

    fn product(&mut self, gram: &mut Gram, site: &Index, means: &[f64], mut count: [usize; 20]) {
        // The cutoff changes only the arithmetic. Use dense columns when
        // the two correction columns would cost as much as the sparse set.
        let n = gram.train.nrows();
        let cutoff = n / 5;
        let mut rare = 0u32;
        let mut support = 0;
        for a in site.residues().filter(|&a| count[a] <= cutoff) {
            rare |= 1_u32 << a;
            support += count[a];
        }
        if rare.count_ones() <= 2 {
            rare = 0;
        }

        let mut modal = None;
        let mut sparse_centering = false;
        if n >= LARGE_GRAM {
            let major = site.residues().max_by_key(|&a| count[a]).unwrap();
            let other: usize = site
                .residues()
                .filter(|&a| a != major)
                .map(|a| count[a])
                .sum();
            let shift = other <= cutoff;
            if shift {
                support = 2 * other;
            }
            if (shift || rare != 0) && self.correction.prepare(&self.mass, n, support) {
                sparse_centering = true;
                if shift {
                    modal = Some(major);
                    count[major] = self.shift_modal(major, n);
                    rare = site.mask;
                }
            }
        }
        let residues = || {
            site.residues()
                .zip(means.iter().copied())
                .map(|(a, mu)| (a, mu - f64::from(modal == Some(a))))
        };
        let squared: f64 = residues()
            .filter(|&(a, _)| rare & (1 << a) != 0)
            .map(|(_, mu)| mu * mu)
            .sum();
        if !sparse_centering && !squared.is_normal() {
            rare = 0;
        }
        if rare != 0 {
            self.projection.fill(0.);
        }
        for (a, mu) in residues() {
            let calls = &self.calls[a];
            if rare & (1 << a) == 0 {
                let col = self.positive.next(gram);
                for (z, &m) in col.iter_mut().zip(&self.mass) {
                    *z = -m * mu;
                }
                for &(i, f) in calls {
                    col[i] += f;
                }
                for z in col {
                    *z *= site.scale;
                }
            } else {
                gram.sparse_outer(calls, count[a], site.scale);
                for &(i, f) in calls {
                    self.projection[i] += mu * f;
                }
            }
        }
        if sparse_centering {
            self.correction
                .add(gram, &self.mass, &self.projection, site.scale, squared);
        } else if rare != 0 {
            // For the rare columns F with training means u and known mass m,
            // (F-muᵀ)(F-muᵀ)ᵀ = FFᵀ + (q-m||u||)(q-m||u||)ᵀ - qqᵀ,
            // where q = Fu/||u||. Apply the same identity to the held-out rows.
            let norm = squared.sqrt();
            let plus = self.positive.next(gram);
            let minus = self.negative.next(gram);
            for i in 0..self.mass.len() {
                let q = self.projection[i] / norm;
                plus[i] = (q - self.mass[i] * norm) * site.scale;
                minus[i] = q * site.scale;
            }
        }
    }
}

// For sparse F let d=m-1 and b=½||μ||² d-Fμ. Then the centered
// product is FFᵀ + dbᵀ + bdᵀ + 1cᵀ + c1ᵀ with c=b+½||μ||² m.
// Only d and b require site-level pair updates. Sum c across the group.
#[derive(Default)]
struct Correction {
    delta: Vec<(usize, f64)>,
    b: Vec<(usize, f64)>,
    offset: Vec<f64>,
}

impl Correction {
    fn prepare(&mut self, mass: &[f64], n: usize, support: usize) -> bool {
        self.delta.clear();
        self.delta.extend(
            mass.iter()
                .copied()
                .enumerate()
                .filter_map(|(i, m)| (m != 1.).then_some((i, m - 1.))),
        );
        // A training-only work estimate. Switch back to two dense
        // correction columns when the sparse product would be expensive.
        let d = self.delta.partition_point(|&(i, _)| i < n);
        d * (support + d) <= n * n / 18
    }

    fn add(&mut self, gram: &mut Gram, mass: &[f64], projection: &[f64], scale: f64, squared: f64) {
        let n = gram.train.nrows();
        let w = scale * scale;
        let h = 0.5 * squared;
        self.b.clear();
        self.offset.resize(mass.len(), 0.);
        for (i, &m) in mass.iter().enumerate() {
            let b = w * (h * (m - 1.) - projection[i]);
            self.offset[i] += b + w * h * m;
            if b != 0. {
                self.b.push((i, b));
            }
        }
        let (d, held_d) = self
            .delta
            .split_at(self.delta.partition_point(|&(i, _)| i < n));
        let (b, held_b) = self.b.split_at(self.b.partition_point(|&(i, _)| i < n));
        // The transpose is supplied by finish except for the diagonal.
        for &(i, f) in d {
            let col = gram.train.col_as_slice_mut(i);
            for &(j, g) in b {
                col[j] += f * g;
            }
            col[i] += f * w * (h * f - projection[i]);
            for &(j, g) in held_b {
                gram.validation[(j - n, i)] += f * g;
            }
        }
        for &(j, g) in b {
            for &(i, f) in held_d {
                gram.validation[(i - n, j)] += f * g;
            }
        }
    }

    fn finish(self, gram: &mut Gram) {
        let n = gram.train.nrows();
        for j in 0..n {
            for i in j + 1..n {
                gram.train[(i, j)] += gram.train[(j, i)];
            }
            if !self.offset.is_empty() {
                let v = self.offset[j];
                for (x, y) in gram.train.col_as_slice_mut(j)[j..]
                    .iter_mut()
                    .zip(&self.offset[j..])
                {
                    *x += v + y;
                }
                for (x, y) in gram
                    .validation
                    .col_as_slice_mut(j)
                    .iter_mut()
                    .zip(&self.offset[n..])
                {
                    *x += v + y;
                }
            }
        }
    }
}

impl AminoDesign<'_> {
    /// Return X Xᵀ and X_valid Xᵀ, sharing the training residue masks,
    /// means and scales across both products.
    pub fn gram(&self, validation: &[usize]) -> Result<Gram> {
        self.gram_with_common(validation, None, None)
    }
    pub(crate) fn gram_with_common(
        &self,
        validation: &[usize],
        cache: Option<&CommonGram>,
        budget: Option<&Budget>,
    ) -> Result<Gram> {
        if let Some(base) = cache {
            ensure!(
                self.rows() >= LARGE_GRAM
                    && self
                        .rows
                        .iter()
                        .chain(validation)
                        .all(|&r| base.ids.get(r).is_some_and(|&i| i != usize::MAX)),
                "incompatible common Gram axis"
            );
        }
        let slots = self.prediction_slots(validation)?;
        let (n, v) = (self.rows(), validation.len());
        let bytes = (n + v).saturating_mul(size_of::<f64>());
        let panel = (PANEL_BYTES / bytes.max(1) / 2).clamp(1, 2048);
        let part = n.saturating_mul(bytes).max(1);
        let limit = 8 * rayon::current_num_threads();
        // Large folds run one at a time. Borrow up to two extra batches
        // from unused tuning cache while computing this Gram matrix.
        // Holding the charge prevents parallel requests from overspending.
        let extra = if n >= LARGE_GRAM && PARTIAL_BYTES / part < limit {
            budget.and_then(|b| b.save((), 2 * PARTIAL_BYTES))
        } else {
            None
        };
        let capacity = if extra.is_some() {
            3 * PARTIAL_BYTES
        } else {
            PARTIAL_BYTES
        };
        let batch = (capacity / part).clamp(1, limit);
        let mut groups = Vec::new();
        let (mut start, mut cols) = (0, 0);
        for (i, seg) in self.segments.iter().enumerate() {
            cols += seg.means.len() - seg.zero_columns;
            if cols >= GROUP_COLUMNS {
                groups.push(&self.segments[start..=i]);
                start = i + 1;
                cols = 0;
            }
        }
        if cols > 0 {
            groups.push(&self.segments[start..]);
        }
        let mut out = Gram::zeros(n, v);
        for group in groups.chunks(batch) {
            let parts: Vec<_> = group
                .par_iter()
                .map(|segs| self.product(segs, &slots, v, panel, cache))
                .collect();
            for part in parts {
                out.accumulate(part?);
            }
        }
        for j in 0..n {
            for i in 0..j {
                out.train[(i, j)] = out.train[(j, i)];
            }
        }
        if let Some(b) = cache {
            // Raw products are shared only for uniform site weights. Apply the
            // current fold's RMS to both the raw term and its centering terms.
            let mut sites = self.segments.iter().flat_map(|s| &s.sites);
            let scale = sites.next().map_or(1., |s| s.scale);
            ensure!(
                sites.all(|s| s.scale == scale),
                "common Gram requires uniform site scales"
            );
            out.entry_bound = out.entry_bound.max(scale);
            let squared = scale * scale;
            for (j, &id) in self.rows.iter().enumerate() {
                let src = b.gram.train.col_as_slice(b.ids[id]);
                for (dst, &i) in out.train.col_as_slice_mut(j).iter_mut().zip(&self.rows) {
                    *dst += squared * src[b.ids[i]];
                }
                for (dst, &i) in out
                    .validation
                    .col_as_slice_mut(j)
                    .iter_mut()
                    .zip(validation)
                {
                    *dst += squared * src[b.ids[i]];
                }
            }
        }
        Ok(out)
    }

    fn product(
        &self,
        segs: &[Segment],
        slots: &[usize],
        v: usize,
        panel: usize,
        cache: Option<&CommonGram>,
    ) -> Result<Gram> {
        let n = self.rows();
        let mut out = Gram::zeros(n, v);
        let columns = segs
            .iter()
            .map(|s| s.means.len() - s.zero_columns)
            .sum::<usize>();
        let mut work = SiteProduct::new(n + v, panel.min(columns.max(1)));
        let mut held = Vec::new();
        for seg in segs {
            if seg.zero_columns == seg.means.len() {
                continue;
            }
            // Validation calls are in alignment order. Merge one site at a time.
            let mut k = 0;
            let mut kept = cache.map_or(&[][..], |b| b.kept[seg.og].as_slice());
            let mut apply = |k: usize, held: &[(usize, u8, f64)]| {
                if kept.first() == Some(&seg.sites[k].position) {
                    kept = &kept[1..];
                    work.recenter(&mut out, seg, k, held);
                } else {
                    work.site(&mut out, seg, k, held);
                }
            };
            if v > 0 {
                self.visit_validation(
                    seg,
                    slots,
                    // Packed validation can skip the entire byte range for a zero-weight site.
                    |site| site.scale != 0.,
                    |pos, i, call| {
                        while k < seg.sites.len() && seg.sites[k].position < pos {
                            apply(k, &held);
                            held.clear();
                            k += 1;
                        }
                        // Raw calls have no offset index. Avoid buffering them at zero weight.
                        if k < seg.sites.len()
                            && seg.sites[k].position == pos
                            && seg.sites[k].scale != 0.
                        {
                            held.extend(call.iter().map(|&(a, f)| (i, a, f)));
                        }
                    },
                )?;
            }
            while k < seg.sites.len() {
                apply(k, &held);
                held.clear();
                k += 1;
            }
            ensure!(kept.is_empty(), "missing common site in fold");
            work.drain(&mut out);
        }
        work.positive.flush(&mut out);
        work.negative.flush(&mut out);
        if n >= LARGE_GRAM {
            work.correction.finish(&mut out);
        }
        Ok(out)
    }
}
impl Gram {
    pub(crate) fn bytes(&self) -> usize {
        use crate::selection::cache::matrix;
        matrix(&self.train) + matrix(&self.validation)
    }
}

pub(crate) struct CommonGram {
    ids: Vec<usize>,
    gram: Gram,
    kept: Vec<Vec<usize>>,
}
impl AminoDesign<'_> {
    // Only the raw frequency products are common. Set the means to zero
    // and omit every site without a support guarantee across all folds.
    pub(crate) fn raw_gram(mut self, kept: Vec<Vec<usize>>) -> Result<CommonGram> {
        let mut ids = vec![usize::MAX; self.store.samples.len()];
        for (i, &row) in self.rows.iter().enumerate() {
            ids[row] = i
        }
        for seg in &mut self.segments {
            let mut keys = kept[seg.og].as_slice();
            seg.means.fill(0.);
            for site in &mut seg.sites {
                if keys.first() == Some(&site.position) {
                    keys = &keys[1..];
                } else {
                    site.scale = 0.;
                    seg.zero_columns += site.mask.count_ones() as usize;
                }
            }
            ensure!(keys.is_empty(), "missing common site in raw Gram");
        }
        let gram = self.gram(&[])?;
        Ok(CommonGram { ids, gram, kept })
    }
}
impl SiteProduct {
    // For training-supported mass m, X=F−mμᵀ. After reusing FFᵀ,
    // add mbᵀ+bmᵀ with b=m||μ||²/2−Fμ. Novel validation states never
    // match a training residue, and are excluded from both m and Fμ.
    fn recenter(&mut self, gram: &mut Gram, seg: &Segment, k: usize, held: &[(usize, u8, f64)]) {
        let site = &seg.sites[k];
        let n = gram.train.nrows();
        let mut mu = [0.; 21];
        let mut sq = 0.;
        for (a, &v) in site.residues().zip(&seg.means[site.first..]) {
            mu[a] = v;
            sq += v * v;
        }

        for ((m, q), &code) in self.mass[..n]
            .iter_mut()
            .zip(&mut self.projection)
            .zip(&seg.codes[k * n..(k + 1) * n])
        {
            *m = f64::from(code != NO_SINGLE);
            *q = mu[code as usize];
        }
        seg.mixtures(k, |i, call| {
            for &(a, f) in call {
                self.mass[i] += f;
                self.projection[i] += f * mu[a as usize];
            }
        });
        self.mass[n..].fill(0.);
        self.projection[n..].fill(0.);
        for &(i, a, f) in held {
            if site.mask & (1 << a) != 0 {
                self.mass[n + i] += f;
                self.projection[n + i] += f * mu[a as usize];
            }
        }
        // Reuse a mask until the sparse deviation costs more than a dense product.
        // m = anchor + δ. Accumulate b for the shared anchor and
        // update the sparse δ terms immediately. finish folds in the
        // transpose, except for the diagonal and held-out rows.
        self.diff.clear();
        if self.width > 0 {
            for (i, (&x, &y)) in self.mass.iter().zip(&self.anchor).enumerate() {
                if x != y {
                    self.diff.push((i, x - y));
                    if self.diff.len() > 8 {
                        self.drain(gram);
                        break;
                    }
                }
            }
        }
        if self.width == 0 {
            self.anchor.clone_from(&self.mass);
            self.diff.clear();
        }
        self.width += 1;
        let h = 0.5 * sq;
        let squared = site.scale * site.scale;
        for ((b, z), &m) in self.b.iter_mut().zip(&mut self.projection).zip(&self.mass) {
            *z = squared * (h * m - *z);
            *b += *z;
        }
        for &(i, f) in &self.diff {
            if i < n {
                let col = gram.train.col_as_slice_mut(i);
                for (out, &b) in col.iter_mut().zip(&self.projection) {
                    *out += f * b;
                }
                col[i] += f * self.projection[i];
                for (out, &b) in gram
                    .validation
                    .col_as_slice_mut(i)
                    .iter_mut()
                    .zip(&self.projection[n..])
                {
                    *out += f * b;
                }
            } else {
                for (j, &b) in self.projection[..n].iter().enumerate() {
                    gram.validation[(i - n, j)] += f * b;
                }
            }
        }
    }
    // A sum and difference of two rank-one products supplies the
    // symmetric anchor update. Balance their magnitudes by group size.
    fn drain(&mut self, gram: &mut Gram) {
        if self.width == 0 {
            return;
        }
        let scale = (0.5 * self.width as f64).sqrt();
        let inv = 0.5 / scale;
        let plus = self.positive.next(gram);
        let minus = self.negative.next(gram);
        for i in 0..self.b.len() {
            let m = self.anchor[i] * scale;
            let b = self.b[i] * inv;
            plus[i] = m + b;
            minus[i] = m - b;
        }
        self.b.fill(0.);
        self.width = 0;
    }
}

impl CommonGram {
    pub(crate) fn bytes(&self) -> usize {
        use crate::selection::cache::allocation;
        self.gram.bytes()
            + allocation(&self.ids)
            + allocation(&self.kept)
            + self.kept.iter().map(allocation).sum::<usize>()
    }
}
#[test]
fn zero_weight_gaps_leave_packed_validation_aligned() -> Result<()> {
    use crate::amino::Store;
    use std::fs;
    let d = tempfile::tempdir()?;
    let p = d.path();
    fs::create_dir(p.join("og"))?;
    fs::write(p.join("meta.tsv"), "id\na\nb\nc\nd\ne\n")?;
    fs::write(
        p.join("og/X.fa"),
        ">a\nAAAAA\n>b\nCCCCC\n>c\nACACA\n>d_1\nAACCA\n>d_2\nCCAAC\n>e\nA-CTC\n",
    )?;
    fs::write(
        p.join("data.yml"),
        "dataset:\n  metadata: {path: meta.tsv, sample_id_col: id}\n  amino_acid: {alignment_dir: og, aggregation: aa_frequency}\n",
    )?;
    let store = Store::open(&p.join("data.yml"))?;
    let groups = [vec![0, 1, 2]];
    let mut raw = AminoDesign::build(&store, &groups, Default::default())?;
    let mut packed =
        AminoDesign::for_fold(&store, &groups, Default::default(), &[3, 4], None, None)?;
    for design in [&mut raw, &mut packed] {
        let seg = &mut design.segments[0];
        assert_eq!(seg.sites.len(), 5);
        for k in [0, 2, 4] {
            seg.sites[k].scale = 0.;
            seg.zero_columns += seg.sites[k].mask.count_ones() as usize;
        }
    }
    let rows = [4, 3];
    let expected = raw.gram(&rows)?;
    let actual = packed.gram(&rows)?;
    assert_eq!(expected.train, actual.train);
    assert_eq!(expected.validation, actual.validation);
    // e has a gap and an unseen state at the two retained sites. d has mixtures.
    assert!((0..3).all(|j| actual.validation[(0, j)] == 0.));
    assert!((0..3).any(|j| actual.validation[(1, j)] != 0.));
    Ok(())
}

#[test]
fn panel_edges_inside_sites_preserve_training_and_validation_products() {
    use crate::amino::Store;
    use std::fs;
    let d = tempfile::tempdir().unwrap();
    let p = d.path();
    fs::create_dir(p.join("og")).unwrap();
    fs::write(p.join("meta.tsv"), "id\na\nb\nc\nd\n").unwrap();
    fs::write(
        p.join("og/X.fa"),
        ">a\nAA\n>b\nCG\n>c\nDG\n>d_1\nAA\n>d_2\nTT\n",
    )
    .unwrap();
    fs::write(p.join("data.yml"),"dataset:\n  metadata: {path: meta.tsv, sample_id_col: id}\n  amino_acid: {alignment_dir: og, aggregation: aa_frequency}\n").unwrap();
    let store = Store::open(&p.join("data.yml")).unwrap();
    let x = AminoDesign::build(&store, &[vec![0, 1, 2]], Default::default()).unwrap();
    let slots = x.prediction_slots(&[3]).unwrap();
    let product = |size| x.product(&x.segments, &slots, 1, size, None).unwrap();
    let full = product(5);
    for size in 1..5 {
        let b = product(size);
        for j in 0..3 {
            for i in j..3 {
                assert!((full.train[(i, j)] - b.train[(i, j)]).abs() < 1e-14);
            }
            assert!((full.validation[(0, j)] - b.validation[(0, j)]).abs() < 1e-14);
        }
    }
}

#[test]
fn large_gram_matches_centered_columns_for_modal_mixed_and_missing_rows() {
    // Exercise modal, rare-only and dense correction sites in one group.
    // The held-out samples include partial and entirely unrecognized calls.
    let n = LARGE_GRAM;
    for v in [0, 7] {
        let mut gram = Gram::zeros(n, v);
        let mut work = SiteProduct::new(n + v, 2);
        let mut explicit = Mat::<f64>::zeros(n + v, 18);
        for k in 0..3 {
            let site = Index {
                position: k,
                scale: 0.25 * (k + 1) as f64,
                first: 0,
                extra: 0,
                mask: 63,
            };
            let mut means = [0.; 6];
            let mut count = [0; 20];
            work.mass.fill(0.);
            for calls in &mut work.calls {
                calls.clear();
            }
            // Reverse order in each partition to exercise both triangles.
            for i in (0..n).rev().chain((n..n + v).rev()) {
                if (k == 2 && i % 4 == 0) || i % 67 == 0 || i == n {
                    continue;
                }
                let a = if i % 17 == 0 {
                    2 + i % 4
                } else if k == 0 {
                    0
                } else {
                    i % 2
                };
                let m = if i >= n { 0.6 } else { 1. };
                let mut push = |a: usize, f: f64| {
                    work.push(i, a as u8, f);
                    explicit[(i, 6 * k + a)] = f;
                    if i < n {
                        count[a] += 1;
                        means[a] += f;
                    }
                };
                if i % 31 == 0 {
                    push(a, 0.7 * m);
                    push((a + 1) % 6, 0.3 * m);
                } else {
                    push(a, m);
                }
            }
            let sum = work.mass[..n].iter().sum::<f64>();
            for (a, mu) in means.iter_mut().enumerate() {
                *mu /= sum;
                for i in 0..n + v {
                    let x = &mut explicit[(i, 6 * k + a)];
                    *x = (*x - work.mass[i] * *mu) * site.scale;
                }
            }
            let before = work.correction.offset.clone();
            work.product(&mut gram, &site, &means, count);
            assert_eq!(work.correction.offset == before, k == 2);
            if k == 0 {
                assert!(work.calls[0].len() < n / 5);
            }
        }
        work.positive.flush(&mut gram);
        work.negative.flush(&mut gram);
        work.correction.finish(&mut gram);
        let full = &explicit * explicit.transpose();
        for j in 0..n {
            for i in j..n + v {
                let observed = if i < n {
                    gram.train[(i, j)]
                } else {
                    gram.validation[(i - n, j)]
                };
                assert!((observed - full[(i, j)]).abs() < 1e-12, "row {i}, col {j}");
            }
        }
    }
}

#[test]
fn cached_products_follow_training_masks_means_and_row_order() -> Result<()> {
    use crate::amino::Store;
    use crate::matrix::ColumnDesign;
    use std::fs;
    let d = tempfile::tempdir()?;
    let p = d.path();
    fs::create_dir(p.join("og"))?;
    let n = LARGE_GRAM + 4;
    let mut meta = String::from("id\n");
    let mut fasta = String::new();
    for i in 0..n {
        meta.push_str(&format!("s{i}\n"));
        // Several similar missingness patterns, a dense change, mixtures,
        // and an allele observed only in held-out samples.
        let mut calls = String::new();
        for k in 0..10 {
            let a = if (i + k) % 211 == 0 || (k == 5 && i % 9 == 0) {
                '-'
            } else if i >= LARGE_GRAM && k % 2 == 0 {
                'W'
            } else if i % 23 == 0 || (k % 3 == 1 && i % 2 == 0) {
                'C'
            } else {
                'A'
            };
            calls.push(a);
        }
        if i % 53 == 0 || i == LARGE_GRAM {
            fasta.push_str(&format!(">s{i}_1\n{calls}\n>s{i}_2\nAAAAACAAAA\n"));
        } else {
            fasta.push_str(&format!(">s{i}\n{calls}\n"));
        }
    }
    fs::write(p.join("meta.tsv"), meta)?;
    fs::write(p.join("og/test.fa"), fasta)?;
    fs::write(
        p.join("cfg.yml"),
        "dataset:\n  metadata: {path: meta.tsv, sample_id_col: id}\n  amino_acid: {alignment_dir: og, aggregation: aa_frequency}\n",
    )?;
    let store = Store::open(&p.join("cfg.yml"))?;
    let full = AminoDesign::build(&store, &[(0..n).collect()], Default::default())?;
    let base = full.raw_gram(vec![vec![0, 1, 2, 3, 4, 5, 6, 8, 9]])?;
    let held = [n - 1, n - 3, n - 2, n - 4];
    let train = [(0..170).rev().collect(), (170..LARGE_GRAM).rev().collect()];
    let mut x = AminoDesign::for_fold(&store, &train, Default::default(), &held, None, None)?;
    let weights: Vec<_> = (0..x.rows()).map(|i| 1. + (i % 7) as f64).collect();
    // The common raw product precedes fold-local filtering, centering and RMS.
    x.set_weighting(super::Weighting::None, &vec![false; x.rows()], &weights)?;
    let scale = x.feature(0).scale;
    assert!((scale - 1.).abs() > 1e-3);
    let direct = x.gram(&held)?;
    let reused = x.gram_with_common(&held, Some(&base), Some(&Budget::new(3 * PARTIAL_BYTES)))?;
    for (a, b) in [
        (&direct.train, &reused.train),
        (&direct.validation, &reused.validation),
    ] {
        for j in 0..a.ncols() {
            for (&v, &w) in a.col_as_slice(j).iter().zip(b.col_as_slice(j)) {
                assert!((v - w).abs() < 1e-11, "{v} != {w}");
            }
        }
    }

    let r: Vec<_> = (0..x.rows()).map(|i| (i as f64).sin()).collect();
    let other: Vec<_> = r.iter().rev().copied().collect();
    let correlations = |x: &AminoDesign<'_>| {
        let mut out = Vec::new();
        x.visit_correlations(&r, &other, |j, g, h| {
            assert_eq!(j, out.len());
            out.push((g, h));
        });
        out
    };
    let direct = correlations(&x);
    x.prepare_sparse(&weights, true);
    assert!(x.segments[0].modal.bytes() > 0);
    assert_eq!(direct, correlations(&x));
    let screened = |cutoff: f64, working: &[usize]| {
        let mut compact = Vec::new();
        let omitted = x.visit_screened(
            crate::matrix::GradientScan {
                lasso_cutoff: None,
                r: &r,
                dual: &other,
                cutoff,
                working,
                history: &mut Default::default(),
            },
            |j, g, h| compact.push((j, g, h)),
        );
        assert_eq!(compact.len() + omitted, direct.len());
        compact
    };
    let initial: Vec<_> = direct
        .iter()
        .enumerate()
        .map(|(j, &(g, h))| (j, g, h))
        .collect();
    assert_eq!(screened(0., &[]), initial);
    let compact = screened(1e-200, &[]);
    for &(j, u, v) in &compact {
        let (g, h) = direct[j];
        assert!((g - u).abs() < 1e-11 && (h - v).abs() < 1e-11);
        let (s, local) = x.locate(j);
        let (k, _) = s.find(local);
        let norm = x
            .column(j)
            .iter()
            .zip(&x.norm_weights)
            .map(|(z, w)| z * z * w)
            .sum::<f64>()
            .sqrt();
        assert!(norm <= s.norms[k] * scale);
    }
    let working = [1, 4];
    let active = screened(1e4, &working);
    for j in working {
        assert!(active.iter().any(|t| t.0 == j));
    }
    assert!(!active.iter().any(|t| t.0 > 8));
    Ok(())
}
