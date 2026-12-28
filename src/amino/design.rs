//! Compact training view. Each retained site has one byte per training
//! sample plus an exact side stream for mixtures. Expand only the working
//! set for sparse solvers or bounded panels for Gram products.
mod build;
pub(super) mod bundle;
pub(super) mod gram;
mod scan;
pub(super) use build::Layout;
use build::Writer;
pub use gram::Gram;
pub(super) mod importance;
use super::{
    ALPHABET, Compositions, Store,
    packed::Projection,
    transform::{Block, BlockPlan, Partition, Site, SiteFilter},
    views::View,
};
use crate::matrix::{ColumnDesign, Design};
use anyhow::{Result, ensure};
use rayon::prelude::*;

mod weighting;
pub use weighting::Weighting;

const NO_SINGLE: u8 = 20;

struct Index {
    scale: f64,
    position: usize,
    mask: u32,
    first: usize,
    extra: usize,
}
impl Index {
    fn site(&self, means: &[f64]) -> Site {
        let mut values = [0.; 20];
        for (a, &mu) in self.residues().zip(&means[self.first..]) {
            values[a] = mu;
        }
        Site {
            position: self.position,
            observed: 0,
            known: self.mask,
            means: values,
        }
    }

    fn residues(&self) -> impl Iterator<Item = usize> {
        let mut bits = self.mask;
        std::iter::from_fn(move || {
            if bits == 0 {
                return None;
            }
            let a = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            Some(a)
        })
    }
}

struct Segment {
    og: usize,
    first: usize,
    sites: Vec<Index>,
    means: Vec<f64>,
    codes: Vec<u8>,
    extra: Vec<u8>,
    validation: Option<Compositions>,
    validation_ends: Vec<usize>,
    zero_columns: usize,
    norms: Vec<f64>,
    // Consumed immediately by set_weighting for site_cross-only arms.
    cross_scores: Vec<f64>,
    modal: scan::Modal,
}

impl Segment {
    fn record(column: &mut [u8], mixtures: &mut Vec<u8>, i: usize, call: &[(u8, f64)]) {
        if call.len() == 1 {
            column[i] = call[0].0;
        } else {
            mixtures.extend_from_slice(&(i as u32).to_le_bytes());
            mixtures.push(call.len() as u8);
            for &(a, v) in call {
                mixtures.push(a);
                mixtures.extend_from_slice(&v.to_le_bytes());
            }
        }
    }

    fn retained_bytes(&self) -> usize {
        use crate::selection::cache::allocation;
        allocation(&self.sites)
            + allocation(&self.means)
            + allocation(&self.codes)
            + allocation(&self.extra)
            + allocation(&self.validation_ends)
            + allocation(&self.norms)
            + allocation(&self.cross_scores)
            + self.modal.bytes()
            + self.validation.as_ref().map_or(0, |v| allocation(&v.data))
    }

    fn build(
        og: usize,
        x: &Compositions,
        plan: &BlockPlan,
        local: &[usize],
        membership: &[usize],
        held: usize,
        selection: Option<&super::support::Selection<'_>>,
    ) -> Result<Self> {
        let n = membership.len();
        if let Some(summary) = selection.and_then(|s| s.summaries(og)) {
            let mut writer = Writer::new(og, local, n, held, summary);
            while let Some(site) = writer.next() {
                writer.decode(x, site)?;
            }
            return Ok(writer.finish(x));
        }
        let mut sites = Vec::new();
        let mut means = Vec::new();
        let mut codes = Vec::new();
        let mut extra = Vec::new();
        let mut validation_ends = Vec::new();
        let mut validation = (held > 0).then(|| Projection::new(held));

        // Buffer just one site. Training and validation can occur in any
        // order within it, but only training calls contribute to the filter.
        let mut blocks = vec![Block::default(); membership[n - 1] + 1];
        let mut column = vec![NO_SINGLE; n];
        let mut mixtures = Vec::new();
        let mut position = None;
        let mut flush = |pos,
                         blocks: &mut [Block],
                         column: &mut [u8],
                         mixtures: &mut Vec<u8>,
                         validation: &mut Option<Projection>| {
            let retained = plan.training_site(pos, blocks);
            if let Some(v) = validation {
                v.commit_site(retained.is_some());
                if retained.is_some() {
                    validation_ends.push(v.offset());
                }
            }
            if let Some(s) = retained {
                sites.push(Index {
                    scale: 1.,
                    position: pos,
                    mask: s.known,
                    first: means.len(),
                    extra: extra.len(),
                });
                means.extend(s.residues().map(|a| s.means[a]));
                codes.extend_from_slice(column);
                extra.append(mixtures);
            }
            blocks.fill(Block::default());
            column.fill(NO_SINGLE);
            mixtures.clear();
        };
        let mut add = |j: usize, row: usize, call: &[(u8, f64)]| {
            let i = local[row];
            if i == usize::MAX {
                return;
            }
            if position != Some(j) {
                if let Some(pos) = position {
                    flush(
                        pos,
                        &mut blocks,
                        &mut column,
                        &mut mixtures,
                        &mut validation,
                    );
                }
                position = Some(j);
            }
            if i >= n {
                validation.as_mut().unwrap().push_pending(i - n, call);
                return;
            }
            blocks[membership[i]].push(call);
            Self::record(&mut column, &mut mixtures, i, call);
        };
        if let Some(sites) = selection.and_then(|s| s.sites(og)) {
            x.visit_selected(sites, &mut add)?;
        } else {
            x.visit(&mut add)?;
        }
        if let Some(pos) = position {
            flush(
                pos,
                &mut blocks,
                &mut column,
                &mut mixtures,
                &mut validation,
            );
        }
        Ok(Self {
            og,
            first: 0,
            validation_ends,
            validation: validation.map(|v| v.finish(sites.len(), x.records)),
            sites,
            means,
            codes,
            extra,
            zero_columns: 0,
            norms: vec![],
            cross_scores: vec![],
            modal: Default::default(),
        })
    }

    fn find(&self, local: usize) -> (usize, usize) {
        let k = self.sites.partition_point(|s| s.first <= local) - 1;
        let s = &self.sites[k];
        (k, s.residues().nth(local - s.first).unwrap())
    }

    fn mixtures(&self, k: usize, mut visit: impl FnMut(usize, &[(u8, f64)])) {
        let end = self.sites.get(k + 1).map_or(self.extra.len(), |s| s.extra);
        let mut bytes = &self.extra[self.sites[k].extra..end];
        let mut values = [(0, 0.); 20];
        while !bytes.is_empty() {
            let i = u32::from_le_bytes(bytes[..4].try_into().unwrap()) as usize;
            let count = bytes[4] as usize;
            bytes = &bytes[5..];
            for x in &mut values[..count] {
                *x = (
                    bytes[0],
                    f64::from_le_bytes(bytes[1..9].try_into().unwrap()),
                );
                bytes = &bytes[9..];
            }
            visit(i, &values[..count]);
        }
    }

    fn fill_column(&self, j: usize, col: &mut [f64]) {
        let n = col.len();
        let (k, a) = self.find(j);
        let mean = self.means[j];
        let scale = self.sites[k].scale;
        for (value, &c) in col.iter_mut().zip(&self.codes[k * n..(k + 1) * n]) {
            *value = if c == NO_SINGLE {
                0.
            } else {
                (f64::from(c as usize == a) - mean) * scale
            };
        }
        self.mixtures(k, |i, call| {
            let mut mass = 0.;
            let mut freq = 0.;
            for &(c, v) in call {
                mass += v;
                if c as usize == a {
                    freq = v;
                }
            }
            col[i] = (freq - mass * mean) * scale;
        });
    }
}

/// Columns are ordered by OG, one-based alignment position and ALPHABET.
pub struct AminoDesign<'a> {
    store: &'a Store,
    segments: Vec<Segment>,
    rows: Vec<usize>,
    held: Vec<usize>,
    membership: Vec<usize>,
    features: usize,
    norm_weights: Vec<f64>,
}

pub struct Feature<'a> {
    pub orthogroup: &'a str,
    pub position: usize,
    pub residue: char,
    pub mean: f64,
    pub scale: f64,
}

impl<'a> AminoDesign<'a> {
    pub(super) fn retained_ogs(&self) -> impl Iterator<Item = usize> + '_ {
        self.segments.iter().map(|seg| seg.og)
    }
    pub(super) fn og_name(&self, i: usize) -> &str {
        &self.store.profiles[i].orthogroup
    }

    /// Groups contain training rows only. Labels and weights follow the
    /// concatenated group order returned by sample_rows().
    pub fn build(store: &'a Store, groups: &[Vec<usize>], filter: SiteFilter) -> Result<Self> {
        Self::for_fold(store, groups, filter, &[], None, None)
    }

    pub(super) fn for_fold(
        store: &'a Store,
        groups: &[Vec<usize>],
        filter: SiteFilter,
        validation: &[usize],
        view: Option<View<'_>>,
        selection: Option<super::support::Selection<'_>>,
    ) -> Result<Self> {
        let layout = Layout::new(store, groups, filter, validation, view, selection)?;
        let segments = if let Some(v) = view {
            v.map(|og, x| layout.build(og, x))?
        } else {
            (0..store.profiles.len())
                .into_par_iter()
                .map(|og| layout.build(og, &store.read(og)?))
                .collect::<Result<Vec<_>>>()?
        };
        Ok(layout.finish(store, segments))
    }

    pub fn sample_rows(&self) -> &[usize] {
        &self.rows
    }
    pub fn site_count(&self) -> usize {
        self.segments.iter().map(|s| s.sites.len()).sum()
    }
    pub(crate) fn retained_bytes(&self) -> usize {
        use crate::selection::cache::allocation;
        allocation(&self.segments)
            + allocation(&self.rows)
            + allocation(&self.held)
            + allocation(&self.membership)
            + allocation(&self.norm_weights)
            + self
                .segments
                .iter()
                .map(Segment::retained_bytes)
                .sum::<usize>()
    }

    pub fn packed_bytes(&self) -> usize {
        self.segments
            .iter()
            .map(|s| {
                s.codes.len()
                    + s.extra.len()
                    + 8 * s.means.len()
                    + size_of::<Index>() * s.sites.len()
            })
            .sum()
    }
    fn locate(&self, j: usize) -> (&Segment, usize) {
        assert!(j < self.features);
        let k = self.segments.partition_point(|s| s.first <= j) - 1;
        let s = &self.segments[k];
        (s, j - s.first)
    }
    pub fn feature(&self, j: usize) -> Feature<'_> {
        let (s, local) = self.locate(j);
        let (k, a) = s.find(local);
        Feature {
            orthogroup: &self.store.profiles[s.og].orthogroup,
            position: s.sites[k].position + 1,
            residue: ALPHABET[a] as char,
            mean: s.means[local],
            scale: s.sites[k].scale,
        }
    }

    fn prediction_slots(&self, rows: &[usize]) -> Result<Vec<usize>> {
        let mut slots = vec![usize::MAX; self.store.samples.len()];
        for (i, &row) in rows.iter().enumerate() {
            ensure!(
                row < slots.len() && slots[row] == usize::MAX,
                "invalid prediction row"
            );
            slots[row] = i;
        }
        if !self.held.is_empty() {
            ensure!(
                self.held.len() == rows.len() && self.held.iter().all(|&r| slots[r] != usize::MAX),
                "validation rows differ from the prepared fold"
            );
        }
        Ok(slots)
    }

    fn visit_validation(
        &self,
        seg: &Segment,
        slots: &[usize],
        active: impl Fn(&Index) -> bool,
        mut f: impl FnMut(usize, usize, &[(u8, f64)]),
    ) -> Result<()> {
        if let Some(x) = &seg.validation {
            x.visit_sites(
                &seg.validation_ends,
                |k| active(&seg.sites[k]),
                |site, row, call| {
                    f(seg.sites[site].position, slots[self.held[row]], call);
                    Ok(())
                },
            )
        } else {
            self.store.read(seg.og)?.visit(|pos, row, call| {
                let i = slots[row];
                if i != usize::MAX {
                    f(pos, i, call);
                }
            })
        }
    }

    /// Project only the sites used by this model. All training-supported
    /// states at a selected site contribute to its known mass, even when
    /// their own slopes are zero.
    pub fn logits(
        &self,
        rows: &[usize],
        intercept: f64,
        coefficients: &[(usize, f64)],
    ) -> Result<Vec<f64>> {
        use std::collections::BTreeMap;
        let slots = self.prediction_slots(rows)?;
        let mut z = vec![intercept; rows.len()];
        let mut active = BTreeMap::new();
        for &(j, b) in coefficients {
            ensure!(j < self.cols() && b.is_finite(), "invalid model column");
            let (seg, local) = self.locate(j);
            let (k, a) = seg.find(local);
            let idx = &seg.sites[k];
            let (_, sites) = active
                .entry(seg.og)
                .or_insert_with(|| (seg, BTreeMap::new()));
            let (_, beta) = sites
                .entry(idx.position)
                .or_insert_with(|| (idx.site(&seg.means), [0.; 20]));
            beta[a] += b * idx.scale;
        }
        for (og, (seg, sites)) in active {
            let mut lookup = vec![None; self.store.profiles[og].sites as usize];
            for (j, info) in &sites {
                lookup[*j] = Some(info);
            }
            self.visit_validation(
                seg,
                &slots,
                |site| lookup[site.position].is_some(),
                |j, i, call| {
                    if let Some((site, beta)) = lookup[j] {
                        let centered = site.center(call);
                        z[i] += site
                            .residues()
                            .map(|a| centered.values[a] * beta[a])
                            .sum::<f64>();
                    }
                },
            )?;
        }
        Ok(z)
    }

    /// Coefficient indices must be sorted for each model.
    /// Sweep only the union of active OGs. Each model accumulates effects in its
    /// original order. Dense coefficient tables are local to a single OG.
    pub fn logits_batch(
        &self,
        rows: &[usize],
        fits: &[(f64, Vec<(usize, f64)>)],
    ) -> Result<Vec<Vec<f64>>> {
        let slots = self.prediction_slots(rows)?;
        let mut z: Vec<_> = fits.iter().map(|f| vec![f.0; rows.len()]).collect();
        let mut cursor = vec![0; fits.len()];
        for seg in &self.segments {
            let end = seg.first + seg.means.len();
            if !fits
                .iter()
                .zip(&cursor)
                .any(|(f, &k)| f.1.get(k).is_some_and(|v| v.0 < end))
            {
                continue;
            }
            let mut lookup = vec![None; self.store.profiles[seg.og].sites as usize];
            for (model, (_, coefs)) in fits.iter().enumerate() {
                let k = &mut cursor[model];
                while let Some(&(j, b)) = coefs.get(*k) {
                    if j >= end {
                        break;
                    }
                    ensure!(
                        j >= seg.first && b.is_finite(),
                        "invalid or unordered feature"
                    );
                    let (site, a) = seg.find(j - seg.first);
                    let idx = &seg.sites[site];
                    let (_, betas) = lookup[idx.position].get_or_insert_with(|| {
                        (idx.site(&seg.means), Vec::<(usize, [f64; 20])>::new())
                    });
                    if betas.last().is_none_or(|v| v.0 != model) {
                        betas.push((model, [0.; 20]));
                    }
                    betas.last_mut().unwrap().1[a] += b * idx.scale;
                    *k += 1;
                }
            }
            self.visit_validation(
                seg,
                &slots,
                |site| lookup[site.position].is_some(),
                |j, i, call| {
                    if let Some((site, betas)) = &lookup[j] {
                        let centered = site.center(call);
                        for &(model, ref beta) in betas {
                            z[model][i] += site
                                .residues()
                                .map(|a| centered.values[a] * beta[a])
                                .sum::<f64>();
                        }
                    }
                },
            )?;
        }
        ensure!(
            fits.iter().zip(cursor).all(|(f, k)| f.1.len() == k),
            "unknown coefficient"
        );
        Ok(z)
    }
}

impl Design for AminoDesign<'_> {
    fn rows(&self) -> usize {
        self.rows.len()
    }
    fn cols(&self) -> usize {
        self.features
    }
    fn mul(&self, beta: &[f64]) -> Vec<f64> {
        assert_eq!(beta.len(), self.cols());
        let mut out = vec![0.; self.rows()];
        for (j, &b) in beta.iter().enumerate() {
            if b != 0. {
                for (z, &v) in out.iter_mut().zip(self.column(j).iter()) {
                    *z += b * v;
                }
            }
        }
        out
    }
    fn transpose_mul(&self, r: &[f64]) -> Vec<f64> {
        let mut out = Vec::with_capacity(self.cols());
        self.visit_correlations(r, r, |_, g, _| out.push(g));
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matrix::{GradientScan, ScanHistory, dot};
    use std::fs;

    #[test]
    fn shared_initial_scan_matches_direct_paths_and_tied_boundary() -> Result<()> {
        use crate::{config::Constraint, sparse::SparsePath};
        let dir = tempfile::tempdir()?;
        let p = dir.path();
        fs::create_dir(p.join("og"))?;
        fs::write(p.join("meta.tsv"), "id\na\nb\nc\nd\n")?;
        let config = p.join("data.yml");
        fs::write(
            &config,
            "dataset:\n  metadata: {path: meta.tsv, sample_id_col: id}\n  amino_acid: {alignment_dir: og, aggregation: aa_frequency}\n",
        )?;
        for count in [1, 40] {
            let a = "A".repeat(count);
            let c = "C".repeat(count);
            fs::write(
                p.join("og/X.fa"),
                format!(">a\n{a}\n>b\n{c}\n>c\n{a}\n>d\n{c}\n"),
            )?;
            let store = Store::open(&config)?;
            let x = AminoDesign::build(&store, &[vec![0, 1], vec![2, 3]], Default::default())?;
            assert_eq!(x.cols(), 2 * count);
            for sign in [
                Constraint::None,
                Constraint::Nonnegative,
                Constraint::Nonpositive,
            ] {
                let path = |alpha| {
                    SparsePath::new(
                        &x,
                        &[false, true, false, true],
                        &[1., 1., 2., 2.],
                        alpha,
                        sign,
                        Default::default(),
                    )
                };
                let scan = path(0.1)?.initial_scan()?;
                for alpha in [0.1, 0.9, 1.] {
                    for ratio in [1., 0.5] {
                        let mut direct = path(alpha)?;
                        let mut shared = path(alpha)?;
                        let maximum = direct.lambda_max()?;
                        assert_eq!(maximum, scan.peak / alpha);
                        let lambda = maximum * ratio;
                        let endpoint = shared.null_at_max(&scan, lambda);
                        // The 40-site design can overflow the shortlist of
                        // tied peaks when the normalized cutoff rounds down.
                        let needs_scan = count == 40 && lambda / 6. * alpha < 0.25;
                        assert_eq!(endpoint.is_some(), ratio == 1. && !needs_scan);
                        shared.start_from(&scan, lambda);
                        let a = direct.solve_sparse(lambda)?;
                        let b = shared.solve_sparse(lambda)?;
                        if let Some(m) = endpoint {
                            assert_eq!(m.intercept, a.intercept);
                            assert_eq!(m.coefficients, a.coefficients);
                            assert_eq!(m.method, a.method);
                            assert_eq!(m.certificate.objective, a.certificate.objective);
                            assert_eq!(m.certificate.kkt_max, a.certificate.kkt_max);
                            assert_eq!(m.certificate.kkt_sum, a.certificate.kkt_sum);
                            assert!(
                                (m.certificate.dual_gap - a.certificate.dual_gap).abs() < 1e-14
                            );
                        }
                        assert_eq!(a.coefficients, b.coefficients);
                        assert_eq!(a.intercept, b.intercept);
                        assert_eq!(a.certificate.kkt_max, b.certificate.kkt_max);
                        assert_eq!(a.certificate.dual_gap, b.certificate.dual_gap);
                        assert_eq!(a.certificate.scans, b.certificate.scans);
                        assert_eq!(direct.training_logits(), shared.training_logits());
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn null_endpoint_preserves_a_nonzero_intercept_and_the_next_fit() -> Result<()> {
        use crate::{config::Constraint, sparse::SparsePath};
        let dir = tempfile::tempdir()?;
        let p = dir.path();
        fs::create_dir(p.join("og"))?;
        fs::write(p.join("meta.tsv"), "id\na\nb\nc\nd\n")?;
        fs::write(p.join("og/X.fa"), ">a\nAA\n>b\nAC\n>c\nCA\n>d\nCC\n")?;
        let file = p.join("data.yml");
        fs::write(
            &file,
            "dataset:\n  metadata: {path: meta.tsv, sample_id_col: id}\n  amino_acid: {alignment_dir: og, aggregation: aa_frequency}\n",
        )?;
        let store = Store::open(&file)?;
        let x = AminoDesign::build(&store, &[vec![0, 1], vec![2, 3]], Default::default())?;
        for alpha in [0.5, 1.] {
            let path = || {
                SparsePath::new(
                    &x,
                    &[false, false, true, true],
                    &[1., 1., 3., 3.],
                    alpha,
                    Constraint::None,
                    Default::default(),
                )
            };
            let scan = path()?.initial_scan()?;
            let mut shared = path()?;
            let mut direct = path()?;
            let lambda = scan.peak / alpha;
            let m = shared.null_at_max(&scan, lambda).unwrap();
            let expected = direct.solve_ahead(lambda, Some(lambda / 2.))?;
            assert!((m.intercept - 3_f64.ln()).abs() < 1e-14);
            assert_eq!(m.intercept, expected.intercept);
            assert!(m.coefficients.is_empty() && m.certificate.dual_gap <= 1e-11);
            assert_eq!(shared.training_logits(), direct.training_logits());
            shared.start_from(&scan, lambda / 2.);
            let next = shared.solve_sparse(lambda / 2.)?;
            let reference = direct.solve_sparse(lambda / 2.)?;
            assert_eq!(next.coefficients, reference.coefficients);
            assert_eq!(next.intercept, reference.intercept);
        }
        Ok(())
    }

    #[test]
    fn rare_residues_and_mixtures_match_explicit_columns() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let p = dir.path();
        fs::create_dir(p.join("og"))?;
        let mut ids = String::from("id\n");
        let mut fasta = String::new();
        // Five variable sites span one full scatter batch and its tail.
        // C, D and E occur in at most 20% of training rows each.
        for i in 0..20 {
            ids.push_str(&format!("s{i}\n"));
            let a = match i % 10 {
                1 => 'C',
                3 => 'D',
                5 => 'E',
                7 | 9 => 'F',
                _ => 'A',
            };
            fasta.push_str(&format!(">s{i}_1\n{a}{a}{a}{a}{a}\n"));
        }
        ids.push_str("mix\nmissing\n");
        fasta.push_str(">s7_2\nA-DCE\n>mix_1\nDAEAC\n>mix_2\nYWKDL\n>missing\n-----\n");
        fs::write(p.join("meta.tsv"), ids)?;
        fs::write(p.join("og/X.fa"), fasta)?;
        let config = p.join("data.yml");
        fs::write(
            &config,
            "dataset:\n  metadata: {path: meta.tsv, sample_id_col: id}\n  amino_acid: {alignment_dir: og, aggregation: aa_frequency}\n",
        )?;
        let store = Store::open(&config)?;
        let held = [21, 20];
        let groups = [(0..10).collect(), (10..20).collect()];
        let mut x = AminoDesign::for_fold(&store, &groups, Default::default(), &held, None, None)?;
        let labels: Vec<_> = (0..20).map(|i| i % 2 == 1).collect();
        let weights: Vec<_> = (0..20).map(|i| 1. / (i + 1) as f64).collect();
        for method in [Weighting::SiteCross, Weighting::None] {
            x.set_weighting(method, &labels, &weights)?;
            assert_eq!(x.cols(), 25);
            let gram = x.gram(&held)?;
            let columns: Vec<_> = (0..x.cols()).map(|j| x.column(j)).collect();
            let valid: Vec<_> = (0..x.cols())
                .map(|j| x.logits(&held, 0., &[(j, 1.)]))
                .collect::<Result<_>>()?;
            for i in 0..x.rows() {
                for k in 0..x.rows() {
                    let expected = columns.iter().map(|col| col[i] * col[k]).sum::<f64>();
                    assert!((gram.train[(i, k)] - expected).abs() < 1e-13);
                }
                for k in 0..held.len() {
                    let expected = columns
                        .iter()
                        .zip(&valid)
                        .map(|(col, v)| col[i] * v[k])
                        .sum::<f64>();
                    assert!((gram.validation[(k, i)] - expected).abs() < 1e-13);
                }
            }
            let mut history = ScanHistory::default();
            let r: Vec<_> = (0..20)
                .map(|i| if i % 2 == 0 { 0.01 } else { -0.01 })
                .collect();
            let other: Vec<_> = r.iter().zip(&weights).map(|(a, b)| a * b).collect();
            for (dual, cutoff) in [(&r, 0.), (&r, 1.), (&other, 0.01), (&other, 0.)] {
                let mut seen = vec![false; x.cols()];
                let omitted = x.visit_screened(
                    GradientScan {
                        lasso_cutoff: None,
                        r: &r,
                        dual,
                        working: &[6],
                        cutoff,
                        history: &mut history,
                    },
                    |j, g, h| {
                        assert!((g - dot(&columns[j], &r)).abs() < 1e-14);
                        assert!((h - dot(&columns[j], dual)).abs() < 1e-14);
                        seen[j] = true;
                    },
                );
                assert!(seen[6]);
                assert_eq!(omitted, seen.iter().filter(|&&v| !v).count());
                if cutoff == 1. {
                    assert_eq!(omitted, 20);
                }
                for (col, _) in columns.iter().zip(seen).filter(|(_, v)| !*v) {
                    assert!(dot(col, &r).abs() < cutoff && dot(col, dual).abs() < cutoff);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn retained_calls_match_raw_predictions_even_after_input_removal() -> Result<()> {
        let d = tempfile::tempdir()?;
        let p = d.path();
        fs::create_dir(p.join("og"))?;
        fs::write(p.join("meta.tsv"), "id\na\nb\nc\nd\ne\nf\ng\n")?;
        fs::write(
            p.join("og/OG.fa"),
            ">a\nAKT\n>b\nACT\n>c\nAKA\n>d\nACA\n>e_1\nTKA\n>e_2\nTGT\n>f\n---\n>g\nTCG",
        )?;
        let file = p.join("data.yml");
        fs::write(
            &file,
            "dataset:\n  metadata: {path: meta.tsv, sample_id_col: id}\n  amino_acid: {alignment_dir: og, aggregation: aa_frequency}\ncache: {directory: test-cache}\n",
        )?;
        let store = Store::open(&file)?;
        let groups = [vec![3, 0], vec![2, 1]];
        let filter = SiteFilter::default();
        let raw = AminoDesign::build(&store, &groups, filter)?;
        assert!(AminoDesign::for_fold(&store, &groups, filter, &[0], None, None).is_err());
        let packed = AminoDesign::for_fold(&store, &groups, filter, &[6, 4, 5], None, None)?;
        assert_eq!(packed.site_count(), 2);
        let rows = [5, 6, 4];
        let fits = [(0.2, vec![(0, -0.7), (3, 0.4)]), (0., vec![(1, 1.)])];
        let z = raw.logits_batch(&rows, &fits)?;
        let product = raw.gram(&rows)?;
        fs::remove_dir_all(p.join("test-cache"))?;
        assert!(store.read(0).is_err());
        assert_eq!(packed.logits_batch(&rows, &fits)?, z);
        assert_eq!(packed.logits(&rows, fits[0].0, &fits[0].1)?, z[0]);
        let cached = packed.gram(&rows)?;
        assert_eq!(cached.train, product.train);
        assert_eq!(cached.validation, product.validation);
        assert!(packed.gram(&[4, 6]).is_err());
        Ok(())
    }

    #[test]
    fn streamed_lasso_with_ties_in_later_segments_matches_unscreened() -> Result<()> {
        use crate::{config::Constraint, sparse::SparsePath};
        use std::borrow::Cow;
        struct All<'a>(&'a AminoDesign<'a>);
        impl Design for All<'_> {
            fn rows(&self) -> usize {
                self.0.rows()
            }
            fn cols(&self) -> usize {
                self.0.cols()
            }
            fn mul(&self, b: &[f64]) -> Vec<f64> {
                self.0.mul(b)
            }
            fn transpose_mul(&self, r: &[f64]) -> Vec<f64> {
                self.0.transpose_mul(r)
            }
        }
        impl ColumnDesign for All<'_> {
            fn column(&self, j: usize) -> Cow<'_, [f64]> {
                self.0.column(j)
            }
            fn visit_active(
                &self,
                r: &[f64],
                d: &[f64],
                emit: impl FnMut(usize, f64, f64),
            ) -> usize {
                self.0.visit_active(r, d, emit)
            }
        }
        let dir = tempfile::tempdir()?;
        let p = dir.path();
        fs::create_dir(p.join("og"))?;
        fs::write(p.join("meta.tsv"), "id\na\nb\nc\nd\ne\nf\ng\nh\n")?;
        let cfg = p.join("data.yml");
        fs::write(
            &cfg,
            "dataset:\n  metadata: {path: meta.tsv, sample_id_col: id}\n  amino_acid: {alignment_dir: og, aggregation: aa_frequency}\n",
        )?;
        for (idx, codes) in ["ACACACAA", "ACACACAA", "ACACACAC", "CACACACC", "AAAAACCC"]
            .iter()
            .enumerate()
        {
            let fa = "abcdefgh"
                .chars()
                .zip(codes.chars())
                .map(|(id, c)| format!(">{id}\n{}\n", c.to_string().repeat(90)))
                .collect::<String>();
            fs::write(p.join(format!("og/S{idx}.fa")), fa)?;
        }
        let store = Store::open(&cfg)?;
        let groups = [vec![0, 1], vec![2, 3], vec![4, 5], vec![6, 7]];
        let mut x = AminoDesign::build(&store, &groups, Default::default())?;
        let y = [false, true, false, true, false, true, false, true];
        let w = [1., 1., 2., 2., 2., 2., 1., 1.];
        for weighting in [Weighting::None, Weighting::SiteCross] {
            x.set_weighting(weighting, &y, &w)?;
            x.prepare_sparse(&w, weighting == Weighting::None);
            // One worker guarantees that every segment is a separate scan chunk.
            rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()?
                .install(|| -> Result<()> {
                    for sign in [
                        Constraint::None,
                        Constraint::Nonnegative,
                        Constraint::Nonpositive,
                    ] {
                        let full = All(&x);
                        let mut a = SparsePath::new(&full, &y, &w, 1., sign, Default::default())?;
                        let mut b = SparsePath::new(&x, &y, &w, 1., sign, Default::default())?;
                        let peak = a.lambda_max()?;
                        assert!(peak > 0.);
                        let grid = [1., 0.6, 0.25, 0.1, 0.02].map(|ratio| peak * ratio);
                        for (i, &lambda) in grid.iter().enumerate() {
                            let next = grid.get(i + 1).copied();
                            let u = a.solve_ahead(lambda, next)?;
                            let v = b.solve_ahead(lambda, next)?;
                            assert_eq!(u.coefficients, v.coefficients);
                            assert_eq!(u.intercept, v.intercept);
                            assert_eq!(u.certificate.kkt_max, v.certificate.kkt_max);
                            assert_eq!(u.certificate.dual_gap, v.certificate.dual_gap);
                            assert_eq!(a.training_logits(), b.training_logits());
                        }
                    }
                    Ok(())
                })?;
        }
        Ok(())
    }
}
