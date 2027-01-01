//! Build one or two fold-local designs from the same sequence projection.
//! Only decoding is shared. Row maps, filters, means, scores and validation
//! projections always belong to the fold that selected the site.
use super::*;
use crate::amino::support::Selection;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

pub(in crate::amino) struct Layout<'a> {
    plan: BlockPlan,
    local: Vec<usize>,
    rows: Vec<usize>,
    held: Vec<usize>,
    membership: Vec<usize>,
    selection: Option<Selection<'a>>,
}

impl<'a> Layout<'a> {
    pub(in crate::amino) fn new(
        store: &Store,
        groups: &[Vec<usize>],
        filter: SiteFilter,
        validation: &[usize],
        view: Option<View<'_>>,
        selection: Option<Selection<'a>>,
    ) -> Result<Self> {
        let n = view.map_or(store.samples.len(), View::rows);
        let index = |row| view.map_or(Ok(row), |v| v.index(row));
        let mapped;
        let training = if let Some(v) = view {
            mapped = groups
                .iter()
                .map(|g| g.iter().map(|&r| v.index(r)).collect::<Result<Vec<_>>>())
                .collect::<Result<Vec<_>>>()?;
            &mapped[..]
        } else {
            groups
        };
        let plan = BlockPlan::new(
            training,
            &vec![true; n],
            &[Partition {
                training: (0..groups.len()).collect(),
                validation: vec![],
            }],
            filter,
        )?;
        let rows: Vec<_> = groups.iter().flatten().copied().collect();
        let mut local = vec![usize::MAX; n];
        for (i, &row) in training.iter().flatten().enumerate() {
            local[row] = i;
        }
        // Held-out calls use only the site map already chosen by the training
        // plan. Pack in source order and restore the requested order at prediction.
        let mut held = validation.to_vec();
        held.sort_unstable();
        for (i, &row) in held.iter().enumerate() {
            let j = index(row)?;
            ensure!(
                local[j] == usize::MAX,
                "duplicate or overlapping validation sample"
            );
            local[j] = rows.len() + i;
        }
        let membership: Vec<_> = groups
            .iter()
            .enumerate()
            .flat_map(|(g, v)| std::iter::repeat_n(g, v.len()))
            .collect();

        Ok(Self {
            plan,
            local,
            rows,
            held,
            membership,
            selection,
        })
    }

    pub(super) fn build(&self, og: usize, x: &Compositions) -> Result<Segment> {
        Segment::build(
            og,
            x,
            &self.plan,
            &self.local,
            &self.membership,
            self.held.len(),
            self.selection.as_ref(),
        )
    }

    pub(super) fn finish<'s>(
        self,
        store: &'s Store,
        mut segments: Vec<Segment>,
    ) -> AminoDesign<'s> {
        segments.retain(|s| !s.sites.is_empty());
        let mut features = 0;
        for s in &mut segments {
            s.first = features;
            features += s.means.len();
        }
        let Self {
            rows,
            held,
            membership,
            ..
        } = self;
        AminoDesign {
            store,
            segments,
            membership,
            norm_weights: vec![1. / rows.len() as f64; rows.len()],
            rows,
            held,
            features,
        }
    }

    // Allow for a full residue alphabet, a cross score and an end offset
    // per candidate site, in addition to the one-byte codes. Exact mixture
    // streams and projection allocations are checked during construction.
    pub(in crate::amino) fn estimate(rows: usize, sites: usize) -> usize {
        let metadata =
            size_of::<Index>() + (ALPHABET.len() + 1) * size_of::<f64>() + size_of::<usize>();
        rows.saturating_add(metadata).saturating_mul(sites)
    }

    pub(in crate::amino) fn pair<'s>(
        self,
        other: Self,
        store: &'s Store,
        view: View<'_>,
        spare: usize,
    ) -> Result<(AminoDesign<'s>, Option<AminoDesign<'s>>)> {
        // The second design must fit in the selection cache. Check variable
        // length mixtures and projections as each OG completes. If we run
        // out, finish the first fold and leave the next for the usual pass.
        let free = AtomicUsize::new(spare);
        let segments = view.map(|og, x| {
            if free.load(Relaxed) == 0 {
                return Ok((self.build(og, x)?, None));
            }
            let (left, right) = if let (Some(a), Some(b)) = (
                self.selection.as_ref().and_then(|s| s.summaries(og)),
                other.selection.as_ref().and_then(|s| s.summaries(og)),
            ) {
                let a = Writer::new(og, &self.local, self.rows.len(), self.held.len(), a);
                let b = Writer::new(og, &other.local, other.rows.len(), other.held.len(), b);
                a.decode_pair(b, x)?
            } else {
                (self.build(og, x)?, other.build(og, x)?)
            };
            let size = right.retained_bytes() + size_of::<Segment>();
            let prev = free.update(Relaxed, Relaxed, |n| n.saturating_sub(size));
            Ok((left, (prev >= size).then_some(right)))
        })?;
        let mut a = Vec::with_capacity(segments.len());
        let mut b = Vec::with_capacity(segments.len());
        for (x, y) in segments {
            a.push(x);
            b.extend(y);
        }
        let next = (b.len() == a.len()).then(|| other.finish(store, b));
        Ok((self.finish(store, a), next))
    }
}

// Iterate over the retained sites of just one fold, in alignment order.
pub(super) struct Writer<'a> {
    local: &'a [usize],
    n: usize,
    segment: Segment,
    validation: Option<Projection>,
    offsets: Vec<usize>,
    k: usize,
}

impl<'a> Writer<'a> {
    pub(super) fn new(
        og: usize,
        local: &'a [usize],
        n: usize,
        held: usize,
        summary: impl Iterator<Item = (Site, usize, Option<f64>)>,
    ) -> Self {
        let mut sites = Vec::new();
        let mut means = Vec::new();
        let mut scores = Vec::new();
        let mut offsets = Vec::new();
        for (s, offset, score) in summary {
            sites.push(Index {
                position: s.position,
                scale: 1.,
                mask: s.known,
                first: means.len(),
                extra: 0,
            });
            means.extend(s.residues().map(|a| s.means[a]));
            if let Some(score) = score {
                scores.push(score);
            }
            offsets.push(offset);
        }
        let segment = Segment {
            og,
            first: 0,
            validation: None,
            validation_ends: vec![],
            codes: vec![0; sites.len() * n],
            sites,
            means,
            extra: vec![],
            zero_columns: 0,
            norms: vec![],
            cross_scores: scores,
            modal: Default::default(),
        };
        Self {
            local,
            n,
            segment,
            validation: (held > 0).then(|| Projection::new(held)),
            offsets,
            k: 0,
        }
    }

    pub(super) fn next(&mut self) -> Option<(usize, usize)> {
        while self.k < self.segment.sites.len() {
            let s = &mut self.segment;
            let k = self.k;
            s.sites[k].extra = s.extra.len();
            if s.cross_scores.get(k) != Some(&0.) {
                s.codes[k * self.n..(k + 1) * self.n].fill(NO_SINGLE);
                return Some((s.sites[k].position, self.offsets[k]));
            }
            // Zero-weight sites retain their feature and projection indices.
            self.commit();
        }
        None
    }

    #[inline]
    fn push(&mut self, row: usize, call: &[(u8, f64)]) {
        let i = self.local[row];
        if i < self.n {
            let start = self.k * self.n;
            let s = &mut self.segment;
            if call.len() == 1 {
                s.codes[start + i] = call[0].0;
            } else {
                Segment::record(&mut s.codes[start..start + self.n], &mut s.extra, i, call);
            }
        } else if i != usize::MAX {
            self.validation
                .as_mut()
                .unwrap()
                .push_pending(i - self.n, call);
        }
    }

    fn commit(&mut self) {
        if let Some(v) = &mut self.validation {
            v.commit_site(true);
            self.segment.validation_ends.push(v.offset());
        }
        self.k += 1;
    }

    pub(super) fn decode(&mut self, x: &Compositions, site: (usize, usize)) -> Result<()> {
        x.visit_selected(std::iter::once(site), |_, row, call| self.push(row, call))?;
        self.commit();
        Ok(())
    }

    pub(super) fn finish(mut self, x: &Compositions) -> Segment {
        self.segment.validation = self
            .validation
            .map(|v| v.finish(self.segment.sites.len(), x.records));
        self.segment
    }

    fn decode_pair(mut self, mut other: Self, x: &Compositions) -> Result<(Segment, Segment)> {
        // Merge the two sorted site lists. A common site is decoded once,
        // retaining source row order in each destination.
        let (mut a, mut b) = (self.next(), other.next());
        while let Some(site) = a.or(b) {
            if a == b {
                x.visit_selected(std::iter::once(site), |_, row, call| {
                    self.push(row, call);
                    other.push(row, call);
                })?;
                self.commit();
                other.commit();
                a = self.next();
                b = other.next();
            } else if let Some(right) = b
                && a.is_none_or(|left| right < left)
            {
                other.decode(x, right)?;
                b = other.next();
            } else {
                self.decode(x, site)?;
                a = self.next();
            }
        }
        Ok((self.finish(x), other.finish(x)))
    }
}
