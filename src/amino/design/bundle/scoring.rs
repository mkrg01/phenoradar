//! Decode independent OGs in parallel, then add site contributions in model order.
use super::{AminoDesign, ModelSite, Site, Slopes, Store};
use crate::contribution::Values;
use anyhow::Result;
use rayon::prelude::*;

#[derive(Clone, Default)]
pub(super) struct Coverage {
    pub supported: usize,
    pub partial: usize,
    pub novel: usize,
}
// Compute each single-residue term in exactly the same order as for
// mixtures. Reuse those values across all rows of the current site.
struct Contributions<'a> {
    site: &'a Site,
    beta: &'a [f64; 20],
    single: [f64; 20],
}
impl<'a> Contributions<'a> {
    fn new(site: &'a Site, beta: &'a [f64; 20]) -> Self {
        let mut result = Self {
            site,
            beta,
            single: [0.; 20],
        };
        for a in site.residues() {
            result.single[a] = result.value(&site.center(&[(a as u8, 1.)]));
        }
        result
    }
    fn value(&self, c: &crate::amino::transform::Centered) -> f64 {
        self.site
            .residues()
            .map(|a| c.values[a] * self.beta[a])
            .sum()
    }
    fn contribution(&self, p: &mut Coverage, call: &[(u8, f64)]) -> f64 {
        if let &[(a, 1.)] = call {
            if self.site.known & (1 << a) != 0 {
                p.supported += 1;
                return self.single[a as usize];
            }
        } else {
            let c = self.site.center(call);
            if c.known_mass > 0. {
                p.supported += 1;
                p.partial += usize::from(c.has_novel);
                return self.value(&c);
            }
        }
        p.novel += 1;
        -0.
    }
}

// Use the same training alphabet, centering, site multiplier and mixed-call
// rule for fitted and portable models. Only one OG is expanded at a time.
impl AminoDesign<'_> {
    pub(in crate::amino) fn contributions(
        &self,
        slopes: Slopes<'_>,
        held: Option<&[usize]>,
        dst: &mut Values,
    ) -> Result<()> {
        let slots = held.map(|rows| self.prediction_slots(rows)).transpose()?;
        for seg in &self.segments {
            if !slopes.covers(seg) {
                continue;
            }
            let mut active = slopes
                .sites(seg)
                .enumerate()
                .filter_map(|(k, (idx, mut beta, on))| {
                    if !on || idx.scale == 0. {
                        return None;
                    }
                    for a in idx.residues() {
                        beta[a] *= idx.scale;
                    }
                    Some((k, idx.site(&seg.means), beta))
                })
                .peekable();
            if active.peek().is_none() {
                continue;
            }
            if let Some(slots) = &slots {
                let sites = active.collect::<Vec<_>>();
                let mut terms = sites.iter().map(|(_, s, b)| Contributions::new(s, b));
                let mut current = terms.next();
                self.visit_validation(
                    seg,
                    slots,
                    |idx| idx.scale != 0.,
                    |pos, i, call| {
                        while current.as_ref().is_some_and(|v| v.site.position < pos) {
                            current = terms.next();
                        }
                        if let Some(v) = &current
                            && v.site.position == pos
                        {
                            let mut coverage = Coverage::default();
                            let term = v.contribution(&mut coverage, call);
                            dst.support(i, coverage.supported);
                            dst.site(i, seg.og, pos + 1, term);
                        }
                    },
                )?;
            } else {
                let n = self.rows.len();
                for (k, site, beta) in active {
                    let v = Contributions::new(&site, &beta);
                    for (i, &a) in seg.codes[k * n..(k + 1) * n].iter().enumerate() {
                        if a != super::super::NO_SINGLE {
                            dst.support(i, 1);
                            dst.site(i, seg.og, site.position + 1, v.single[a as usize]);
                        }
                    }
                    seg.mixtures(k, |i, call| {
                        let call = site.center(call);
                        dst.support(i, usize::from(call.known_mass > 0.));
                        dst.site(i, seg.og, site.position + 1, v.value(&call))
                    });
                }
            }
            dst.finish_og(seg.og);
        }
        Ok(())
    }
}

struct Panel {
    index: usize,
    gene: usize,
    mean: f64,
    sites: Vec<ModelSite>,
}

impl Panel {
    fn visit(
        &self,
        store: &Store,
        slots: &[Option<usize>],
        counts: &mut [Coverage],
        mut emit: impl FnMut(usize, usize, f64),
    ) -> Result<()> {
        let mut sites = self
            .sites
            .iter()
            .enumerate()
            .map(|(k, (s, b))| (k, Contributions::new(s, b)));
        let mut active = sites.next();
        store.read(self.index)?.visit(|pos, row, call| {
            let Some(i) = slots[row] else { return };
            while active.as_ref().is_some_and(|(_, v)| v.site.position < pos) {
                active = sites.next();
            }
            if let Some((k, v)) = &active
                && v.site.position == pos
            {
                let before = counts[i].supported;
                let value = v.contribution(&mut counts[i], call);
                if counts[i].supported > before {
                    emit(*k, i, value);
                }
            }
        })
    }

    fn bytes(&self, rows: usize) -> usize {
        let per_row = self
            .sites
            .len()
            .saturating_mul(size_of::<f64>())
            .saturating_add(size_of::<Coverage>());
        rows.saturating_mul(per_row)
            .saturating_add(self.sites.capacity() * size_of::<ModelSite>())
    }
}

// Bound staged model sites, per-OG counts and site contributions together.
// Decoded input for one OG per worker is separate from this buffer.
const BATCH_BYTES: usize = 192 << 20;
const BATCH_OGS: usize = 96;

pub(super) struct Scorer<'a> {
    store: &'a Store,
    slots: &'a [Option<usize>],
    logits: Vec<f64>,
    counts: Vec<Coverage>,
    batch: Vec<Panel>,
    bytes: usize,
    details: Option<&'a mut Values>,
}

impl<'a> Scorer<'a> {
    pub fn new(
        store: &'a Store,
        slots: &'a [Option<usize>],
        rows: usize,
        intercept: f64,
        details: Option<&'a mut Values>,
    ) -> Self {
        Self {
            store,
            slots,
            logits: vec![intercept; rows],
            counts: vec![Coverage::default(); rows],
            batch: vec![],
            bytes: 0,
            details,
        }
    }

    pub fn push(
        &mut self,
        index: Option<usize>,
        gene: usize,
        mean: f64,
        sites: Vec<ModelSite>,
    ) -> Result<()> {
        let Some(index) = index else {
            // An absent OG has zero raw contribution but can differ from
            // the negative reference. Keep the model's reduction order.
            if self.details.is_some() && mean != 0. {
                self.flush()?;
                if let Some(t) = &mut self.details {
                    t.finish_with_mean(gene, mean);
                }
            }
            return Ok(());
        };
        let panel = Panel {
            index,
            gene,
            mean,
            sites,
        };
        let bytes = panel.bytes(self.logits.len());
        if self.batch.len() == BATCH_OGS || bytes > BATCH_BYTES - self.bytes {
            self.flush()?;
        }
        if rayon::current_num_threads() == 1 || bytes > BATCH_BYTES || self.logits.is_empty() {
            panel.visit(self.store, self.slots, &mut self.counts, |k, i, v| {
                self.logits[i] += v;
                if let Some(t) = &mut self.details {
                    t.support(i, 1);
                    t.site(i, panel.gene, panel.sites[k].0.position + 1, v);
                }
            })?;
            if let Some(t) = &mut self.details {
                t.finish_with_mean(panel.gene, panel.mean);
            }
            return Ok(());
        }
        self.bytes += bytes;
        self.batch.push(panel);
        Ok(())
    }

    fn flush(&mut self) -> Result<()> {
        let rows = self.logits.len();
        let parts = self
            .batch
            .par_iter()
            .map(|panel| -> Result<_> {
                // Negative zero is an additive identity even for a -0.0 intercept.
                let mut values = vec![-0.; rows * panel.sites.len()];
                let mut counts = vec![Coverage::default(); rows];
                panel.visit(self.store, self.slots, &mut counts, |k, i, v| {
                    values[k * rows + i] = v
                })?;
                Ok((counts, values))
            })
            .collect::<Result<Vec<_>>>()?;
        for (panel, (counts, values)) in self.batch.iter().zip(parts) {
            for (i, (p, q)) in self.counts.iter_mut().zip(counts).enumerate() {
                if let Some(t) = &mut self.details {
                    t.support(i, q.supported);
                }
                p.supported += q.supported;
                p.partial += q.partial;
                p.novel += q.novel;
            }
            for ((s, _), site) in panel.sites.iter().zip(values.chunks_exact(rows)) {
                for (z, v) in self.logits.iter_mut().zip(site) {
                    *z += v;
                }
                if let Some(t) = &mut self.details {
                    for (i, &v) in site.iter().enumerate() {
                        t.site(i, panel.gene, s.position + 1, v);
                    }
                }
            }
            if let Some(t) = &mut self.details {
                t.finish_with_mean(panel.gene, panel.mean);
            }
        }
        self.batch.clear();
        self.bytes = 0;
        Ok(())
    }

    pub fn finish(mut self) -> Result<(Vec<f64>, Vec<Coverage>)> {
        self.flush()?;
        Ok((self.logits, self.counts))
    }
}
