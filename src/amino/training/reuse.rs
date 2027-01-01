//! An inner split owns its exact training membership and validation union.
//! This cache holds invariant arrays. The tuning plan owns path endpoints.
use super::{AminoDesign, Condition, DatasetView, Gram, LambdaScale, Scope, Shared, Weighting};
use crate::{
    amino::design::gram::{CommonGram, LARGE_GRAM},
    selection::cache::{Budget, Saved, allocation},
    sparse::InitialScan,
};
use anyhow::Result;
use std::collections::BTreeMap;

#[derive(Default)]
struct Parts<'b> {
    gram: Option<Saved<'b, Gram>>,
    initial: Option<Saved<'b, InitialScan>>,
}

pub(super) struct Reuse<'s, 'b> {
    pub scope: Scope,
    // A live fold prepared together with its (budgeted) successor.
    pub ready: Option<AminoDesign<'s>>,
    pub budget: Option<&'b Budget>,
    pub common: Option<&'b CommonGram>,
    // A paired design has no fitted scales until its own fold starts.
    pub design: Option<Saved<'b, (Option<Weighting>, bool, AminoDesign<'s>)>>,
    parts: BTreeMap<Weighting, Parts<'b>>,
}
impl<'s, 'b> Reuse<'s, 'b> {
    pub fn new(scope: Scope, budget: Option<&'b Budget>, common: Option<&'b CommonGram>) -> Self {
        Self {
            scope,
            ready: None,
            budget,
            common,
            design: None,
            parts: BTreeMap::new(),
        }
    }
    pub fn restore(&mut self, arm: &Condition, shared: &mut Shared) {
        if let Some(part) = self.parts.get_mut(&arm.feature_weighting) {
            if arm.has_ridge() && shared.gram.is_none() {
                shared.gram = part.gram.take().map(|v| v.value);
            }
            if arm.has_sparse()
                && shared.initial.is_none()
                && (arm.lambda_scale == LambdaScale::Ratio || arm.alphas().len() > 1)
            {
                // An absolute single-alpha path must not acquire a new seed
                // just because another path ran in a previous round.
                shared.initial = part.initial.take().map(|v| v.value);
            }
        }
    }

    pub fn retain(&mut self, method: Weighting, shared: Shared) {
        let Some(budget) = self.budget else { return };
        let part = self.parts.entry(method).or_default();
        if let Some(gram) = shared.gram {
            let bytes = gram.bytes();
            part.gram = budget.save(gram, bytes);
        }
        if let Some(scan) = shared.initial {
            let bytes = scan.bytes();
            part.initial = budget.save(scan, bytes);
        }
    }
}

impl DatasetView<'_> {
    /// Project once on the same eligible axis used by the inner fits.
    pub(super) fn common_gram<'b, 'a>(
        &self,
        arm: usize,
        sets: impl Iterator<Item = &'a [String]>,
        budget: &'b Budget,
    ) -> Result<Option<Saved<'b, CommonGram>>> {
        let scope = Scope::Inner(arm);
        let Some(view) = self.store.views.get(scope) else {
            return Ok(None);
        };
        let groups: Vec<Vec<_>> = self
            .rows
            .values()
            .map(|rows| {
                rows.iter()
                    .filter_map(|&i| {
                        let r = self.mapped[i];
                        (self.samples[i].eligible[arm] && view.projected(r).is_some()).then_some(r)
                    })
                    .collect()
            })
            .collect();
        let sizes: Vec<_> = groups.iter().map(Vec::len).collect();
        let n = sizes.iter().sum::<usize>();
        let raw = n.saturating_mul(n).saturating_mul(8);
        if n < LARGE_GRAM || raw > budget.available() {
            return Ok(None);
        }
        let Some(sites) = self.support.common(arm, &sizes, sets, self.filter) else {
            return Ok(None);
        };
        let bytes = allocation(&sites) + sites.iter().map(allocation).sum::<usize>();
        if raw.saturating_add(bytes) > budget.available() {
            return Ok(None);
        }
        let groups: Vec<_> = groups.into_iter().filter(|g| !g.is_empty()).collect();
        let design =
            AminoDesign::for_fold(self.store, &groups, self.filter, &[], Some(view), None)?;
        let size = sites.iter().map(Vec::len).sum::<usize>();
        let base = design.raw_gram(sites)?;
        let bytes = base.bytes();
        let saved = budget.save(base, bytes);
        if saved.is_some() {
            eprintln!(
                "Amino-acid inner Ridge: sharing raw products for {size} sites ({:.1} MiB)",
                bytes as f64 / 1048576.
            );
        }
        Ok(saved)
    }
}
