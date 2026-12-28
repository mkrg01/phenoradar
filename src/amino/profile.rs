//! Diagnostic summaries only. No site is removed from the stored inputs.
use super::Compositions;
use anyhow::Result;
use serde::Serialize;

#[derive(Clone, Default, Serialize)]
pub struct Profile {
    pub orthogroup: String,
    pub cache_hit: bool,
    pub records: usize,
    pub samples: usize,
    pub sites: u64,
    pub missing: u64,
    pub single: u64,
    pub mixed: u64,
    pub mixed_states: u64,
    pub passed_sites: u64,
    pub passed_missing: u64,
    pub passed_single: u64,
    pub passed_mixed: u64,
    pub passed_mixed_states: u64,
    pub passed_features: u64,
    pub dense_bytes: u64,
    pub bitmap_bytes: u64,
    pub list_bytes: u64,
    pub packed_bytes: u64,
    #[serde(skip)]
    pub state_histogram: [u64; 21],
    #[serde(skip)]
    pub passed_histogram: [u64; 21],
}

#[derive(Default, Clone, Copy)]
struct Counts {
    states: u32,
    single: u32,
    mixed: u32,
    mixed_states: u64,
}

impl Profile {
    pub(super) fn new(
        og: &str,
        x: &Compositions,
        include: &[bool],
        cache_hit: bool,
        filter: super::SiteFilter,
    ) -> Result<Self> {
        let samples = include.iter().filter(|&&b| b).count();
        let mut stats = Self {
            orthogroup: og.into(),
            samples,
            records: x.records,
            cache_hit,
            sites: x.width as u64,
            packed_bytes: x.packed_bytes() as u64,
            ..Default::default()
        };
        let mut sites = vec![Counts::default(); x.width];
        let mut observed = 0u64;
        let mut extra = 0u64;
        x.visit(|j, i, values| {
            observed += 1;
            if values.len() > 1 {
                extra += 1 + 9 * values.len() as u64;
            }
            if !include[i] {
                return;
            }
            let c = &mut sites[j];
            if values.len() == 1 {
                c.single += 1;
            } else {
                c.mixed += 1;
                c.mixed_states += values.len() as u64;
            }
            for &(a, _) in values {
                c.states |= 1 << a;
            }
        })?;
        let overhead = 5 * stats.sites + extra;
        stats.dense_bytes = overhead + stats.sites * x.rows as u64;
        stats.bitmap_bytes = overhead + stats.sites * x.rows.div_ceil(8) as u64 + observed;
        stats.list_bytes = overhead + observed * if x.rows <= 65536 { 3 } else { 5 };
        let required = filter.required(samples) as u64;
        for c in sites {
            let (single, mixed) = (u64::from(c.single), u64::from(c.mixed));
            let missing = samples as u64 - single - mixed;
            stats.single += single;
            stats.mixed += mixed;
            stats.missing += missing;
            stats.mixed_states += c.mixed_states;
            let states = c.states.count_ones();
            stats.state_histogram[states as usize] += 1;
            if single + mixed >= required && states >= filter.min_residue_states {
                stats.passed_histogram[states as usize] += 1;
                stats.passed_sites += 1;
                stats.passed_missing += missing;
                stats.passed_single += single;
                stats.passed_mixed += mixed;
                stats.passed_mixed_states += c.mixed_states;
                stats.passed_features += u64::from(states);
            }
        }
        Ok(stats)
    }
}
