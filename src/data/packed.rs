//! An OG keeps its nonzero TPMs in sample order. The prefix count for each
//! 64-sample word gives constant-time access without expanding the column.
use anyhow::{Result, ensure};
use std::ops::Index;

pub struct Column {
    pub(super) words: Box<[u64]>,
    pub(super) values: Box<[f64]>,
    pub(super) zeros: Box<[u32]>,
    offsets: Box<[u32]>,
    rows: usize,
}

impl Column {
    // Both the builder and cache decoder supply one word per 64 rows,
    // with no set padding bits and one positive value for each set bit.
    pub(super) fn new(rows: usize, words: Vec<u64>, values: Vec<f64>, zeros: Vec<u32>) -> Self {
        let mut total = 0;
        let offsets = words
            .iter()
            .map(|word| {
                let base = total;
                total += word.count_ones();
                base
            })
            .collect();
        debug_assert_eq!(total as usize, values.len());
        Self {
            rows,
            words: words.into(),
            offsets,
            values: values.into(),
            zeros: zeros.into(),
        }
    }

    /// True for a recorded sample–OG pair, including a measured zero.
    pub(crate) fn recorded_tpm(&self, row: usize) -> Option<f64> {
        let tpm = self[row];
        (tpm > 0. || self.zeros.binary_search(&(row as u32)).is_ok()).then_some(tpm)
    }

    pub fn is_recorded(&self, row: usize) -> bool {
        self.recorded_tpm(row).is_some()
    }

    pub(crate) fn count_in(&self, mask: &[(usize, u64)]) -> u32 {
        mask.iter()
            .map(|&(index, group)| (self.words[index] & group).count_ones())
            .sum()
    }
}

impl Index<usize> for Column {
    type Output = f64;
    #[inline]
    fn index(&self, row: usize) -> &f64 {
        assert!(row < self.rows);
        let word = self.words[row / 64];
        let bit = 1u64 << (row % 64);
        if word & bit == 0 {
            return &0.;
        }
        let rank = self.offsets[row / 64] + (word & (bit - 1)).count_ones();
        &self.values[rank as usize]
    }
}

/// Temporary row IDs are separate from values to avoid per-entry padding.
/// The one dense scratch column is shared across all OGs.
#[derive(Default)]
pub(super) struct Pending {
    rows: Vec<u32>,
    values: Vec<f64>,
}

impl Pending {
    pub(super) fn push(&mut self, row: usize, v: f64, scratch: &mut [f64]) -> Result<()> {
        self.rows.push(row as u32);
        self.values.push(v);
        // Bound staging space even for input with arbitrarily many duplicates.
        if self.rows.len() / 2 >= scratch.len() {
            self.coalesce(scratch)?;
        }
        Ok(())
    }

    fn coalesce(&mut self, scratch: &mut [f64]) -> Result<()> {
        let mut len = 0;
        for j in 0..self.rows.len() {
            let row = self.rows[j];
            let sum = &mut scratch[row as usize];
            if sum.is_nan() {
                *sum = self.values[j];
                self.rows[len] = row;
                len += 1;
            } else {
                *sum += self.values[j];
                ensure!(sum.is_finite(), "overflow summing TPM");
            }
        }
        self.rows.truncate(len);
        self.values.truncate(len);
        for (&row, val) in self.rows.iter().zip(&mut self.values) {
            *val = std::mem::replace(&mut scratch[row as usize], f64::NAN);
        }
        Ok(())
    }

    pub(super) fn finish(mut self, scratch: &mut [f64], recorded: &mut [usize]) -> Result<Column> {
        self.coalesce(scratch)?;
        let mut words = vec![0u64; scratch.len().div_ceil(64)];
        let mut zeros = Vec::new();
        for (&row, &v) in self.rows.iter().zip(&self.values) {
            let i = row as usize;
            recorded[i] += 1;
            if v == 0. {
                zeros.push(row);
            } else {
                scratch[i] = v;
                words[i / 64] |= 1u64 << (i % 64);
            }
        }
        zeros.sort_unstable();
        self.values.clear();
        for (index, &bits) in words.iter().enumerate() {
            let mut word = bits;
            while word != 0 {
                let i = index * 64 + word.trailing_zeros() as usize;
                self.values
                    .push(std::mem::replace(&mut scratch[i], f64::NAN));
                word &= word - 1;
            }
        }
        Ok(Column::new(scratch.len(), words, self.values, zeros))
    }
}
