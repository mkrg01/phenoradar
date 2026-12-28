//! Bound retained buffers, separate from live fits and the input cache.
//! A charge follows each buffer until it is dropped or taken for active use.
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

pub(crate) struct Budget {
    free: AtomicUsize,
    reserved: usize,
}

pub(crate) struct Saved<'a, T> {
    pub value: T,
    _charge: Charge<'a>,
}

struct Charge<'a>(&'a Budget, usize);
impl Drop for Charge<'_> {
    fn drop(&mut self) {
        self.0.free.fetch_add(self.1, Relaxed);
    }
}

impl Budget {
    pub fn new(bytes: usize) -> Self {
        Self {
            free: AtomicUsize::new(bytes),
            // Leave room for small Gram matrices and gradient scans when
            // the first few designs would otherwise exhaust the cache.
            reserved: bytes / 3,
        }
    }

    pub fn available(&self) -> usize {
        self.free.load(Relaxed)
    }

    pub fn save<T>(&self, value: T, bytes: usize) -> Option<Saved<'_, T>> {
        self.retain(value, bytes, 0).ok()
    }

    pub fn design<T>(&self, value: T, bytes: usize) -> Option<Saved<'_, T>> {
        self.try_design(value, bytes).ok()
    }
    pub fn try_design<T>(&self, value: T, bytes: usize) -> Result<Saved<'_, T>, T> {
        self.retain(value, bytes, self.reserved)
    }

    fn retain<T>(&self, value: T, bytes: usize, reserve: usize) -> Result<Saved<'_, T>, T> {
        let Some(size) = bytes.checked_add(size_of::<T>()) else {
            return Err(value);
        };
        if self
            .free
            .try_update(Relaxed, Relaxed, |free| {
                free.checked_sub(size).filter(|&n| n >= reserve)
            })
            .is_err()
        {
            return Err(value);
        }
        Ok(Saved {
            value,
            _charge: Charge(self, size),
        })
    }
}

// All cached matrices are constructed at their final dimensions. Include
// faer's SIMD padding between columns, including short validation matrices.
pub(crate) fn matrix(x: &faer::Mat<f64>) -> usize {
    x.col_stride()
        .unsigned_abs()
        .saturating_mul(x.ncols())
        .saturating_mul(size_of::<f64>())
}

pub(crate) fn allocation<T>(v: &Vec<T>) -> usize {
    v.capacity() * size_of::<T>()
}

#[cfg(test)]
mod tests {
    use super::*;
    use rayon::prelude::*;

    #[test]
    fn reservations_cover_concurrent_entries_and_release_on_drop() {
        let budget = Budget::new(300);
        assert!(budget.design((), 201).is_none());
        let x = budget.design((), 200).unwrap();
        let small: Vec<_> = (0..1000)
            .into_par_iter()
            .filter_map(|_| budget.save((), 5))
            .collect();
        assert_eq!(small.len(), 20);
        assert_eq!(budget.available(), 0);
        drop((x, small));
        assert_eq!(budget.available(), 300);
        assert!(budget.save(1, usize::MAX).is_none());
        assert!(Budget::new(0).save(1, 0).is_none());
    }
}
