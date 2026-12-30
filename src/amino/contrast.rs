//! Training-group contrasts, shared by direct scans and block summaries.
// Count both states before site-level missingness. Unassigned projected
// rows (usize::MAX) are not members of a training block.
pub(super) fn paired_blocks(count: usize, membership: &[usize], labels: &[bool]) -> Vec<bool> {
    let mut states = vec![0u8; count];
    for (&g, &label) in membership.iter().zip(labels) {
        if g != usize::MAX {
            states[g] |= 1 << (label as u8);
        }
    }
    states.into_iter().map(|s| s == 3).collect()
}

#[derive(Default, Clone)]
pub(super) struct Contrast {
    pub count: [usize; 2],
    pub sums: [[f64; 20]; 2],
}
impl Contrast {
    pub fn paired(&self) -> bool {
        !self.count.contains(&0)
    }
    pub fn difference(&self, a: usize) -> f64 {
        self.sums[1][a] / self.count[1] as f64 - self.sums[0][a] / self.count[0] as f64
    }
}

// Accumulate each unordered pair once, in training group and residue order.
// A paired block with a zero contrast still contributes to the denominator.
#[derive(Default)]
pub(super) struct Cross {
    prefix: [f64; 20],
    paired_groups: usize,
    dot: f64,
}
impl Cross {
    pub fn begin_group(&mut self) {
        self.paired_groups += 1;
    }

    pub fn add(&mut self, a: usize, d: f64) {
        if d.abs() >= 1e-13 {
            self.dot += self.prefix[a] * d;
            self.prefix[a] += d;
        }
    }

    pub fn score(self, training_pairs: usize) -> f64 {
        let n = self.paired_groups;
        let score = if n >= 2 {
            self.dot / ((n * (n - 1) / 2) as f64)
        } else if n == 1 && training_pairs == 1 {
            self.prefix.iter().map(|v| v * v).sum()
        } else {
            0.
        };
        if score >= 1e-14 { score } else { 0. }
    }
}
