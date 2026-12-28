//! Binary continuous-time Markov model. Rates are ML estimates. Marginals
//! condition on these estimates, the supplied root prior and observed tips.
use super::{Model, tree::Node};
use anyhow::{Result, ensure};

type Pair = [f64; 2];
type Matrix = [Pair; 2];
// Work in log space, including products over arbitrarily many siblings.
// Rows are the parent state and columns the child state. expm1 preserves
// small transition probabilities even on very short branches.
fn log_transition([a, b]: Pair, t: f64) -> Matrix {
    let s = a + b;
    let z = -s * t;
    let change = -z.exp_m1();
    let p = (a / s) * change;
    let q = (b / s) * change;
    let decay = z.exp();
    [[(decay + q).ln(), p.ln()], [q.ln(), (decay + p).ln()]]
}
fn product(x: Pair, y: Pair) -> Pair {
    [x[0] + y[0], x[1] + y[1]]
}
fn log_sum([a, b]: Pair) -> f64 {
    let hi = a.max(b);
    if hi == f64::NEG_INFINITY {
        return hi;
    }
    hi + (a.min(b) - hi).exp().ln_1p()
}
fn probabilities(x: Pair) -> Pair {
    let p = x.map(|v| (v - x[0].max(x[1])).exp());
    p.map(|v| v / (p[0] + p[1]))
}
fn across(p: Matrix, x: Pair) -> Pair {
    p.map(|row| log_sum(product(row, x)))
}

struct Likelihood<'a> {
    tree: &'a [Node],
    prior: Pair,
    active: Vec<usize>,
    up: Vec<Pair>,
    message: Vec<Pair>,
}

impl<'a> Likelihood<'a> {
    fn new(tree: &'a [Node], obs: &[Option<u8>], prior: Pair) -> Self {
        let mut active = Vec::new();
        let mut known = vec![false; tree.len()];
        let mut up = vec![[0.; 2]; tree.len()];
        for (i, n) in tree.iter().enumerate().rev() {
            if let Some(k) = obs[i] {
                up[i][1 - k as usize] = f64::NEG_INFINITY;
                known[i] = true;
            } else {
                known[i] = n.children.iter().any(|&c| known[c])
            }
            // All-missing subtrees have likelihood one at any rate.
            if known[i] {
                active.push(i)
            }
        }
        Self {
            tree,
            prior: prior.map(f64::ln),
            active,
            up,
            message: vec![[0.; 2]; tree.len()],
        }
    }

    fn score(&mut self, rates: Pair) -> f64 {
        for &i in &self.active {
            let n = &self.tree[i];
            if !n.children.is_empty() {
                self.up[i] = n
                    .children
                    .iter()
                    .fold([0.; 2], |p, &j| product(p, self.message[j]));
            }
            if i != 0 {
                self.message[i] = across(log_transition(rates, n.length), self.up[i]);
            }
        }
        log_sum(product(self.up[0], self.prior))
    }

    fn marginals(&self, rates: Pair) -> Vec<Pair> {
        let mut down = vec![self.prior; self.tree.len()];
        for (i, n) in self.tree.iter().enumerate() {
            // Left and right sibling products exclude the child's own
            // evidence without division, including at zero-length edges.
            let mut left = down[i];
            for &j in &n.children {
                down[j] = left;
                left = product(left, self.message[j]);
            }
            let mut right = [0.; 2];
            for &j in n.children.iter().rev() {
                let x = product(down[j], right);
                let [[a, b], [c, d]] = log_transition(rates, self.tree[j].length);
                down[j] = across([[a, c], [b, d]], x);
                right = product(right, self.message[j]);
            }
            down[i] = probabilities(product(down[i], self.up[i]));
        }
        down
    }
}

// Match the rate bounds of the reference analysis. Search log10 rates,
// including endpoints and the equal-rate submodel in the ARD search.
const LO: f64 = -9.;
const HI: f64 = 3.;
#[derive(Clone, Copy)]
struct Point {
    x: Pair,
    ll: f64,
}
impl Point {
    fn rates(self) -> Pair {
        self.x.map(|v| 10f64.powf(v))
    }
    fn better(self, b: Self) -> Self {
        if b.ll > self.ll { b } else { self }
    }
}
impl Likelihood<'_> {
    fn at(&mut self, x: Pair) -> Point {
        let mut p = Point {
            x: x.map(|v| v.clamp(LO, HI)),
            ll: 0.,
        };
        p.ll = self.score(p.rates());
        p
    }
    fn equal_rates(&mut self) -> Point {
        let grid: Vec<_> = (0..=24)
            .map(|k| self.at([LO + 0.5 * k as f64; 2]))
            .collect();
        let mut best = grid[0].better(grid[grid.len() - 1]);
        for (i, &p) in grid.iter().enumerate() {
            best = best.better(p);
            let left = grid[i.saturating_sub(1)];
            let right = grid[(i + 1).min(grid.len() - 1)];
            if p.ll < left.ll || p.ll < right.ll || (left.ll == p.ll && p.ll == right.ll) {
                continue;
            }
            let (mut l, mut r) = (left.x[0], right.x[0]);
            let w = (5_f64.sqrt() - 1.) / 2.;
            let mut a = self.at([r - w * (r - l); 2]);
            let mut b = self.at([l + w * (r - l); 2]);
            while r - l > 1e-9 {
                if a.ll > b.ll {
                    r = b.x[0];
                    b = a;
                    a = self.at([r - w * (r - l); 2]);
                } else {
                    l = a.x[0];
                    a = b;
                    b = self.at([l + w * (r - l); 2]);
                }
            }
            best = best.better(a).better(b);
        }
        best
    }
    // Two-dimensional bounded Nelder–Mead. Start with inward offsets near
    // either bound. Multiple starts guard against distinct local maxima.
    fn simplex(&mut self, p: Point) -> Result<Point> {
        let [x, y] = p.x;
        let offset = |v: f64| if v > HI - 0.4 { v - 0.4 } else { v + 0.4 };
        let mut s = [p, self.at([offset(x), y]), self.at([x, offset(y)])];
        for _ in 0..400 {
            s.sort_by(|a, b| b.ll.total_cmp(&a.ll));
            let [a, b, c] = s;
            if (0..2).all(|i| (a.x[i] - b.x[i]).abs().max((a.x[i] - c.x[i]).abs()) < 1e-8) {
                return Ok(a);
            }
            let trial = |k: f64| {
                std::array::from_fn(|i| {
                    let mid = (a.x[i] + b.x[i]) * 0.5;
                    mid + k * (mid - c.x[i])
                })
            };
            let reflected = self.at(trial(1.));
            if reflected.ll > a.ll {
                s[2] = reflected.better(self.at(trial(2.)));
            } else if reflected.ll > b.ll {
                s[2] = reflected;
            } else {
                let contracted = self.at(trial(if reflected.ll > c.ll { 0.5 } else { -0.5 }));
                if contracted.ll > reflected.ll.max(c.ll) {
                    s[2] = contracted;
                } else {
                    for v in &mut s[1..] {
                        *v = self.at(std::array::from_fn(|i| 0.5 * (v.x[i] + a.x[i])));
                    }
                }
            }
        }
        anyhow::bail!("ARD rate optimization did not converge")
    }
    fn asymmetric(&mut self, er: Point) -> Result<Point> {
        let mut coarse = er;
        for i in 0..=8 {
            for j in 0..=8 {
                coarse = coarse.better(self.at([i, j].map(|k| LO + 1.5 * f64::from(k))));
            }
        }
        let x = er.x[0];
        let mut best = er;
        for start in [
            coarse,
            er,
            self.at([x - 1., x + 1.]),
            self.at([x + 1., x - 1.]),
        ] {
            best = best.better(self.simplex(start)?);
        }
        Ok(best)
    }
}

pub(super) struct Fit {
    pub rates: Pair,
    pub log_likelihood: f64,
    pub posterior: Vec<Pair>,
    pub at_bound: bool,
}
pub(super) fn fit(tree: &[Node], obs: &[Option<u8>], prior: Pair, model: Model) -> Result<Fit> {
    let mut l = Likelihood::new(tree, obs, prior);
    let mut best = l.equal_rates();
    ensure!(
        best.ll.is_finite(),
        "zero likelihood for all rates, check conflicting states on zero-length branches"
    );
    if matches!(model, Model::Ard) {
        best = l.asymmetric(best)?
    }
    let rates = best.rates();
    let log_likelihood = l.score(rates);
    let posterior = l.marginals(rates);
    ensure!(
        posterior.iter().flatten().all(|x| x.is_finite()),
        "nonfinite ancestral probability"
    );
    Ok(Fit {
        rates,
        log_likelihood,
        posterior,
        at_bound: best.x.iter().any(|&x| x <= LO + 1e-7 || x >= HI - 1e-7),
    })
}

#[cfg(test)]
mod tests {
    use super::super::{Lengths, tree::parse};
    use super::*;

    // Independent enumeration of every joint state assignment, including
    // an entirely unobserved clade and a zero-length observation.
    #[test]
    fn pruning_and_marginals_match_joint_distribution() {
        let tree = parse("((a:0,b:0.7):0.3,(c:1,d:2):0.1,e:1.8);", Lengths::Input).unwrap();
        let obs = [None, None, Some(0), Some(1), None, None, None, Some(0)];
        for [a, b] in [[0.3, 0.3], [0.17, 0.98]] {
            for prior in [[0.5, 0.5], [2. / 3., 1. / 3.]] {
                let mut total = 0.;
                let mut ones = vec![0.; tree.len()];
                for mask in 0usize..1 << tree.len() {
                    let state = |i: usize| (mask >> i) & 1;
                    if obs
                        .iter()
                        .enumerate()
                        .any(|(i, v)| v.is_some_and(|k| k as usize != state(i)))
                    {
                        continue;
                    }
                    let mut p = prior[state(0)];
                    for (i, n) in tree.iter().enumerate() {
                        for &j in &n.children {
                            let pi = [b / (a + b), a / (a + b)][state(j)];
                            p *= pi
                                + (f64::from(state(i) == state(j)) - pi)
                                    * (-(a + b) * tree[j].length).exp();
                        }
                    }
                    total += p;
                    for (i, v) in ones.iter_mut().enumerate() {
                        *v += p * state(i) as f64
                    }
                }
                let mut l = Likelihood::new(&tree, &obs, prior);
                assert!((l.score([a, b]).exp() - total).abs() < 1e-14);
                for (p, sum) in l.marginals([a, b]).iter().zip(ones) {
                    assert!((p[1] - sum / total).abs() < 1e-13);
                    assert!((p[0] + p[1] - 1.).abs() < 1e-14);
                }
            }
        }
    }

    #[test]
    fn er_recovers_known_optimum_and_checks_bounds() {
        // Fix root state 0 by an observed child at t=0. One of four
        // independent t=1 tips is 1, so p01=1/4 and q=ln(2)/2.
        let obs = [None, Some(0), Some(0), Some(0), Some(0), Some(1), None];
        for t in [1., 4e-4, 2.7e8] {
            let tree = parse(
                &format!("(root:0,a:{t},b:{t},c:{t},d:{t},e:{t});"),
                Lengths::Input,
            )
            .unwrap();
            let f = fit(&tree, &obs, [0.5; 2], Model::Er).unwrap();
            assert!((f.rates[0] * t - 2_f64.ln() * 0.5).abs() < 5e-8);
            assert!((f.posterior[6][1] - 0.25).abs() < 5e-8);
            assert!(!f.at_bound);
            let ard = fit(&tree, &obs, [0.5; 2], Model::Ard).unwrap();
            assert!(ard.log_likelihood >= f.log_likelihood);
        }
        let tree = parse("(a:0,b:0);", Lengths::Input).unwrap();
        assert!(fit(&tree, &[None, Some(0), Some(1)], [0.5; 2], Model::Er).is_err());
        let tree = parse("(a:0,b:1e-6);", Lengths::Input).unwrap();
        assert!(
            fit(&tree, &[None, Some(0), Some(1)], [0.5; 2], Model::Er)
                .unwrap()
                .at_bound
        );
    }

    #[test]
    fn ard_recovers_both_transition_rates() {
        // Zero edges fix the root to 0 and its internal child to 1. Each has
        // five positive edges. The MLEs for P01 and P10 are 1/5 and 2/5.
        let obs = [
            None,
            None,
            Some(1),
            Some(0),
            Some(0),
            Some(1),
            Some(1),
            Some(1),
            Some(0),
            Some(0),
            Some(0),
            Some(0),
            Some(0),
        ];
        for t in [1., 7e-4, 2e8] {
            let text =
                format!("((z:0,a:{t},b:{t},c:{t},d:{t},e:{t}):{t},f:0,g:{t},h:{t},i:{t},j:{t});");
            let tree = parse(&text, Lengths::Input).unwrap();
            let f = fit(&tree, &obs, [0.5; 2], Model::Ard).unwrap();
            let a = -0.4_f64.ln() / 3.;
            assert!((f.rates[0] * t - a).abs() < 1e-7);
            assert!((f.rates[1] * t - 2. * a).abs() < 1e-7);
            assert!(!f.at_bound);
        }
    }

    #[test]
    fn wide_polytomy_does_not_underflow() {
        let labels: Vec<_> = (0..2000).map(|i| i.to_string()).collect();
        let tree = parse(&format!("({},unknown);", labels.join(",")), Lengths::Unit).unwrap();
        let mut obs = vec![None];
        obs.extend((0..2000).map(|i| Some(u8::from(i >= 1000))));
        obs.push(None);
        let mut l = Likelihood::new(&tree, &obs, [0.5; 2]);
        assert!(l.score([0.01; 2]).is_finite());
        let p = l.marginals([0.01; 2]);
        assert!((p[0][1] - 0.5).abs() < 1e-9);
        assert!((p.last().unwrap()[1] - 0.5).abs() < 1e-9);
    }
}
