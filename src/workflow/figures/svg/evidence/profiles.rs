//! Within-class observations for the OG rows in an individual prediction.
use super::*;
use crate::workflow::figures::tables::{Site, Term};
use std::collections::BTreeMap;

const LEFT: f64 = 163.;
const RIGHT: f64 = 322.;

pub(super) enum Profiles {
    Expression(f64),
    Sites,
    // Older runs can contain training effects without residue profiles.
    Effects(f64),
    None,
}

impl Profiles {
    pub(super) fn new(s: &Evidence) -> Self {
        if !s.is_amino_acid() {
            let mut hi = 1_f64;
            for t in &s.terms {
                if let Some(v) = t.tpm {
                    hi = hi.max((1. + v).log2());
                }
                if let Some(groups) = t.points.as_ref().and_then(|p| p.expression.as_ref()) {
                    for g in groups {
                        if let Some(&last) = g.last() {
                            hi = hi.max(last);
                        }
                    }
                }
            }
            Self::Expression(4. * (hi / 4.).ceil())
        } else if s.terms.iter().any(|t| !t.sites.is_empty()) {
            Self::Sites
        } else if s.terms.iter().any(|t| t.ranges.is_some()) {
            let mut hi = 0_f64;
            for t in &s.terms {
                hi = hi.max(t.delta.abs());
                for v in t
                    .points
                    .iter()
                    .flat_map(|p| p.delta.iter().flatten())
                    .chain(t.ranges.iter().flatten().flatten())
                {
                    hi = hi.max(v.abs());
                }
            }
            Self::Effects(if hi > 0. { hi } else { 1. })
        } else {
            Self::None
        }
    }

    pub(super) fn axis(&self, p: &mut Canvas, heading: f64, top: f64, bottom: f64) {
        let (title, lo, hi) = match self {
            Self::Sites => {
                for (x, label) in [
                    (160., "Site"),
                    (241., "Residue frequency"),
                    (319., "Sample"),
                ] {
                    p.text(x, heading, label, "middle");
                }
                return;
            }
            Self::Expression(hi) => ("log₂(TPM + 1)", 0., *hi),
            Self::Effects(hi) => ("OG contribution (Δ log odds)", -*hi, *hi),
            Self::None => return,
        };
        p.text((LEFT + RIGHT) / 2., heading, title, "middle");
        for k in 0..=4 {
            let q = k as f64 / 4.;
            let x = LEFT + q * (RIGHT - LEFT);
            p.line(x, top, x, bottom, "#EDF0F2");
            p.tick(x, bottom, &number(lo + q * (hi - lo)));
        }
        p.line(LEFT, bottom, RIGHT, bottom, INK);
    }

    pub(super) fn row(&self, p: &mut Canvas, c: &Settings, t: &Term, y: f64) {
        let colors = [&c.colors.trait_0, &c.colors.trait_1];
        match self {
            Self::Sites => {
                let n = t.sites.len();
                if n == 0 {
                    p.text(241., y + 2.35, "–", "middle");
                    return;
                }
                let span = 119. / n as f64;
                for (k, site) in t.sites.iter().enumerate() {
                    let start = 181.5 + k as f64 * span;
                    let dx = if n == 1 { 0. } else { (k as f64 - 0.5) * 22. };
                    p.text(160. + dx, y + 2.35, &site.position.to_string(), "middle");
                    residues(p, site, colors, start, y, span - 2., 319. + dx);
                }
            }
            Self::Expression(hi) => {
                let x = |v: f64| LEFT + (RIGHT - LEFT) * v / hi;
                if let Some(g) = t.points.as_ref().and_then(|p| p.expression.as_ref()) {
                    for i in 0..2 {
                        violin(p, &g[i], y, if i == 0 { -1. } else { 1. }, *hi, colors[i]);
                    }
                }
                if let Some(tpm) = t.tpm {
                    write!(
                        p.0,
                        r#"<g class="sample-expression"><title>TPM = {tpm}</title>"#
                    )
                    .unwrap();
                    p.diamond(x((1. + tpm).log2()), y, 3.1, INK);
                    p.0.push_str("</g>");
                } else {
                    p.text((LEFT + RIGHT) / 2., y + 2.35, "×", "middle");
                }
            }
            Self::Effects(hi) => {
                let x = |v: f64| (LEFT + RIGHT) / 2. + (RIGHT - LEFT) * v / (2. * hi);
                if let Some(q) = t.ranges {
                    for j in 0..2 {
                        let yy = y + if j == 0 { -5. } else { 5. };
                        let [a, b, d] = q[j].map(x);
                        p.rect(a, yy - 1., d - a, 2., colors[j]);
                        p.line(b, yy - 3., b, yy + 3., colors[j]);
                        if let Some(obs) = &t.points {
                            dots(p, &obs.delta[j], x, yy, colors[j]);
                        }
                    }
                }
                p.diamond(x(t.delta), y, 3.1, INK);
            }
            Self::None => {}
        }
    }
}

fn dots(p: &mut Canvas, values: &[f64], x: impl Fn(f64) -> f64, y: f64, color: &str) {
    for (j, &v) in values.iter().enumerate() {
        let dy = 2.8 * ((j as f64 + 0.5) / values.len() as f64 - 0.5);
        writeln!(
            p.0,
            r#"<circle cx="{:.2}" cy="{:.2}" r="0.55" fill="{color}" fill-opacity="0.54"/>"#,
            x(v),
            y + dy
        )
        .unwrap();
    }
}

// Reflect the Gaussian kernel at zero. The two half violins have the same
// maximum height, independent of the number of observations in each class.
fn violin(p: &mut Canvas, v: &[f64], mid: f64, side: f64, hi: f64, color: &str) {
    let n = v.len();
    if n == 0 {
        return;
    }
    let median = (v[(n - 1) / 2] + v[n / 2]) / 2.;
    let x = |a: f64| LEFT + (RIGHT - LEFT) * a / hi;
    let y = mid + 3.25 * side;
    write!(
        p.0,
        r#"<g class="training-expression"><title>n = {n} · Median = {:.3}</title>"#,
        median
    )
    .unwrap();
    if n > 1 && v[0] < v[n - 1] {
        const H: f64 = 0.32;
        let lo = (v[0] - 3.5 * H).max(0.);
        let end = (v[n - 1] + 3.5 * H).min(hi);
        let kernel = |z: f64| (-0.5 * (z / H).powi(2)).exp();
        let axis = |j: usize| lo + (end - lo) * j as f64 / 120.;
        let density: [f64; 121] = std::array::from_fn(|j| {
            let t = axis(j);
            v.iter().map(|&a| kernel(t - a) + kernel(t + a)).sum()
        });
        let peak = density.iter().copied().fold(0., f64::max);
        write!(p.0, r#"<path d="M{:.2},{y:.2}"#, x(lo)).unwrap();
        for (j, d) in density.iter().enumerate() {
            write!(p.0, " L{:.2},{:.2}", x(axis(j)), y + side * 7.45 * d / peak).unwrap();
        }
        writeln!(p.0,r#" L{:.2},{y:.2} Z" fill="{color}" fill-opacity="0.20" stroke="{color}" stroke-width="0.42"/>"#,x(end)).unwrap();
    }
    dots(p, v, x, y + side * 1.4, color);
    p.rect(x(median) - 0.44, y + side * 2.1 - 2.5, 0.88, 5., color);
    p.0.push_str("</g>");
}

fn by_frequency(freq: &BTreeMap<char, f64>) -> Vec<char> {
    let mut order: Vec<_> = freq.keys().copied().collect();
    order.sort_by(|a, b| freq[b].total_cmp(&freq[a]).then(a.cmp(b)));
    order
}

fn tip(m: &BTreeMap<char, f64>) -> String {
    if m.is_empty() {
        return "No observation".into();
    }
    by_frequency(m)
        .into_iter()
        .map(|a| format!("{a} {:.3}%", 100. * m[&a]))
        .collect::<Vec<_>>()
        .join(" · ")
}

fn residues(
    p: &mut Canvas,
    site: &Site,
    colors: [&String; 2],
    x: f64,
    y: f64,
    w: f64,
    sample: f64,
) {
    let mut total = site.groups[0].clone();
    for (&aa, &f) in &site.groups[1] {
        *total.entry(aa).or_default() += f;
    }
    let order = by_frequency(&total);
    write!(
        p.0,
        r#"<g class="residue-profile" data-site="{}">"#,
        site.position
    )
    .unwrap();
    for (j, group) in site.groups.iter().enumerate() {
        let top = y - 9.6 + 10. * j as f64;
        write!(
            p.0,
            "<g><title>Site {} · n = {} · {}</title>",
            site.position,
            site.counts[j],
            tip(group)
        )
        .unwrap();
        let mut left = x;
        if group.is_empty() {
            p.text(x + w / 2., top + 6.8, "–", "middle");
        }
        for aa in &order {
            if let Some(f) = group.get(aa) {
                let width = w * f;
                p.rect(left, top, width, 9.1, colors[j]);
                if left > x {
                    p.line(left, top, left, top + 9.1, "#FFFFFF");
                }
                if width >= 7. {
                    write!(p.0,r##"<text x="{:.2}" y="{:.2}" font-size="6.5" text-anchor="middle" fill="#FFFFFF" font-weight="bold">{aa}</text>"##,left+width/2.,top+6.85).unwrap();
                }
                left += width;
            }
        }
        p.0.push_str("</g>");
    }
    let raw = by_frequency(&site.sample);
    let observed = match raw.as_slice() {
        [] => "–".into(),
        [a] => a.to_string(),
        [a, b] => format!("{a}/{b}"),
        [a, b, ..] => format!("{a}/{b}…"),
    };
    write!(p.0,r#"<g><title>Sample · {}</title><text x="{sample}" y="{:.2}" text-anchor="middle" font-weight="bold" font-size="{}">{observed}</text></g></g>"#,tip(&site.sample),y+2.6,if raw.len()<=1 {9.} else {6.5}).unwrap();
}
