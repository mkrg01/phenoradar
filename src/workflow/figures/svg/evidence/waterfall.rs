//! Signed OG differences add to the fitted logit, including omitted terms.
use super::{profiles::Profiles, *};
use crate::workflow::figures::tables::Term;

const LEFT: f64 = 349.;
const END: f64 = 474.;
const RIGHT: f64 = 507.;
const MUTED: &str = "#78848F";

struct Axis {
    step: f64,
    first: i32,
    last: i32,
}
impl Axis {
    fn new(values: &[f64]) -> Self {
        let lo = values.iter().copied().fold(0., f64::min);
        let hi = values.iter().copied().fold(0., f64::max);
        if lo == hi {
            return Self {
                step: 0.5,
                first: -2,
                last: 2,
            };
        }
        let unit = 10_f64.powf((hi - lo).log10().floor() - 1.);
        let step = [1., 2., 2.5, 5., 10., 20., 25., 50.]
            .into_iter()
            .map(|m| m * unit)
            .find(|d| (hi / d).ceil() - (lo / d).floor() <= 6.)
            .unwrap_or(100. * unit);
        Self {
            step,
            first: (lo / step).floor() as i32,
            last: (hi / step).ceil() as i32,
        }
    }
    fn x(&self, v: f64) -> f64 {
        LEFT + (END - LEFT) * (v / self.step - self.first as f64) / (self.last - self.first) as f64
    }
    fn draw(&self, p: &mut Canvas, top: f64, bottom: f64) {
        for j in self.first..=self.last {
            let v = j as f64 * self.step;
            let x = self.x(v);
            p.line(x, top, x, bottom, if j == 0 { MUTED } else { "#E9EDF0" });
            p.tick(x, bottom, &number(v));
        }
        p.line(LEFT, bottom, END, bottom, INK);
    }
}

fn signed(v: f64) -> String {
    if v == 0. {
        "0".into()
    } else if !(0.01..10000.).contains(&v.abs()) {
        format!("{v:+.1e}")
    } else {
        format!("{v:+.2}")
    }
}

fn label_lines(t: &Term, limit: f64) -> (Vec<String>, Vec<String>) {
    let id = &t.row.id;
    let name = t.row.label.strip_suffix(&format!(" ({id})"));
    let lines = name
        .filter(|&n| n != id)
        .map(|n| wrap(n, limit))
        .unwrap_or_default();
    (lines, wrap(id, limit))
}

fn hatch(p: &mut Canvas, x: f64, y: f64, w: f64, h: f64, color: &str) {
    write!(p.0,r#"<rect x="{x:.3}" y="{y:.3}" width="{w:.3}" height="{h}" fill="url(#missing)" stroke="{color}" stroke-width="0.5"/>"#).unwrap();
}

fn legend(p: &mut Canvas, c: &Settings, y: f64, mode: &Profiles, missing: bool) {
    let mut items = vec![
        (c.state(0), c.colors.trait_0.as_str()),
        (c.state(1), c.colors.trait_1.as_str()),
    ];
    if matches!(mode, Profiles::Expression(_) | Profiles::Effects(_)) {
        items.push(("Sample", "diamond"));
    }
    if missing {
        items.push((
            if matches!(mode, Profiles::Expression(_)) {
                "Missing TPM"
            } else {
                "No matching residue"
            },
            "hatch",
        ));
    }
    let span = |s: &str| s.chars().map(width).sum::<f64>() + 25.;
    let mut x = 7. + ((270. - items.iter().map(|(s, _)| span(s)).sum::<f64>()) / 2.).max(0.);
    for (s, key) in items {
        match key {
            "diamond" => p.diamond(x + 3., y, 3.3, INK),
            "hatch" => hatch(p, x, y - 2.5, 7., 5., INK),
            color => p.rect(x, y - 2., 6., 4., color),
        }
        p.text(x + 10., y + 2.35, s, "start");
        x += span(s);
    }
}

fn step(p: &mut Canvas, c: &Settings, y: f64, ends: [f64; 2], delta: f64, missing: bool) {
    let [a, b] = ends;
    let color = if delta > 0. {
        &c.colors.trait_1
    } else {
        &c.colors.trait_0
    };
    if missing {
        hatch(p, a.min(b), y - 4., (b - a).abs(), 8., color);
    } else {
        p.rect(a.min(b), y - 4., (b - a).abs(), 8., color);
    }
    p.text(RIGHT, y + 2.35, &signed(delta), "end");
}

pub(in crate::workflow::figures) fn individual(s: &Evidence, c: &Settings) -> String {
    let mut p = Canvas(String::new());
    let y = header(&mut p, s, c, RIGHT);
    let heading = if let Some(scores) = &s.outer {
        super::super::probability::outer_points(&mut p, scores, c, y + 15., RIGHT) + 17.
    } else {
        let prob = probability(s.probability);
        let eq = if prob.starts_with(['<', '>']) {
            ""
        } else {
            "= "
        };
        p.text(
            7.,
            y + 16.,
            &format!("P({}) {eq}{prob}", c.inline_state(1)),
            "start",
        );
        y + 31.
    };
    let mode = Profiles::new(s);
    let missing = s.terms.iter().any(|t| !t.supported);
    if missing {
        p.0.push_str(r##"<defs><pattern id="missing" width="3" height="3" patternUnits="userSpaceOnUse" patternTransform="rotate(35)"><rect width="3" height="3" fill="#FFFFFF"/><path d="M0 0V3" stroke="#66727E" stroke-width="1.1"/></pattern></defs>"##);
    }
    let limit = match mode {
        Profiles::Sites => 126.,
        Profiles::None => 305.,
        _ => 147.,
    };
    let names: Vec<_> = s.terms.iter().map(|t| label_lines(t, limit)).collect();
    let lines = names
        .iter()
        .map(|(a, b)| a.len() + b.len())
        .max()
        .unwrap_or(0);
    let pitch = (lines as f64 * 7.5 + 3.5).max(26.);
    let baseline = heading + 12.;
    let top = baseline + 9.;
    let bottom = top + s.terms.len() as f64 * pitch;
    let other = bottom + 17.;
    let total = other + 17.;
    let mut values = vec![s.totals.baseline];
    for t in &s.terms {
        values.push(values.last().unwrap() + t.delta);
    }
    let remainder = s.totals.logit - values.last().unwrap();
    values.push(s.totals.logit);
    let axis = Axis::new(&values);
    let x = |v| axis.x(v);
    p.0.push_str(r#"<g font-weight="bold">"#);
    p.text(7., heading, "Orthogroup", "start");
    p.text((LEFT + END) / 2., heading, "Cumulative log odds", "middle");
    p.0.push_str("</g>");
    mode.axis(&mut p, heading, top, bottom);
    axis.draw(&mut p, heading + 6., total + 10.);
    let mut prev = baseline;
    for (i, &value) in values.iter().enumerate() {
        let next = if i < s.terms.len() {
            top + (i as f64 + 0.5) * pitch
        } else if i == s.terms.len() {
            other
        } else {
            total
        };
        p.dashed(x(value), prev, x(value), next);
        prev = next;
    }
    for (label, y, color, value) in [
        (
            format!("{} mean", c.state(0)),
            baseline,
            MUTED,
            s.totals.baseline,
        ),
        ("Total".to_owned(), total, INK, s.totals.logit),
    ] {
        p.0.push_str(r#"<g font-weight="bold">"#);
        p.text(338., y + 2.35, &label, "end");
        p.text(RIGHT, y + 2.35, &signed(value), "end");
        p.line(x(0.), y, x(value), y, color);
        p.diamond(x(value), y, 3.5, color);
        p.0.push_str("</g>");
    }
    p.line(7., top, 338., top, GRID);
    for (i, (t, (name, id))) in s.terms.iter().zip(names).enumerate() {
        let y = top + (i as f64 + 0.5) * pitch;
        if i > 0 && t.delta < 0. && s.terms[i - 1].delta >= 0. {
            p.line(7., y - 0.5 * pitch, 338., y - 0.5 * pitch, GRID);
        }
        writeln!(p.0,r#"<g class="og"><title>{} · Raw = {:.6} · {} mean = {:.6} · Δ = {:.6} · {:.2}% of absolute Δ</title>"#,
            xml(&t.row.id),t.raw,xml(c.inline_state(0)),t.baseline,t.delta,s.totals.share(t.delta.abs())).unwrap();
        let mut yy = y + 2.35 - 3.75 * (name.len() + id.len() - 1) as f64;
        for line in &name {
            p.text(7., yy, line, "start");
            yy += 7.5;
        }
        if !name.is_empty() {
            p.0.push_str(r##"<g fill="#526170">"##);
        }
        for line in id {
            p.text(7., yy, &line, "start");
            yy += 7.5;
        }
        if !name.is_empty() {
            p.0.push_str("</g>");
        }
        mode.row(&mut p, c, t, y);
        step(
            &mut p,
            c,
            y,
            [x(values[i]), x(values[i + 1])],
            t.delta,
            !t.supported,
        );
        p.0.push_str("</g>");
    }
    p.text(338., other + 2.35, "Other OGs", "end");
    let delta = if remainder.abs() <= 1e-12 * (1. + s.totals.positive - s.totals.negative) {
        0.
    } else {
        remainder
    };
    step(
        &mut p,
        c,
        other,
        [x(values[s.terms.len()]), x(s.totals.logit)],
        delta,
        false,
    );
    legend(&mut p, c, total - 6., &mode, missing);
    let mut svg = Canvas::new(&s.sample, RIGHT + 8., total + 26.);
    svg.0.push_str(&p.0);
    svg.0.push_str("</svg>\n");
    svg.0
}
