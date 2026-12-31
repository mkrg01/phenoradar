use super::super::tables::{Distribution, Folds, Interval};
use super::{Canvas, GRID, INK, Settings, number, width, xml};
use std::fmt::Write;

const L: f64 = 32.;
const B: f64 = 171.;
const TOP: f64 = 21.;

fn y(v: f64) -> f64 {
    B - 3. - (B - TOP - 6.) * v
}
fn axes(p: &mut Canvas, r: f64, c: &Settings) {
    for i in 0..=5 {
        let v = i as f64 / 5.;
        p.line(L, y(v), r, y(v), GRID);
        p.line(L - 2.5, y(v), L, y(v), INK);
        p.text(L - 5., y(v) + 2.3, &number(v), "end");
    }
    p.dashed(L, y(0.5), r, y(0.5));
    p.line(L, TOP, L, B, INK);
    p.line(L, B, r, B, INK);
    p.vertical(
        9.,
        (TOP + B) / 2.,
        &format!("Predicted probability of {}", c.inline_state(1)),
    );
}

fn summary(v: &[f64]) -> [f64; 5] {
    let quantile = |f| crate::workflow::profiles::quantile(v, f);
    let (q1, m, q3) = (quantile(0.25), quantile(0.5), quantile(0.75));
    let span = 1.5 * (q3 - q1);
    let min = v
        .iter()
        .find(|&&x| x >= q1 - span)
        .copied()
        .unwrap_or(q1)
        .min(q1);
    let max = v
        .iter()
        .rev()
        .find(|&&x| x <= q3 + span)
        .copied()
        .unwrap_or(q3)
        .max(q3);
    [min, q1, m, q3, max]
}

// Values are sorted once by the table reader. Preserve ties and all outliers.
// Horizontal position encodes rank within this group, never the input row order.
fn distribution(p: &mut Canvas, v: &[f64], x: f64, step: f64, color: &str, fold: bool) {
    box_points(
        p,
        v,
        x,
        step,
        color,
        if fold { Style::Fold } else { Style::Trait },
        y,
    );
}

pub(super) enum Style {
    Trait,
    Fold,
    Expression,
}
pub(super) fn box_points(
    p: &mut Canvas,
    v: &[f64],
    x: f64,
    step: f64,
    color: &str,
    style: Style,
    y: impl Fn(f64) -> f64,
) {
    let n = v.len();
    if n == 0 {
        return;
    }
    let (w, spread, radius, mean) = match style {
        Style::Trait => (
            0.275,
            0.17,
            if n > 100 { 1.18 } else { 1.52 },
            Some((2.65, INK)),
        ),
        Style::Fold => (0.18, 0.08, 0.92, Some((1.85, color))),
        Style::Expression => (0.34, 0.28, 0.75, None),
    };
    let (w, spread) = (w * step, spread * step);
    let [lo, q1, median, q3, hi] = summary(v);
    let show_box = matches!(style, Style::Trait) || n >= 3;
    writeln!(p.0, r#"<g class="distribution" data-n="{n}">"#).unwrap();
    if show_box {
        for (v, q) in [(lo, q1), (hi, q3)] {
            p.line(x, y(v), x, y(q), "#5A626C");
            p.line(x - w * 0.5, y(v), x + w * 0.5, y(v), "#5A626C");
        }
        writeln!(p.0,r#"<rect class="iqr" x="{:.3}" y="{:.4}" width="{:.3}" height="{:.4}" fill="{color}" fill-opacity="0.23" stroke="{color}" stroke-width="0.55" stroke-opacity="0.72"/>"#,x-w,y(q3),2.*w,y(q1)-y(q3)).unwrap();
    }
    for (i, &value) in v.iter().enumerate() {
        let dx = if n == 1 {
            0.
        } else {
            spread * (2. * i as f64 / (n - 1) as f64 - 1.)
        };
        writeln!(
            p.0,
            r#"<circle cx="{:.5}" cy="{:.5}" r="{radius}" fill="{color}" opacity="0.74"/>"#,
            x + dx,
            y(value)
        )
        .unwrap();
    }
    if show_box {
        let yy = y(median);
        writeln!(p.0,r#"<line class="median" x1="{:.3}" x2="{:.3}" y1="{yy:.4}" y2="{yy:.4}" stroke="{INK}" stroke-width="0.8"/>"#,x-w,x+w).unwrap();
    }
    if let Some((r, fill)) = mean {
        p.diamond(x, y(v.iter().sum::<f64>() / n as f64), r, fill);
    }
    p.0.push_str("</g>\n");
}

pub(super) fn by_trait(title: &str, data: &Distribution, c: &Settings) -> Canvas {
    let count = data.iter().filter(|v| !v.is_empty()).count();
    let width = if count == 3 { 362. } else { 252. };
    let mut p = Canvas::new(title, width, 199.);
    let r = width - 8.;
    axes(&mut p, r, c);
    let step = (r - L) / count as f64;
    let mut x = L + step / 2.;
    for (i, v) in data.iter().enumerate() {
        if v.is_empty() {
            continue;
        }
        distribution(
            &mut p,
            v,
            x,
            step.min(188.),
            [&c.colors.trait_0, &c.colors.trait_1, &c.colors.accent][i],
            false,
        );
        p.text(x, 15., &format!("n = {}", v.len()), "middle");
        p.text(
            x,
            B + 12.,
            if i == 2 { "Unlabeled" } else { c.state(i) },
            "middle",
        );
        x += step;
    }
    let mid = (L + r) / 2.;
    p.diamond(mid - 13., 192., 2.6, INK);
    p.text(mid - 7., 194.3, "Mean", "start");
    p
}

pub(super) fn by_fold(title: &str, data: &Folds, c: &Settings) -> Canvas {
    let n = data.rows.len();
    let step = (478. / n as f64).clamp(20., 70.);
    let [extra0, extra1] = super::state_padding(c);
    let r = L + (step * n as f64).max(142. + extra0 + extra1);
    let longest = data
        .rows
        .iter()
        .map(|(label, _)| c.fold(label, data.groups).chars().map(width).sum::<f64>())
        .fold(0., f64::max);
    let rotated = longest > step - 3.;
    let bottom = B + if rotated { longest + 19. } else { 24. };
    let mut p = Canvas::new(title, r + 9., bottom + 27.);
    axes(&mut p, r, c);
    let mid = (L + r) / 2.;
    for (i, (label, vs)) in data.rows.iter().enumerate() {
        let label = c.fold(label, data.groups);
        let x = L + (i as f64 + 0.5) * (r - L) / n as f64;
        for (z, color) in [&c.colors.trait_0, &c.colors.trait_1]
            .into_iter()
            .enumerate()
        {
            p.text(
                x,
                bottom + z as f64 * 9.,
                &vs[z].len().to_string(),
                "middle",
            );
            distribution(
                &mut p,
                &vs[z],
                x + (z as f64 - 0.5) * step * 0.48,
                step,
                color,
                true,
            );
        }
        if rotated {
            writeln!(
                p.0,
                r#"<g transform="translate({x} {}) rotate(-90)">"#,
                B + 5.
            )
            .unwrap();
            p.text(0., 2., label, "end");
            p.0.push_str("</g>");
        } else {
            p.tick(x, B, label);
        }
    }
    let start = mid - 55. - (extra0 + extra1) / 2.;
    for (x, color, s) in [
        (start, &c.colors.trait_0, c.state(0)),
        (start + 40. + extra0, &c.colors.trait_1, c.state(1)),
    ] {
        p.rect(x, 7., 7., 5., color);
        p.text(x + 10., 12., s, "start");
    }
    let mean = start + 84. + extra0 + extra1;
    p.diamond(mean, 9.5, 2.6, INK);
    p.text(mean + 6., 12., "Mean", "start");
    let axis = c.held_out();
    for z in 0..2 {
        let yy = bottom + z as f64 * 9.;
        p.rect(
            L - 12.,
            yy - 4.8,
            6.,
            5.,
            [&c.colors.trait_0, &c.colors.trait_1][z],
        );
        p.text(L - 16., yy, "n", "end");
    }
    let bottom = bottom + 21.;
    p.text(
        mid,
        bottom,
        if data.groups { &axis } else { "CV fold" },
        "middle",
    );
    p
}

pub(super) fn histogram(title: &str, bins: &[usize; 10], c: &Settings) -> Canvas {
    let (l, b, w) = (35., 126., 30.);
    let mut p = Canvas::new(title, 346., 155.);
    let max = *bins.iter().max().unwrap() as f64;
    let step = 10f64.powf((max / 4.).log10().floor()).max(1.);
    let step = (max / (4. * step)).ceil() * step;
    let y = |n: f64| b - n * 106. / max;
    for j in 0..=10 {
        p.tick(l + w * j as f64, b, &number(j as f64 / 10.));
    }
    for j in 0..=(max / step) as usize {
        let v = step * j as f64;
        p.line(l - 2.5, y(v), l, y(v), INK);
        p.text(l - 5., y(v) + 2.3, &number(v), "end");
    }
    for (i, &n) in bins.iter().enumerate() {
        let x = l + i as f64 * w;
        p.rect(
            x + 0.35,
            y(n as f64),
            w - 0.7,
            b - y(n as f64),
            &c.colors.accent,
        );
        p.text(x + w / 2., y(n as f64) - 3., &n.to_string(), "middle");
    }
    p.line(l, 8., l, b, INK);
    p.line(l, b, l + w * 10., b, INK);
    p.vertical(8., 67., "Number of samples");
    p.text(
        l + 5. * w,
        b + 22.,
        &format!("Predicted probability of {}", c.inline_state(1)),
        "middle",
    );
    p
}

pub(super) fn robustness(title: &str, items: &[Interval], c: &Settings) -> Canvas {
    let count = items.len();
    let r = 369.;
    let mut p = Canvas::new(title, 382., 200.);
    let x = |i: usize| {
        if count == 1 {
            (r + L) / 2.
        } else {
            L + 5. + (r - L - 10.) * i as f64 / (count - 1) as f64
        }
    };
    axes(&mut p, r, c);
    for (i, row) in items.iter().enumerate() {
        let xx = x(i);
        writeln!(p.0, "<g><title>{}</title>", xml(&row.id)).unwrap();
        let col = if row.stable {
            &c.colors.trait_1
        } else {
            &c.colors.trait_0
        };
        p.line(xx, y(row.low), xx, y(row.high), col);
        p.circle(xx, y(row.prob), 1.35, col, row.stable, 1.);
        p.0.push_str("</g>");
    }
    let n = items.iter().filter(|r| r.stable).count();
    p.circle(103., 10., 2., &c.colors.trait_1, true, 1.);
    p.text(109., 12., &format!("Stable ({n})"), "start");
    p.circle(194., 10., 2., &c.colors.trait_0, false, 1.);
    p.text(
        200.,
        12.,
        &format!("Reached or crossed 0.5 ({})", count - n),
        "start",
    );
    for i in 0..=5.min(count - 1) {
        let j = i * (count - 1) / 5.min(count - 1).max(1);
        p.tick(x(j), B, &(j + 1).to_string());
    }
    p.text(
        (r + L) / 2.,
        B + 22.,
        "Rank by full-model probability (≥ 0.5)",
        "middle",
    );
    p
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn interpolated_quartiles_and_tukey_range() {
        assert_eq!(summary(&[0., 1., 2., 3., 9.]), [0., 1., 2., 3., 3.]);
        assert_eq!(summary(&[0., 1.]), [0., 0.25, 0.5, 0.75, 1.]);
        assert_eq!(summary(&[0.5]), [0.5; 5]);
    }
}
