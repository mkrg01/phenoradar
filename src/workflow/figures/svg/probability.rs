use super::super::tables::{Distribution, Folds, Interval, TargetScores};
use super::{Canvas, GRID, INK, Settings, number, width, xml};
use std::fmt::Write;

const L: f64 = 32.;
const B: f64 = 171.;
const TOP: f64 = 21.;

fn y(v: f64) -> f64 {
    B - (B - TOP) * v
}
fn axes(p: &mut Canvas, r: f64, c: &Settings) {
    axes_at(p, L, r, c);
}
fn axes_at(p: &mut Canvas, left: f64, r: f64, c: &Settings) {
    for i in 0..=5 {
        let v = i as f64 / 5.;
        p.line(left, y(v), r, y(v), GRID);
        p.line(left - 2.5, y(v), left, y(v), INK);
        p.text(left - 5., y(v) + 2.3, &number(v), "end");
    }
    p.dashed(left, y(0.5), r, y(0.5));
    p.line(left, TOP, left, B, INK);
    p.line(left, B, r, B, INK);
    p.vertical(
        9.,
        (TOP + B) / 2.,
        &format!("Predicted probability of {}", c.inline_state(1)),
    );
}

pub(super) fn summary(v: &[f64]) -> [f64; 5] {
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
        Style::Fold => (0.18, 0.10, 0.92, None),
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
    let label_width = c
        .trait_state_labels
        .iter()
        .map(|s| s.chars().map(width).sum::<f64>())
        .fold(0., f64::max);
    let left = L.max(label_width + 23.);
    let r = left + (step * n as f64).max(142.);
    let longest = data
        .rows
        .iter()
        .map(|(label, _)| c.fold(label, data.groups).chars().map(width).sum::<f64>())
        .fold(0., f64::max);
    let rotated = longest > step - 3.;
    let bottom = B + if rotated { longest + 18. } else { 22. };
    let mut p = Canvas::new(title, r + 9., bottom + 14.);
    let mid = (left + r) / 2.;
    p.0.push_str(r#"<g transform="translate(0 8)">"#);
    axes_at(&mut p, left, r, c);
    for (j, color) in [&c.colors.trait_0, &c.colors.trait_1]
        .into_iter()
        .enumerate()
    {
        let y = 1. + 9. * j as f64;
        p.text(left - 12., y, &format!("n ({})", c.inline_state(j)), "end");
        p.rect(left - 9., y - 5., 6., 5., color);
    }
    for (i, (label, vs)) in data.rows.iter().enumerate() {
        let label = c.fold(label, data.groups);
        let x = left + (i as f64 + 0.5) * (r - left) / n as f64;
        for (z, color) in [&c.colors.trait_0, &c.colors.trait_1]
            .into_iter()
            .enumerate()
        {
            p.text(x, 1. + z as f64 * 9., &vs[z].len().to_string(), "middle");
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
    let axis = c.held_out();
    p.text(
        mid,
        bottom,
        if data.groups { &axis } else { "CV fold" },
        "middle",
    );
    p.0.push_str("</g>");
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

fn outer_axis(scores: &TargetScores, c: &Settings) -> String {
    if scores.groups {
        c.held_out()
    } else {
        "Held-out fold".into()
    }
}

fn fold_width(scores: &TargetScores, c: &Settings) -> f64 {
    scores
        .labels
        .iter()
        .map(|id| c.fold(id, scores.groups).chars().map(width).sum::<f64>())
        .fold(0., f64::max)
}

// Keep the final fit separate. Neither within-fold selection nor a fixed-penalty
// block deletion is an additional point in this series.
pub(super) fn outer_points(
    p: &mut Canvas,
    scores: &TargetScores,
    c: &Settings,
    top: f64,
    right: f64,
) -> f64 {
    let left = 34.;
    let height = 57.;
    let bottom = top + height;
    let end = right - 60.;
    let step = (end - left) / scores.probs.len() as f64;
    let y = |v: f64| bottom - height * v;
    let labels = fold_width(scores, c);
    let rotate = labels + 4. > step;
    let stride = (9. / step).ceil() as usize;
    let axis_y = bottom + if rotate { labels + 16. } else { 22. };
    p.line(left, top, left, bottom, INK);
    for v in [0., 0.5, 1.] {
        p.text(left - 4., y(v) + 2.3, &number(v), "end");
        if v == 0.5 {
            p.dashed(left, y(v), right, y(v))
        } else {
            p.line(left, y(v), right, y(v), if v == 0. { INK } else { GRID })
        }
    }
    let title = format!("P({})", c.inline_state(1));
    p.vertical(
        10.,
        top + height / 2.,
        if title.chars().map(width).sum::<f64>() <= height {
            &title
        } else {
            "Probability"
        },
    );
    for (i, (id, &v)) in scores.labels.iter().zip(&scores.probs).enumerate() {
        let xx = left + (i as f64 + 0.5) * step;
        let label = c.fold(id, scores.groups);
        write!(
            p.0,
            r#"<g class="outer-probability"><title>{} · {:.6}</title>"#,
            xml(label),
            v
        )
        .unwrap();
        p.circle(xx, y(v), 2.1_f64.min(step * 0.4), INK, true, 1.);
        if i % stride == 0 {
            fold_tick(p, xx, bottom, label, rotate);
        }
        p.0.push_str("</g>");
    }
    p.line(end, top - 3., end, bottom + 3., GRID);
    let cx = (end + right) / 2.;
    let cy = y(scores.final_prob);
    p.diamond(cx, cy, 4., INK);
    let value = xml(&super::evidence::probability(scores.final_prob));
    let label_y = cy + if cy < top + 15. { 13. } else { -7. };
    writeln!(p.0, r##"<text x="{cx}" y="{label_y}" text-anchor="middle" font-weight="bold" stroke="#FFFFFF" stroke-width="2" paint-order="stroke">{value}</text>"##).unwrap();
    p.text(cx, bottom + 10., "Final", "middle");
    p.text((left + end) / 2., axis_y, &outer_axis(scores, c), "middle");
    axis_y
}

fn fold_tick(p: &mut Canvas, x: f64, bottom: f64, label: &str, rotate: bool) {
    if rotate {
        write!(
            p.0,
            r#"<g transform="translate({} {}) rotate(-90)">"#,
            x + 2.35,
            bottom + 4.
        )
        .unwrap();
        p.text(0., 0., label, "end");
        p.0.push_str("</g>");
    } else {
        p.text(x, bottom + 10., label, "middle");
    }
}

pub(super) fn targets(title: &str, rows: &[std::rc::Rc<TargetScores>], c: &Settings) -> Canvas {
    let scores = &rows[0];
    let text_width = |s: &str| s.chars().map(width).sum::<f64>();
    let legend = format!("Probability of {}", c.inline_state(1));
    let left = rows
        .iter()
        .map(|r| text_width(&r.sample))
        .fold(text_width(&legend) + 93., f64::max)
        + 13.;
    let step = (165. / scores.probs.len() as f64).clamp(10., 32.);
    let end = left + step * scores.probs.len() as f64;
    let top = 25.;
    let bottom = top + rows.len() as f64 * 10.;
    let labels = fold_width(scores, c);
    let rotate = labels + 2. > step;
    let axis = bottom + if rotate { labels + 16. } else { 23. };
    let mut p = Canvas::new(title, end + 53., axis + 6.);

    p.text(6., 11., &legend, "start");
    let x = 16. + text_width(&legend);
    super::tree::gradient(&mut p, x, 6., 72., |v| super::tree::state_color(v, c));
    for v in [0., 0.5, 1.] {
        p.text(x + 72. * v, 19., &number(v), "middle");
    }
    p.text((left + end) / 2., 16., "Outer CV", "middle");
    p.text(end + 26., 16., "Final", "middle");
    for (i, row) in rows.iter().enumerate() {
        let y = top + i as f64 * 10.;
        p.text(left - 6., y + 7.3, &row.sample, "end");
        for (j, (id, &v)) in row.labels.iter().zip(&row.probs).enumerate() {
            let label = c.fold(id, row.groups);
            let x = left + j as f64 * step;
            write!(
                p.0,
                "<g><title>{} · {} · {:.6}</title>",
                xml(&row.sample),
                xml(label),
                v
            )
            .unwrap();
            p.rect(x, y, step - 0.45, 9.55, &super::tree::state_color(v, c));
            p.0.push_str("</g>");
            if i == 0 {
                fold_tick(&mut p, x + step / 2., bottom, label, rotate);
            }
        }
        p.rect(
            end + 6.,
            y,
            10.,
            9.55,
            &super::tree::state_color(row.final_prob, c),
        );
        p.text(
            end + 45.,
            y + 7.3,
            &super::evidence::probability(row.final_prob),
            "end",
        );
    }
    p.text((left + end) / 2., axis, &outer_axis(scores, c), "middle");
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
