use super::super::tables::{Effects, Row, Selection};
use super::*;

pub(super) fn label_positions(rows: &[Row], top: f64) -> (f64, Vec<f64>, f64) {
    let left = rows
        .iter()
        .map(|r| r.label.chars().map(width).sum::<f64>())
        .fold(0., f64::max)
        .clamp(68., 270.)
        .ceil()
        + 13.;
    let h = row_height(rows.iter().map(|r| r.label.as_str()), left - 13.);
    let positions = (0..rows.len())
        .map(|i| top + (i as f64 + 0.5) * h)
        .collect();
    (left, positions, top + rows.len() as f64 * h)
}
pub(super) fn label(p: &mut Canvas, s: &str, l: f64, y: f64) {
    let lines = wrap(s, l - 13.);
    for (i, t) in lines.iter().enumerate() {
        p.text(
            l - 6.,
            y + 2.35 + (i as f64 - (lines.len() - 1) as f64 / 2.) * 8.5,
            t,
            "end",
        );
    }
}
pub(super) fn limit(max: f64) -> f64 {
    if max <= 0. {
        return 1.;
    }
    let base = 10f64.powf(max.log10().floor());
    [1., 1.2, 1.6, 2., 2.4, 3., 4., 5., 6., 8., 10.]
        .into_iter()
        .map(|x| x * base)
        .find(|&x| x >= max)
        .unwrap_or(max)
}
pub(super) fn axis(p: &mut Canvas, [l, r, t, b]: [f64; 4], name: &str, max: f64, signed: bool) {
    let min = if signed { -max } else { 0. };
    for i in 0..=4 {
        let f = i as f64 / 4.;
        let x = l + f * (r - l);
        let v = min + f * (max - min);
        p.line(x, t, x, b, if v == 0. { INK } else { GRID });
        p.tick(x, b, &number(v));
    }
    p.line(l, b, r, b, INK);
    p.text((l + r) / 2., b + 22., name, "middle");
}
pub(super) fn signed(title: &str, rows: &[Row], c: &Settings) -> Canvas {
    let (l, positions, b) = label_positions(rows, 6.);
    let r = l + 236.;
    let mut p = Canvas::new(title, r + 16., b + 27.);
    let max = limit(
        rows.iter()
            .filter_map(|r| r.coefficient)
            .map(f64::abs)
            .fold(0., f64::max),
    );
    axis(&mut p, [l, r, 6., b], "Signed coefficient", max, true);
    for (row, y) in rows.iter().zip(positions) {
        let beta = row.coefficient.unwrap_or_default();
        label(&mut p, &row.label, l, y);
        let v = beta / max * (r - l) * 0.5;
        p.rect(
            (l + r) / 2. + v.min(0.),
            y - 3.2,
            v.abs(),
            6.4,
            if v < 0. {
                &c.colors.trait_0
            } else {
                &c.colors.trait_1
            },
        );
    }
    p
}

pub(super) fn effects(title: &str, v: &Effects, heat: bool, c: &Settings) -> Canvas {
    let top = if heat { 25. } else { 18. };
    let (l, positions, b) = label_positions(&v.rows, top);
    let cols = v.labels.len();
    let max = limit(v.importance.iter().flatten().copied().fold(0., f64::max));
    let step = (244. / cols as f64).max(8.);
    let r = l + step * cols as f64;
    let longest = v
        .labels
        .iter()
        .map(|s| c.fold(s, v.groups).chars().map(width).sum::<f64>())
        .fold(0., f64::max);
    let rotate = heat && longest > step - 1.;
    let end = if rotate { b + longest + 18. } else { b + 22. };
    let mut p = Canvas::new(title, r + 17., end + 6.);
    for (row, &y) in v.rows.iter().zip(&positions) {
        label(&mut p, &row.label, l, y);
    }
    if heat {
        p.text(l, 12., "OG importance (%)", "start");
        writeln!(
            p.0,
            r##"<defs><linearGradient id="importance"><stop stop-color="#FFFFFF"/><stop offset="1" stop-color="{}"/></linearGradient></defs>"##,
            c.colors.accent
        ).unwrap();
        p.rect(r - 132., 6., 112., 6., "url(#importance)");
        p.text(r - 137., 12., "0", "end");
        p.text(r - 16., 12., &number(max), "start");
        for (j, id) in v.labels.iter().enumerate() {
            let id = c.fold(id, v.groups);
            let x = l + step * (j as f64 + 0.5);
            if rotate {
                writeln!(
                    p.0,
                    r#"<g transform="translate({x} {}) rotate(-90)">"#,
                    b + 5.
                )
                .unwrap();
                p.text(0., 2.2, id, "end");
                p.0.push_str("</g>");
            } else {
                p.text(x, b + 10., id, "middle");
            }
            let mut y0 = top;
            for (i, &y) in positions.iter().enumerate() {
                let h = 2. * (y - y0);
                let value = v.importance[i][j];
                writeln!(p.0,r#"<rect x="{:.3}" y="{y0:.3}" width="{:.3}" height="{:.3}" fill="{}" fill-opacity="{:.5}"><title>{} · {} · {:.4}%</title></rect>"#,x-step/2.,step-0.25,h-0.25,c.colors.accent,value/max,xml(&v.rows[i].id),xml(id),value).unwrap();
                y0 += h;
            }
        }
        p.line(l, b, r, b, INK);
        p.line(l, top, l, b, INK);
        let axis = c.held_out();
        p.text(
            (l + r) / 2.,
            end,
            if v.groups { &axis } else { "CV fold" },
            "middle",
        );
    } else if let Some(beta) = &v.coefficients {
        p.circle(l + 66., 8., 1.4, &c.colors.accent, true, 0.64);
        p.text(l + 71., 10.3, "Outer fit", "start");
        p.diamond(l + 126., 8., 2.65, INK);
        p.text(l + 132., 10.3, "Mean", "start");
        let bound = limit(beta.iter().flatten().map(|x| x.abs()).fold(0., f64::max));
        for (z, matrix, extent, caption) in [
            (0, &v.importance, max, "OG importance (%)"),
            (1, beta, bound, "Signed coefficient"),
        ] {
            let left = l + z as f64 * 132.;
            let right = left + 112.;
            let x = |a: f64| {
                left + 2.
                    + if z == 0 {
                        108. * a / extent
                    } else {
                        54. * (1. + a / extent)
                    }
            };
            axis(
                &mut p,
                [left + 2., right - 2., top, b],
                caption,
                extent,
                z == 1,
            );
            for (i, &y) in positions.iter().enumerate() {
                let mut vals = matrix[i].clone();
                vals.sort_by(f64::total_cmp);
                for (j, &a) in vals.iter().enumerate() {
                    let dy = if cols > 1 {
                        (j as f64 / (cols - 1) as f64 - 0.5) * 4.
                    } else {
                        0.
                    };
                    p.circle(x(a), y + dy, 1.07, &c.colors.accent, true, 0.54);
                }
                p.diamond(x(vals.iter().sum::<f64>() / cols as f64), y, 2.45, INK);
            }
        }
    }
    p
}

// Tick positions in log10 coordinates, labels in the original units.
pub(super) fn log_ticks(low: f64, high: f64, capacity: f64) -> Vec<(f64, String)> {
    let ticks_per_decade = capacity / (high - low);
    let stride = ticks_per_decade.recip().ceil().max(1.) as i32;
    let multiples: &[f64] = if ticks_per_decade >= 3. {
        &[1., 2., 5.]
    } else {
        &[1.]
    };
    let mut ticks = Vec::new();
    for power in low.floor() as i32..=high.ceil() as i32 {
        if power % stride != 0 {
            continue;
        }
        for m in multiples {
            let x = power as f64 + m.log10();
            if x >= low && x <= high {
                let label = if (-3..=3).contains(&power) {
                    number(m * 10f64.powi(power))
                } else {
                    format!("{m}e{power}")
                };
                ticks.push((x, label));
            }
        }
    }
    ticks
}

pub(super) fn tick_step(raw: f64) -> f64 {
    let unit = 10f64.powf(raw.log10().floor());
    [1., 2., 2.5, 5., 10.]
        .into_iter()
        .map(|m| m * unit)
        .find(|&s| s >= raw && s > 0.)
        .unwrap_or(raw)
}

fn linear_ticks(a: f64, b: f64) -> Vec<(f64, String)> {
    let step = tick_step((b - a) / 5.);
    let first = (a / step).ceil();
    let precision = (1. - step.log10().floor()).clamp(0., 12.) as usize;
    (0..=5)
        .map(|i| (first + i as f64) * step)
        .filter(|&u| u <= b + step * 1e-8)
        .map(|u| {
            let label = if u == 0. {
                "0".to_owned()
            } else if precision == 0 {
                format!("{u:.0}")
            } else if step < 0.0001 {
                format!("{u:.2e}")
            } else {
                format!("{u:.precision$}")
                    .trim_end_matches('0')
                    .trim_end_matches('.')
                    .to_owned()
            };
            (u, label)
        })
        .collect()
}

pub(super) fn selection(title: &str, v: &Selection, c: &Settings) -> Canvas {
    let count = v.curves.len();
    let cols = count.min(5);
    let rows = count.div_ceil(cols);
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    let mut a = f64::INFINITY;
    let mut b = f64::NEG_INFINITY;
    let mut min_mean = f64::INFINITY;
    let mut max_mean = f64::NEG_INFINITY;
    for row in v.curves.iter().flat_map(|r| &r.1) {
        lo = lo.min(row.lambda.log10());
        hi = hi.max(row.lambda.log10());
        min_mean = min_mean.min(row.mean);
        max_mean = max_mean.max(row.mean);
        a = a.min(row.mean - row.se.unwrap_or_default());
        b = b.max(row.mean + row.se.unwrap_or_default());
    }
    if hi == lo {
        lo -= 0.5;
        hi += 0.5;
    }
    if b == a {
        a -= 0.05;
        b += 0.05;
    }
    // Transform the original error limits individually. Never discard a
    // nonpositive whisker or add a pseudocount to make a plot logarithmic.
    let log = a > 0. && selection::log_loss_axis(&v.metric, min_mean, max_mean);
    let scale = |u: f64| if log { u.log10() } else { u };
    (a, b) = (scale(a), scale(b));
    let height = if count == 1 {
        122.
    } else if log {
        70.
    } else {
        55.
    };
    let pad = (b - a) * if count == 1 { 0.045 } else { 0.065 };
    let ticks = if log {
        log_ticks(a - pad, b + pad, height / 11.)
    } else {
        linear_ticks(a, b)
    };
    let margin = ticks
        .iter()
        .map(|(_, s)| s.chars().map(width).sum::<f64>() + 18.)
        .fold(36., f64::max);
    let span = if count == 1 {
        308.
    } else {
        ((508. - margin) / cols as f64).min(182.)
    };
    let labeled = v.curves.iter().any(|(id, _)| !id.is_empty());
    let lines = v
        .curves
        .iter()
        .map(|(id, _)| wrap(id, span - 12.).len())
        .max()
        .unwrap_or(1);
    let band = if labeled { lines as f64 * 8.5 + 3. } else { 0. };
    let h = height + band + 19.;
    let w = margin + 2. + span * cols as f64;
    let end = 20. + rows as f64 * h;
    let mut p = Canvas::new(title, w, end + 14.);
    let mid = w / 2. + 13.;
    let label = match v.metric.as_str() {
        "log_loss" if log => "Log loss (log scale)",
        "log_loss" => "Log loss",
        "balanced_accuracy" => "Balanced accuracy",
        "mcc" => "MCC",
        _ => &v.metric,
    };
    p.vertical(8., end / 2. + 5., label);
    let mut axis = if v.ratio {
        "log₁₀(λ / λmax)"
    } else {
        "log₁₀(λ)"
    }
    .to_owned();
    if let Some(alpha) = &v.alpha {
        write!(axis, "   (α = {alpha})").unwrap();
    }
    p.text(mid, end + 8., &axis, "middle");
    p.line(mid - 83., 7., mid - 72., 7., INK);
    p.circle(mid - 77.5, 7., 1.5, INK, true, 1.);
    p.text(mid - 68., 9.4, "Inner CV mean ± s.e.", "start");
    if v.curves.iter().flat_map(|r| &r.1).any(|r| r.selected) {
        p.diamond(mid + 20., 7., 3.6, &c.colors.accent);
        p.text(mid + 27., 9.4, "Selected setting", "start");
    }
    for (i, (id, points)) in v.curves.iter().enumerate() {
        let l = margin + (i % cols) as f64 * span;
        let r = l + span - 12.;
        let t = 20. + (i / cols) as f64 * h + band;
        let bottom = t + height;
        let x = |u: f64| l + 5. + (u - lo) / (hi - lo) * (r - l - 10.);
        let lower_pad = if !log && a >= 0. { pad.min(a) } else { pad };
        let position = |u: f64| bottom - (u - a + lower_pad) / (b - a + pad + lower_pad) * height;
        let y = |u: f64| position(scale(u));
        if !id.is_empty() {
            let caption = wrap(id, span - 12.);
            for (k, text) in caption.iter().rev().enumerate() {
                p.text((l + r) / 2., t - 4. - k as f64 * 8.5, text, "middle");
            }
        }
        for (u, text) in &ticks {
            let yy = position(*u);
            p.line(l, yy, r, yy, GRID);
            if i % cols == 0 {
                p.text(l - 4., yy + 2., text, "end");
            }
        }
        let stride = ((hi - lo) / if count == 1 { 7. } else { 3. })
            .ceil()
            .max(1.);
        let mut tick = (lo / stride).ceil() * stride;
        let mut ticks = vec![];
        while tick <= hi {
            ticks.push(tick);
            tick += stride;
        }
        if ticks.len() < 2 {
            ticks = vec![lo, hi];
        }
        for u in ticks {
            p.line(x(u), t, x(u), bottom, GRID);
            if i + cols >= count {
                p.tick(x(u), bottom, &number(u));
            }
        }
        p.line(l, t, l, bottom, INK);
        p.line(l, bottom, r, bottom, INK);
        for seg in points.windows(2) {
            p.line(
                x(seg[0].lambda.log10()),
                y(seg[0].mean),
                x(seg[1].lambda.log10()),
                y(seg[1].mean),
                INK,
            );
        }
        for pt in points {
            let u = x(pt.lambda.log10());
            write!(
                p.0,
                "<g><title>λ{} = {} · Mean = {}",
                if v.ratio { " / λmax" } else { "" },
                pt.lambda,
                pt.mean
            )
            .unwrap();
            if let Some(se) = pt.se {
                write!(p.0, " · s.e. = {se}").unwrap();
            }
            if pt.selected {
                p.0.push_str(" · Selected");
            }
            p.0.push_str("</title>");
            if let Some(se) = pt.se {
                p.line(u, y(pt.mean - se), u, y(pt.mean + se), "#70797F");
                for yy in [y(pt.mean - se), y(pt.mean + se)] {
                    p.line(u - 1., yy, u + 1., yy, "#70797F");
                }
            }
            if pt.selected {
                p.diamond(
                    u,
                    y(pt.mean),
                    if count == 1 { 3.7 } else { 3.0 },
                    &c.colors.accent,
                );
            } else {
                p.circle(
                    u,
                    y(pt.mean),
                    if count == 1 { 1.4 } else { 0.82 },
                    INK,
                    true,
                    1.,
                );
            }
            p.0.push_str("</g>");
        }
    }
    p
}
