//! Annotations and observed shares have different row rankings and scales.
use super::super::tables::enrichment::{Kind, Matrix};
use super::{
    Canvas, GRID, INK, Settings, number,
    tree::{gradient, tint},
    width, wrap, xml,
};
use std::fmt::Write;

pub(super) fn draw(title: &str, m: &Matrix, c: &Settings) -> Canvas {
    let dots = m.kind == Kind::Annotation;
    let measure = match m.kind {
        Kind::Annotation => "Annotation",
        Kind::Contribution if m.binary => "Share of selected features (%)",
        Kind::Contribution => "Share of observed weight (%)",
        Kind::Cpm => "log₂(CPM + 1)",
        Kind::Profile => "Within-OG share of CPM (%)",
    };
    let contribution = m.kind == Kind::Contribution;
    let high = m
        .rows
        .iter()
        .take(super::super::tables::enrichment::ROWS)
        .flat_map(|r| &r.1)
        .copied()
        .filter(|v| v.is_finite())
        .fold(0., f64::max);
    let max = if m.kind == Kind::Cpm {
        high.ceil().max(1.)
    } else {
        [1., 2., 5., 10., 20., 25., 50., 75., 100.]
            .into_iter()
            .find(|v| *v >= high)
            .unwrap_or(100.)
    };
    let shade = |v: f64| {
        let f = (v / max).clamp(0., 1.);
        tint(
            "#F5F7F8",
            &c.colors.accent,
            if contribution { f.sqrt() } else { f },
        )
    };
    let extent = |text: &str| text.chars().map(width).sum::<f64>();
    let margin = m
        .rows
        .iter()
        .map(|r| extent(&r.0))
        .fold(0., f64::max)
        .clamp(130., 259.);
    let left = margin + 12.;
    let columns: Vec<_> = m.labels.iter().map(|s| wrap(s, 131.)).collect();
    let longest = columns
        .iter()
        .flatten()
        .map(|s| extent(s))
        .fold(0., f64::max);
    let mut right = left;
    let cols: Vec<_> = columns
        .iter()
        .map(|lines| {
            let w = (8.25 * lines.len() as f64 + 3.)
                .max(((504. - left) / columns.len() as f64).clamp(19., 28.));
            right += w;
            (right - w, w)
        })
        .collect();
    let top = (longest + 13.).max(42.);
    let h = super::row_height(m.rows.iter().map(|r| r.0.as_str()), margin);
    let mut bottom = top;
    let rows: Vec<_> = m
        .rows
        .iter()
        .map(|(label, _)| {
            let lines = wrap(label, margin);

            bottom += h;
            (bottom - h, h, lines)
        })
        .collect();
    let mut p = Canvas::new(title, right + 6., bottom + 5.);
    if !dots {
        let x = left - 116.;
        p.text(x + 52., top - 26., measure, "middle");
        gradient(&mut p, x, top - 22., 104., |f| {
            shade(max * if contribution { f * f } else { f })
        });
        let ticks = &[0., 0.25, 0.5, 1.];
        for &v in ticks {
            let pos = x + 104. * if contribution { f64::sqrt(v) } else { v };
            p.line(pos, top - 17., pos, top - 15., INK);
            p.text(pos, top - 8., &number(v * max), "middle");
        }
    }
    for ((x, w), lines) in cols.iter().zip(&columns) {
        let cx = x + w * 0.5;
        let y = top - 5.;
        writeln!(
            p.0,
            r#"<g transform="translate({cx:.2} {y:.2}) rotate(-90)">"#
        )
        .unwrap();
        for (k, line) in lines.iter().enumerate() {
            p.text(
                0.,
                2.35 + (k as f64 - (lines.len() - 1) as f64 / 2.) * 8.25,
                line,
                "start",
            );
        }
        p.0.push_str("</g>");
        if dots {
            p.line(cx, top, cx, bottom, GRID)
        }
    }
    for (i, ((y, h, lines), (og, values))) in rows.iter().zip(&m.rows).enumerate() {
        let mid = y + h * 0.5;
        for (k, line) in lines.iter().enumerate() {
            p.text(
                left - 5.,
                mid + 2.35 + (k as f64 - (lines.len() - 1) as f64 / 2.) * 8.3,
                line,
                "end",
            );
        }
        if dots {
            p.line(left, mid, right, mid, GRID)
        }
        let other = contribution && i == super::super::tables::enrichment::ROWS;
        if other {
            p.line(5., *y, right, *y, INK)
        }
        for ((&(x, w), &value), label) in cols.iter().zip(values).zip(&m.labels) {
            let cx = x + w * 0.5;
            if dots {
                if value > 0. {
                    writeln!(p.0, "<g><title>{} · {}</title>", xml(og), xml(label)).unwrap();
                    p.circle(cx, mid, 2.65, &c.colors.accent, true, 1.);
                    p.0.push_str("</g>");
                }
                continue;
            }
            let text = if value.is_finite() {
                number(value)
            } else {
                "undefined".to_owned()
            };
            writeln!(
                p.0,
                "<g><title>{} · {} · {} {}</title>",
                xml(og),
                xml(label),
                measure,
                text
            )
            .unwrap();
            if value.is_finite() && other {
                p.text(cx, mid + 2.35, &format!("{value:.0}%"), "middle");
            } else if value.is_finite() {
                let fill = shade(value);
                p.rect(x + 0.33, y + 0.42, w - 0.66, h - 0.84, &fill);
            } else {
                p.rect(cx - 2., mid - 0.4, 4., 0.8, "#636C73");
            }
            p.0.push_str("</g>");
        }
    }
    p
}

pub(super) fn stability(
    title: &str,
    rows: &[super::super::tables::enrichment::Stability],
    c: &Settings,
) -> Canvas {
    let has_final = rows.iter().any(|r| r.final_ratio.is_some());
    let label_width = rows
        .iter()
        .map(|r| r.label.chars().map(width).sum::<f64>())
        .fold(0., f64::max)
        .clamp(75., 207.);
    let left = label_width + 12.;
    let right = left + 198.;
    let freq = right + 44.;
    let adj = freq + 46.;
    let mut pos = 17.;
    let h = super::row_height(rows.iter().map(|r| r.label.as_str()), label_width).max(15.);
    let labels: Vec<_> = rows
        .iter()
        .map(|r| {
            let words = wrap(&r.label, label_width);

            pos += h;
            (pos - h / 2., words)
        })
        .collect();
    let bottom = pos + 2.;
    let mut p = Canvas::new(title, if has_final { adj } else { freq } + 7., bottom + 27.);
    let mut low = 1f64;
    let mut high = 1f64;
    for r in rows {
        for value in r.folds.iter().map(|a| a.1).chain(r.final_ratio) {
            low = low.min(value);
            high = high.max(value);
        }
    }
    let (ticks, min, max, scale) = super::ratio_axis(low, high);
    let x = |v: f64| left + (scale.position(v) - min) / (max - min) * (right - left);
    for v in ticks {
        p.line(x(v), 16., x(v), bottom, GRID);
        p.tick(x(v), bottom, &number(v));
    }
    p.line(x(1.), 16., x(1.), bottom, "#677884");
    p.line(left, bottom, right, bottom, INK);
    p.text(
        (left + right) / 2.,
        bottom + 22.,
        scale.label("Enrichment (observed / expected)"),
        "middle",
    );
    let gray = "#647582";
    p.circle(left + 4., 8., 1.3, gray, true, 0.8);
    p.text(left + 10., 10.3, "Outer fold", "start");
    let diamond = |p: &mut Canvas, x: f64, y: f64| {
        writeln!(p.0,r##"<path d="M{x:.2} {:.2}l3.2 3.2 -3.2 3.2 -3.2 -3.2Z" stroke="#fff" stroke-width="0.6" fill="{}"/>"##,y-3.2,c.colors.accent).unwrap();
    };
    if has_final {
        diamond(&mut p, left + 59., 8.);
        p.text(left + 66., 10.3, "Final fit", "start");
        p.text(adj, 10.3, "Adj. P (final)", "end");
    }
    p.text(freq, 10.3, "Sig. folds", "end");
    for (r, (y, lines)) in rows.iter().zip(labels) {
        for (j, s) in lines.iter().enumerate() {
            p.text(
                left - 6.,
                y + 2.35 + (j as f64 - (lines.len() - 1) as f64 * 0.5) * 8.4,
                s,
                "end",
            );
        }
        for (i, (id, v)) in r.folds.iter().enumerate() {
            let rank = (i as f64 + 0.5) / r.folds.len() as f64 - 0.5;
            let offset = if has_final { -2.15 } else { 0. };
            writeln!(p.0, "<g><title>Fold {} · {v:.5}</title>", xml(id)).unwrap();
            p.circle(x(*v), y + offset - 5.2 * rank, 1.03, gray, true, 0.65);
            p.0.push_str("</g>");
        }
        if let Some(v) = r.final_ratio {
            diamond(&mut p, x(v), y + 3.25);
        }
        if has_final {
            p.text(
                adj,
                y + 2.35,
                &r.final_p_adjusted.map(number).unwrap_or_else(|| "–".into()),
                "end",
            );
        }
        let counts = if r.n_tested == 0 {
            "–".to_owned()
        } else {
            format!("{}/{}", r.n_significant, r.n_tested)
        };
        writeln!(
            p.0,
            "<g><title>{} of {} folds tested</title>",
            r.n_tested, r.n_folds
        )
        .unwrap();
        p.text(freq, y + 2.35, &counts, "end");
        p.0.push_str("</g>");
    }
    p
}
