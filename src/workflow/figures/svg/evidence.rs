//! Individual held-out predictions and validation-group contrasts.
use super::super::tables::{Contrasts, Evidence};
use super::models::{axis, label, label_positions, limit};
use super::*;

fn range(p: &mut Canvas, start: f64, end: f64, y: f64, color: &str) {
    writeln!(p.0,r#"<line x1="{start:.3}" y1="{y:.3}" x2="{end:.3}" y2="{y:.3}" stroke-width="1.6" stroke="{color}" stroke-linecap="round"/>"#).unwrap();
}
fn probability(x: f64) -> String {
    if x > 0. && x < 0.001 {
        "<0.001".into()
    } else if x > 0.999 && x < 1. {
        ">0.999".into()
    } else {
        format!("{x:.3}")
    }
}
pub(in crate::workflow::figures) fn individual(s: &Evidence, c: &Settings) -> String {
    let rows: Vec<_> = s.terms.iter().map(|t| t.row.clone()).collect();
    let (label_width, _, _) = label_positions(&rows, 0.);
    let l = label_width.max(149.);
    let [extra0, extra1] = state_padding(c);
    let r = l + 224_f64.max(188. + extra0 + extra1);
    let subtitle = match s.state {
        Some(state) if s.group.is_some() => {
            let group = s.group.as_deref().unwrap();
            let display = if c.group_labels.contains_key(group) {
                c.group(group).to_string()
            } else {
                format!("{} {}", c.group_display_name, group)
            };
            format!("{}   ·   {display}", c.state(state))
        }
        Some(state) if !s.fold.is_empty() => format!("{}   ·   Fold {}", c.state(state), s.fold),
        Some(state) => c.state(state).to_owned(),
        None => "Unlabeled".to_owned(),
    };
    let lines = wrap(&s.sample, r - 123.);
    let state_lines = wrap(&subtitle, 110.);
    let yy = 22. + (lines.len().max(state_lines.len()) - 1) as f64 * 9.;
    let reference = s.reference.unwrap();
    let train = s.terms.iter().any(|t| t.ranges.is_some());
    let top = yy + 58.;
    let mut b = top;
    let mut labels = vec![];
    for t in &s.terms {
        let lines = wrap(&t.row.label, l - 13.);
        let height = (lines.len() as f64 * 8.5 + 4.).max(if train { 18. } else { 14. });
        labels.push((b + height / 2., lines, b));
        b += height;
    }
    let mut p = Canvas::new(
        &s.sample,
        r + 16.,
        if rows.is_empty() { top + 3. } else { b + 29. },
    );
    for (i, line) in lines.iter().enumerate() {
        p.text(6., 10. + 9. * i as f64, line, "start");
    }
    for (i, line) in state_lines.iter().enumerate() {
        p.text(r, 10. + i as f64 * 9., line, "end");
    }
    let x = |v: f64| l + (r - l - 28.) * v;
    p.dashed(x(0.5), yy - 4., x(0.5), yy + 16.);
    let color = if s.probability >= 0.5 {
        &c.colors.trait_1
    } else {
        &c.colors.trait_0
    };
    for (j, (name, a)) in [
        ("Predicted probability", s.probability),
        ("Unsupported OGs at reference", reference),
    ]
    .into_iter()
    .enumerate()
    {
        let y = yy + j as f64 * 11.;
        p.text(l - 6., y + 2.35, name, "end");
        p.line(l, y, x(1.), y, GRID);
        if j == 0
            && let Some((lo, hi, _)) = s.stability
        {
            range(&mut p, x(lo), x(hi), y, "#818990");
            for end in [lo, hi] {
                p.line(x(end), y - 2., x(end), y + 2., INK);
            }
        }
        p.circle(x(a), y, 2.25, color, j == 0, 1.);
        p.text(r, y + 2.35, &probability(a), "end");
    }
    p.line(l, yy + 18., x(1.), yy + 18., INK);
    for a in [0., 0.25, 0.5, 0.75, 1.] {
        p.tick(x(a), yy + 18., &number(a));
    }
    if s.stability.is_some() {
        range(&mut p, l - 118., l - 106., yy + 25.5, "#818990");
        p.text(l - 101., yy + 27.8, "Block-removal range", "start");
    }
    if !rows.is_empty() {
        let max = s
            .terms
            .iter()
            .flat_map(|t| std::iter::once(t.delta).chain(t.ranges.into_iter().flatten().flatten()))
            .map(f64::abs)
            .fold(0., f64::max);
        let bound = limit(max);
        let sx = |u: f64| l + (r - l) * 0.5 * (1. + u / bound);
        let legend = top - 11.;
        p.circle(l + 3., legend, 1.8, INK, true, 1.);
        p.text(l + 9., legend + 2.35, "Sample", "start");
        if s.terms.iter().any(|t| !t.supported) {
            p.circle(l + 45., legend, 1.8, INK, false, 1.);
            p.text(l + 51., legend + 2.35, "Unsupported", "start");
        }
        if train {
            for (offset, caption, ink) in [
                (104., c.state(0), &c.colors.trait_0),
                (147. + extra0, c.state(1), &c.colors.trait_1),
            ] {
                range(&mut p, l + offset, l + offset + 11., legend, ink);
                p.line(
                    l + offset + 5.5,
                    legend - 2.,
                    l + offset + 5.5,
                    legend + 2.,
                    ink,
                );
                p.text(l + offset + 14., legend + 2.35, caption, "start");
            }
            p.text(l - 6., legend + 2.35, "Training median and IQR", "end");
        }
        axis(
            &mut p,
            [l, r, top, b],
            &format!(
                "OG contribution relative to training {} (log odds)",
                c.inline_state(0)
            ),
            bound,
            true,
        );
        for (i, ((y, lines, above), t)) in labels.into_iter().zip(&s.terms).enumerate() {
            writeln!(
                p.0,
                r#"<g class="og"><title>{} · Δ = {:.6}</title>"#,
                xml(&t.row.id),
                t.delta
            )
            .unwrap();
            for (k, line) in lines.iter().enumerate() {
                p.text(
                    l - 6.,
                    y + 2.35 + (k as f64 - (lines.len() - 1) as f64 / 2.) * 8.5,
                    line,
                    "end",
                );
            }
            if i > 0 && t.delta < 0. && s.terms[i - 1].delta > 0. {
                p.line(l, above, r, above, GRID);
            }
            if let Some(q) = t.ranges {
                for (dy, band, ink) in [
                    (-4., q[0], &c.colors.trait_0),
                    (4., q[1], &c.colors.trait_1),
                ] {
                    range(&mut p, sx(band[0]), sx(band[2]), y + dy, ink);
                    p.line(sx(band[1]), y + dy - 1.9, sx(band[1]), y + dy + 1.9, ink);
                }
            }
            p.line(sx(0.), y, sx(t.delta), y, INK);
            p.circle(sx(t.delta), y, 1.85, INK, t.supported, 1.);
            p.0.push_str("</g>");
        }
    }
    p.0.push_str("</svg>\n");
    p.0
}

pub(super) fn contrasts(title: &str, v: &Contrasts, c: &Settings) -> Canvas {
    let n = v.groups.len();
    let top = 30.;
    let (l, positions, b) = label_positions(&v.rows, top);
    let step = (220. / n as f64).max(8.);
    let r = l + step * n as f64;
    let longest = v
        .groups
        .iter()
        .map(|s| c.group(s).chars().map(width).sum::<f64>())
        .fold(0., f64::max);
    let rotated = longest > step - 1.;
    let end = if rotated { b + longest + 19. } else { b + 23. };
    let mut p = Canvas::new(title, r + 92., end + 6.);
    let bound = limit(
        v.values
            .iter()
            .flatten()
            .flatten()
            .map(|x| x.abs())
            .fold(0., f64::max),
    );
    p.text(l, 12., "Contribution to separation (log odds)", "start");
    writeln!(p.0,r##"<defs><linearGradient id="sign"><stop stop-color="{}"/><stop offset="0.5" stop-color="#FFFFFF"/><stop offset="1" stop-color="{}"/></linearGradient></defs>"##,c.colors.trait_0,c.colors.trait_1).unwrap();
    p.rect(r - 77., 6., 64., 6., "url(#sign)");
    p.text(r - 80., 12., &number(-bound), "end");
    p.text(r - 45., 21., "0", "middle");
    p.text(r - 10., 12., &number(bound), "start");
    p.text(r + 22., 23., "Mean", "middle");
    p.text(r + 64., 23., "Positive (%)", "middle");
    let mut start = top;
    for ((row, &y), vals) in v.rows.iter().zip(&positions).zip(&v.values) {
        label(&mut p, &row.label, l, y);
        let h = 2. * (y - start);
        let mut count = 0;
        let mut positive = 0;
        let mut total = 0.;
        for (j, a) in vals.iter().enumerate() {
            let x = l + j as f64 * step;
            if let Some(a) = a {
                count += 1;
                positive += usize::from(*a > 0.);
                total += a;
                let fill = if *a >= 0. {
                    &c.colors.trait_1
                } else {
                    &c.colors.trait_0
                };
                writeln!(p.0,r#"<rect x="{x:.3}" y="{start:.3}" width="{:.3}" height="{:.3}" fill="{fill}" fill-opacity="{:.6}"><title>{} · {} · {:.6}</title></rect>"#,step-0.3,h-0.3,a.abs()/bound,xml(&row.id),xml(c.group(&v.groups[j])),a).unwrap();
            } else {
                p.text(x + step / 2., y + 2.35, "–", "middle");
            }
        }
        if count > 0 {
            p.text(r + 22., y + 2.35, &number(total / count as f64), "middle");
            p.text(
                r + 64.,
                y + 2.35,
                &format!("{:.1}", 100. * positive as f64 / count as f64),
                "middle",
            );
        } else {
            for x in [r + 22., r + 64.] {
                p.text(x, y + 2.35, "–", "middle");
            }
        }
        start += h;
    }
    for (i, g) in v.groups.iter().enumerate() {
        let g = c.group(g);
        let x = l + step * (i as f64 + 0.5);
        if rotated {
            writeln!(
                p.0,
                r#"<g transform="translate({x} {}) rotate(-90)">"#,
                b + 5.
            )
            .unwrap();
            p.text(0., 2., g, "end");
            p.0.push_str("</g>");
        } else {
            p.text(x, b + 10., g, "middle");
        }
    }
    p.line(l, b, r, b, INK);
    p.line(l, top, l, b, INK);
    p.text((l + r) / 2., end, &c.held_out(), "middle");
    p
}

// For a positive prediction the lower endpoint determines robustness.
// Include the original probability so an exact 0.5 tie is never called stable.
pub(super) fn sensitivity(title: &str, points: &[(String, f64, f64)], c: &Settings) -> Canvas {
    let mut p = Canvas::new(title, 268., 264.);
    let x = |v: f64| 36. + 218. * v;
    let y = |v: f64| 232. - 218. * v;
    for q in [0., 0.25, 0.5, 0.75, 1.] {
        p.tick(x(q), 236., &number(q));
        p.line(29., y(q), 32., y(q), INK);
        p.text(26., y(q) + 2.35, &number(q), "end");
    }
    p.line(32., 10., 32., 236., INK);
    p.line(32., 236., 258., 236., INK);
    p.dashed(x(0.5), 10., x(0.5), 236.);
    p.dashed(32., y(0.5), 258., y(0.5));
    p.vertical(9., 123., "Probability with unsupported OGs at reference");
    p.text(
        145.,
        258.,
        "Minimum probability across full and block-removal fits",
        "middle",
    );
    for (id, lo, adj) in points {
        let pass = *lo > 0.5 && *adj >= 0.5;
        writeln!(p.0, "<g><title>{} · {:.6}, {:.6}</title>", xml(id), lo, adj).unwrap();
        let color = if pass {
            &c.colors.trait_1
        } else {
            &c.colors.trait_0
        };
        p.circle(x(*lo), y(*adj), 2., color, pass, 0.8);
        p.0.push_str("</g>");
    }
    p
}
