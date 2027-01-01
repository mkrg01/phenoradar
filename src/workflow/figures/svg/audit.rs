use super::super::tables::audit::{Audit, Expression, Group};
use super::{
    Canvas, GRID, INK, Settings,
    diagnostics::show_score,
    models, number,
    probability::{Style, box_points},
    width, wrap, xml,
};
use std::fmt::Write;

pub(super) fn draw(title: &str, v: &Audit, c: &Settings) -> Canvas {
    match v {
        Audit::Groups(groups) => groups_plot(title, groups, c),
        Audit::Expression(rows) => confusion(title, rows, c),
        Audit::Loss(rows, groups, final_fit) => loss(title, rows, *groups, *final_fit, c),
        Audit::Counts(rows, aa, groups) => counts(title, rows, *aa, *groups, c),
        Audit::Comparison(metrics, counts) => {
            let mut p = Canvas::new(title, 452., 125.);
            p.line(8., 15., 444., 15., GRID);
            let x = |v: f64| 97. + 157. * v;
            let colors = [INK, &c.colors.accent, &c.colors.trait_1];
            for (i, label) in ["CV macro", "CV pooled", "External test"]
                .iter()
                .enumerate()
            {
                let x = 307. + i as f64 * 55.;
                // Keep the cohort sizes available on hover without a figure footnote.
                let [n0, n1] = counts[usize::from(i == 2)];
                writeln!(
                    p.0,
                    "<g><title>{label} · {} (n = {n0}) · {} (n = {n1})</title>",
                    xml(c.state(0)),
                    xml(c.state(1))
                )
                .unwrap();
                match i {
                    0 => p.diamond(x - 20., 7.7, 2.2, colors[i]),
                    1 => p.rect(x - 21.55, 6.15, 3.1, 3.1, colors[i]),
                    _ => p.circle(x - 20., 7.7, 1.7, colors[i], true, 1.),
                }
                p.text(x - 15., 10., label, "start");
                p.0.push_str("</g>");
            }
            for (j, label) in [
                "Balanced accuracy",
                "MCC",
                "ROC AUC",
                "Average precision",
                "Brier score",
                "Log loss",
            ]
            .iter()
            .enumerate()
            {
                let y = 24. + j as f64 * 18.;
                let min = if j == 1 && metrics.iter().any(|v| v[j].is_some_and(|a| a < 0.)) {
                    -1.
                } else {
                    0.
                };
                let max = if j == 5 {
                    models::limit(metrics.iter().filter_map(|v| v[j]).fold(0.001, f64::max))
                } else {
                    1.
                };
                p.text(69., y + 2.3, label, "end");
                p.text(x(0.) - 6., y + 2.3, &number(min), "end");
                p.text(x(1.) + 4., y + 2.3, &number(max), "start");
                p.line(x(0.), y, x(1.), y, GRID);
                for (i, row) in metrics.iter().enumerate() {
                    if let Some(v) = row[j] {
                        let xx = x((v - min) / (max - min));
                        let yy = y + (i as f64 - 1.) * 3.6;
                        match i {
                            0 => p.diamond(xx, yy, 2.2, colors[i]),
                            1 => p.rect(xx - 1.55, yy - 1.55, 3.1, 3.1, colors[i]),
                            _ => p.circle(xx, yy, 1.7, colors[i], true, 1.),
                        }
                    }
                    let text = row[j].map_or_else(|| "—".into(), show_score);
                    p.text(307. + i as f64 * 55., y + 2.3, &text, "middle");
                }
            }
            p
        }
    }
}

fn left<'a>(labels: impl Iterator<Item = &'a str>) -> f64 {
    labels
        .map(|s| s.chars().map(width).sum::<f64>() + 12.)
        .fold(35., f64::max)
}
fn loss(
    title: &str,
    rows: &[(String, f64, f64)],
    groups: bool,
    final_fit: bool,
    c: &Settings,
) -> Canvas {
    let l = left(rows.iter().map(|r| c.fold(&r.0, groups)));
    let r = l + 200.;
    let b = 25. + rows.len() as f64 * 11.;
    let mut p = Canvas::new(title, r + 16., b + 28.);
    let max = models::limit(rows.iter().map(|r| r.1.max(r.2)).fold(0., f64::max));
    let x = |v: f64| l + 200. * v / max;
    models::axis(&mut p, [l, r, 17., b], "Log loss", max, false);
    p.circle(l + 52., 8., 2., INK, false, 1.);
    p.text(l + 58., 10.3, "Training", "start");
    p.circle(l + 101., 8., 2., &c.colors.accent, true, 1.);
    p.text(
        l + 107.,
        10.3,
        if final_fit { "Test" } else { "Validation" },
        "start",
    );
    for (i, (id, a, z)) in rows.iter().enumerate() {
        let y = 24. + i as f64 * 11.;
        p.text(l - 6., y + 2.3, c.fold(id, groups), "end");
        p.line(x(*a), y, x(*z), y, "#88959B");
        p.circle(x(*a), y, 2.1, INK, false, 1.);
        p.circle(x(*z), y, 1.65, &c.colors.accent, true, 1.);
    }
    p
}

fn integer(n: usize) -> String {
    let digits = n.to_string();
    let mut out = String::new();
    for (i, ch) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

#[test]
fn count_plot_shows_exact_counts_and_keeps_zero_on_a_linear_axis() {
    let draw = |n| {
        let rows = [
            ("1".into(), [1_410_388, 7_552_971, n]),
            ("2".into(), [2000, 4000, 1131]),
        ];
        counts("counts", &rows, true, false, &Settings::default()).0
    };
    let spread = draw(15);
    assert!(spread.contains("1,410,388") && spread.contains("7,552,971"));
    assert!(spread.contains("Nonzero coefficients (log scale)"));
    assert!(spread.contains(">20</text>") && spread.contains(">500</text>"));
    assert!(!draw(0).contains("log scale"));
    assert!(!draw(1131).contains("<circle"));
}

fn counts(
    title: &str,
    rows: &[(String, [usize; 3])],
    aa: bool,
    groups: bool,
    c: &Settings,
) -> Canvas {
    let header = if groups {
        c.group_display_name.as_str()
    } else if rows.len() > 1 {
        "Fold"
    } else {
        ""
    };
    let l = left(rows.iter().map(|r| c.fold(&r.0, groups)).chain([header]));
    let labels = if aa {
        ["Retained sites", "Residue features", "Nonzero coefficients"]
    } else {
        [
            "Retained OGs",
            "Positive-weight OGs",
            "Nonzero coefficients",
        ]
    };
    let min = rows.iter().map(|r| r.1[2]).min().unwrap_or(0) as f64;
    let max = rows.iter().map(|r| r.1[2]).max().unwrap_or(0) as f64;
    let spread = min < max;
    let log = min > 0. && max / min >= 10.;
    let ends = [l + 49., l + 124., l + 203.];
    let plot = l + 217.;
    let right = if spread { plot + 160. } else { ends[2] };
    let bottom = 18. + 12. * rows.len() as f64;
    let mut p = Canvas::new(title, right + 14., bottom + if spread { 16. } else { 2. });
    p.text(l - 6., 10., header, "end");
    for j in 0..3 {
        p.text(ends[j], 10., labels[j], "end");
    }
    if spread {
        p.text(
            (plot + right) / 2.,
            10.,
            if log {
                "Nonzero coefficients (log scale)"
            } else {
                "Nonzero coefficients"
            },
            "middle",
        );
    }
    p.line(5., 15., right + 3., 15., GRID);
    for (i, (id, v)) in rows.iter().enumerate() {
        let y = 24. + 12. * i as f64;
        if i > 0 && i % 5 == 0 {
            p.line(5., y - 6., right + 3., y - 6., GRID);
        }
        p.text(l - 6., y + 2.3, c.fold(id, groups), "end");
        for j in 0..3 {
            p.text(ends[j], y + 2.3, &integer(v[j]), "end");
        }
    }
    if spread {
        // A dot plot need not start at zero. Bound it by the observed
        // counts with tick labels in the original count units.
        let (lo, hi, ticks) = if log {
            let lo = min.log10() - 0.1;
            let hi = max.log10() + 0.1;
            // Reserve space for four digits and a gap between adjacent ticks.
            let ticks = models::log_ticks(lo, hi, (right - plot - 4.) / 23.);
            (lo, hi, ticks)
        } else {
            let intervals = if max >= 100_000. { 3. } else { 5. };
            let step = models::tick_step((max - min) / intervals).ceil().max(1.);
            let lo = (min / step).floor() * step;
            let hi = (max / step).ceil() * step;
            let ticks = (0..=6)
                .map(|i| lo + i as f64 * step)
                .take_while(|&u| u <= hi)
                .map(|u| (u, integer(u as usize)))
                .collect();
            (lo, hi, ticks)
        };
        let x = |v: f64| plot + 2. + (v - lo) / (hi - lo) * (right - plot - 4.);
        p.line(plot, bottom, right, bottom, INK);
        for (u, text) in ticks {
            p.line(x(u), 16., x(u), bottom, GRID);
            p.tick(x(u), bottom, &text);
        }
        for (i, (_, v)) in rows.iter().enumerate() {
            let v = v[2] as f64;
            p.circle(
                x(if log { v.log10() } else { v }),
                24. + 12. * i as f64,
                1.9,
                &c.colors.accent,
                true,
                1.,
            );
        }
    }
    p
}

pub(super) fn groups_plot(title: &str, rows: &[Group], c: &Settings) -> Canvas {
    let l = left(
        rows.iter()
            .map(|g| g.group_id.as_str())
            .chain([rows[0].group_col.as_str()]),
    );
    let r = l + 182.;
    let b = 28. + 11. * rows.len() as f64;
    let unit = rows
        .iter()
        .map(|g| g.n_samples.to_string().len() as f64 * 4.3 + 8.)
        .fold(22., f64::max);
    let mut edge = r + 9.;
    let headers = ["n", c.state(0), c.state(1)];
    let cols = headers.map(|label| {
        let w = (label.chars().map(width).sum::<f64>() + 9.).max(unit);
        edge += w;
        edge - w / 2.
    });
    let mut p = Canvas::new(title, edge + 4., b + 28.);
    let x = |v: f64| l + (r - l) * v;
    models::axis(
        &mut p,
        [l, r, 23., b],
        &format!("Predicted probability of {}", c.inline_state(1)),
        1.,
        false,
    );
    p.dashed(x(0.5), 23., x(0.5), b);
    p.text(l - 6., 18., &rows[0].group_col, "end");
    let mid = (cols[1] + cols[2]) / 2.;
    p.text(mid, 8., "Predicted", "middle");
    for (x, label) in cols.into_iter().zip(headers) {
        p.text(x, 18., label, "middle");
    }
    for (i, g) in rows.iter().enumerate() {
        let y = 30. + 11. * i as f64;
        p.text(l - 6., y + 2.3, &g.group_id, "end");
        p.line(x(g.prob_min), y, x(g.prob_max), y, "#849397");
        p.rect(
            x(g.prob_q1),
            y - 1.45,
            x(g.prob_q3) - x(g.prob_q1),
            2.9,
            "#96B4C3",
        );
        p.circle(x(g.prob_median), y, 1.95, &c.colors.accent, true, 1.);
        for (x, count) in cols
            .into_iter()
            .zip([g.n_samples, g.n_pred_negative, g.n_pred_positive])
        {
            p.text(x, y + 2.3, &count.to_string(), "middle");
        }
    }
    p
}

fn confusion(title: &str, rows: &[Expression], c: &Settings) -> Canvas {
    let cols = rows.len().min(3);
    let names = rows.iter().map(|r| wrap(&r.name, 140.)).collect::<Vec<_>>();
    let head = names.iter().map(|n| n.len()).max().unwrap_or(1) as f64 * 8.5;
    let span = head + 123.;
    let height = span * rows.len().div_ceil(cols) as f64 + 19.;
    let mut p = Canvas::new(title, cols as f64 * 161. + 17., height);
    p.vertical(8., height / 2., "log₂(TPM + 1)");
    for (k, f) in rows.iter().enumerate() {
        let l = 34. + (k % cols) as f64 * 161.;
        let t = 21. + head + (k / cols) as f64 * span;
        let base = t + 72.;
        let max = models::limit(f.values.iter().flatten().copied().fold(0., f64::max));
        for (j, s) in names[k].iter().enumerate() {
            p.text(l + 58., t - head - 11. + 8.5 * j as f64, s, "middle");
        }
        let y = |v: f64| base - 69. * v / max;
        for v in [0., max / 2., max] {
            p.text(l - 4., y(v) + 2.3, &number(v), "end");
            p.line(l, y(v), l + 124., y(v), GRID);
        }
        p.line(l, t, l, base, INK);
        p.line(l, base, l + 124., base, INK);
        for (i, s) in ["TN", "FP", "FN", "TP"].iter().enumerate() {
            let x = l + 15.5 + 31. * i as f64;
            let col = if i < 2 {
                &c.colors.trait_0
            } else {
                &c.colors.trait_1
            };
            let v = &f.values[i];
            if v.is_empty() {
                p.text(x, y(max / 2.) + 2., "—", "middle");
            } else {
                box_points(&mut p, v, x, 31., col, Style::Expression, y);
            }
            let n = if v.len() == f.totals[i] {
                v.len().to_string()
            } else {
                format!("{}/{}", v.len(), f.totals[i])
            };
            p.text(x, t - 3., &n, "middle");
            p.text(x, base + 10., s, "middle");
        }
        for i in 0..2 {
            p.text(l + 31. + 62. * i as f64, base + 20., c.state(i), "middle");
        }
    }
    p
}
