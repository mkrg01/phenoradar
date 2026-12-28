use super::super::tables::audit::{Audit, Expression, Group};
use super::{
    Canvas, GRID, INK, Settings,
    diagnostics::show_score,
    models, number,
    probability::{Style, box_points},
    width, wrap,
};

pub(super) fn draw(title: &str, v: &Audit, c: &Settings) -> Canvas {
    match v {
        Audit::Groups(groups) => groups_plot(title, groups, c),
        Audit::Expression(rows) => confusion(title, rows, c),
        Audit::Loss(rows, groups, final_fit) => loss(title, rows, *groups, *final_fit, c),
        Audit::Counts(rows, aa, groups) => counts(title, rows, *aa, *groups, c),
        Audit::Comparison(metrics, counts) => {
            let note = format!(
                "CV rows   ·   {} (n = {})   {} (n = {})       |       External test   ·   {} (n = {})   {} (n = {})",
                c.state(0),
                counts[0][0],
                c.state(1),
                counts[0][1],
                c.state(0),
                counts[1][0],
                c.state(1),
                counts[1][1]
            );
            let lines = wrap(&note, 430.);
            let mut p = Canvas::new(title, 452., 132. + 9. * lines.len() as f64);
            p.line(8., 126., 444., 126., GRID);
            for (i, s) in lines.iter().enumerate() {
                p.text(226., 135. + 9. * i as f64, s, "middle");
            }
            let x = |v: f64| 97. + 157. * v;
            let colors = [INK, &c.colors.accent, &c.colors.trait_1];
            for (i, label) in ["CV macro", "CV pooled", "External test"]
                .iter()
                .enumerate()
            {
                let x = 307. + i as f64 * 55.;
                match i {
                    0 => p.diamond(x - 20., 7.7, 2.2, colors[i]),
                    1 => p.rect(x - 21.55, 6.15, 3.1, 3.1, colors[i]),
                    _ => p.circle(x - 20., 7.7, 1.7, colors[i], true, 1.),
                }
                p.text(x - 15., 10., label, "start");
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

fn counts(
    title: &str,
    rows: &[(String, [usize; 3])],
    aa: bool,
    groups: bool,
    c: &Settings,
) -> Canvas {
    let l = left(rows.iter().map(|r| c.fold(&r.0, groups)));
    let h = 19. + 12. * rows.len() as f64;
    let mut p = Canvas::new(title, l + 337., h + 3.);
    let labels = if aa {
        ["Retained sites", "Residue features", "Nonzero coefficients"]
    } else {
        [
            "Retained OGs",
            "Positive-weight OGs",
            "Nonzero coefficients",
        ]
    };
    let max = rows.iter().flat_map(|r| r.1).max().unwrap_or(1).max(1);
    let sites = rows.iter().map(|r| r.1[0]).max().unwrap_or(1).max(1);
    for (j, s) in labels.iter().enumerate() {
        let xx = l + 111. * j as f64;
        p.text(xx, 10., s, "start");
        let cap = if aa && j == 0 { sites } else { max };
        for (i, (id, v)) in rows.iter().enumerate() {
            let y = 21. + 12. * i as f64;
            if j == 0 {
                p.text(xx - 6., y + 2.3, c.fold(id, groups), "end");
            }
            p.rect(xx, y - 2., 64., 4., "#EFF2F3");
            p.rect(
                xx,
                y - 2.,
                64. * v[j] as f64 / cap as f64,
                4.,
                if j == 2 { &c.colors.accent } else { "#78888E" },
            );
            if v[j] > 0 && 64. * v[j] as f64 / (cap as f64) < 0.7 {
                p.circle(
                    xx + 64. * v[j] as f64 / cap as f64,
                    y,
                    0.95,
                    &c.colors.accent,
                    true,
                    1.,
                );
            }
            p.text(xx + 103., y + 2.3, &v[j].to_string(), "end");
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
    let b = 18. + 11. * rows.len() as f64;
    let mut p = Canvas::new(title, r + 30., b + 28.);
    let x = |v: f64| l + (r - l) * v;
    models::axis(
        &mut p,
        [l, r, 13., b],
        &format!("Predicted probability of {}", c.inline_state(1)),
        1.,
        false,
    );
    p.dashed(x(0.5), 13., x(0.5), b);
    p.text(l - 6., 8., &rows[0].group_col, "end");
    p.text(r + 20., 8., "n", "end");
    for (i, g) in rows.iter().enumerate() {
        let y = 20. + 11. * i as f64;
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
        p.text(r + 20., y + 2.3, &g.n_samples.to_string(), "end");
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
