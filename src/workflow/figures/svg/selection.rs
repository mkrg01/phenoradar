//! Summaries of the evaluated settings and repeat-level validation metrics.
use super::super::tables::{Joint, Learning};
use super::*;
use std::collections::BTreeMap;

fn unique(values: impl Iterator<Item = f64>) -> Vec<f64> {
    let mut v = values.collect::<Vec<_>>();
    v.sort_by(f64::total_cmp);
    v.dedup_by(|a, b| a.total_cmp(b).is_eq());
    v
}

fn precise(v: f64) -> String {
    if v != 0. && !(0.01..1000.).contains(&v.abs()) {
        format!("{v:.2e}")
    } else {
        number(v)
    }
}

pub(super) fn log_loss_axis(metric: &str, low: f64, high: f64) -> bool {
    metric == "log_loss" && low > 0. && high / low >= 10.
}

/// Blank = not evaluated. For CV, report counts of selected outer fits
/// without comparing inner scores across different training populations.
pub(super) fn grid(title: &str, v: &Joint, c: &Settings) -> Canvas {
    let a = unique(v.cells.iter().map(|r| r.0));
    let lambda = unique(v.cells.iter().map(|r| r.1));
    let mut values = BTreeMap::new();
    for &(alpha, l, score, selected) in &v.cells {
        let i = a.binary_search_by(|x| x.total_cmp(&alpha)).unwrap();
        let j = lambda.binary_search_by(|x| x.total_cmp(&l)).unwrap();
        let cell = values.entry((i, j)).or_insert((0., false));
        if !v.cv || selected {
            cell.0 += score;
        }
        cell.1 |= selected;
    }
    let high = values
        .values()
        .map(|x| x.0)
        .fold(f64::NEG_INFINITY, f64::max);
    let low = if v.cv {
        0.
    } else {
        values.values().map(|x| x.0).fold(f64::INFINITY, f64::min)
    };
    let step = (445. / lambda.len() as f64).clamp(17., 45.);
    let left: f64 = 45.;
    let width = (left + lambda.len() as f64 * step + 10.).max(270.);
    let bottom = 29. + 16. * a.len() as f64;
    let mut p = Canvas::new(title, width, bottom + 50.);
    let loss = !v.cv && v.metric == "log_loss";
    let log = !v.cv && log_loss_axis(&v.metric, low, high);
    let key = if v.cv {
        "Selected folds".to_owned()
    } else {
        format!("Mean inner CV {}", v.metric.replace('_', " "))
    };
    let legend = if log {
        format!("{key} (log scale)")
    } else {
        key.clone()
    };
    p.text(6., 10., &legend, "start");
    let hue = |u: f64| tree::tint("#E7EEF1", &c.colors.accent, if loss { 1. - u } else { u });
    if high > low {
        tree::gradient(&mut p, 120., 5., 66., hue);
        p.text(120., 20., &precise(low), "middle");
        p.text(186., 20., &precise(high), "middle");
        if log {
            p.text(
                153.,
                20.,
                &precise(10f64.powf(low.log10().midpoint(high.log10()))),
                "middle",
            );
        }
    } else {
        p.text(139., 10., &precise(low), "middle");
    }
    if !v.cv {
        p.diamond(width - 53., 8., 3.4, INK);
        p.text(width - 46., 10., "Selected", "start");
    }
    p.vertical(8., (29. + bottom) / 2., "α");
    for (i, alpha) in a.iter().enumerate() {
        p.text(left - 5., 39.3 + 16. * i as f64, &precise(*alpha), "end");
    }
    for (j, l) in lambda.iter().enumerate() {
        let x = left + (j as f64 + 0.5) * step;
        writeln!(
            p.0,
            r#"<g transform="translate({x} {}) rotate(-90)">"#,
            bottom + 3.
        )
        .unwrap();
        p.text(0., 2.3, &precise(*l), "end");
        p.0.push_str("</g>");
    }
    for ((i, j), (score, chosen)) in values {
        let x = left + j as f64 * step;
        let y = 29. + i as f64 * 16.;
        let u = if log {
            (score.log10() - low.log10()) / (high.log10() - low.log10())
        } else if high > low {
            (score - low) / (high - low)
        } else {
            0.
        };
        writeln!(
            p.0,
            "<g><title>α = {}, λ{} = {}, {} = {}</title>",
            a[i],
            if v.ratio { " / λmax" } else { "" },
            lambda[j],
            xml(&key),
            score
        )
        .unwrap();
        p.rect(x + 0.5, y + 0.5, step - 1., 15., &hue(u));
        if v.cv && chosen {
            if u > 0.6 {
                p.0.push_str(r##"<g fill="#FFFFFF">"##);
            }
            p.text(x + step / 2., y + 10.3, &score.to_string(), "middle");
            if u > 0.6 {
                p.0.push_str("</g>");
            }
        } else if chosen {
            // Keep the marker visible even in the darkest cell.
            p.diamond(x + step / 2., y + 8., 5., "#FFFFFF");
            p.diamond(x + step / 2., y + 8., 4., INK);
        }
        p.0.push_str("</g>");
    }
    p.text(
        (left + left + lambda.len() as f64 * step) * 0.5,
        bottom + 43.,
        if v.ratio { "λ / λmax" } else { "λ" },
        "middle",
    );
    p
}

pub(super) fn learning(title: &str, v: &Learning, c: &Settings) -> Canvas {
    let first = *v.sizes.keys().next().unwrap();
    let last = *v.sizes.keys().next_back().unwrap();
    let mut p = Canvas::new(title, 505., 296.);
    let accent = &c.colors.accent;
    let repeat = tree::tint("#FFFFFF", accent, 0.38);
    p.circle(202., 7., 1.4, &repeat, true, 1.);
    p.text(208., 9.3, "Repeat", "start");
    p.line(254., 7., 267., 7., accent);
    p.circle(260., 7., 1.7, accent, true, 1.);
    p.text(272., 9.3, "Mean", "start");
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
        let left = 34. + (j % 3) as f64 * 167.;
        let top = 31. + (j / 3) as f64 * 129.;
        let bottom = top + 93.;
        let x = |n: usize| {
            if last == first {
                left + 63.
            } else {
                left + 3. + (n - first) as f64 * 120. / (last - first) as f64
            }
        };
        let max = if j < 4 {
            1.
        } else {
            models::limit(
                v.sizes
                    .values()
                    .flatten()
                    .filter_map(|a| a[j])
                    .fold(0.001, f64::max),
            )
        };
        let min = if j == 1 { -1. } else { 0. };
        let y = |a: f64| bottom - 3. - 87. * (a - min) / (max - min);
        p.text(left + 63., top - 6., label, "middle");
        for tick in [min, (min + max) * 0.5, max] {
            p.text(left - 4., y(tick) + 2.3, &precise(tick), "end");
            p.line(left, y(tick), left + 126., y(tick), GRID);
        }
        p.line(left, top, left, bottom, INK);
        p.line(left, bottom, left + 126., bottom, INK);
        let mut prev = None;
        let mut last_tick = left - 30.;
        for (&n, rows) in &v.sizes {
            let xx = x(n);
            if n == last || n == first || (xx - last_tick >= 20. && x(last) - xx >= 20.) {
                p.tick(xx, bottom, &n.to_string());
                last_tick = xx;
            }
            let scores: Vec<_> = rows.iter().filter_map(|r| r[j]).collect();
            if scores.is_empty() {
                prev = None;
                continue;
            }
            let mean = scores.iter().sum::<f64>() / scores.len() as f64;
            writeln!(
                p.0,
                "<g><title>{n} groups · {label} = {mean} ({} repeats)</title>",
                scores.len()
            )
            .unwrap();
            for value in scores {
                p.circle(xx, y(value), 1.1, &repeat, true, 0.75);
            }
            if let Some((px, py)) = prev {
                p.line(px, py, xx, y(mean), accent);
            }
            p.circle(xx, y(mean), 1.65, accent, true, 1.);
            p.0.push_str("</g>");
            prev = Some((xx, y(mean)));
        }
    }
    p.text(252., 286., "Training groups", "middle");
    p
}
