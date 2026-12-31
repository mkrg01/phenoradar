use super::super::tables::{Curve, Performance};
use super::*;

pub(super) fn show_score(x: f64) -> String {
    // Summing the precision increments of a perfect ranking can leave a
    // few ulps of error. Keep genuinely small differences visible.
    if (x.abs() - 1.).abs() <= 16. * f64::EPSILON {
        return if x < 0. { "−1.0000" } else { "1.0000" }.into();
    }
    for digits in 4..=7 {
        let s = format!("{x:.digits$}");
        if let Ok(v) = s.parse::<f64>()
            && (v == x || (v.abs() != 1. && v != 0.))
        {
            return s.replace('-', "−");
        }
    }
    if x.abs() < 0.5 {
        format!("{x:.1e}")
    } else if x < 0. {
        ">−1.0000000".to_owned()
    } else {
        "<1.0000000".to_owned()
    }
}

#[test]
fn perfect_score_tolerates_roundoff_but_keeps_small_differences() {
    assert_eq!(show_score(0.9999999999999986), "1.0000");
    assert_eq!(show_score(0.9999999), "0.9999999");
    assert_eq!(show_score(1e-10), "1.0e-10");
}

pub(super) fn confusion(title: &str, cells: &[[usize; 2]; 2], c: &Settings) -> Canvas {
    let [a, b] = state_padding(c);
    let l = 35. + a.max(b);
    let t = 9.;
    let w = 79_f64.max(l);
    let bottom = t + 2. * w;
    let mut p = Canvas::new(title, l + 2. * w + 11., bottom + 31.);
    for (i, row) in cells.iter().enumerate() {
        let n = row[0] + row[1];
        let cy = t + (i as f64 + 0.5) * w;
        let label = c.state(i);
        p.text(l - 4., cy + 2., label, "end");
        p.text(l + (i as f64 + 0.5) * w, bottom + 11., label, "middle");
        for (j, &a) in row.iter().enumerate() {
            let x = l + j as f64 * w;
            let y = t + i as f64 * w;
            let ratio = if n == 0 { 0. } else { a as f64 / n as f64 };
            let color = if i == 0 {
                &c.colors.trait_0
            } else {
                &c.colors.trait_1
            };
            writeln!(p.0,r##"<rect x="{x}" y="{y}" width="{w}" height="{w}" stroke="#DDE1E4" stroke-width="0.5" fill="{color}" fill-opacity="{:.4}"/>"##,0.04+ratio*0.36).unwrap();
            p.text(x + w / 2., cy - 2., &a.to_string(), "middle");
            let pct = if n == 0 {
                "—".into()
            } else {
                format!("{:.1}%", ratio * 100.)
            };
            p.text(x + w / 2., cy + 7., &pct, "middle");
        }
    }
    p.vertical(8., t + w, "Observed trait");
    p.text(l + w, bottom + 23., "Predicted trait", "middle");
    p
}

pub(super) fn curve(title: &str, v: &Curve, c: &Settings) -> Canvas {
    let mut p = Canvas::new(title, 252., 258.);
    let x = |v: f64| 32. + 208. * v;
    let y = |v: f64| 230. - 208. * v;
    p.line(30., 20., 30., 232., INK);
    p.line(30., 232., 242., 232., INK);
    for i in 0..=5 {
        let t = i as f64 / 5.;
        p.tick(x(t), 232., &number(t));
        p.line(27.5, y(t), 30., y(t), INK);
        p.text(25., y(t) + 2.3, &number(t), "end");
    }
    p.vertical(
        9.,
        126.,
        if v.pr {
            "Precision"
        } else {
            "True positive rate"
        },
    );
    p.text(
        136.,
        254.,
        if v.pr {
            "Recall"
        } else {
            "False positive rate"
        },
        "middle",
    );
    let fold_mean = !v.folds.is_empty();
    let desc = match (v.pr, fold_mean) {
        (true, true) => "Mean AP",
        (true, false) => "Average precision",
        (false, true) => "Mean ROC AUC",
        (false, false) => "ROC AUC",
    };
    p.line(30., 6., 42., 6., &c.colors.accent);
    p.text(46., 8., &format!("{desc}  {}", show_score(v.area)), "start");
    p.dashed(151., 6., 162., 6.);
    if v.pr {
        p.text(
            166.,
            8.,
            &format!("Prevalence = {}", show_score(v.baseline)),
            "start",
        );
        p.dashed(x(0.), y(v.baseline), x(1.), y(v.baseline));
    } else {
        p.text(166., 8., "Chance", "start");
        p.dashed(x(0.), y(0.), x(1.), y(1.));
    }
    if fold_mean {
        p.line(30., 14.5, 42., 14.5, "#AEB8BC");
        p.text(
            46.,
            16.5,
            &format!("Held-out folds (n = {})", v.folds.len()),
            "start",
        );
    }
    let mut paint = |points: &[(f64, f64)], color: &str, w: f64| {
        write!(p.0,r#"<polyline fill="none" stroke="{color}" stroke-width="{w}" stroke-linejoin="round" points=""#).unwrap();
        for &(a, b) in points {
            write!(p.0, "{:.4},{:.4} ", x(a), y(b)).unwrap();
        }
        p.0.push_str("\"/>\n");
    };
    for line in &v.folds {
        paint(line, "#C7CFD3", 0.5);
    }
    paint(&v.line, &c.colors.accent, 1.);
    p
}

pub(super) fn performance(title: &str, v: &Performance, c: &Settings) -> Canvas {
    let n = v.rows.len();
    let base = 22. + n as f64 * 11.;
    let end = base + 30.;
    let header = if v.groups {
        c.group_display_name.as_str()
    } else {
        "Fold"
    };
    let left = v
        .rows
        .iter()
        .map(|r| c.fold(&r.0, v.groups))
        .chain([header])
        .map(|label| label.chars().map(width).sum::<f64>() + 10.)
        .fold(52., f64::max);
    let mut p = Canvas::new(title, left + 465., end + 16.);
    p.text(left - 5., 12., header, "end");
    for (i, (id, _)) in v.rows.iter().enumerate() {
        p.text(left - 5., 24. + i as f64 * 11., c.fold(id, v.groups), "end");
    }
    for i in (5..n).step_by(5) {
        let y = 16.5 + 11. * i as f64;
        p.line(6., y, left + 455., y, GRID);
    }
    p.text(left - 5., base + 11.3, "Macro mean", "end");
    p.text(left - 5., base + 23.3, "Pooled", "end");
    for (j, name) in [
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
        let l = left + j as f64 * 77.;
        let r = l + 62.;
        let min = if j == 1
            && (v.rows.iter().any(|t| t.1[j].is_some_and(|x| x < 0.))
                || v.pooled[j].is_some_and(|x| x < 0.))
        {
            -1.
        } else {
            0.
        };
        let max = if j < 4 {
            1.
        } else {
            let m = v.rows.iter().filter_map(|r| r.1[j]).fold(0.001, f64::max);
            let step = 10f64.powf(m.log10().floor() - 1.);
            (m / step).ceil() * step
        };
        let x = |t: f64| l + 2. + 58. * (t - min) / (max - min);
        p.text(l + 31., 12., name, "middle");
        for tick in [min, (min + max) * 0.5, max] {
            p.line(x(tick), 16., x(tick), end, GRID);
            p.tick(x(tick), end, &number(tick));
        }
        for (i, (_, scores)) in v.rows.iter().enumerate() {
            let y = 22. + i as f64 * 11.;
            if let Some(t) = scores[j] {
                p.circle(x(t), y, 1.75, &c.colors.accent, true, 1.);
            } else {
                p.text(l + 31., y + 2.3, "—", "middle");
            }
        }
        p.line(l, base - 2., r, base - 2., "#ADB5BC");
        p.line(l, end, r, end, INK);
        for (i, score) in [v.means[j], v.pooled[j]].into_iter().enumerate() {
            let y = base + 9. + i as f64 * 12.;
            if let Some(t) = score {
                let xx = x(t);
                let right = xx > l + 31.;
                if i == 0 {
                    p.diamond(xx, y, 2.65, INK);
                } else {
                    p.rect(xx - 1.6, y - 1.6, 3.2, 3.2, INK);
                }
                p.text(
                    xx + if right { -4. } else { 4. },
                    y + 2.3,
                    &show_score(t),
                    if right { "end" } else { "start" },
                );
            } else {
                p.text(l + 31., y + 2.3, "—", "middle");
            }
        }
    }
    p
}

#[test]
fn long_group_heading_fits_the_performance_panel() {
    let style = Settings {
        group_display_name: "Phylogenetic block".into(),
        ..Default::default()
    };
    let v = Performance {
        groups: true,
        rows: vec![("1".into(), [Some(0.5); 6])],
        means: [Some(0.5); 6],
        pooled: [Some(0.5); 6],
        counts: [1, 1],
    };
    let svg = performance("metrics", &v, &style).0;
    let x = svg
        .lines()
        .find(|s| s.contains(">Phylogenetic block<"))
        .unwrap()
        .split('"')
        .nth(1)
        .unwrap()
        .parse::<f64>()
        .unwrap();
    assert!(x >= style.group_display_name.chars().map(width).sum::<f64>());
}
