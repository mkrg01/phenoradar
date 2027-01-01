//! Matched group axes, with measured values and model scores kept separate.
use super::super::tables::profiles::{Cell, Feature, Profiles, View};
use super::{
    Canvas, GRID, INK, Settings, number,
    probability::{Style, box_points},
    tree::{gradient, tint},
    width, wrap, xml,
};
use crate::workflow::profiles::quantile;
use std::fmt::Write;

const PAPER: &str = "#FAFBFC";
const MUTED: &str = "#8C959D";
const TPM: &str = "log₂(TPM + 1)";
fn states(c: &Settings) -> [&str; 2] {
    [&c.colors.trait_0, &c.colors.trait_1]
}

struct Axis<'a> {
    data: &'a Profiles,
    left: f64,
    step: f64,
    rotate: bool,
    height: f64,
}
impl<'a> Axis<'a> {
    fn new(c: &Settings, data: &'a Profiles, left: f64, min_step: f64) -> Self {
        let n = data.groups.len() as f64;
        let step = ((509. - left) / n).clamp(min_step, 54_f64.max((335. - left) / n));
        let longest = data
            .groups
            .iter()
            .map(|s| c.group(s).chars().map(width).sum::<f64>())
            .fold(0., f64::max);
        let rotate = longest + 2. > step;
        Self {
            data,
            left,
            step,
            rotate,
            height: if rotate { longest + 6. } else { 13. },
        }
    }
    fn right(&self) -> f64 {
        self.left + self.step * self.data.groups.len() as f64
    }
    fn mid(&self, i: usize) -> f64 {
        self.left + self.step * (i as f64 + 0.5)
    }
    fn labels(&self, c: &Settings, p: &mut Canvas, top: f64) {
        for (i, g) in self.data.groups.iter().enumerate() {
            let g = c.group(g);
            let x = self.mid(i);
            if self.rotate {
                let y = top + self.height - 3.;
                writeln!(p.0, r#"<g transform="rotate(-90 {x} {y})">"#).unwrap();
                p.text(x, y + 2.4, g, "start");
                p.0.push_str("</g>");
            } else {
                p.text(x, top + 9., g, "middle")
            }
        }
    }
}

fn legend(p: &mut Canvas, x: f64, y: f64, c: &Settings) {
    let [extra, _] = super::state_padding(c);
    for (i, color) in states(c).iter().enumerate() {
        let x = x + i as f64 * (40. + extra);
        p.rect(x, y - 5., 6., 5., color);
        p.text(x + 9., y, c.state(i), "start");
    }
}
fn missing(p: &mut Canvas, x: f64, y: f64) {
    p.rect(x - 2., y - 0.4, 4., 0.8, "#626B75");
}
fn heading(f: &Feature) -> String {
    if f.peak > 0 {
        format!("{}   ·   Site {}", f.label, f.peak)
    } else {
        f.label.clone()
    }
}
fn tooltip(c: &Settings, p: &mut Canvas, g: &str, t: usize, cell: &Cell) {
    writeln!(
        p.0,
        "<g><title>{} {}, {} · {} / {} observed</title>",
        xml(&c.group_display_name),
        xml(c.group(g)),
        xml(c.inline_state(t)),
        cell.observed,
        cell.total
    )
    .unwrap();
}
fn median(cell: &Cell) -> Option<f64> {
    (!cell.values.is_empty()).then(|| quantile(&cell.values, 0.5))
}

fn heatmap(title: &str, data: &Profiles, v: View, c: &Settings) -> Canvas {
    let diff = matches!(v, View::Contrast);
    let aa = matches!(v, View::Frequencies);
    let max = if aa {
        1.
    } else {
        data.features
            .iter()
            .flat_map(|f| f.groups.values())
            .map(|cells| {
                let [a, b] = cells.each_ref().map(median);
                if diff {
                    a.zip(b).map_or(0., |(x, y)| (x - y).abs())
                } else {
                    a.unwrap_or(0.).max(b.unwrap_or(0.))
                }
            })
            .fold(2., f64::max)
            .ceil()
    };
    let color = |value: f64| {
        tint(
            PAPER,
            if !diff {
                &c.colors.accent
            } else if value < 0. {
                &c.colors.trait_0
            } else {
                &c.colors.trait_1
            },
            (value.abs() / max).min(1.),
        )
    };
    let w = if aa { 186. } else { 220. };
    let axis = Axis::new(
        c,
        data,
        w + if aa { 25. } else { 12. },
        if diff {
            data.features[0]
                .groups
                .values()
                .flatten()
                .map(|v| v.total.to_string().len() as f64 * 4.3 + 2.)
                .fold(11., f64::max)
        } else {
            15.
        },
    );
    let top = if diff { 49. } else { 26. };
    let headings: Vec<_> = data.features.iter().map(heading).collect();
    let min_height = if aa {
        9.5 * data
            .features
            .iter()
            .map(|f| f.residues.len())
            .max()
            .unwrap_or(1) as f64
    } else {
        18.
    };

    let labels: Vec<_> = headings
        .iter()
        .map(|text| {
            let mut lines = wrap(text, w);
            // Do not orphan the site number on its own line.
            if aa
                && lines.len() > 1
                && let Some((first, last)) = text.rsplit_once("   ·   Site ")
            {
                lines = wrap(first, w);
                lines.push(format!("Site {last}"));
            }
            lines
        })
        .collect();
    let h = labels
        .iter()
        .map(|lines| 3.5 + 8.5 * lines.len() as f64)
        .fold(min_height, f64::max);
    let stride = h + if aa { 3. } else { 1.4 };
    let y = top + stride * headings.len() as f64;
    let layout = labels
        .into_iter()
        .enumerate()
        .map(|(i, lines)| (top + stride * i as f64, h, lines));
    let r = axis.right();
    let label = if aa {
        "Mean frequency"
    } else if diff {
        &format!(
            "Δ median log₂(TPM + 1)   ({} − {})",
            c.inline_state(1),
            c.inline_state(0)
        )
    } else {
        "Median log₂(TPM + 1)"
    };
    let legend_end = if diff {
        6.
    } else {
        82. + super::state_padding(c).iter().sum::<f64>()
    };
    let x = (r - 105.)
        .max(212.)
        .max(legend_end + 25. + label.chars().map(width).sum::<f64>());
    let mut p = Canvas::new(
        title,
        (r + 6.).max(336.).max(x + 111.),
        y + axis.height + 17.,
    );
    if !diff {
        legend(&mut p, 6., 12., c);
    }
    p.text(x - 20., 12., label, "end");
    let low = if diff { -max } else { 0. };
    gradient(&mut p, x, 7., 82., |u| color(low + (max - low) * u));
    p.text(x - 3., 12., &number(low), "end");
    p.text(x + 85., 12., &number(max), "start");
    if diff {
        p.text(x + 41., 20., "0", "middle");

        // These are cohort sizes, not OG-specific nonmissing denominators.
        for (j, color) in states(c).iter().enumerate() {
            let base = 31. + j as f64 * 9.;
            p.text(
                axis.left - 16.,
                base,
                &format!("n ({})", c.inline_state(j)),
                "end",
            );
            p.rect(axis.left - 12., base - 5., 6., 5., color);
            for (i, g) in data.groups.iter().enumerate() {
                if let Some(cells) = data.features[0].groups.get(g) {
                    p.text(axis.mid(i), base, &cells[j].total.to_string(), "middle");
                }
            }
        }
    } else {
        for i in 0..data.groups.len() {
            for (j, color) in states(c).iter().enumerate() {
                let x = axis.mid(i) + (j as f64 - 1.) * (axis.step - 2.) / 2.;
                p.rect(x + 0.25, 20., (axis.step - 3.) / 2., 3., color);
            }
        }
    }
    for (f, (top, h, lines)) in data.features.iter().zip(layout) {
        for (i, s) in lines.iter().enumerate() {
            p.text(
                w + 4.,
                top + h / 2. + 2.4 + (i as f64 - (lines.len() - 1) as f64 / 2.) * 8.25,
                s,
                "end",
            );
        }
        let mut letters: Vec<_> = f.residues.iter().copied().map(Some).collect();
        if letters.is_empty() {
            letters.push(None)
        }
        let dy = h / letters.len() as f64;
        for (k, residue) in letters.iter().enumerate() {
            let y = top + k as f64 * dy;
            if let Some(r) = residue {
                p.text(axis.left - 6., y + dy / 2. + 2.4, &r.to_string(), "middle")
            }
            for (i, g) in data.groups.iter().enumerate() {
                let Some(cells) = f.groups.get(g) else {
                    continue;
                };
                let n = if diff { 1 } else { 2 };
                let step = (axis.step - 2.) / n as f64;
                for (j, cell) in cells.iter().take(n).enumerate() {
                    let value = match v {
                        View::Contrast => {
                            median(&cells[1]).zip(median(&cells[0])).map(|(a, b)| a - b)
                        }
                        View::Medians => median(cell),
                        _ => residue.and_then(|r| cell.frequencies.get(&r).copied()),
                    };
                    let x = axis.mid(i) + (j as f64 - n as f64 / 2.) * step;
                    let info = if diff {
                        format!(
                            "{} {} · n = {}, {}",
                            xml(&c.group_display_name),
                            xml(c.group(g)),
                            cells[0].observed,
                            cells[1].observed
                        )
                    } else {
                        format!(
                            "{} {} · {} · n = {}",
                            xml(&c.group_display_name),
                            xml(c.group(g)),
                            xml(c.inline_state(j)),
                            cell.observed
                        )
                    };
                    writeln!(
                        p.0,
                        "<g><title>{info} · {}</title>",
                        value.map_or_else(|| "missing".into(), number)
                    )
                    .unwrap();
                    p.rect(
                        x + 0.25,
                        y + 0.16,
                        step - 0.5,
                        dy - 0.32,
                        &value.map_or_else(|| "#E5E8EB".into(), color),
                    );
                    if value.is_none() {
                        missing(&mut p, x + step / 2., y + dy / 2.)
                    }
                    p.0.push_str("</g>");
                }
            }
        }
    }
    axis.labels(c, &mut p, y);
    p.text(
        (r + axis.left) / 2.,
        y + axis.height + 10.,
        &c.group_display_name,
        "middle",
    );
    p
}

// Use distinct fills even for related residues. Large segments are lettered
// directly, and the key for each alignment includes its rare residues.
fn residue_color(r: char) -> &'static str {
    match r {
        'A' => "#A7D1C0",
        'C' => "#E7BE57",
        'D' => "#E58B79",
        'E' => "#F3B0A6",
        'F' => "#BEA6D0",
        'G' => "#DACAA2",
        'H' => "#A3AADE",
        'I' => "#7BA9D2",
        'K' => "#7EBAC3",
        'L' => "#C3D8EC",
        'M' => "#8E9DD1",
        'N' => "#E9B684",
        'P' => "#CDBCA3",
        'Q' => "#D6ACBB",
        'R' => "#95C6DF",
        'S' => "#65B3CE",
        'T' => "#E6B7A2",
        'V' => "#E9D298",
        'W' => "#CFB7E2",
        _ => "#D2BFCD",
    }
}
fn composition(p: &mut Canvas, cell: &Cell, x: f64, y: f64, w: f64, h: f64) {
    let mut base = y + h;
    for (&r, &v) in &cell.frequencies {
        let dy = v * h;
        if dy <= 0. {
            continue;
        }
        base -= dy;
        writeln!(p.0, "<g><title>{r} · {}</title>", number(v)).unwrap();
        p.rect(x - w / 2., base, w, dy, residue_color(r));
        if dy > 8. {
            p.text(x, base + dy / 2. + 2.4, &r.to_string(), "middle")
        }
        p.0.push_str("</g>");
    }
}

fn distributions(title: &str, data: &Profiles, aa: bool, c: &Settings) -> Canvas {
    let axis = Axis::new(c, data, 33., 22.);
    let r = axis.right();
    let right = r.max(335.);
    let max = if aa {
        1.
    } else {
        let high = data
            .features
            .iter()
            .flat_map(|f| f.groups.values().flatten())
            .filter_map(|s| s.values.last().copied())
            .fold(0., f64::max);
        (high / 4.).ceil().max(1.) * 4.
    };
    let h = if aa { 65. } else { 72. };
    let repeat = data.features.len() > 2 && !axis.rotate;
    let mut y = if repeat { 33. } else { 18. };
    let mut labels = vec![];
    for f in &data.features {
        let room = right - axis.left - 15. * f.residues.len() as f64;
        let extra = if room < 150. { 12. } else { 0. };
        let lines = wrap(
            &heading(f),
            if extra > 0. { right - axis.left } else { room },
        );
        y += lines.len() as f64 * 8.5 + extra;
        labels.push((y, lines, extra));
        y += h + 19.;
    }
    let mut p = Canvas::new(title, right + 7., y + axis.height + 7.);
    legend(&mut p, axis.left, 11., c);
    if repeat {
        axis.labels(c, &mut p, 15.);
    }
    p.vertical(9., y / 2., if aa { "Mean residue frequency" } else { TPM });
    for (f, (label, lines, extra)) in data.features.iter().zip(labels) {
        let top = label + 7.;
        let base = top + h;
        for (j, s) in lines.iter().rev().enumerate() {
            p.text(axis.left, label - extra - j as f64 * 8.5, s, "start")
        }
        for (i, &r) in f.residues.iter().rev().enumerate() {
            let x = right - 12. - 15. * i as f64;
            p.rect(x, label - 5., 6., 5., residue_color(r));
            p.text(x + 7., label, &r.to_string(), "start");
        }
        let y = |x: f64| base - h * x / max;
        let ticks = if aa { 2 } else { 4 };
        for j in 0..=ticks {
            let v = max * j as f64 / ticks as f64;
            p.line(axis.left, y(v), r, y(v), if j == 0 { INK } else { GRID });
            p.text(axis.left - 4., y(v) + 2.3, &number(v), "end");
        }
        let step = ((axis.step - 3.) / 2.).min(42.);
        for (i, g) in data.groups.iter().enumerate() {
            let Some(cells) = f.groups.get(g) else {
                continue;
            };
            for (j, cell) in cells.iter().enumerate() {
                let color = states(c)[j];
                let x = axis.mid(i) + (j as f64 - 0.5) * step;
                tooltip(c, &mut p, g, j, cell);
                if aa {
                    p.rect(x - step * 0.45, base + 1.2, step * 0.9, 2.2, color)
                }
                if cell.observed == 0 {
                    missing(&mut p, x, top + h / 2.);
                } else if aa {
                    composition(&mut p, cell, x, top, step * 0.9, h);
                } else {
                    box_points(&mut p, &cell.values, x, step, color, Style::Expression, y);
                }
                p.0.push_str("</g>");
            }
        }
    }
    axis.labels(c, &mut p, y - 9.);
    p.text(
        (r + axis.left) / 2.,
        y + axis.height,
        &c.group_display_name,
        "middle",
    );
    p
}

fn alignment(title: &str, data: &Profiles, c: &Settings) -> Canvas {
    let left = 39.;
    let right = 500.;
    let span = right - left;
    // Only the height encodes importance. Use the same stem width for every OG.
    const STEM: f64 = 0.7;
    let h = 55.;
    let mut y = 17.;
    let mut labels = vec![];
    let max = data
        .features
        .iter()
        .flat_map(|f| &f.sites)
        .map(|v| v.0)
        .fold(0., f64::max);
    let unit = 10f64.powf(max.max(1e-12).log10().floor());
    let high = unit * (max / unit).ceil().max(1.);
    for f in &data.features {
        let lines = wrap(&heading(f), span);
        y += lines.len() as f64 * 8.5;
        labels.push((y, lines));
        y += h + 29.;
    }
    let mut p = Canvas::new(title, 516., y + 9.);
    p.vertical(
        9.,
        y / 2.,
        if data.cv {
            "Mean site importance (%)"
        } else {
            "Site importance (%)"
        },
    );
    p.rect(left, 6., 10., 3., GRID);
    p.text(left + 14., 10., "Filtered", "start");
    p.rect(left + 51., 6., 10., 3., MUTED);
    p.text(left + 65., 10., "Retained", "start");
    for (f, (label, lines)) in data.features.iter().zip(labels) {
        for (j, s) in lines.iter().rev().enumerate() {
            p.text(left, label - j as f64 * 8.5, s, "start")
        }
        let base = label + h + 7.;
        let n = f.sites.len();
        let step = span / n as f64;
        let x = |j: usize| left + step * (j as f64 - 0.5);
        let y = |v: f64| base - v * h / high;
        for v in [0., high / 2., high] {
            p.line(left, y(v), right, y(v), GRID);
            p.text(left - 4., y(v) + 2.35, &number(v), "end");
        }
        p.rect(left, base + 1., span, 2.5, GRID);
        for (i, &(v, retained)) in f.sites.iter().enumerate() {
            if !retained {
                continue;
            }
            let centre = x(i + 1);
            p.rect(centre - step / 2., base + 1., step.max(0.36), 2.5, MUTED);
            if v > 0. {
                writeln!(p.0, "<g><title>Site {} · {}%</title>", i + 1, number(v)).unwrap();
                p.rect(
                    centre - STEM / 2.,
                    y(v),
                    STEM,
                    base - y(v),
                    &c.colors.accent,
                );
                p.0.push_str("</g>");
            }
        }
        p.circle(
            x(f.peak),
            y(f.sites[f.peak - 1].0),
            2.,
            &c.colors.accent,
            true,
            1.,
        );
        let scale = 10f64.powf((n as f64 / 6.).log10().floor());
        let stride = ([1., 2., 5., 10.]
            .into_iter()
            .map(|k| scale * k)
            .find(|k| *k * 6. >= n as f64)
            .unwrap_or(10. * scale) as usize)
            .max(1);
        for j in 1..=n {
            if j == 1 || j == n || (j % stride == 0 && x(j) - x(1) > 25. && x(n) - x(j) > 25.) {
                p.tick(x(j), base + 4., &j.to_string());
            }
        }
    }
    p.text((left + right) / 2., y + 1., "Alignment position", "middle");
    p
}

pub(super) fn draw(title: &str, data: &Profiles, v: View, c: &Settings) -> Canvas {
    match v {
        View::Expression | View::Composition => {
            distributions(title, data, matches!(v, View::Composition), c)
        }
        View::Alignment => alignment(title, data, c),
        _ => heatmap(title, data, v, c),
    }
}

#[test]
fn alignment_length_does_not_change_stem_width() {
    let features = [151, 1004]
        .into_iter()
        .map(|n| {
            let mut sites = vec![(0., false); n];
            sites[87] = (6., true);
            Feature {
                sites,
                peak: 88,
                ..Default::default()
            }
        })
        .collect();
    let rows = Profiles {
        cv: false,
        groups: vec![],
        features,
    };
    let svg = alignment("Sites", &rows, &Settings::default()).0;
    let widths: Vec<_> = svg
        .split("<title>Site 88 ")
        .skip(1)
        .map(|row| {
            row.split_once("width=")
                .unwrap()
                .1
                .split_whitespace()
                .next()
                .unwrap()
        })
        .collect();
    assert_eq!(widths.len(), 2);
    assert_eq!(widths[0], widths[1]);
}
