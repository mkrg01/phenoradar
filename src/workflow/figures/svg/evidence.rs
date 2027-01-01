//! Individual held-out predictions and validation-group contrasts.
use super::super::tables::{Contrasts, Evidence};
use super::models::{label, label_positions, limit};
use super::*;

fn range(p: &mut Canvas, start: f64, end: f64, y: f64, color: &str) {
    writeln!(p.0,r#"<line x1="{start:.3}" y1="{y:.3}" x2="{end:.3}" y2="{y:.3}" stroke-width="1.6" stroke="{color}" stroke-linecap="round"/>"#).unwrap();
}
pub(super) fn probability(x: f64) -> String {
    if x > 0. && x < 0.001 {
        "<0.001".into()
    } else if x > 0.999 && x < 1. {
        ">0.999".into()
    } else {
        format!("{x:.3}")
    }
}
// Only format unambiguous taxon names. Keep unknown identifiers intact.
pub(super) fn sample_title(id: &str) -> Option<(String, String)> {
    let (taxon, run) = id.rsplit_once('_')?;
    if !["SRR", "DRR", "ERR"].iter().any(|prefix| {
        run.strip_prefix(prefix)
            .is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
    }) {
        return None;
    }
    Some((taxon_title(taxon)?, run.to_string()))
}

pub(super) fn taxon_title(taxon: &str) -> Option<String> {
    let words: Vec<_> = taxon.split(['_', ' ']).collect();
    let epithet = |w: &str| {
        !w.is_empty()
            && w.starts_with(|c: char| c.is_ascii_lowercase())
            && w.chars().all(|c| c.is_ascii_lowercase() || c == '-')
    };
    let [genus, species, rest @ ..] = words.as_slice() else {
        return None;
    };
    if !genus.starts_with(|c: char| c.is_ascii_uppercase())
        || !epithet(&genus[1..])
        || !epithet(species)
        || matches!(*species, "sp" | "spp" | "cf")
    {
        return None;
    }
    let suffix = match rest {
        [] => String::new(),
        [rank, sub] if matches!(*rank, "subsp." | "var." | "ssp.") && epithet(sub) => {
            format!(r#" <tspan font-style="normal">{rank}</tspan> {sub}"#)
        }
        [sub] if epithet(sub) => format!(" {sub}"),
        _ => return None,
    };
    Some(format!("{genus} {species}{suffix}"))
}

fn header(p: &mut Canvas, s: &Evidence, c: &Settings, right: f64) -> f64 {
    let left = 7.;
    let subtitle = match s.state {
        Some(state) if s.group.is_some() => {
            let group = s.group.as_deref().unwrap();
            let display = if c.group_labels.contains_key(group) {
                c.group(group).to_string()
            } else {
                format!("{} {}", c.group_display_name, group)
            };
            format!("{}  ·  {display}", c.state(state))
        }
        Some(state) if !s.fold.is_empty() => format!("{}  ·  Fold {}", c.state(state), s.fold),
        Some(state) => c.state(state).to_owned(),
        None if s.outer.is_some() => String::new(),
        None => "Unlabeled".into(),
    };
    let room = right - left - 15. - subtitle.chars().map(width).sum::<f64>();
    let mut y = 12.;
    if let Some((name, run)) = sample_title(&s.sample)
        && s.sample.chars().map(width).sum::<f64>() * 1.3 + 12. <= room
    {
        writeln!(p.0,r##"<text x="{left}" y="12"><tspan font-style="italic" font-size="9">{name}</tspan><tspan dx="8" fill="#59636D">{run}</tspan></text>"##).unwrap();
    } else {
        for line in wrap(&s.sample, right - left - 7.) {
            p.text(left, y, &line, "start");
            y += 9.;
        }
        if s.sample.chars().map(width).sum::<f64>() <= room {
            y -= 9.;
        }
    }
    if !subtitle.is_empty() {
        p.text(right, y, &subtitle, "end");
    }
    if s.outer.is_none() {
        p.line(7., y + 5., right, y + 5., GRID);
    }
    y
}

// All points, including repeated measurements, sorted by value within a class.
// Vertical displacement is rank, not an additional measurement.
fn training_box(p: &mut Canvas, values: &[f64], y: f64, x: impl Fn(f64) -> f64, color: &str) {
    if values.is_empty() {
        return;
    }
    let n = values.len();
    let [lo, q1, median, q3, hi] = super::probability::summary(values);
    writeln!(
        p.0,
        r#"<g class="training-box" data-n="{n}"><title>n = {n} · median {median:.4}</title>"#
    )
    .unwrap();
    if n >= 3 {
        for (end, q) in [(lo, q1), (hi, q3)] {
            p.line(x(end), y, x(q), y, color);
            p.line(x(end), y - 1.8, x(end), y + 1.8, color);
        }
        writeln!(p.0,r#"<rect class="iqr" x="{:.4}" y="{:.3}" width="{:.4}" height="6.6" fill="{color}" fill-opacity="0.12" stroke="{color}" stroke-width="0.55"/>"#,x(q1),y-3.3,x(q3)-x(q1)).unwrap();
    }
    for (j, &v) in values.iter().enumerate() {
        let dy = if n > 1 {
            5. * (j as f64 / (n - 1) as f64 - 0.5)
        } else {
            0.
        };
        writeln!(
            p.0,
            r#"<circle cx="{:.3}" cy="{:.3}" r="0.77" fill="{color}" fill-opacity="0.53"/>"#,
            x(v),
            y + dy
        )
        .unwrap();
    }
    if n >= 3 {
        p.line(x(median), y - 3.3, x(median), y + 3.3, color);
    }
    p.0.push_str("</g>");
}

fn signed(v: f64) -> String {
    if v.abs() < 0.00001 {
        return "0".into();
    }
    if v.abs() < 0.01 {
        return format!("{v:+.1e}");
    }
    format!("{v:+.2}")
}

fn summary(p: &mut Canvas, s: &Evidence, c: &Settings, y: f64, r: f64) {
    let reference = s.reference.unwrap();
    let label = if s.is_amino_acid() {
        "Unmatched OGs"
    } else {
        "Missing OGs"
    };
    let sensitivity = format!("{label} at {} baseline", c.inline_state(0));
    let predicted = format!("Predicted probability of {}", c.inline_state(1));
    let left = 13.
        + [&sensitivity, &predicted]
            .iter()
            .map(|s| s.chars().map(width).sum::<f64>())
            .fold(106., f64::max);
    let right = left + 105.;
    let x = |v: f64| left + 105. * v;
    p.dashed(x(0.5), y - 5., x(0.5), y + 17.);
    for (j, (name, v)) in [(&predicted, s.probability), (&sensitivity, reference)]
        .into_iter()
        .enumerate()
    {
        let cy = y + 12. * j as f64;
        p.text(left - 6., cy + 2.35, name, "end");
        p.line(left, cy, right, cy, GRID);
        if j == 0
            && let Some((lo, hi, _)) = s.stability
        {
            range(p, x(lo), x(hi), cy, "#818990");
            for end in [lo, hi] {
                p.line(x(end), cy - 2., x(end), cy + 2., INK);
            }
        }
        let color = if v >= 0.5 {
            &c.colors.trait_1
        } else {
            &c.colors.trait_0
        };
        p.circle(x(v), cy, 2.2, color, j == 0, 1.);
        p.text(right + 31., cy + 2.35, &probability(v), "end");
    }
    p.line(left, y + 19., right, y + 19., INK);
    for v in [0., 0.5, 1.] {
        p.tick(x(v), y + 19., &number(v));
    }
    if s.stability.is_some() {
        range(p, 8., 20., y + 26.5, "#818990");
        p.text(25., y + 28.8, "Block-removal range", "start");
    }
    let start = right + 48.;
    p.line(start - 6., y - 4., start - 6., y + 29., GRID);
    let totals = s.totals;
    let width = (r - start) / 4.;
    for (j, (heading, value)) in [
        ("Baseline", totals.baseline),
        ("Positive Δ", totals.positive),
        ("Negative Δ", totals.negative),
        ("Log odds", totals.logit),
    ]
    .into_iter()
    .enumerate()
    {
        let cx = start + width * (0.5 + j as f64);
        p.text(cx, y + 5., heading, "middle");
        p.text(cx, y + 20., &signed(value), "middle");
    }
    p.line(start, y + 10., r, y + 10., GRID);
}

pub(in crate::workflow::figures) fn individual(s: &Evidence, c: &Settings) -> String {
    let expression = s
        .terms
        .iter()
        .any(|t| t.tpm.is_some() || t.points.as_ref().is_some_and(|p| p.expression.is_some()));
    let train = s.terms.iter().any(|t| t.ranges.is_some());
    let missing = s.terms.iter().any(|t| !t.supported);
    let label_end = if expression { 187. } else { 211. };
    let h = row_height(
        s.terms.iter().map(|t| t.row.label.as_str()),
        label_end - 13.,
    )
    .max(if train { 28. } else { 16. });
    let [p0, p1] = state_padding(c);
    let r = (509. + (p0 + p1) * 1.5).max(
        c.group_display_name.chars().map(width).sum::<f64>()
            + s.group
                .as_ref()
                .map_or(0., |g| c.group(g).chars().map(width).sum::<f64>())
            + 85.
            + p0.max(p1),
    );
    let mut p = Canvas(String::new());
    let y = header(&mut p, s, c, r);
    let legend = if let Some(scores) = &s.outer {
        super::probability::outer_points(&mut p, scores, c, y + 18., r) + 16.
    } else {
        summary(&mut p, s, c, y + 17., r);
        y + 60.
    };
    let top = legend + 20.;
    let b = top + h * s.terms.len() as f64;
    let mut svg = Canvas::new(
        &s.sample,
        r + 7.,
        if s.terms.is_empty() { legend } else { b + 38. },
    );
    if !s.terms.is_empty() {
        let mut key = 7.;
        if train {
            p.text(key, legend + 2.35, "Training", "start");
            key += 36.;
            for (state, color) in [&c.colors.trait_0, &c.colors.trait_1]
                .into_iter()
                .enumerate()
            {
                p.rect(key, legend - 2.5, 7., 5., color);
                p.text(key + 10., legend + 2.35, c.state(state), "start");
                key += c.state(state).chars().map(width).sum::<f64>() + 25.;
            }
        }
        p.circle(key, legend, 2., INK, true, 1.);
        p.text(key + 6., legend + 2.35, "Sample", "start");
        if missing {
            p.circle(key + 49., legend, 2., INK, false, 1.);
            p.text(
                key + 55.,
                legend + 2.35,
                if s.is_amino_acid() {
                    "No matching residue (raw = 0)"
                } else {
                    "Missing TPM"
                },
                "start",
            );
        }
        let last = r - 71.;
        let left = if expression {
            label_end + 130.
        } else {
            label_end
        };
        let tpm_right = left - 16.;
        let tpm_max = s
            .terms
            .iter()
            .flat_map(|t| {
                t.tpm.map(|x| (1. + x).log2()).into_iter().chain(
                    t.points
                        .as_ref()
                        .and_then(|d| d.expression.as_ref())
                        .into_iter()
                        .flatten()
                        .flatten()
                        .copied(),
                )
            })
            .fold(1., f64::max);
        let tpm_bound = (tpm_max / 4.).ceil() * 4.;
        let tx = |v: f64| label_end + (tpm_right - label_end) * v / tpm_bound;
        let max = s
            .terms
            .iter()
            .map(|t| {
                let mut m = t.delta.abs();
                if let Some(obs) = &t.points {
                    for values in &obs.delta {
                        for v in [values.first(), values.last()].into_iter().flatten() {
                            m = m.max(v.abs());
                        }
                    }
                } else if let Some(q) = t.ranges {
                    for v in q.into_iter().flatten() {
                        m = m.max(v.abs());
                    }
                }
                m
            })
            .fold(0., f64::max);
        let bound = limit(max);
        let sx = |v: f64| left + (last - left) * 0.5 * (1. + v / bound);
        let heading = top - 6.;
        p.text(7., heading, "Orthogroup", "start");
        if expression {
            p.text(
                (label_end + tpm_right) * 0.5,
                heading,
                "log₂(TPM + 1)",
                "middle",
            );
            for i in 0..=4 {
                let v = tpm_bound * i as f64 / 4.;
                p.line(tx(v), top, tx(v), b, GRID);
                p.tick(tx(v), b, &number(v));
            }
        }
        p.text(
            (left + last) * 0.5,
            heading,
            "Contribution (Δ log odds)",
            "middle",
        );
        for i in -2..=2 {
            let v = i as f64 * bound * 0.5;
            p.line(sx(v), top, sx(v), b, if i == 0 { INK } else { GRID });
            p.tick(sx(v), b, &number(v));
        }
        let delta_x = r - 38.;
        p.text(delta_x, heading, "Δ", "end");
        p.text(r, heading, "Share (%)", "end");
        p.line(7., top, r, top, GRID);
        let mut shown = 0.;
        let mut mass = 0.;
        for (i, t) in s.terms.iter().enumerate() {
            let y = top + (i as f64 + 0.5) * h;
            writeln!(
                p.0,
                r#"<g class="og"><title>{} · Raw = {:.6} · {} mean = {:.6} · Δ = {:.6}</title>"#,
                xml(&t.row.id),
                t.raw,
                xml(c.inline_state(0)),
                t.baseline,
                t.delta
            )
            .unwrap();
            label(&mut p, &t.row.label, label_end, y);
            if let Some(points) = &t.points {
                for (j, color) in [&c.colors.trait_0, &c.colors.trait_1]
                    .into_iter()
                    .enumerate()
                {
                    let cy = y + if j == 0 { -7. } else { 7. };
                    training_box(&mut p, &points.delta[j], cy, sx, color);
                    if let Some(raw) = &points.expression {
                        training_box(&mut p, &raw[j], cy, tx, color);
                    }
                }
            } else if let Some(q) = t.ranges {
                for (dy, band, color) in [
                    (-6., q[0], &c.colors.trait_0),
                    (6., q[1], &c.colors.trait_1),
                ] {
                    range(&mut p, sx(band[0]), sx(band[2]), y + dy, color);
                    p.line(sx(band[1]), y + dy - 2., sx(band[1]), y + dy + 2., color);
                }
            }
            if let Some(raw) = t.tpm {
                writeln!(p.0, "<g><title>TPM = {raw}</title>").unwrap();
                p.circle(tx((raw + 1.).log2()), y, 1.95, INK, true, 1.);
                p.0.push_str("</g>");
            } else if expression {
                p.text((label_end + tpm_right) * 0.5, y + 2.35, "NA", "middle");
            }
            p.circle(sx(t.delta), y, 1.95, INK, t.supported, 1.);
            p.text(delta_x, y + 2.35, &signed(t.delta), "end");
            p.text(
                r,
                y + 2.35,
                &format!("{:.1}", s.totals.share(t.delta.abs())),
                "end",
            );
            shown += t.delta;
            mass += t.delta.abs();
            if i + 1 < s.terms.len() {
                p.line(7., y + h * 0.5, r, y + h * 0.5, GRID);
            }
            p.0.push_str("</g>");
        }
        p.line(7., b, r, b, INK);
        let other = s.totals.positive - s.totals.negative - mass;
        if other > 1e-10 {
            p.text(7., b + 20., "Other OGs", "start");
            p.text(
                delta_x,
                b + 20.,
                &signed(s.totals.positive + s.totals.negative - shown),
                "end",
            );
            p.text(r, b + 20., &format!("{:.1}", s.totals.share(other)), "end");
        }
        if s.outer.is_some() {
            let t = s.totals;
            for (i, (name, value)) in [
                ("Baseline", t.baseline),
                ("Positive Δ", t.positive),
                ("Negative Δ", t.negative),
                ("Log odds", t.logit),
            ]
            .into_iter()
            .enumerate()
            {
                p.text(
                    7. + i as f64 * (r - 7.) / 4.,
                    b + 32.,
                    &format!("{name}   {}", signed(value)),
                    "start",
                );
            }
        } else {
            p.text(
                7.,
                b + 32.,
                &format!(
                    "Δ relative to the training {} mean   ·   Share of total absolute contribution",
                    c.inline_state(0)
                ),
                "start",
            );
        }
    }
    svg.0.push_str(&p.0);
    svg.0.push_str("</svg>\n");
    svg.0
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
    let x = |v: f64| 32. + 226. * v;
    let y = |v: f64| 236. - 226. * v;
    for q in [0., 0.25, 0.5, 0.75, 1.] {
        p.tick(x(q), 236., &number(q));
        p.line(29., y(q), 32., y(q), INK);
        p.text(26., y(q) + 2.35, &number(q), "end");
    }
    p.line(32., 10., 32., 236., INK);
    p.line(32., 236., 258., 236., INK);
    p.dashed(x(0.5), 10., x(0.5), 236.);
    p.dashed(32., y(0.5), 258., y(0.5));
    p.vertical(9., 123., "Probability with unmatched OGs at baseline");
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn italicize_only_recognizable_taxa_and_keep_the_accession_separate() {
        assert_eq!(
            sample_title("Catalpa_bungei_DRR762211"),
            Some(("Catalpa bungei".to_owned(), "DRR762211".to_owned()))
        );
        let (name, run) = sample_title("Oryza_sativa_subsp._japonica_SRR12").unwrap();
        assert!(name.contains(r#"<tspan font-style="normal">subsp.</tspan>"#));
        assert_eq!(run, "SRR12");
        for id in [
            "g",
            "Sample_42_SRR123",
            "A&B_test_SRR12",
            "Populus_sp_ERR1",
            "Custom_ID_v2",
        ] {
            assert!(sample_title(id).is_none());
        }
    }

    #[test]
    fn common_og_pitch_is_not_a_function_of_each_label() {
        let rows = [
            "short".to_owned(),
            "a long label ".repeat(9),
            "other".to_owned(),
        ]
        .map(|label| crate::workflow::figures::tables::Row {
            id: String::new(),
            label,
            coefficient: None,
        });
        let (_, centers, bottom) = label_positions(&rows, 30.);
        let h = (bottom - 30.) / 3.;
        assert!(h > 12.);
        assert_eq!(centers, [30. + 0.5 * h, 30. + 1.5 * h, 30. + 2.5 * h]);
    }
}
