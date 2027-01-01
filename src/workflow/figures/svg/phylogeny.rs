use super::super::tables::Comparison;
use super::{Canvas, INK, Settings, number, width, xml};
use std::fmt::Write;

pub(super) fn scatter(title: &str, rows: &[Comparison]) -> Canvas {
    let mut p = Canvas::new(title, 238., 236.);
    let x = |v: f64| 31. + 198. * v;
    let y = |v: f64| 205. - 198. * v;
    p.dashed(x(0.5), y(0.), x(0.5), y(1.));
    p.dashed(x(0.), y(0.5), x(1.), y(0.5));
    p.line(31., 205., 229., 205., INK);
    p.line(31., 205., 31., 7., INK);
    for i in 0..=5 {
        let t = i as f64 / 5.;
        p.tick(x(t), 205., &number(t));
        p.line(28.4, y(t), 31., y(t), INK);
        p.text(26., y(t) + 2.3, &number(t), "end");
    }
    p.vertical(9., 106., "Molecular model probability");
    p.text(130., 228., "Phylogenetic probability", "middle");
    for row in rows {
        write!(p.0, "<g><title>{}</title>", xml(&row.sample_id)).unwrap();
        let phylo = row.phylo_prob.unwrap();
        p.circle(x(phylo), y(row.prob), 1.45, INK, true, 0.55);
        p.0.push_str("</g>");
    }
    p
}

pub(super) fn candidates(title: &str, rows: &[Comparison], c: &Settings) -> Canvas {
    let left = rows
        .iter()
        .map(|r| r.sample_id.chars().map(width).sum::<f64>())
        .fold(0., f64::max)
        + 12.;
    let w = (left + 187.).max(252.);
    let x = |v: f64| left + (w - left - 14.) * v;
    let bottom = 22. + rows.len() as f64 * 10.;
    let mut p = Canvas::new(title, w, bottom + 29.);
    p.circle(left, 8., 1.8, &c.colors.trait_0, false, 1.);
    p.text(left + 5., 10.4, "Phylogeny", "start");
    p.diamond(left + 66., 8., 3., &c.colors.trait_1);
    p.text(left + 71., 10.4, "Molecular model", "start");
    p.dashed(x(0.5), 17., x(0.5), bottom);
    for (i, row) in rows.iter().enumerate() {
        let y = 22. + i as f64 * 10.;
        let a = x(row.phylo_prob.unwrap());
        let b = x(row.prob);
        p.text(left - 7., y + 2., &row.sample_id, "end");
        p.line(a, y, b, y, "#9AA4A8");
        p.circle(a, y, 1.8, &c.colors.trait_0, false, 1.);
        p.diamond(b, y, 3., &c.colors.trait_1);
    }
    p.line(left, bottom, x(1.), bottom, INK);
    for i in 0..=5 {
        let t = i as f64 / 5.;
        p.tick(x(t), bottom, &number(t));
    }
    p.text(
        x(0.5),
        bottom + 22.,
        &format!("Probability of {}", c.inline_state(1)),
        "middle",
    );
    p
}

struct LabeledPoint<'a> {
    row: &'a Comparison,
    x: f64,
    y: f64,
    label_y: f64,
    text: String,
    width: f64,
}

const OFFSET: f64 = 5.;
const PITCH: f64 = 10.5;

// With all labels to the right, only points already visited can obstruct
// the next label. Reuse a level when the two names fit side by side.
fn place_labels(points: &mut [LabeledPoint<'_>], height: f64) {
    // Reserve the x axis for ticks. Allow two extra rows above a cluster at p = 1.
    let last = height - 4.;
    points.sort_by(|a, b| b.x.total_cmp(&a.x).then(a.y.total_cmp(&b.y)));
    let mut blocked = Vec::new();
    for i in 0..points.len() {
        let (placed, rest) = points.split_at_mut(i);
        let p = &mut rest[0];
        let left = p.x + OFFSET;
        let right = left + p.width;
        blocked.clear();
        for q in placed.iter().rev().take_while(|q| q.x <= right + 4.) {
            if q.x + OFFSET < right + 3. {
                blocked.push((q.label_y - PITCH, q.label_y + PITCH));
            }
            if q.x >= left - 3.5 {
                blocked.push((q.y - 7.5, q.y + 7.5));
                if q.y != q.label_y {
                    blocked.push((q.y.min(q.label_y) - 5., q.y.max(q.label_y) + 5.));
                }
            }
        }
        // Find the closest free position on either side of the point.
        blocked.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let mut below = p.y.min(last);
        let mut above = below;
        for &(lo, hi) in &blocked {
            if lo < below && below < hi {
                below = hi;
            }
        }
        for &(lo, hi) in blocked.iter().rev() {
            if lo < above && above < hi {
                above = lo;
            }
        }
        p.label_y = if below > last || (above >= -2. * PITCH && p.y - above < below - p.y) {
            above
        } else {
            below
        };
    }
    points.sort_by(|a, b| a.label_y.total_cmp(&b.label_y));
}

pub(super) fn candidate_scatter(title: &str, rows: &[Comparison]) -> Canvas {
    let left = 31.;
    let height = (13. * rows.len() as f64).max(220.);
    let w = height.min(315.);
    let x = |v: f64| left + 2. * w * v;
    let mut counts = std::collections::BTreeMap::new();
    let labels: Vec<_> = rows
        .iter()
        .map(|row| {
            let source = row.name.as_deref().unwrap_or(&row.sample_id);
            let (name, run) = super::evidence::sample_title(source)
                .map(|(name, run)| (Some(name), Some(run)))
                .unwrap_or_else(|| (super::evidence::taxon_title(source), None));
            let text = name.map_or_else(
                || xml(source),
                |name| format!(r#"<tspan font-style="italic">{name}</tspan>"#),
            );
            *counts.entry(text.clone()).or_insert(0) += 1;
            let display = if run.is_some() {
                source.rsplit_once('_').unwrap().0
            } else {
                source
            };
            (text, run, display.chars().map(width).sum::<f64>())
        })
        .collect();
    let mut points = Vec::with_capacity(rows.len());
    let mut right = left + w;
    for (row, (mut text, run, mut size)) in rows.iter().zip(labels) {
        if counts[&text] > 1 {
            let id = &row.sample_id;
            let suffix = run.or_else(|| super::evidence::sample_title(id).map(|(_, run)| run));
            let suffix = suffix.as_ref().unwrap_or(id);
            write!(
                text,
                r##"<tspan dx="3" fill="#59636D">{}</tspan>"##,
                xml(suffix)
            )
            .unwrap();
            size += 3. + suffix.chars().map(width).sum::<f64>();
        }
        let xx = x(row.phylo_prob.unwrap());
        right = right.max(xx + OFFSET + size);
        points.push(LabeledPoint {
            row,
            x: xx,
            y: 2. * height * (1. - row.prob),
            label_y: 0.,
            text,
            width: size,
        });
    }
    place_labels(&mut points, height);
    let top = 9. - points.iter().map(|p| p.label_y).fold(0., f64::min);
    let bottom = top + height;
    let y = |v: f64| top + 2. * height * (1. - v);
    let mut p = Canvas::new(title, right + 9., bottom + 31.);
    p.line(left, top, left, bottom, INK);
    p.line(left, bottom, x(0.5), bottom, INK);
    for i in 0..=5 {
        let t = i as f64 / 10.;
        p.tick(x(t), bottom, &number(t));
        let yy = y(t + 0.5);
        p.line(left - 2.6, yy, left, yy, INK);
        p.text(left - 5., yy + 2.3, &number(t + 0.5), "end");
    }
    p.vertical(9., top + height / 2., "Molecular model probability");
    p.text(
        left + w / 2.,
        bottom + 23.,
        "Phylogenetic probability",
        "middle",
    );
    for pt in &points {
        if (pt.label_y - pt.y).abs() > 3. {
            p.line(
                pt.x,
                top + pt.y,
                pt.x + OFFSET - 1.5,
                top + pt.label_y,
                "#909BA3",
            );
        }
    }
    for pt in &points {
        writeln!(p.0, r##"<g class="candidate-point"><title>{} · Phylogeny {:.6} · Model {:.6}</title><circle cx="{:.4}" cy="{:.4}" r="2" stroke="#FFFFFF" stroke-width="0.4"/></g>"##, xml(&pt.row.sample_id), pt.row.phylo_prob.unwrap(), pt.row.prob, pt.x, top + pt.y).unwrap();
    }
    for pt in &points {
        writeln!(
            p.0,
            r#"<text class="candidate-name" x="{:.2}" y="{:.2}">{}</text>"#,
            pt.x + OFFSET,
            top + pt.label_y + 2.35,
            pt.text
        )
        .unwrap();
    }
    p
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn candidate_names_stay_local_and_share_levels_only_when_they_fit() {
        let row = Comparison {
            condition: String::new(),
            sample_id: String::new(),
            name: None,
            prob: 1.,
            phylo_prob: Some(0.1),
            positive_candidate: Some(true),
        };
        let mut points = [35., 120., 128., 155., 243.].map(|x| LabeledPoint {
            row: &row,
            x,
            y: 0.,
            label_y: 0.,
            text: String::new(),
            width: 65.,
        });
        place_labels(&mut points, 220.);
        // Isolated points keep their own label directly beside them. Three
        // close points share the original level and one level on either side.
        assert_eq!(
            points.iter().map(|p| p.label_y).collect::<Vec<_>>(),
            [-PITCH, 0., 0., 0., PITCH]
        );
        for (i, p) in points.iter().enumerate() {
            for q in &points[..i] {
                assert!((p.x - q.x).abs() > p.width || (p.label_y - q.label_y).abs() >= PITCH);
            }
        }
    }
}
