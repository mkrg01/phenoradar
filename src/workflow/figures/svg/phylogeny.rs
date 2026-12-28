use super::super::tables::Comparison;
use super::{Canvas, GRID, INK, Settings, number, width, xml};
use std::fmt::Write;

pub(super) fn scatter(title: &str, rows: &[Comparison], c: &Settings) -> Canvas {
    let mut p = Canvas::new(title, 238., 236.);
    let x = |v: f64| 35. + 190. * v;
    let y = |v: f64| 201. - 190. * v;
    p.line(x(0.), y(0.), x(1.), y(1.), GRID);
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
    for highlight in [false, true] {
        for row in rows
            .iter()
            .filter(|r| (r.positive_candidate == Some(true)) == highlight)
        {
            write!(p.0, "<g><title>{}</title>", xml(&row.sample_id)).unwrap();
            let (color, opacity) = if highlight {
                (&c.colors.trait_1, 0.83)
            } else {
                (&c.colors.trait_0, 0.38)
            };
            p.circle(
                x(row.phylo_prob.unwrap()),
                y(row.prob),
                1.45,
                color,
                true,
                opacity,
            );
            p.0.push_str("</g>");
        }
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
