//! Small editable SVG panels. Dimensions and font sizes are in printer's points.
use super::{
    Settings,
    tables::{Panel, Point},
};
use std::fmt::Write;

const INK: &str = "#20262B";
const GRID: &str = "#DDE1E4";
pub(super) fn xml(s: &str) -> String {
    s.chars()
        .filter(|&c| c >= ' ' || matches!(c, '\t' | '\n' | '\r'))
        .collect::<String>()
        .replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}
struct Canvas(String);
impl Canvas {
    fn new(title: &str, w: f64, h: f64) -> Self {
        Self(format!(
            r##"<svg xmlns="http://www.w3.org/2000/svg" width="{:.3}mm" height="{:.3}mm" viewBox="0 0 {w} {h}" font-family="Arial, Liberation Sans, sans-serif" font-size="7" fill="{INK}" role="img">
<title>{}</title>
<rect width="{w}" height="{h}" fill="#FFFFFF"/>
"##,
            w * 25.4 / 72.,
            h * 25.4 / 72.,
            xml(title)
        ))
    }
    fn text(&mut self, x: f64, y: f64, t: &str, anchor: &str) {
        writeln!(
            self.0,
            r#"<text x="{x:.2}" y="{y:.2}" text-anchor="{anchor}">{}</text>"#,
            xml(t)
        )
        .unwrap()
    }
    fn line(&mut self, x: f64, y: f64, u: f64, v: f64, color: &str) {
        writeln!(self.0,r#"<line x1="{x:.2}" y1="{y:.2}" x2="{u:.2}" y2="{v:.2}" stroke="{color}" stroke-width="0.5"/>"#).unwrap()
    }
    fn circle(&mut self, x: f64, y: f64, r: f64, c: &str, solid: bool, opacity: f64) {
        let fill = if solid { c } else { "#FFFFFF" };
        writeln!(self.0,r#"<circle cx="{x:.2}" cy="{y:.2}" r="{r}" fill="{fill}" stroke="{c}" stroke-width="0.65" opacity="{opacity}"/>"#).unwrap()
    }
    fn tick(&mut self, x: f64, y: f64, label: &str) {
        self.line(x, y, x, y + 2.6, INK);
        self.text(x, y + 10., label, "middle");
    }
    fn bar(&mut self, x: f64, y: f64, w: f64, c: &str) {
        writeln!(
            self.0,
            r#"<rect x="{x}" y="{:.2}" width="{w:.3}" height="6.4" fill="{c}"/>"#,
            y - 3.2
        )
        .unwrap()
    }
}

// Approximate Arial advances conservatively, including long unbroken IDs.
fn width(c: char) -> f64 {
    (match c {
        'i' | 'l' | '!' | '.' | ',' | ':' | ';' | ' ' | 'I' | '|' => 0.30,
        'f' | 't' | 'r' | '-' | '(' | ')' | '/' => 0.4,
        'm' | 'w' | 'M' | 'W' | '@' => 1.,
        'A'..='Z' => 0.80,
        'a'..='z' | '0'..='9' | '₀'..='₉' => 0.61,
        _ => 1.08,
    }) * 7.
}
// The compact legends reserve 27 pt per state name, excluding the marker.
// Keep their spacing for short labels and add room only where needed.
fn state_padding(c: &Settings) -> [f64; 2] {
    c.trait_state_labels
        .each_ref()
        .map(|label| (label.chars().map(width).sum::<f64>().ceil() - 27.).max(0.))
}

// Use the tallest label once per panel so the geometry never encodes label length.
fn row_height<'a>(labels: impl Iterator<Item = &'a str>, room: f64) -> f64 {
    let lines = labels.map(|s| wrap(s, room).len()).max().unwrap_or(1);
    3.5 + 8.5 * lines as f64
}

fn wrap(text: &str, limit: f64) -> Vec<String> {
    let mut lines = vec![];
    let mut line = String::new();
    let mut used = 0.;
    for word in text.split_whitespace() {
        let len = word.chars().map(width).sum::<f64>();
        if !line.is_empty() {
            if used + width(' ') + len > limit {
                lines.push(std::mem::take(&mut line));
                used = 0.;
            } else {
                line.push(' ');
                used += width(' ');
            }
        }
        for ch in word.chars() {
            if used + width(ch) > limit {
                lines.push(std::mem::take(&mut line));
                used = 0.;
            }
            line.push(ch);
            used += width(ch);
        }
    }
    lines.push(line);
    lines
}
fn number(v: f64) -> String {
    if v != 0. && v.abs() < 0.001 {
        return format!("{v:.1e}");
    }
    format!("{v:.3}")
        .trim_end_matches('0')
        .trim_end_matches('.')
        .to_owned()
}

#[derive(Clone, Copy)]
enum Scale {
    Linear,
    Log2,
    Log2OnePlus,
}

impl Scale {
    fn position(self, value: f64) -> f64 {
        match self {
            Self::Linear => value,
            Self::Log2 => value.log2(),
            Self::Log2OnePlus => (1. + value).log2(),
        }
    }

    fn label(self, axis: &str) -> &str {
        match self {
            Self::Log2OnePlus => "Enrichment (observed / expected) · log₂(1 + ratio) scale",
            _ => axis,
        }
    }
}

fn ratio_axis(min: f64, max: f64) -> (Vec<f64>, f64, f64, Scale) {
    // A term can have zero importance in some folds and a very large
    // enrichment in others. Keep zero and the null ratio (1) distinct.
    if min == 0. && max > 3. {
        let hi = max.log2().ceil() as i32;
        let stride = (hi + 4) / 5;
        let mut ticks = vec![0., 1.];
        ticks.extend((1..=hi).filter(|i| i % stride == 0).map(|i| 2f64.powi(i)));
        let scale = Scale::Log2OnePlus;
        let end = scale.position(max.max(*ticks.last().unwrap()));
        (ticks, 0., end + 0.22, scale)
    } else if min > 0. && (max > 3. || min < 0.45) {
        let lo = min.log2().floor() as i32;
        let hi = max.max(1.).log2().ceil() as i32;
        let stride = ((hi - lo + 5) / 6).max(1);
        let ticks = (lo..=hi)
            .filter(|x| x % stride == 0)
            .map(|x| 2f64.powi(x))
            .collect::<Vec<_>>();
        (ticks, lo as f64 - 0.22, hi as f64 + 0.22, Scale::Log2)
    } else {
        let span = (max.max(1.) - min).max(0.1);
        let step = [0.025, 0.05, 0.1, 0.2, 0.5, 1.0]
            .into_iter()
            .find(|x| x * 5. >= span)
            .unwrap_or((span / 4.).ceil());
        let lo = 1. - ((1. - min) / step).ceil() * step;
        let n = ((max.max(1.) - lo) / step).ceil().max(1.) as usize;
        (
            (0..=n).map(|i| lo + step * i as f64).collect(),
            (lo - step * 0.18).max(0.),
            lo + step * (n as f64 + 0.18),
            Scale::Linear,
        )
    }
}

fn ranked(title: &str, items: &[Point], axis: &str, enrich: bool, c: &Settings) -> Canvas {
    let label_width = items
        .iter()
        .map(|e| e.label.chars().map(width).sum::<f64>())
        .fold(0., f64::max)
        .clamp(68., 270.);
    let left = (label_width + 13.).ceil();
    let effective = items.iter().any(|r| r.effective_ogs.is_some());
    let right = left
        + if effective {
            152.
        } else if enrich {
            207.
        } else {
            236.
        };
    let mut y = if enrich { 18. } else { 5. };
    let row_height = row_height(items.iter().map(|e| e.label.as_str()), label_width);
    let labels: Vec<_> = items
        .iter()
        .map(|e| {
            let lines = wrap(&e.label, label_width);

            y += row_height;
            (y - row_height / 2., lines)
        })
        .collect();
    let bottom = y + 2.;
    let top = if enrich { 17. } else { 4. };
    let counts = items.iter().any(|r| r.member_ogs.is_some());
    let adj_x = right
        + if effective {
            115.
        } else if counts {
            78.
        } else {
            46.
        };
    let floor = items.iter().find_map(|r| r.resolution);
    let mut p = Canvas::new(
        title,
        if enrich { adj_x + 7. } else { right + 14. },
        bottom + if floor.is_some() { 40. } else { 27. },
    );
    let max = items.iter().map(|e| e.value).fold(0., f64::max);
    let (ticks, low, high, scale) = if enrich {
        let min = items.iter().map(|e| e.value).fold(1., f64::min);
        ratio_axis(min, max)
    } else {
        let step = 10f64.powf((max / 4.).log10().floor());
        let unit = [1., 2., 2.5, 5., 10.]
            .into_iter()
            .map(|v| v * step)
            .find(|v| v * 5. >= max)
            .unwrap_or(10. * step);
        let count = (max / unit).ceil() as usize;
        (
            (0..=count).map(|i| i as f64 * unit).collect(),
            0.,
            unit * count as f64,
            Scale::Linear,
        )
    };
    let x = |v: f64| left + (scale.position(v) - low) / (high - low) * (right - left);
    for tick in ticks {
        let pos = x(tick);
        p.line(pos, top, pos, bottom, GRID);
        p.tick(pos, bottom, &number(tick));
    }
    if enrich {
        if counts {
            p.text(right + 33., 10., "OGs", "end");
        }
        if effective {
            p.text(right + 69., 10., "Eff. OGs", "end");
        }
        p.text(adj_x, 10., "Adjusted P", "end");
        p.line(x(1.), top, x(1.), bottom, "#737D89");
    }
    for ((mid, lines), e) in labels.iter().zip(items) {
        writeln!(p.0, "<g><title>{}</title>", xml(&e.label)).unwrap();
        for (i, line) in lines.iter().enumerate() {
            p.text(
                left - 6.,
                mid + 2.35 + (i as f64 - (lines.len() - 1) as f64 / 2.) * 8.5,
                line,
                "end",
            );
        }
        if enrich {
            p.line(x(1.), *mid, x(e.value), *mid, &c.colors.accent);
            p.circle(
                x(e.value),
                *mid,
                2.5,
                &c.colors.accent,
                e.adjusted < 0.05,
                1.,
            );
            let adj = if e.adjusted >= 0.0495 && e.adjusted < 0.05 {
                "<0.050".to_owned()
            } else if e.adjusted < 0.001 {
                "<0.001".to_owned()
            } else {
                format!("{:.3}", e.adjusted)
            };
            if let Some(count) = e.member_ogs {
                p.text(right + 33., mid + 2.35, &count.to_string(), "end");
            }
            if let Some(n) = e.effective_ogs {
                p.text(right + 69., mid + 2.35, &format!("{n:.1}"), "end");
            }
            p.text(adj_x, mid + 2.35, &adj, "end");
            if e.resolution.is_some() {
                p.text(adj_x + 1., mid + 1., "*", "start");
            }
        } else {
            p.bar(left, *mid, x(e.value) - left, &c.colors.accent);
        }
        p.0.push_str("</g>\n");
    }
    if !enrich {
        p.line(left, top, left, bottom, INK);
    }
    p.line(left, bottom, right, bottom, INK);
    p.text(
        (left + right) / 2.,
        bottom + 22.,
        scale.label(axis),
        "middle",
    );
    if let Some(limit) = floor {
        p.text(
            adj_x,
            bottom + 34.,
            &format!("* Raw P at permutation limit ({limit:.2e})"),
            "end",
        );
    }
    p
}

mod audit;
mod diagnostics;
mod enrichment;
mod evidence;
mod selection;
pub(super) use evidence::individual;
mod models;
mod phylogeny;
mod probability;
mod profiles;
mod tree;

impl Canvas {
    fn vertical(&mut self, x: f64, y: f64, label: &str) {
        writeln!(self.0, r#"<g transform="rotate(-90 {x} {y})">"#).unwrap();
        self.text(x, y, label, "middle");
        self.0.push_str("</g>");
    }
    fn diamond(&mut self, x: f64, y: f64, r: f64, fill: &str) {
        writeln!(self.0,r##"<polygon points="{x:.3},{:.3} {:.3},{y:.3} {x:.3},{:.3} {:.3},{y:.3}" fill="{fill}" stroke="#FFFFFF" stroke-width="0.4"/>"##,y-r,x+r,y+r,x-r).unwrap();
    }
    fn dashed(&mut self, x: f64, y: f64, x2: f64, y2: f64) {
        self.0.push_str(r#"<g stroke-dasharray="2.5 2.5">"#);
        self.line(x, y, x2, y2, "#868F97");
        self.0.push_str("</g>");
    }
    fn rect(&mut self, x: f64, y: f64, w: f64, h: f64, color: &str) {
        writeln!(
            self.0,
            r#"<rect x="{x:.3}" y="{y:.3}" width="{w:.3}" height="{h:.3}" fill="{color}"/>"#
        )
        .unwrap();
    }
}

pub(super) fn pages(title: &str, panel: &Panel, style: &Settings) -> Vec<String> {
    if let Panel::Audit(super::tables::audit::Audit::Groups(rows)) = panel
        && rows.len() > 40
    {
        return rows
            .chunks(40)
            .enumerate()
            .map(|(i, page)| {
                let mut canvas = audit::groups_plot(&format!("{title} · {}", i + 1), page, style);
                canvas.0.push_str("</svg>\n");
                canvas.0
            })
            .collect();
    }
    if let Panel::TargetFolds(rows) = panel
        && rows.len() > 55
    {
        return rows
            .chunks(55)
            .enumerate()
            .map(|(i, page)| {
                let mut canvas = probability::targets(&format!("{title} · {}", i + 1), page, style);
                canvas.0.push_str("</svg>\n");
                canvas.0
            })
            .collect();
    }
    vec![draw(title, panel, style)]
}

pub(super) fn draw(title: &str, panel: &Panel, colors: &Settings) -> String {
    let mut p = match panel {
        Panel::Learning(v) => selection::learning(title, v, colors),
        Panel::Joint(v) => selection::grid(title, v, colors),
        Panel::Audit(v) => audit::draw(title, v, colors),
        Panel::Profiles(rows, v) => profiles::draw(title, rows, *v, colors),
        Panel::Tree(v) => tree::draw(title, v, colors),
        Panel::Importance(v, cv) => ranked(
            title,
            v,
            if *cv {
                "Mean OG importance (%)"
            } else {
                "OG importance (%)"
            },
            false,
            colors,
        ),
        Panel::Stability(rows) => enrichment::stability(title, rows, colors),
        Panel::Matrix(m) => enrichment::draw(title, m, colors),
        Panel::Enrichment(v) => ranked(title, v, "Enrichment (observed / expected)", true, colors),
        Panel::CandidateDifferences(v) => phylogeny::candidates(title, v, colors),
        Panel::ProbabilityScatter(v) => phylogeny::scatter(title, v),
        Panel::CandidateScatter(v) => phylogeny::candidate_scatter(title, v),
        Panel::Probabilities(v) => probability::by_trait(title, v, colors),
        Panel::Sensitivity(v) => evidence::sensitivity(title, v, colors),
        Panel::Contrasts(v) => evidence::contrasts(title, v, colors),
        Panel::ByFold(v) => probability::by_fold(title, v, colors),
        Panel::TargetFolds(rows) => probability::targets(title, rows, colors),
        Panel::Histogram(bins) => probability::histogram(title, bins, colors),
        Panel::Confusion(cells) => diagnostics::confusion(title, cells, colors),
        Panel::Curve(v) => diagnostics::curve(title, v, colors),
        Panel::Performance(v) => diagnostics::performance(title, v, colors),
        Panel::Signed(rows) => models::signed(title, rows, colors),
        Panel::Effects(v, heat) => models::effects(title, v, *heat, colors),
        Panel::Selection(v) => models::selection(title, v, colors),
        Panel::Robustness(v) => probability::robustness(title, v, colors),
    };
    p.0.push_str("</svg>\n");
    p.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scatter_uses_one_point_style_and_axis_aligned_guides() {
        let rows = [0.2, 0.8].map(|prob| super::super::tables::Comparison {
            condition: String::new(),
            sample_id: prob.to_string(),
            prob,
            phylo_prob: Some(0.3),
            positive_candidate: Some(prob >= 0.5),
            name: None,
        });
        let panel = Panel::ProbabilityScatter(rows.into());
        let svg = draw("Comparison", &panel, &Settings::default());
        let doc = roxmltree::Document::parse(&svg).unwrap();
        let points: Vec<_> = doc
            .descendants()
            .filter(|n| n.has_tag_name("circle"))
            .collect();
        assert_eq!(points.len(), 2);
        for attr in ["fill", "stroke", "opacity"] {
            assert_eq!(points[0].attribute(attr), points[1].attribute(attr));
        }
        assert_eq!(svg.matches("stroke-dasharray").count(), 2);
        for line in doc.descendants().filter(|n| n.has_tag_name("line")) {
            assert!(
                line.attribute("x1") == line.attribute("x2")
                    || line.attribute("y1") == line.attribute("y2")
            );
        }
    }

    #[test]
    fn confusion_matrix_leaves_room_for_either_state_label() {
        let panel = Panel::Confusion([[19, 1], [2, 18]]);
        for labels in [
            ["Non-C₄", "C₄"],
            ["Freshwater", "Marine"],
            ["Woody", "Herbaceous"],
        ] {
            let settings = Settings {
                trait_state_labels: labels.map(str::to_string),
                ..Settings::default()
            };
            let svg = draw("Confusion matrix", &panel, &settings);
            let doc = roxmltree::Document::parse(&svg).unwrap();
            for label in labels {
                let row = doc
                    .descendants()
                    .find(|n| {
                        n.has_tag_name("text")
                            && n.attribute("text-anchor") == Some("end")
                            && n.text() == Some(label)
                    })
                    .unwrap();
                let x = row.attribute("x").unwrap().parse::<f64>().unwrap();
                assert!(x >= label.chars().map(width).sum::<f64>() + 4., "{label}");
            }
            if labels[1] == "C₄" {
                assert!(svg.contains("viewBox=\"0 0 204 198\""));
            }
        }
    }

    #[test]
    fn enrichment_axes_include_zero_and_the_null_without_negative_ticks() {
        for max in [1., 3., 3.1, 123., 2085.] {
            let (ticks, lo, hi, scale) = ratio_axis(0., max);
            assert_eq!(ticks[0], 0.);
            assert!(ticks.contains(&1.));
            assert!(ticks.windows(2).all(|p| p[0] < p[1]));
            assert_eq!(lo, scale.position(0.));
            assert!(scale.position(max) < hi);
            assert!(scale.position(0.) < scale.position(1.));
            assert!(ticks.iter().all(|&t| scale.position(t) < hi));
        }
        assert!(matches!(ratio_axis(0.6, 1.4).3, Scale::Linear));
        assert!(matches!(ratio_axis(0.1, 150.).3, Scale::Log2));
    }
}
