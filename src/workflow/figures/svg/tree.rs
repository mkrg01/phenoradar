//! Rectangular phylograms. All geometry is in points. Keep every tip in
//! input order, including those with no molecular prediction.
use super::super::tables::tree::{Tree, Value, View};
use super::{Canvas, GRID, INK, Settings, number, width, wrap, xml};
use std::fmt::Write;
const LEFT: f64 = 10.;
const TOP: f64 = 55.;
const STEP: f64 = 10.5;
const SECONDARY: &str = "#64707A";
const BLANK: &str = "#E4E7E9";

struct Layout {
    order: Vec<usize>,
    x: Vec<f64>,
    y: Vec<f64>,
    step: f64,
    bottom: f64,
    edge: f64,
    span: f64,
    scale: f64,
}
impl Layout {
    fn new(v: &View) -> Self {
        let tree = &v.tree.nodes;
        let mut order = vec![];
        let mut pending = vec![v.root];
        let mut tips = 0;
        let mut x = vec![0.; tree.len()];
        let mut y = vec![0.; tree.len()];
        let mut distance = 0_f64;
        while let Some(i) = pending.pop() {
            order.push(i);
            if tree[i].children.is_empty() {
                tips += 1;
            }
            for &j in tree[i].children.iter().rev() {
                x[j] = x[i] + tree[j].branch_length.unwrap();
                distance = distance.max(x[j]);
                pending.push(j);
            }
        }
        let step = if v.compact {
            (560. / tips as f64).min(4.)
        } else {
            STEP
        };
        let span = if v.compact { 255. } else { 145. };
        let scale = if distance > 0. { span / distance } else { 0. };
        let mut row = 0;
        for &i in &order {
            x[i] = LEFT + x[i] * scale;
            if tree[i].children.is_empty() {
                y[i] = TOP + (row as f64 + 0.5) * step;
                row += 1;
            }
        }
        for &i in order.iter().rev() {
            let children = &tree[i].children;
            if let (Some(&a), Some(&b)) = (children.first(), children.last()) {
                y[i] = (y[a] + y[b]) / 2.;
            }
        }
        Self {
            order,
            x,
            y,
            step,
            bottom: TOP + tips as f64 * step,
            edge: LEFT + span,
            span,
            scale,
        }
    }
}

pub(super) fn tint(a: &str, b: &str, t: f64) -> String {
    let rgb = |i| {
        let channel = |c: &str| u8::from_str_radix(&c[i..i + 2], 16).unwrap() as f64;
        (channel(a) * (1. - t) + channel(b) * t).round() as u8
    };
    format!("#{:02X}{:02X}{:02X}", rgb(1), rgb(3), rgb(5))
}
pub(super) fn state_color(p: f64, c: &Settings) -> String {
    tint(
        "#F5F6F4",
        if p < 0.5 {
            &c.colors.trait_0
        } else {
            &c.colors.trait_1
        },
        (2. * p - 1.).abs(),
    )
}

fn split(p: &mut Canvas, x: f64, y: f64, q: f64, c: &Settings) {
    let r = 2.25;
    let green = &c.colors.trait_1;
    p.circle(
        x,
        y,
        r,
        if q > 0.9999 { green } else { &c.colors.trait_0 },
        true,
        1.,
    );
    if (0.0001..=0.9999).contains(&q) {
        let a = std::f64::consts::TAU * q;
        write!(
            p.0,
            r#"<path d="M{x:.3} {y:.3}v-{r}A{r} {r} 0 {} 1 {:.3} {:.3}Z" fill="{green}"/>"#,
            u8::from(q > 0.5),
            x + r * a.sin(),
            y - r * a.cos()
        )
        .unwrap();
    }
}
fn branches(p: &mut Canvas, v: &View, l: &Layout, c: &Settings) {
    let nodes = &v.tree.nodes;
    let stroke = (l.step * 0.55).min(0.55);
    for &i in &l.order {
        let n = &nodes[i];
        let x = l.x[i];
        let y = l.y[i];
        let mut d = String::new();
        if i != v.root {
            write!(d, "M{:.3} {y:.3}H{x:.3}", l.x[n.parent as usize]).unwrap();
        }
        if let (Some(&a), Some(&b)) = (n.children.first(), n.children.last()) {
            write!(d, "M{x:.3} {:.3}V{:.3}", l.y[a], l.y[b]).unwrap();
        } else if !v.compact && l.edge - x > 1. {
            write!(p.0,r#"<path d="M{x:.3} {y:.3}H{:.3}" fill="none" stroke="{GRID}" stroke-width="0.4" stroke-dasharray="1.2 1.4"/>"#,l.edge).unwrap();
        }
        let color = if v.compact {
            state_color(n.p_1, c)
        } else {
            SECONDARY.to_string()
        };
        write!(p.0,r#"<path d="{d}" stroke="{color}" fill="none" stroke-width="{stroke:.3}"><title>Branch {i} {} · P(1) = {:.5}</title></path>"#,xml(&n.name),n.p_1).unwrap();
    }
    if !v.compact {
        for &i in &l.order {
            let n = &nodes[i];
            if n.children.is_empty() {
                continue;
            }
            write!(
                p.0,
                "<g data-branch-id=\"{i}\"><title>Node {i} {} · P(1) = {:.5}</title>",
                xml(&n.name),
                n.p_1
            )
            .unwrap();
            split(p, l.x[i], l.y[i], n.p_1, c);
            p.0.push_str("</g>");
        }
    }
    if l.scale > 0. {
        let target = l.span / l.scale / 4.;
        let step = 10f64.powf(target.log10().floor());
        let value = step
            * if target >= 5. * step {
                5.
            } else if target >= 2. * step {
                2.
            } else {
                1.
            };
        let x = LEFT + value * l.scale;
        let y = l.bottom + 7.;
        p.line(LEFT, y, x, y, INK);
        for u in [LEFT, x] {
            p.line(u, y - 1.6, u, y + 1.6, INK)
        }
        p.text(x + 4., y + 2.3, &number(value), "start");
    }
}

const GROUPS: [(&str, &str); 7] = [
    ("AILMV", "#AFCBDD"),
    ("FWY", "#C7B6D8"),
    ("STNQ", "#ABD8C8"),
    ("DE", "#EFAD91"),
    ("KRH", "#8DAADB"),
    ("GP", "#DFD4A7"),
    ("C", "#EAC975"),
];
pub(super) fn gradient(p: &mut Canvas, x: f64, y: f64, w: f64, f: impl Fn(f64) -> String) {
    // A continuous fill avoids hairline gaps between adjacent rectangles.
    let id = format!("scale-{}", p.0.len());
    write!(p.0, r#"<defs><linearGradient id="{id}">"#).unwrap();
    for i in 0..=20 {
        let u = i as f64 / 20.;
        write!(p.0, r#"<stop offset="{u}" stop-color="{}"/>"#, f(u)).unwrap();
    }
    p.0.push_str("</linearGradient></defs>");
    p.rect(x, y, w, 5., &format!("url(#{id})"));
}
fn feature_cell(
    p: &mut Canvas,
    (x, y): (f64, f64),
    h: f64,
    value: Option<&Value>,
    c: &Settings,
    limit: f64,
    compact: bool,
) {
    let w = 11.;
    let t = y - h / 2.;
    match value {
        None => {
            p.rect(x, t, w, h, BLANK);
            if !compact {
                p.line(x + 4., y, x + 7., y, SECONDARY)
            }
        }
        Some(Value::Tpm(v)) => {
            let color = tint(
                "#F6FAFC",
                &c.colors.accent,
                v.ln_1p() / std::f64::consts::LN_2 / limit,
            );
            write!(p.0, "<g><title>{v} TPM</title>").unwrap();
            p.rect(x, t, w, h, &color);
            p.0.push_str("</g>");
        }
        Some(Value::Residues(values)) => {
            let mut left = x;
            let mut label = "·".to_owned();
            for &(a, f) in values {
                let color = GROUPS
                    .iter()
                    .find(|g| g.0.contains(a))
                    .map_or(BLANK, |g| g.1);
                write!(p.0, "<g><title>{a} {:.1}%</title>", 100. * f).unwrap();
                p.rect(left, t, w * f, h, color);
                left += w * f;
                p.0.push_str("</g>");
                if f > 0.5 {
                    label = a.to_string()
                }
            }
            if !compact {
                p.text(x + w / 2., y + 2.4, &label, "middle")
            }
        }
    }
}

fn axis(p: &mut Canvas, x: f64, bottom: f64, label: &str) {
    p.text(x + 31., 32., label, "middle");
    for i in 0..=2 {
        let xx = x + i as f64 * 31.;
        p.text(xx, 44., ["0", "0.5", "1"][i], "middle");
        if i == 1 {
            p.dashed(xx, 49., xx, bottom)
        } else {
            p.line(xx, 49., xx, bottom, GRID)
        }
    }
}
fn max_tpm(tree: &Tree) -> f64 {
    tree.columns
        .values()
        .flat_map(|c| c.values.values())
        .filter_map(|v| match v {
            Value::Tpm(t) => Some(*t),
            _ => None,
        })
        .fold(0., f64::max)
}
pub(super) fn draw(title: &str, v: &View, c: &Settings) -> Canvas {
    let l = Layout::new(v);
    let tree = &v.tree;
    let compact = v.compact;
    let mut tips = l
        .order
        .iter()
        .map(|&i| &tree.nodes[i])
        .filter(|n| n.children.is_empty())
        .map(|n| &tree.tips[&n.name]);
    let has_model = tips.clone().any(|s| s.prob.is_some());
    let has_ranges = tips.clone().any(|s| s.refit_prob_min.is_some());
    let has_phylo = tips.any(|s| s.phylo_prob.is_some());
    let aa = tree.columns.values().any(|f| f.site.is_some());
    let trait_x = l.edge + 13.;
    let model_x = trait_x + 18.;
    let phylo_x = model_x
        + if !has_model {
            0.
        } else if compact {
            if has_ranges { 45. } else { 15. }
        } else {
            82.
        };
    let start = phylo_x
        + if !has_phylo {
            if compact && has_model { 6. } else { 0. }
        } else if compact {
            20.
        } else {
            78.
        };
    let tips_x = start + tree.columns.len() as f64 * 12. + 5.;
    let label_width = if compact {
        0.
    } else {
        l.order
            .iter()
            .map(|&i| &tree.nodes[i])
            .filter(|n| n.children.is_empty())
            .map(|n| n.name.chars().map(width).sum::<f64>())
            .fold(0., f64::max)
    };
    let [extra0, extra1] = super::state_padding(c);
    let shift = extra0 + extra1;
    let w = (tips_x + label_width + 10.).max(if compact { 370. } else { 430. } + shift);
    let limit = (max_tpm(tree).ln_1p() / std::f64::consts::LN_2)
        .ceil()
        .max(1.);
    let mut key = vec![];
    for (i, col) in &tree.columns {
        let label = if let Some(site) = col.site {
            format!("{} · site {site}", col.label)
        } else {
            col.label.clone()
        };
        for (j, line) in wrap(&label, w - 38.).into_iter().enumerate() {
            key.push((if j == 0 { i.to_string() } else { String::new() }, line))
        }
    }
    let foot = if key.is_empty() {
        18.
    } else {
        44. + key.len() as f64 * 9.
    };
    let mut p = Canvas::new(title, w, l.bottom + foot);
    branches(&mut p, v, &l, c);
    let h = if compact { l.step + 0.01 } else { l.step - 0.6 };

    // Shared trait colours, with marker shapes distinguishing the source.
    for (x, name, color) in [
        (10., c.state(0), &c.colors.trait_0),
        (57. + extra0, c.state(1), &c.colors.trait_1),
    ] {
        p.rect(x, 7., 6., 6., color);
        p.text(x + 10., 12.5, name, "start");
    }
    if compact {
        p.text(111. + shift, 12.5, "P(1)", "start");
        p.text(
            209. + shift,
            12.5,
            &format!("{} tips", tree.tips.len()),
            "start",
        );
        gradient(&mut p, 132. + shift, 7., 66., |t| state_color(t, c));
        p.text(132. + shift, 22., "0", "middle");
        p.text(165. + shift, 22., "0.5", "middle");
        p.text(198. + shift, 22., "1", "middle");
        // Rotate about the bottom of every heading, on its own track's centre.
        let mut header = |x: f64, name: &str| {
            let y = TOP - 4.;
            write!(p.0, r#"<g transform="rotate(-90 {x} {y})">"#).unwrap();
            p.text(x, y + 2.35, name, "start");
            p.0.push_str("</g>");
        };
        header(trait_x, "Trait");
        if has_model {
            header(model_x + 5.5, "Model");
        }
        if has_ranges {
            header(model_x + 20.5, "Refit min");
            header(model_x + 35.5, "Refit max");
        }
        if has_phylo {
            header(phylo_x + 5.5, "ASR");
        }
    } else {
        split(&mut p, 108. + shift, 10., 0.55, c);
        p.text(115. + shift, 12.5, "Ancestral state", "start");
        p.text(trait_x, 38., "Trait", "middle");
        if has_model {
            p.circle(187. + shift, 10., 1.95, INK, true, 1.);
            p.text(194. + shift, 12.5, "Held-out CV", "start");
            p.diamond(246. + shift, 10., 3.3, &c.colors.accent);
            p.text(253. + shift, 12.5, "Target", "start");
            if has_ranges {
                p.line(289. + shift, 10., 303. + shift, 10., INK);
                p.text(307. + shift, 12.5, "Block-removal range", "start");
            }
            axis(&mut p, model_x, l.bottom, "Model P(1)");
        }
        if has_phylo {
            axis(&mut p, phylo_x, l.bottom, "Phylogeny P(1)");
        }
    }
    if !tree.columns.is_empty() {
        p.text(
            start + 6. * tree.columns.len() as f64,
            if compact { 36. } else { 30. },
            if aa { "Site" } else { "OG" },
            "middle",
        );
        for (k, rank) in tree.columns.keys().enumerate() {
            p.text(
                start + k as f64 * 12. + 5.5,
                if compact { 49. } else { 44. },
                &rank.to_string(),
                "middle",
            );
        }
    }

    for &i in &l.order {
        let n = &tree.nodes[i];
        if !n.children.is_empty() {
            continue;
        }
        let y = l.y[i];
        let s = &tree.tips[&n.name];
        let label = |a: Option<f64>| a.map_or_else(|| "–".into(), |t| format!("{t:.4}"));
        writeln!(
            p.0,
            r#"<g data-branch-id="{i}"><title>{} · {} · model {} · phylogeny {}</title>"#,
            xml(&n.name),
            xml(&s.source),
            label(s.prob),
            label(s.phylo_prob)
        )
        .unwrap();
        if let Some(state) = s.observed_state {
            let h = if compact { h } else { 6.5 };
            p.rect(
                trait_x - 3.25,
                y - h / 2.,
                6.5,
                h,
                if state == 1 {
                    &c.colors.trait_1
                } else {
                    &c.colors.trait_0
                },
            );
        } else if !compact {
            p.line(trait_x - 1.7, y, trait_x + 1.7, y, SECONDARY);
        }
        if compact {
            for (x, prob) in [
                (model_x, s.prob),
                (model_x + 15., s.refit_prob_min),
                (model_x + 30., s.refit_prob_max),
                (phylo_x, s.phylo_prob),
            ] {
                if let Some(v) = prob {
                    p.rect(x, y - h / 2., 11., h, &state_color(v, c))
                }
            }
        } else {
            if let (Some(a), Some(b)) = (s.refit_prob_min, s.refit_prob_max) {
                let x = model_x + 62. * a;
                let u = model_x + 62. * b;
                p.line(x, y, u, y, INK);
                for e in [x, u] {
                    p.line(e, y - 1.7, e, y + 1.7, INK);
                }
            }
            if let Some(prob) = s.prob {
                let x = model_x + 62. * prob;
                if s.source == "cv" {
                    p.circle(x, y, 1.95, INK, true, 1.)
                } else {
                    p.diamond(x, y, 3.3, &c.colors.accent)
                }
            }
            if let Some(prob) = s.phylo_prob {
                p.circle(phylo_x + 62. * prob, y, 1.95, &c.colors.trait_1, true, 1.)
            }
            p.text(tips_x, y + 2.35, &n.name, "start");
        }
        for (k, col) in tree.columns.values().enumerate() {
            feature_cell(
                &mut p,
                (start + k as f64 * 12., y),
                h,
                col.values.get(&n.name),
                c,
                limit,
                compact,
            )
        }
        p.0.push_str("</g>");
    }
    if !key.is_empty() {
        let y = l.bottom + 21.;
        if aa {
            for (i, (label, color)) in GROUPS.iter().enumerate() {
                let x = 10. + i as f64 * 41.;
                p.rect(x, y, 7., 7., color);
                p.text(x + 10., y + 6., label, "start");
            }
        } else {
            p.text(10., y + 5., "log₂(TPM + 1)", "start");
            p.text(72., y + 5., "0", "end");
            gradient(&mut p, 76., y, 63., |t| {
                tint("#F6FAFC", &c.colors.accent, t)
            });
            p.text(143., y + 5., &number(limit), "start");
        }
        let x = if aa { 294. } else { 174. };
        p.rect(x, y, 7., 7., BLANK);
        p.text(x + 11., y + 6., "Missing", "start");
        for (j, (id, text)) in key.iter().enumerate() {
            let y = l.bottom + 39. + 9. * j as f64;
            p.text(18., y, id, "end");
            p.text(24., y, text, "start");
        }
    }
    p
}

#[test]
fn overview_headers_share_a_bottom_edge() {
    let tree = Tree {
        nodes: std::rc::Rc::new(
            serde_json::from_str(r#"[{"branch_id":0,"parent":-1,"name":"a","p_1":0.8}]"#).unwrap(),
        ),
        tips: serde_json::from_str(
            r#"{"a":{"condition":"A","sample_id":"a","source":"external_test",
             "n_predictions":1,"prob":0.9,"phylo_prob":0.8,"refit_prob_min":0.7,"refit_prob_max":0.95}}"#,
        )
        .unwrap(),
        columns: Default::default(),
    };
    let mut view = View {
        tree: tree.into(),
        root: 0,
        compact: true,
    };
    let svg = draw("Overview", &view, &Settings::default()).0;
    for name in ["Trait", "Model", "Refit min", "Refit max", "ASR"] {
        assert!(svg.contains(&format!(
            r#"y="{:.2}" text-anchor="start">{name}</text>"#,
            TOP - 4. + 2.35
        )));
    }
    let tree = std::rc::Rc::get_mut(&mut view.tree).unwrap();
    tree.tips.get_mut("a").unwrap().phylo_prob = None;
    assert!(
        !draw("Overview", &view, &Settings::default())
            .0
            .contains(">ASR<")
    );
    view.compact = false;
    assert!(
        !draw("Tree", &view, &Settings::default())
            .0
            .contains("Phylogeny P(1)")
    );
}
