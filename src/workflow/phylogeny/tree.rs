//! Rooted Newick. Nodes are allocated in preorder, so both likelihood passes
//! and the reader work without recursion, including on highly unbalanced trees.
use super::Lengths;
use anyhow::{Context, Result, bail, ensure};
use std::collections::HashSet;

#[derive(Default)]
pub(super) struct Node {
    pub name: String,
    pub children: Vec<usize>,
    pub length: f64,
}

struct Reader<'a>(&'a str);
impl Reader<'_> {
    fn take(&mut self, c: char) -> bool {
        if let Some(s) = self.0.strip_prefix(c) {
            self.0 = s;
            true
        } else {
            false
        }
    }
    fn space(&mut self) -> Result<()> {
        loop {
            self.0 = self.0.trim_start();
            if !self.take('[') {
                return Ok(());
            }
            let mut depth = 1;
            let mut end = None;
            for (i, c) in self.0.char_indices() {
                match c {
                    '[' => depth += 1,
                    ']' => {
                        depth -= 1;
                        if depth == 0 {
                            end = Some(i);
                            break;
                        }
                    }
                    _ => (),
                }
            }
            let i = end.context("unterminated Newick comment")?;
            ensure!(
                !self.0[..i].trim().eq_ignore_ascii_case("&U"),
                "expected a rooted tree, found [&U]"
            );
            self.0 = &self.0[i + 1..];
        }
    }
    fn field(&mut self) -> &str {
        let n = self
            .0
            .find(|c: char| c.is_whitespace() || "(),:;[]'\"".contains(c))
            .unwrap_or(self.0.len());
        let (s, tail) = self.0.split_at(n);
        self.0 = tail;
        s
    }
    fn label(&mut self) -> Result<String> {
        let Some(q @ ('\'' | '"')) = self.0.chars().next() else {
            return Ok(self.field().to_owned());
        };
        self.take(q);
        let mut s = String::new();
        loop {
            let n = self.0.find(q).context("unterminated Newick label")?;
            s.push_str(&self.0[..n]);
            self.0 = &self.0[n + 1..];
            if !self.take(q) {
                return Ok(s);
            }
            s.push(q);
        }
    }
}

pub(super) fn parse(text: &str, mode: Lengths) -> Result<Vec<Node>> {
    let mut r = Reader(text.trim_start_matches('\u{feff}'));
    let mut nodes: Vec<Node> = vec![];
    let mut stack: Vec<usize> = vec![];
    let mut tips = HashSet::new();
    let mut closing = false;
    loop {
        r.space()?;
        let id = if closing {
            stack.pop().context("unexpected ')' in tree")?
        } else {
            let id = nodes.len();
            nodes.push(Node::default());
            if let Some(&p) = stack.last() {
                nodes[p].children.push(id)
            }
            if r.take('(') {
                stack.push(id);
                continue;
            }
            id
        };
        let node = &mut nodes[id];
        node.name = r.label()?;
        if node.children.is_empty() {
            ensure!(!node.name.trim().is_empty(), "missing Newick tip label");
            ensure!(
                tips.insert(node.name.clone()),
                "duplicate tip {}",
                node.name
            );
        }
        r.space()?;
        let length = if r.take(':') {
            r.space()?;
            let t: f64 = r.field().parse().context("invalid Newick length")?;
            ensure!(
                t.is_finite() && t >= 0.,
                "branch lengths must be finite and nonnegative"
            );
            r.space()?;
            Some(t)
        } else {
            None
        };
        if id == 0 {
            ensure!(r.take(';'), "expected ';' at end of rooted Newick tree");
            r.space()?;
            ensure!(
                r.0.is_empty() && tips.len() >= 2,
                "expected one tree with at least two tips"
            );
            return Ok(nodes);
        }
        node.length = match mode {
            Lengths::Unit => 1.,
            Lengths::Input => length.with_context(|| {
                format!(
                    "missing length at node {id}, supply lengths or set branch_length_mode: unit"
                )
            })?,
        };
        closing = r.take(')');
        if !closing && !r.take(',') {
            bail!("expected ',' or ')' after node {id}")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rooted_newick() {
        let n = parse(
            " [&R] (('a'' b':1e-2[&&NHX:id=1],β:0)98:2, c_d:1, \"x,y\":2 )root:1;",
            Lengths::Input,
        )
        .unwrap();
        assert_eq!(n[0].children, [1, 4, 5]);
        assert_eq!(n[1].name, "98");
        assert_eq!(n[2].name, "a' b");
        assert_eq!(n[2].length, 0.01);
        assert_eq!(n[3].name, "β");
        assert_eq!(n[4].name, "c_d");
        assert_eq!(n[5].name, "x,y");
        assert_eq!(parse("(a,b:0);", Lengths::Unit).unwrap()[2].length, 1.);
        for text in [
            "(a:0,b);",
            "(a:1,a:2);",
            "(a:-1,b:1);",
            "(a:NaN,b:1);",
            "(a:1,b:2,);",
            "[&U](a:1,b:2);",
            "(a:1,b:2);(c,d);",
            "((a:1,b:1);",
            "(a:1,b:2)[;",
            "('a:1,b:1);",
        ] {
            assert!(parse(text, Lengths::Input).is_err(), "{text}");
        }
    }
}
