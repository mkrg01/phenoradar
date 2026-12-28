//! PyMOL only draws an already selected structure. No executable input is
//! interpolated into the script; all user-controlled identifiers are data.
use super::{Candidate, Reference, Settings, table};
use anyhow::Result;
use serde_json::json;
use std::{fs, path::Path, process::Command};

pub(super) fn write(
    dir: &Path,
    r: &Reference,
    c: &Candidate,
    i: usize,
    settings: &Settings,
    anchors: &[super::functional::Anchor],
) -> Result<&'static str> {
    let st = &c.structure;
    let file = if st.path.extension().is_some_and(|s| s == "cif") {
        "structure.cif"
    } else {
        "structure.pdb"
    };
    fs::copy(&st.path, dir.join(file))?;
    fs::write(
        dir.join("reference.fa"),
        format!(">{}\n{}\n", r.accession, r.sequence),
    )?;
    let mut sites = table(&dir.join("sites.tsv"))?;
    let mut shown = vec![];
    for s in c.scores[i].ordered() {
        let mut s = s.clone();
        if s.status == "match"
            && s.raw_importance > 0.
            && shown.len() < settings.top_sites_per_orthogroup
        {
            s.displayed = true;
            shown.push(json!({"auth":s.auth_residue,"column":s.position_1based,"position":s.uniprot_position,"aa":s.reference_aa}));
        }
        sites.serialize(s)?;
    }
    sites.flush()?;
    let scene = json!({"file":file,"chain":st.chain,"sites":shown,"structure_id":st.structure_id,"accession":r.accession,
        "focus_min_plddt":settings.focus_min_plddt,"anchors":anchors,
        "orthogroup":r.orthogroup,"source":st.source,"orthodb_gene_ids":r.orthodb_gene_ids,"orthodb_release":settings.orthodb_release});
    fs::write(dir.join("scene.json"), serde_json::to_vec_pretty(&scene)?)?;
    fs::write(dir.join("render.py"), include_str!("render.py"))?;
    if !settings.render {
        return Ok("script_only");
    }
    let result = Command::new("pymol")
        .args(["-cq", "render.py"])
        .current_dir(dir)
        .output();
    let message = match result {
        Ok(out) if out.status.success() && complete(dir) => return Ok("rendered"),
        Ok(out) => format!(
            "{}\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        ),
        Err(e) => e.to_string(),
    };
    fs::write(dir.join("render.log"), message)?;
    super::super::warn(format!(
        "PyMOL did not render {}. Run pymol -cq render.py in {} to retry.",
        st.structure_id,
        dir.display()
    ));
    Ok("render_failed")
}

// PyMOL can return success even when a script stops before saving the session.
fn complete(dir: &Path) -> bool {
    let Ok(data) = fs::read(dir.join("render_views.json")) else {
        return false;
    };
    let Ok(report) = serde_json::from_slice::<serde_json::Value>(&data) else {
        return false;
    };
    let Some(views) = report["views"].as_object() else {
        return false;
    };
    let exists = |name: &str| {
        dir.join(name)
            .metadata()
            .is_ok_and(|m| m.is_file() && m.len() > 0)
    };
    exists("sites.pse")
        && ["front", "side", "top"]
            .iter()
            .all(|name| views.contains_key(*name) && exists(&format!("{name}.png")))
}

#[test]
fn completion_requires_each_overview_and_session() {
    let temp = tempfile::tempdir().unwrap();
    let dir = temp.path();
    for file in ["front.png", "side.png", "sites.pse"] {
        fs::write(dir.join(file), b"x").unwrap();
    }
    assert!(!complete(dir));
    let report = json!({"views":{"front":{}, "side":{}, "top":{}}});
    fs::write(dir.join("render_views.json"), report.to_string()).unwrap();
    assert!(!complete(dir));
    fs::write(dir.join("top.png"), b"").unwrap();
    assert!(!complete(dir));
    fs::write(dir.join("top.png"), b"x").unwrap();
    assert!(complete(dir));
    fs::write(dir.join("sites.pse"), b"").unwrap();
    assert!(!complete(dir));
}
